"""Testes de regressao para R0-F2 (F10, F11, F12 e R1-config)."""
from __future__ import annotations

import asyncio
from pathlib import Path
import time

import aiohttp
from aiohttp import web
import pytest

from bench import PROFILE_3090_27B
from bench.fakes import V4Engine
from conftest import Fake, be, make_cfg
from pool_proxy import clock as clockmod, config as cfgmod
from pool_proxy.app import App
from pool_proxy.scheduler import MigrationOutcome, RxSysfsThermalCollector

DEPLOY_DIR = Path(__file__).resolve().parents[1] / "deploy"


class _V4Engine(V4Engine):
    """`V4Engine` + `cache_n` derivado do ultimo restore (o efeito da migracao quente).

    Unica diferenca em relacao ao duplo da bancada: o contrato v4 base ja' vem dele.
    """

    async def _chat(self, request):
        if self.restores and self.cache_n is None:
            last = next(reversed(self.restores.values()))
            self.cache_n = int(last["tokens"])
        return await super()._chat(request)

    async def _chat(self, request):
        if self.restores and self.cache_n is None:
            last = next(reversed(self.restores.values()))
            self.cache_n = int(last["tokens"])
        return await super()._chat(request)


async def _direct_v4_pair(tmp_path: Path):
    shared = tmp_path / "slots"
    shared.mkdir()
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"gguf-r0-f2")
    e1 = _V4Engine("rtx3090-27b", shared, PROFILE_3090_27B, np=2)
    e2 = _V4Engine("rx-27b", shared, PROFILE_3090_27B, np=2)
    await e1.start()
    await e2.start()
    cfg = cfgmod.from_dict({
        "models": ["local/pool", "qwen3.8-27b"],
        "backends": [
            {
                "name": "rtx3090-27b",
                "url": e1.url,
                "np": 2,
                "ctx_max": 131072,
                "models": ["local/pool", "qwen3.8-27b"],
                "engine_id": e1.engine_id,
                "engine_owner": "pool-proxy",
                "handoff_model_path": "/models/m.gguf",
                "handoff_gguf_path": str(gguf),
                "slotops_ledger_dir": str(tmp_path / "l1"),
            },
            {
                "name": "rx-27b",
                "url": e2.url,
                "np": 2,
                "ctx_max": 131072,
                "models": ["local/pool", "qwen3.8-27b"],
                "engine_id": e2.engine_id,
                "engine_owner": "pool-proxy",
                "handoff_model_path": "/models/m.gguf",
                "handoff_gguf_path": str(gguf),
                "slotops_ledger_dir": str(tmp_path / "l2"),
            },
        ],
        "settings": {
            "health_interval_s": 3600.0,
            "handoff_source_dir": str(shared),
            "handoff_target_dir": str(shared),
            "units": {
                "enabled": True,
                "default_mode": "S",
                "units": {
                    "u-3090": {"arch": "cuda", "vram_gib": 23.5},
                    "u-rx": {"arch": "hip", "vram_gib": 19.2},
                },
                "products": {"27b": {"ctx_min": 131072, "prefer": ["u-3090", "u-rx"]}},
                "modes": {
                    "S": {
                        "placements": [
                            {"product": "27b", "backend": "rtx3090-27b", "units": ["u-3090"], "model": "mi50-27b", "ctx": 131072},
                            {"product": "27b", "backend": "rx-27b", "units": ["u-rx"], "model": "qwen3.8-27b-rx7900xt", "ctx": 131072},
                        ]
                    }
                },
                "scheduler": {
                    "enabled": True,
                    "checkpoint_on_turn": True,
                    "rx_thermal_gate": False,
                    "migration_saturation_wait_s": 0.1,
                },
            },
        },
    })
    app = App(cfg)
    runner = web.AppRunner(app.build(), handler_cancellation=True)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
    return app, runner, url, aiohttp.ClientSession(), e1, e2


async def test_f10_direct_engine_save_checkpoint_and_warm_v4_migration(tmp_path):
    """F10: save/checkpoint/restore v4 funcionam em engines diretas (nao-router) com warm_v4 e tokens_saved > 0."""
    app, runner, url, http, e1, e2 = await _direct_v4_pair(tmp_path)
    try:
        hdr = {"x-session-id": "s-f10-direct"}
        txt = "x " * 1200
        async with http.post(
            url + "/v1/chat/completions",
            json={"model": "local/pool", "messages": [{"role": "user", "content": txt}]},
            headers=hdr,
        ) as r1:
            assert r1.status == 200, await r1.text()
            assert r1.headers.get("X-Pool-Backend") == "rtx3090-27b"

        rec = app.scheduler.vault.get("s-f10-direct")
        assert rec is not None and rec.v4_snapshot is not None, "checkpoint v4 deve ser salvo em engine direta"
        assert len(e1.saves) >= 1

        app.scheduler.set_board_draining("rtx3090-27b", True)
        async with http.post(
            url + "/v1/chat/completions",
            json={"model": "local/pool", "messages": [{"role": "user", "content": txt}]},
            headers=hdr,
        ) as r2:
            assert r2.status == 200, await r2.text()
            assert r2.headers.get("X-Pool-Backend") == "rx-27b"

        assert app.scheduler.migration_history, "migracao deveria ter sido registrada"
        mig = app.scheduler.migration_history[-1]
        assert mig.outcome == MigrationOutcome.WARM_V4, (mig.outcome, mig.error, mig.cold_fallback_reason)
        assert mig.tokens_saved > 0
        snap = app.scheduler.snapshot()
        assert snap["migrations"]["warm_v4"] == 1
        assert snap["migrations"]["tokens_saved"] > 0
        assert len(e2.restores) >= 1
    finally:
        await http.close()
        await runner.cleanup()
        await e1.stop()
        await e2.stop()


async def test_f11_worker_does_not_spin_with_system_clock():
    """F11: worker do scheduler com SystemClock dorme ~0.25s entre ciclos em vez de girar em falso."""
    a = Fake("a")
    await a.start()
    backends = [be(a, np=2, ctx_max=131072, kv_unified_ctx=131072)]
    cfg = make_cfg(
        backends,
        units={
            "enabled": True,
            "default_mode": "S",
            "units": {"u-a": {"arch": "cuda", "vram_gib": 23.5}},
            "products": {"27b": {"ctx_min": 131072, "prefer": ["u-a"]}},
            "modes": {"S": {"placements": [{"product": "27b", "backend": "a", "units": ["u-a"], "model": "m", "ctx": 131072}]}},
            "scheduler": {"enabled": True, "rx_thermal_gate": False},
        },
    )
    app = App(cfg)
    runner = web.AppRunner(app.build(), handler_cancellation=True)
    await runner.setup()
    try:
        assert app.clock is clockmod.SYSTEM
        sch = app.scheduler
        cycles = 0
        orig = sch._dispatch_pending

        async def counting():
            nonlocal cycles
            cycles += 1
            return await orig()

        sch._dispatch_pending = counting
        sch.start()
        t0 = time.monotonic()
        await asyncio.sleep(0.3)
        dt = time.monotonic() - t0
        await sch.stop()
        assert cycles <= 5, f"worker girando em falso com SystemClock: {cycles} ciclos em {dt:.2f}s"
    finally:
        await runner.cleanup()
        await a.stop()


@pytest.mark.parametrize("setup_rel", ["setups/s-ag.yaml", "setups/s-mix.yaml"])
def test_f12_product_of_recognizes_public_and_litellm_aliases(setup_rel: str):
    """F12: product_of() reconhece nomes publicos e aliases do LiteLLM para o produto certo."""
    cfg = cfgmod.load(str(DEPLOY_DIR / setup_rel))
    app = App(cfg)
    assert app.units is not None
    for name in ("local/pool", "qwen3.8-27b", "task/code", "task/dense", "claude-sonnet-4-6", "batch/27b", "mi50-27b"):
        assert app.units.product_of(name) == "27b", f"{setup_rel}: {name!r} -> {app.units.product_of(name)!r}"
    for name in ("qwen3.6-35b", "qwen3.6-35b-mhip", "task/moe", "task/vision", "amd/active", "batch/35b", "nvidia/qwen36-3090"):
        assert app.units.product_of(name) == "35b", f"{setup_rel}: {name!r} -> {app.units.product_of(name)!r}"


@pytest.mark.parametrize(
    "config_rel",
    ["setups/s-ag.yaml", "setups/s-mix.yaml", "config-r1-candidate.yaml"],
)
def test_r1_configs_scheduler_enabled_collectors_and_mutual_exclusion(config_rel: str, tmp_path: Path):
    """R1-config: configs S-AG, S-MIX e candidata R1 tem scheduler ligado, coletores e exclusao mutua."""
    cfg = cfgmod.load(str(DEPLOY_DIR / config_rel))
    sc = cfg.settings.units.scheduler
    assert sc.enabled is True, f"{config_rel}: scheduler deve estar enabled: true"
    assert sc.rx_expected_uuid == "GPU-2d4056c3af2f7817"
    assert sc.rx_sysfs_root == "/sys/bus/pci/devices/0000:85:00.0"
    assert sc.gpu_log_paths, f"{config_rel}: gpu_log_paths deve estar preenchido"

    # Valida que RxSysfsThermalCollector le o caminho PCI direto (/sys/bus/pci/devices/0000:85:00.0).
    # t2527: o diretorio FALSO nao precisa do nome PCI (`0000:85:00.0` tem `:`, proibido no
    # Windows — era a unica razao das 3 falhas desta linha na baseline do Windows). O caminho
    # de verdade continua sendo o da config, conferido acima.
    pci_dir = tmp_path / "pci-dev"
    (pci_dir / "hwmon" / "hwmon0").mkdir(parents=True)
    (pci_dir / "device").write_text("0x744c\n", encoding="ascii")
    (pci_dir / "unique_id").write_text("0x2d4056c3af2f7817\n", encoding="ascii")
    (pci_dir / "hwmon" / "hwmon0" / "power1_cap").write_text("238000000\n", encoding="ascii")
    (pci_dir / "hwmon" / "hwmon0" / "temp1_input").write_text("64000\n", encoding="ascii")
    (pci_dir / "power_dpm_force_performance_level").write_text("manual\n", encoding="ascii")
    (pci_dir / "pp_dpm_sclk").write_text("0: 500Mhz \n1: 1200Mhz \n2: 2075Mhz *\n", encoding="ascii")
    (pci_dir / "mem_info_vram_used").write_text(str(10 * 1024**3), encoding="ascii")
    (pci_dir / "mem_info_vram_total").write_text(str(20 * 1024**3), encoding="ascii")

    col = RxSysfsThermalCollector(str(pci_dir), expected_uuid=sc.rx_expected_uuid)
    therm, used, total = col.sample_sync()
    assert therm.in_contract is True, therm
    assert used > 9.0 and total > 19.0

    app = App(cfg)
    assert app.scheduler is not None
    # Exclusao mutua entre :8005 (u-hip-35b / amd-block-*) e :8002 (rx-27b) refletida no modelo
    # de placa. t2154/R1: o S-AG padrao da candidata passou a ser 27B na 3090 + 27B na RX solo
    # (:8002), entao o teste olha todo modo que declare um board `amd-block-*` (a exclusao e
    # calculada no build da placa a partir de TODOS os modos) em vez de so o setup padrao.
    modes = cfg.settings.units.modes
    checked = 0
    for mode_name in modes:
        app.scheduler.setup = mode_name
        app.scheduler._init_boards_for_setup(mode_name)
        for b in app.scheduler.boards.values():
            if b.backend.startswith("amd-block"):
                assert "rx-27b" in getattr(b, "exclusive_with", ()), (
                    f"{config_rel}/{mode_name}: {b.backend} deve refletir exclusao mutua com rx-27b"
                )
                checked += 1
    assert checked, f"{config_rel}: esperado board amd-block-* em algum modo"
