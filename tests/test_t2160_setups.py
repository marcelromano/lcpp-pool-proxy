"""t2160 — setups S-MIX/S-35N no scheduler: config, atuador de engine e `/pool/setup`.

Sem GPU, sem deploy: os duplos de `ParkOps`/`StateTransport` sao os do `test_r0_scheduler`
(reaproveitados para nao duplicar semantica de v4) e o atuador e testado com
`asyncio.create_subprocess_exec` monkeypatched (nada de ssh na suite).
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from aiohttp.test_utils import TestClient, TestServer

from pool_proxy import config as cfgmod
from pool_proxy.obs.metrics import Metrics
from pool_proxy.scheduler import BoardHealthSample, GlobalScheduler, ThermalState
from pool_proxy.units import EngineActuator, EndpointFacts, HostSample

V4 = {
    "contract": "mainline-v1.0.0+fork-cd18e6ef5",
    "family": "mainline-v1.0.0+fork",
    "kv_layout": "upstream-v1.0.0-rotation",
    "state_version": 4,
    "read_versions": [4],
    "write_versions": [4],
}
GGUF_27B = "/models/swift15-27b-gsqrco-iq3s-mtp/Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"
GGUF_35B_IQ4 = "/models/qwen3.6-35b-a3b-iq4xs/Qwen3.6-35B-A3B-IQ4_XS-4.19bpw.gguf"
GGUF_35B_IQ3 = "/models/qwen3.6-35b-a3b-iq3s/Qwen3.6-35B-A3B-IQ3_S-3.06bpw.gguf"


#: t2494/S3: `FakeClock`/`FakeProbe` vem da bancada (um dono por duplo); este modulo
#: continua reexportando os dois nomes porque seis arquivos de teste os importam daqui.
from bench.fakes import FakeClock, FakePark, FakeProbe  # noqa: E402

class Park(FakePark):
    """FakePark compartilhado + transporte v4 determinístico deste cenário t2160."""

    def __init__(self, clock: FakeClock, *, controls_engines: bool = True) -> None:
        super().__init__(running=("rtx3090-27b", "rx-27b"),
                         backends=("rtx3090-27b", "rx-27b", "rtx3090-35b",
                                   "amd-block-27b", "amd-block-35b"))
        self.clock = clock
        self.controls_engines = controls_engines
        # O fake antigo não publicava a dica opcional de produto ativo; preserve o contrato.
        self.active_product = None
        self.free.update({b: 2 for b in self.ready})
        facts = {
            "rtx3090-27b": EndpointFacts(model_path=GGUF_27B, gguf_sha256="a" * 64,
                                         state_contract=dict(V4), ctx_slot=131072, np=2),
            "rx-27b": EndpointFacts(model_path=GGUF_27B, gguf_sha256="a" * 64,
                                    state_contract=dict(V4), ctx_slot=131072, np=2),
            "rtx3090-35b": EndpointFacts(model_path=GGUF_35B_IQ3, gguf_sha256="c" * 64,
                                         state_contract=dict(V4), ctx_slot=262144, np=2,
                                         cache_type_k="q8_0", cache_type_v="q8_0"),
            "amd-block-35b": EndpointFacts(model_path=GGUF_35B_IQ4, gguf_sha256="d" * 64,
                                           state_contract=dict(V4), ctx_slot=262144, np=2,
                                           cache_type_k="q8_0", cache_type_v="q8_0"),
        }
        self.facts.update({(backend, ""): value for backend, value in facts.items()})
        self.blobs: dict[tuple[str, str], dict] = {}

    async def endpoint_facts(self, backend, model=""):
        return self.facts.get((backend, model or "")) or self.facts.get((backend, ""))

    async def activate(self, backend, model=""):
        # Preserve the legacy adapter's event contract and absence of a loaded-model hint.
        self.events.append(("activate", backend))
        self.ready[backend] = True

    async def save_v4(self, backend, slot, session_id, model=""):
        self.events.append(("save_v4", backend, slot, session_id))
        await self.clock.sleep(0.1)
        blob = {"session_id": session_id, "origin": backend, "slot": slot, "tokens": 1}
        self.blobs[(backend, session_id)] = blob
        return blob, 1, 0.1

    async def restore_v4(self, backend, slot, session_id, state, model=""):
        self.events.append(("restore_v4", backend, slot, session_id))
        await self.clock.sleep(0.1)
        return True, 0.1

    async def erase_slot(self, backend, slot, model=""):
        self.events.append(("erase", backend, slot))


class Health:
    async def collect(self, board):
        return BoardHealthSample(
            http_ok=True, engine_on_gpu=True,
            thermal=(ThermalState(required=True, power_cap_w=238.0, sclk_mhz=2075,
                                  sclk_level="2", perf_level="manual")
                     if board.thermal.required else None),
        )


def make_cfg(*, actuator: dict | None = None, modes_over: dict | None = None):
    """S-AG (27B nas duas placas) / S-MIX (35B M-HIP) / S-35N (35B IQ3_S na 3090)."""
    modes = {
        "S-AG": {"block": True, "placements": [
            {"product": "27b", "backend": "rtx3090-27b", "units": ["u-3090"], "model": "mi50-27b", "ctx": 131072},
            {"product": "27b", "backend": "rx-27b", "units": ["u-rx"], "model": "qwen3.8-27b-rx", "ctx": 131072},
        ]},
        "S-MIX": {"block": True, "placements": [
            {"product": "27b", "backend": "rtx3090-27b", "units": ["u-3090"], "model": "mi50-27b", "ctx": 131072},
            {"product": "35b", "backend": "amd-block-35b", "units": ["u-rx", "u-mi50"], "model": "qwen3.6-35b-mhip", "ctx": 262144},
        ]},
        "S-35N": {"block": True, "placements": [
            {"product": "35b", "backend": "rtx3090-35b", "units": ["u-3090"], "model": "qwen3.6-35b-iq3s", "ctx": 262144},
            {"product": "27b", "backend": "rx-27b", "units": ["u-rx"], "model": "qwen3.8-27b-rx", "ctx": 131072},
        ]},
    }
    if modes_over:
        modes.update(modes_over)
    raw = {
        "models": ["local/pool", "qwen3.8-27b", "qwen3.6-35b"],
        "backends": [
            {"name": "rtx3090-27b", "url": "http://127.0.0.1:8001", "np": 2, "ctx_max": 131072,
             "kv_unified_ctx": 131072, "prefill_tps": 630, "decode_tps": 65,
             "engine_id": "e-3090-27", "engine_owner": "pool-proxy",
             "handoff_model_path": GGUF_27B, "handoff_gguf_path": GGUF_27B},
            {"name": "rtx3090-35b", "url": "http://127.0.0.1:8001", "np": 2, "ctx_max": 262144,
             "prefill_tps": 3340, "decode_tps": 235,
             "engine_id": "e-3090-35", "engine_owner": "pool-proxy",
             "handoff_model_path": GGUF_35B_IQ3, "handoff_gguf_path": GGUF_35B_IQ3},
            {"name": "rx-27b", "url": "http://127.0.0.1:8002", "np": 2, "ctx_max": 131072,
             "kv_unified_ctx": 131072, "prefill_tps": 700, "decode_tps": 56,
             "engine_id": "e-rx-27", "engine_owner": "pool-proxy",
             "handoff_model_path": GGUF_27B, "handoff_gguf_path": GGUF_27B},
            {"name": "amd-block-27b", "url": "http://127.0.0.1:8005", "np": 2, "ctx_max": 131072,
             "kv_unified_ctx": 131072, "prefill_tps": 700, "decode_tps": 56,
             "engine_id": "e-amd-27", "engine_owner": "pool-proxy"},
            {"name": "amd-block-35b", "url": "http://127.0.0.1:8005", "np": 2, "ctx_max": 262144,
             "prefill_tps": 1270, "decode_tps": 108,
             "engine_id": "e-amd-35", "engine_owner": "pool-proxy",
             "handoff_model_path": GGUF_35B_IQ4, "handoff_gguf_path": GGUF_35B_IQ4},
        ],
        "settings": {
            "units": {
                "enabled": True,
                "default_mode": "S-AG",
                "units": {
                    "u-3090": {"arch": "cuda", "vram_gib": 23.5, "host": "rtx3090"},
                    "u-rx": {"arch": "hip", "vram_gib": 19.2, "host": "rx", "thermal_gate": True},
                    "u-mi50": {"arch": "hip", "vram_gib": 15.4, "host": "mi50"},
                },
                "products": {
                    "27b": {"ctx_min": 131072, "prefer": ["u-3090", "u-rx", "u-mi50"],
                            "models": ["local/pool", "qwen3.8-27b"]},
                    "35b": {"ctx_min": 262144, "prefer": ["u-rx", "u-3090", "u-mi50"],
                            "models": ["qwen3.6-35b"]},
                },
                "modes": modes,
                "actuator": actuator if actuator is not None else {
                    "enabled": True,
                    "engines": {
                        "rtx3090-27b": {"host": "engine-rtx3090", "unit": "nvidia-ik"},
                        "rtx3090-35b": {"host": "engine-rtx3090", "unit": "nvidia-ik-35b"},
                        "rx-27b": {"host": "engine-rx", "unit": "u-rx-27b"},
                        "amd-block-35b": {"host": "engine-rx", "unit": "u-hip-35b"},
                    },
                },
                "handoff": {"enabled": True, "min_tokens": 8192, "state_version": 4,
                            "cache_type_k": "q8_0", "cache_type_v": "q4_0",
                            "per_product": {"27b": {"cache_type_k": "q8_0", "cache_type_v": "q4_0"},
                                            "35b": {"cache_type_k": "q8_0", "cache_type_v": "q8_0"}}},
                "scheduler": {"enabled": True, "interactive_timeout_s": 5.0,
                              "migration_saturation_wait_s": 0.2},
                "drain_timeout_s": 5.0,
                "eval_interval_s": 3600.0,
            }
        },
    }
    return cfgmod.from_dict(raw)


def make_sched(**kw):
    clock = FakeClock()
    park = Park(clock, controls_engines=kw.pop("controls_engines", True))
    cfg = make_cfg(**kw)
    sched = GlobalScheduler(
        cfg.settings.units, {b.name: b for b in cfg.backends}, ops=park, transport=park,
        metrics=Metrics(), clock=clock.now, sleep=clock.sleep, host_probe=FakeProbe(),
        health_collector=Health(),
    )
    for b in sched.boards.values():
        sched.update_board_health(b.backend, BoardHealthSample(
            http_ok=True, engine_on_gpu=True,
            thermal=(ThermalState(required=True, power_cap_w=238.0, sclk_mhz=2075,
                                  sclk_level="2", perf_level="manual")
                     if b.thermal.required else None)))
    return sched, park, cfg


# ---------------------------------------------------------------------------
# 1. config
# ---------------------------------------------------------------------------


def test_config_has_three_setups_and_actuator():
    cfg = make_cfg()
    units = cfg.settings.units
    assert sorted(units.modes) == ["S-35N", "S-AG", "S-MIX"]
    assert units.default_mode == "S-AG"
    assert units.actuator.enabled is True
    assert {k: (v.host, v.unit) for k, v in units.actuator.engines.items()} == {
        "rtx3090-27b": ("engine-rtx3090", "nvidia-ik"),
        "rtx3090-35b": ("engine-rtx3090", "nvidia-ik-35b"),
        "rx-27b": ("engine-rx", "u-rx-27b"),
        "amd-block-35b": ("engine-rx", "u-hip-35b"),
    }
    assert "35b" in [p.product for p in units.modes["S-35N"].placements]


@pytest.mark.parametrize("actuator, trecho", [
    ({"enabled": True, "engines": {"nao-existe": {"host": "h", "unit": "u"}}}, "backend inexistente"),
    ({"enabled": True, "engines": {"rx-27b": {"host": "h; rm -rf /", "unit": "u"}}}, "host invalido"),
    ({"enabled": True, "engines": {"rx-27b": {"host": "h", "unit": "u|x"}}}, "unit invalido"),
    ({"enabled": True}, "enabled sem engines"),
    ({"enabled": True, "command": ["ssh", "{host}"], "engines": {"rx-27b": {"host": "h", "unit": "u"}}},
     "sem {action}"),
    ({"enabled": True, "start_timeout_s": 0,
      "engines": {"rx-27b": {"host": "h", "unit": "u"}}}, "timeouts"),
])
def test_actuator_rejects_bad_config(actuator, trecho):
    with pytest.raises(ValueError, match=trecho):
        make_cfg(actuator=actuator)


# ---------------------------------------------------------------------------
# 2. atuador (argv sem shell)
# ---------------------------------------------------------------------------


def test_actuator_argv_substitui_sem_shell():
    cfg = make_cfg()
    act = EngineActuator(cfg.settings.units.actuator)
    assert act.enabled is True
    assert act.argv("start", "rtx3090-35b") == [
        "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
        "engine-rtx3090", "unit", "start", "nvidia-ik-35b",
    ]
    assert act.argv("stop", "amd-block-35b")[-3:] == ["unit", "stop", "u-hip-35b"]
    assert act.argv("start", "amd-block-27b") is None       # backend sem engine mapeada
    with pytest.raises(ValueError, match="acao invalida"):
        act.argv("restart", "rx-27b")


async def test_actuator_run_rc_nao_zero_falha_fechado(monkeypatch):
    cfg = make_cfg()
    act = EngineActuator(cfg.settings.units.actuator)
    seen = {}

    class Proc:
        returncode = 1

        async def communicate(self):
            return b"engine-ctl: unit 'x' fora da allowlist", None

    async def fake_exec(*argv, **kw):
        seen["argv"] = argv
        return Proc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    assert await act.run("start", "rx-27b") is False
    assert act.last_error == "rc=1"
    assert seen["argv"][-1] == "u-rx-27b"


# ---------------------------------------------------------------------------
# 3. troca de setup
# ---------------------------------------------------------------------------


async def test_sag_para_smix_migra_27b_da_rx_e_troca_a_engine():
    sched, park, _cfg = make_sched()
    # Sessao de 27B residente na RX (a placa que sai): forca afinidade drenando a 3090
    sched.set_board_draining("rtx3090-27b", True)
    lease = await sched.submit("s-rx", "27b", 16000, 32)
    assert lease.board == "rx-27b"
    await sched.complete_turn(lease, 16032)
    lease.release()
    sched.set_board_draining("rtx3090-27b", False)

    assert await sched.switch_setup("S-MIX", "manual") is True
    assert sched.setup == "S-MIX"
    # 0 sessao perdida no 27B: o KV foi salvo na RX e restaurado na 3090 (mesmo GGUF/contrato)
    assert sched.vault.get("s-rx").board == "rtx3090-27b"
    assert ("save_v4", "rx-27b", 0, "s-rx") in park.events
    assert ("restore_v4", "rtx3090-27b", 0, "s-rx") in park.events
    # ordem: drena a RX, migra (save/restore), SO DEPOIS para a engine antiga e sobe a nova;
    # o save da sessao ja acontece no checkpoint do turno (complete_turn), entao a ordem
    # exigida e dreno -> restore no destino -> parada -> subida.
    idx_drain = park.events.index(("drain", "rx-27b"))
    idx_restore = park.events.index(("restore_v4", "rtx3090-27b", 0, "s-rx"))
    idx_off = park.events.index(("deactivate", "rx-27b"))
    idx_on = park.events.index(("activate", "amd-block-35b"))
    assert idx_drain < idx_restore < idx_off < idx_on
    # a 3090 nao e tocada (placement mantido)
    assert ("deactivate", "rtx3090-27b") not in park.events
    assert sched.serves_product("35b") is True


async def test_smix_para_sag_estaciona_35b_e_recusa_com_produto_ausente():
    sched, park, _cfg = make_sched()
    assert await sched.switch_setup("S-MIX", "manual") is True
    lease = await sched.submit("s-35", "35b", 24000, 32)
    assert lease.board == "amd-block-35b"
    await sched.complete_turn(lease, 24032)
    lease.release()

    assert await sched.switch_setup("S-AG", "manual") is True
    # o 35B deixa de existir no S-AG: sessao estacionada (sem placa para o produto)
    assert sched.vault.get("s-35") is not None
    assert sched.vault.get("s-35").board is None
    assert sched.serves_product("35b") is False
    assert sched.serves_product("27b") is True


async def test_sag_para_s35n_migra_o_27b_da_3090_para_a_rx():
    sched, park, _cfg = make_sched()
    lease = await sched.submit("s-3090", "27b", 16000, 32)
    assert lease.board == "rtx3090-27b"
    await sched.complete_turn(lease, 16032)
    lease.release()

    assert await sched.switch_setup("S-35N", "manual") is True
    assert sched.setup == "S-35N"
    assert sched.vault.get("s-3090").board == "rx-27b"
    assert ("save_v4", "rtx3090-27b", 0, "s-3090") in park.events
    assert ("restore_v4", "rx-27b", 0, "s-3090") in park.events
    assert ("deactivate", "rtx3090-27b") in park.events
    assert ("activate", "rtx3090-35b") in park.events
    # a RX continua de pe (placement mantido): nao drena nem reinicia
    assert ("drain", "rx-27b") not in park.events
    assert ("deactivate", "rx-27b") not in park.events

    # volta ao S-AG: o 27B da RX continua la; a 35B desce e a nvidia-ik volta
    assert await sched.switch_setup("S-AG", "manual") is True
    assert sched.setup == "S-AG"
    assert ("deactivate", "rtx3090-35b") in park.events
    assert ("activate", "rtx3090-27b") in park.events
    # a placa da RX foi preservada na troca (kept) e a sessao continua nela
    assert sched.vault.get("s-3090").board == "rx-27b"


async def test_sem_atuador_placement_novo_so_ativa_com_unidade_de_pe():
    # Sem atuador o pool nao move processo: placement novo so e ativado se a unidade ja
    # tem backend saudavel (gate da t2154). Com a unidade sem prova, o modo entra mas o
    # backend nao e "ativado" (a placa fica ABSENT ate alguem subir a engine).
    sched, park, _cfg = make_sched(controls_engines=False)
    park.present["u-rx"] = False           # unidade sem backend saudavel
    assert await sched.switch_setup("S-MIX", "manual") is True
    assert sched.setup == "S-MIX"
    assert ("activate", "amd-block-35b") not in park.events
    # com a unidade de pe, o gate antigo deixa ativar (comportamento pre-t2160)
    sched2, park2, _cfg2 = make_sched(controls_engines=False)
    assert await sched2.switch_setup("S-MIX", "manual") is True
    assert ("activate", "amd-block-35b") in park2.events


# ---------------------------------------------------------------------------
# 4. POST/GET /pool/setup
# ---------------------------------------------------------------------------


def _app(sched):
    from pool_proxy.app import App
    app = App.__new__(App)
    app.scheduler = sched
    app.units = sched.unit_router
    app.metrics = Metrics()
    app.testjobs = None
    app.cfg = make_cfg()          # middleware `_client_auth` le `cfg.settings.client_key_env`
    return app


def _setup_app(app):
    """App minimo com SO as rotas de /pool/setup (o build() completo exige o servico todo)."""
    from aiohttp import web
    wa = web.Application(middlewares=[app._request_metrics, app._client_auth])
    wa.router.add_post("/pool/setup", app.setup_ep)
    wa.router.add_get("/pool/setup", app.setup_ep)
    return wa


async def _client(app):
    server = TestServer(_setup_app(app))
    client = TestClient(server)
    await client.start_server()
    return client


async def test_ordinary_setup_post_is_read_only_while_f864_owns_launch_lock(monkeypatch):
    from types import SimpleNamespace
    from pool_proxy.scheduler import SetupSwitchRefused

    monkeypatch.setenv("POOL_SETUP_KEY", "setup-only")
    sched, _park, _cfg = make_sched()
    sched._f864_launch_lock = asyncio.Lock()
    refusal = SetupSwitchRefused("cooperative_recovery_required", status=503)
    sched.last_refusal = refusal
    sched.unit_router = SimpleNamespace(pinned=True)
    client = await _client(_app(sched))
    headers = {"Authorization": "Bearer setup-only"}
    try:
        async with sched._f864_launch_lock:
            # A no-op POST would still update `pinned` if admitted.
            for setup in (sched.setup, "S-MIX"):
                with pytest.raises(SetupSwitchRefused) as preflight:
                    sched.preflight_setup_switch(setup)
                assert preflight.value.status == 409
                reply = await client.post("/pool/setup", headers=headers, json={"setup": setup})
                assert reply.status == 409
                assert (await reply.json())["error"]["reason"] == "cooperative_trial_active"
            # Emulate an already accepted task starting after the lock was taken.
            assert not await sched._run_setup_switch(sched.setup, "manual", pin=True)
            assert sched.last_refusal is refusal
            assert sched.unit_router.pinned is True and not sched._switch_tasks
        assert sched.preflight_setup_switch(sched.setup)["noop"] is True
    finally:
        await client.close()


async def test_pool_setup_endpoint_auth_e_agendamento(monkeypatch):
    monkeypatch.setenv("POOL_SETUP_KEY", "s3cr3t")
    sched, _park, _cfg = make_sched()
    app = _app(sched)
    client = await _client(app)
    try:
        r = await client.get("/pool/setup")
        assert r.status == 401
        headers = {"Authorization": "Bearer s3cr3t"}
        r = await client.get("/pool/setup", headers=headers)
        assert r.status == 200
        body = await r.json()
        assert body["setup"] == "S-AG" and sorted(body["modes"]) == ["S-35N", "S-AG", "S-MIX"]
        assert body["actuator"] is True             # duplo declara controls_engines
        r = await client.post("/pool/setup", headers=headers, json={"setup": "NOPE"})
        assert r.status == 400
        assert "S-MIX" in (await r.json())["error"]["modes"]
        r = await client.post("/pool/setup", headers=headers, json={})
        assert r.status == 400
        r = await client.post("/pool/setup", headers=headers, json={"setup": "S-MIX"})
        assert r.status == 202
        assert (await r.json())["to"] == "S-MIX"
        # a troca corre em background: espera as tasks do scheduler (relogio virtual, sem
        # poll de parede); t2497/sug. 4 da onda 1.
        await asyncio.gather(*list(sched._switch_tasks))
        assert sched.switching is None and sched.setup == "S-MIX"
        assert sched.last_switch["ok"] is True
        assert sched.last_switch["reason"] == "manual"
    finally:
        await client.close()


async def test_pool_setup_usa_drain_key_como_fallback(monkeypatch):
    monkeypatch.delenv("POOL_SETUP_KEY", raising=False)
    monkeypatch.setenv("POOL_DRAIN_KEY", "drain-key")
    sched, _park, _cfg = make_sched()
    client = await _client(_app(sched))
    try:
        r = await client.get("/pool/setup", headers={"Authorization": "Bearer drain-key"})
        assert r.status == 200
        r = await client.get("/pool/setup", headers={"Authorization": "Bearer outro"})
        assert r.status == 401
    finally:
        await client.close()


async def test_pool_setup_sem_chave_no_ambiente_e_401_fail_closed(monkeypatch):
    monkeypatch.delenv("POOL_SETUP_KEY", raising=False)
    monkeypatch.delenv("POOL_DRAIN_KEY", raising=False)
    sched, _park, _cfg = make_sched()
    client = await _client(_app(sched))
    try:
        r = await client.post("/pool/setup", json={"setup": "S-MIX"})
        assert r.status == 401
    finally:
        await client.close()


# ---------------------------------------------------------------------------
# 5. gate termico da RX: niveis de sclk (t2160)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("level, mhz, ok", [
    ("S", 0, True),        # repouso (RDNA3 marca S mesmo com manual)
    ("1", 2075, True),     # topo real neste driver (t2143) — agora declarado na config
    ("2", 2075, True),     # rotulo esperado em outras versoes
    ("1", 0, True),        # nivel declarado vale sem exigir o MHz instantaneo
    ("0", 500, False),     # nivel baixo fora da lista e sem MHz equivalente = reprova
    ("3", 2075, True),     # nivel desconhecido, mas MHz equivalentes provam o regime
])
def test_rx_sclk_levels_da_config(level, mhz, ok):
    from pool_proxy.scheduler import ThermalState
    th = ThermalState(required=True, power_cap_w=238.0, sclk_mhz=mhz, sclk_level=level,
                      perf_level="manual", expected_sclk_level="1,2")
    assert th.in_contract is ok, th.violation_reason()


def test_config_declara_os_dois_niveis_do_host():
    cfg = make_cfg()
    assert cfg.settings.units.scheduler.rx_thermal_sclk_levels == ["2"]   # default da suite
    from pool_proxy import config as cfgmod
    import os
    vivo = os.path.join(os.path.dirname(__file__), "..", "deploy", "config-r1-candidate.yaml")
    sc = cfgmod.load(vivo).settings.units.scheduler
    assert sc.rx_thermal_sclk_levels == ["1", "2"]
    assert sc.rx_thermal_sclk_mhz == 2075 and sc.rx_thermal_power_cap_w == 238.0


async def test_falha_no_rollback_nao_deixa_switching_preso():
    """t2160: se a reativacao da engine antiga tambem falhar, o estado fecha mesmo assim."""
    sched, park, _cfg = make_sched()

    async def boom(backend, model=""):
        park.events.append(("activate_fail", backend))
        raise RuntimeError("engine_nao_subiu")

    orig = park.activate
    park.activate = boom            # ativacao da placa nova e do rollback falham
    assert await sched.switch_setup("S-MIX", "manual") is False
    assert sched.setup == "S-AG"
    assert sched.switching is None                  # nao fica preso
    assert all(not b.switching and not b.draining for b in sched.boards.values())
    park.activate = orig
    # a troca seguinte pode ser pedida de novo (nao ha 409 eterno)
    assert await sched.switch_setup("S-MIX", "manual") is True
    assert sched.setup == "S-MIX"


async def test_config_do_r1_tem_os_backends_no_atuador():
    from pool_proxy import config as cfgmod
    import os
    vivo = os.path.join(os.path.dirname(__file__), "..", "deploy", "config-r1-candidate.yaml")
    cfg = cfgmod.load(vivo)
    a = cfg.settings.units.actuator
    assert a.enabled and a.command[1:3] == ["-i", "/etc/pool-proxy/actuator_key"]
    # t2191/FN7: o S-FN acrescentou a quinta engine ao atuador (Flash-Next na RX solo).
    assert {k: v.unit for k, v in a.engines.items()} == {
        "rtx3090-27b": "nvidia-ik", "rtx3090-35b": "nvidia-ik-35b",
        "rx-27b": "u-rx-27b", "amd-block-35b": "u-hip-35b",
        "rx-flashnext": "u-rx-flashnext",
    }
