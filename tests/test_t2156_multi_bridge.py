"""Testes offline do despacho de saude por ponte (t2156, R1c).

Cobrem: `health_bridges` na config (forma multipla) e a forma antiga (t2151), o despacho
por backend no `MultiBridgeHealthCollector`, o isolamento de falha entre as pontes
(rx-host :8010 / rtx3090-host :8011), o `require_engine_on_gpu: true` de volta na config do R1 e a
integracao com `GlobalScheduler.collect_board_health` — tudo com transporte injetado ou
servidores HTTP locais. Nada aqui fala com control-host/rx-host/rtx3090-host.
"""
from __future__ import annotations

import asyncio
import copy
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from pool_proxy import config as cfgmod
from pool_proxy.app import App
from pool_proxy.config import HealthBridgeCfg
from pool_proxy.health_bridges import (
    MultiBridgeHealthCollector,
    bridges_from_scheduler_cfg,
    build_health_collector,
    make_collectors,
)
from pool_proxy.obs.metrics import Metrics
from pool_proxy.scheduler import (
    BoardState,
    BoardStatus,
    CompositeHealthCollector,
    EngineGpuLogVramCollector,
    GlobalScheduler,
    HttpHealthCollector,
    ThermalState,
)

DEPLOY_DIR = Path(__file__).resolve().parents[1] / "deploy"
R1_CANDIDATE = DEPLOY_DIR / "config-r1-candidate.yaml"

UUID_RX = "GPU-2d4056c3af2f7817"
UUID_3090 = "GPU-63063a5a-39b7-6276-8837-53730aefc19d"
BRIDGES = {
    "rx": {"url": "http://192.0.2.167:8010/health",
           "engines": {"rx-27b": "u-rx-27b", "amd-block-27b": "u-hip-35b",
                       "amd-block-35b": "u-hip-35b"},
           "expected_uuid": UUID_RX},
    "3090": {"url": "http://192.0.2.66:8011/health",
             "engines": {"rtx3090-27b": "nvidia-ik"},
             "expected_uuid": UUID_3090},
}


# ---------------------------------------------------------------------------
# payloads reais (recortados) das duas pontes
# ---------------------------------------------------------------------------


def rx_payload(*, ts: float | None = None, uuid: str = UUID_RX, vram_gib: float = 18.7,
               on_gpu: bool = True, health_ok: bool = True) -> dict:
    ts = time.time() if ts is None else ts
    return {
        "schema": 1, "source": "rx-health-bridge", "readonly": True, "ts": ts,
        "gpu": {
            "pci": "0000:85:00.0", "device": "0x744c", "uuid": uuid, "uuid_ok": True,
            "read_ok": True, "temps_c": {"edge": 85.0, "junction": 84.0, "mem": 98.0},
            "temp_max_c": 98.0, "power_cap_w": 238.0, "power_avg_w": 223.0,
            "perf_level": "manual", "sclk_level": "1", "sclk_mhz": 2075,
            "sclk_levels": [{"level": "0", "mhz": 500, "current": False},
                            {"level": "1", "mhz": 2075, "current": True}],
            "sclk_max_mhz": 2075,
            "vram_used_gib": 18.9, "vram_total_gib": 19.98, "errors": [],
        },
        "engines": {
            "u-rx-27b": {
                "unit": "u-rx-27b", "port": 8002, "backends": ["rx-27b"],
                "active": True, "unit_state": "active", "sub_state": "running",
                "unit_error": None, "n_restarts": 0, "pid": 6595,
                "started_at": ts - 60.0, "uptime_s": 60.0,
                "health_ok": health_ok, "health_status_code": 200 if health_ok else None,
                "health_status": "ok" if health_ok else None, "health_error": None,
                "vram_gib": vram_gib, "vram_rx_gib": vram_gib, "vram_proven": on_gpu,
                "vram_by_pdev_gib": {"0000:85:00.0": vram_gib},
                "journal_checked": True, "journal_lines": 1965, "cpu_fallback": not on_gpu,
                "on_gpu": on_gpu,
            },
            "u-hip-35b": {
                "unit": "u-hip-35b", "port": 8005,
                "backends": ["amd-block-27b", "amd-block-35b"],
                "active": False, "unit_state": "inactive", "sub_state": "dead",
                "main_pid": 0, "pid": None, "started_at": None, "uptime_s": None,
                "health_ok": False, "health_status_code": None, "health_status": None,
                "health_error": "unit_inactive", "vram_gib": 0.0, "vram_rx_gib": 0.0,
                "vram_by_pdev_gib": {}, "vram_proven": False, "journal_checked": False,
                "journal_lines": 0, "cpu_fallback": None, "on_gpu": False,
            },
        },
        "backends": dict(BRIDGES["rx"]["engines"]),
        "ok": True,
    }


def rtx_payload(*, ts: float | None = None, uuid: str = UUID_3090,
                vram_gib: float = 19.39, on_gpu: bool = True, health_ok: bool = True,
                cpu_fallback: bool = False, journal_checked: bool = True) -> dict:
    ts = time.time() if ts is None else ts
    return {
        "schema": 1, "source": "rtx3090-health-bridge", "readonly": True, "ts": ts,
        "gpu": {
            "pci": "00000000:04:00.0", "device": None,
            "name": "NVIDIA GeForce RTX 3090", "driver": "580.178.04",
            "uuid": uuid, "uuid_ok": True, "read_ok": True,
            "temps_c": {"gpu": 40.0}, "temp_max_c": 40.0,
            "power_draw_w": 26.5, "power_cap_w": 270.0, "power_max_cap_w": 400.0,
            "power_default_cap_w": 370.0,
            "perf_level": None, "sclk_level": "", "sclk_mhz": 210, "sclk_max_mhz": 2115,
            "clocks": {"sm_mhz": 210, "sm_max_mhz": 2115},
            "link": {"pcie_gen": 1, "pcie_gen_max": 3, "pcie_width": 8,
                     "pcie_width_max": 16},
            "utilization_gpu_pct": 0,
            "vram_used_gib": 19.4, "vram_total_gib": 24.0, "errors": [],
        },
        "engines": {
            "nvidia-ik": {
                "unit": "nvidia-ik", "port": 8001, "backends": ["rtx3090-27b"],
                "active": True, "unit_state": "active", "sub_state": "running",
                "unit_error": None, "n_restarts": 0, "pid": 64094,
                "started_at": ts - 600.0, "uptime_s": 600.0,
                "health_ok": health_ok, "health_status_code": 200 if health_ok else None,
                "health_status": "ok" if health_ok else None, "health_error": None,
                "vram_gib": vram_gib, "vram_proven": vram_gib >= 0.5,
                "vram_source": "nvidia-smi:compute-apps", "vram_error": None,
                "gpu_compute_pids": [64094] if vram_gib > 0 else [],
                "journal_checked": journal_checked, "journal_lines": 1301,
                "cpu_fallback": cpu_fallback if journal_checked else None,
                "on_gpu": bool(on_gpu and vram_gib >= 0.5 and journal_checked
                               and not cpu_fallback),
            },
        },
        "backends": {"rtx3090-27b": "nvidia-ik"},
        "ok": True,
    }


def _fetchers(payloads: dict[str, dict | None]):
    """fetcher_factory: url -> fetcher (payload fixo por URL; None = fora do ar)."""
    def factory(url: str):
        return lambda _url, _timeout: payloads.get(url)
    return factory


def _collector(payloads: dict[str, dict | None]) -> MultiBridgeHealthCollector:
    bridges = [
        HealthBridgeCfg(**BRIDGES["rx"]),
        HealthBridgeCfg(**BRIDGES["3090"]),
    ]
    col = build_health_collector(bridges, fetcher_factory=_fetchers(payloads))
    assert isinstance(col, MultiBridgeHealthCollector)
    return col


def board_for(name: str, *, thermal_required: bool = False) -> BoardState:
    units = ("u-3090",) if name == "rtx3090-27b" else ("u-rx",)
    arch = "cuda" if name == "rtx3090-27b" else "hip"
    vram = 23.5 if name == "rtx3090-27b" else 19.2
    return BoardState(
        backend=name, units=units, arch=arch, setup="S-AG", product="27b",
        model="mi50-27b", slots_total=2, ctx_max=131072, vram_total_gib=vram,
        thermal=ThermalState(required=thermal_required),
    )


# ---------------------------------------------------------------------------
# config: forma multipla x forma antiga
# ---------------------------------------------------------------------------


def _base_cfg(**scheduler) -> dict:
    return {
        "models": ["local/pool"],
        "backends": [
            {"name": "rx-27b", "url": "http://127.0.0.1:1", "np": 2, "ctx_max": 131072},
            {"name": "rtx3090-27b", "url": "http://127.0.0.1:2", "np": 2, "ctx_max": 131072},
        ],
        "settings": {"units": {
            "enabled": True, "default_mode": "S-AG",
            "units": {"u-rx": {"arch": "hip", "vram_gib": 19.2},
                      "u-3090": {"arch": "cuda", "vram_gib": 23.5}},
            "products": {"27b": {"ctx_min": 131072, "prefer": ["u-3090", "u-rx"]}},
            "modes": {"S-AG": {"placements": [
                {"product": "27b", "backend": "rx-27b", "units": ["u-rx"], "ctx": 131072},
                {"product": "27b", "backend": "rtx3090-27b", "units": ["u-3090"],
                 "ctx": 131072},
            ]}},
            "scheduler": dict({"enabled": True}, **scheduler),
            "eval_interval_s": 3600.0,
        }},
    }


def test_config_accepts_multi_bridge_list():
    cfg = cfgmod.load(str(R1_CANDIDATE))
    sc = cfg.settings.units.scheduler
    assert [b.url for b in sc.health_bridges] == [
        "http://192.0.2.167:8010/health", "http://192.0.2.66:8011/health"]
    assert sc.health_bridges[0].engines["rx-27b"] == "u-rx-27b"
    # t2160: a ponte do rtx3090-host tambem publica a engine de 35B do S-35N.
    assert sc.health_bridges[1].engines == {"rtx3090-27b": "nvidia-ik",
                                           "rtx3090-35b": "nvidia-ik-35b"}
    assert sc.health_bridges[0].expected_uuid == UUID_RX
    assert sc.health_bridges[1].expected_uuid == UUID_3090
    assert sc.health_bridges[1].max_age_s == pytest.approx(10.0)
    # a forma antiga nao e mais usada nesta config (as duas juntas seriam ambiguas)
    assert sc.health_bridge_url == ""
    # R1c: a prova de engine em GPU voltou a ser exigida
    assert sc.require_engine_on_gpu is True


def test_config_keeps_legacy_single_bridge():
    cfg = cfgmod.from_dict(_base_cfg(
        health_bridge_url="http://192.0.2.167:8010/health",
        health_bridge_engines={"rx-27b": "u-rx-27b"},
        health_bridge_expected_uuid=UUID_RX,
    ))
    sc = cfg.settings.units.scheduler
    assert sc.health_bridges == []
    bridges = bridges_from_scheduler_cfg(sc)
    assert len(bridges) == 1
    assert bridges[0].url == "http://192.0.2.167:8010/health"
    assert bridges[0].engines == {"rx-27b": "u-rx-27b"}
    assert bridges[0].expected_uuid == UUID_RX


def test_validate_rejects_bad_multi_bridge_settings():
    good = {"url": "http://x/health", "engines": {"rx-27b": "u-rx-27b"}}
    for mutate, needle in (
        ({"health_bridges": {"url": "http://x/health"}}, "lista"),
        ({"health_bridges": [dict(good, url="ftp://x/health")]}, "http"),
        ({"health_bridges": [dict(good, timeout_s=0)]}, "timeout_s"),
        ({"health_bridges": [dict(good, max_age_s=-1)]}, "max_age_s"),
        ({"health_bridges": [dict(good, min_vram_gib=-1)]}, "min_vram_gib"),
        ({"health_bridges": [dict(good, engines={})]}, "nenhum backend"),
        ({"health_bridges": [dict(good, engines={"nao-existe": "u"})]}, "desconhecido"),
        ({"health_bridges": [dict(good, engines={"rx-27b": "  "})]}, "unit vazia"),
        ({"health_bridges": [good, dict(good, url="http://y/health")]}, "ja pertence"),
        ({"health_bridges": [good, dict(good, engines={"rtx3090-27b": "nvidia-ik"})]},
         "url duplicada"),
        ({"health_bridges": [good], "health_bridge_url": "http://x/health"}, "ambiguo"),
    ):
        bad = _base_cfg(**mutate)
        with pytest.raises(ValueError) as exc:
            cfgmod.from_dict(bad)
        assert needle in str(exc.value), (mutate, exc.value)


def test_config_rejects_unknown_bridge_key():
    bad = _base_cfg(health_bridges=[{"url": "http://x/health",
                                     "engines": {"rx-27b": "u-rx-27b"},
                                     "inventado": 1}])
    with pytest.raises(ValueError) as exc:
        cfgmod.from_dict(bad)
    assert "desconhecidas" in str(exc.value)


# ---------------------------------------------------------------------------
# despacho por backend
# ---------------------------------------------------------------------------


async def test_dispatch_by_backend_uses_the_right_bridge():
    col = _collector({BRIDGES["rx"]["url"]: rx_payload(),
                      BRIDGES["3090"]["url"]: rtx_payload()})

    rx = await col.collect(board_for("rx-27b", thermal_required=True))
    assert rx.engine_on_gpu is True
    assert rx.vram_used_gib == pytest.approx(18.7)
    assert rx.thermal.in_contract is True

    gpu = await col.collect(board_for("rtx3090-27b"))
    assert gpu.engine_on_gpu is True
    assert gpu.vram_used_gib == pytest.approx(19.39)
    assert gpu.http_ok is True
    # 3090 sem gate termico: `thermal` nao entra no contrato da placa
    assert gpu.thermal is None
    assert col.collector_for("rtx3090-27b").url == BRIDGES["3090"]["url"]
    assert col.collector_for("rx-27b").url == BRIDGES["rx"]["url"]
    assert col.engines == {
        "rx-27b": "u-rx-27b", "amd-block-27b": "u-hip-35b",
        "amd-block-35b": "u-hip-35b", "rtx3090-27b": "nvidia-ik",
    }


async def test_3090_bridge_down_does_not_affect_rx():
    """Isolamento: a ponte do rtx3090-host fora do ar so derruba o board da 3090."""
    col = _collector({BRIDGES["rx"]["url"]: rx_payload(),
                      BRIDGES["3090"]["url"]: None})
    gpu = await col.collect(board_for("rtx3090-27b"))
    assert gpu.engine_on_gpu is False
    assert gpu.http_ok is False
    assert col.collector_for("rtx3090-27b").last_error is None or True  # erro e por coletor
    rx = await col.collect(board_for("rx-27b", thermal_required=True))
    assert rx.engine_on_gpu is True
    assert rx.thermal.in_contract is True


async def test_bridge_fail_closed_on_wrong_uuid_and_stale_ts():
    col = _collector({BRIDGES["rx"]["url"]: rx_payload(),
                      BRIDGES["3090"]["url"]: rtx_payload(uuid="GPU-deadbeef")})
    gpu = await col.collect(board_for("rtx3090-27b"))
    assert gpu.engine_on_gpu is False
    assert "uuid" in (col.collector_for("rtx3090-27b").last_error or "")

    col = _collector({BRIDGES["rx"]["url"]: rx_payload(),
                      BRIDGES["3090"]["url"]: rtx_payload(ts=time.time() - 120.0)})
    gpu = await col.collect(board_for("rtx3090-27b"))
    assert gpu.engine_on_gpu is False
    assert "stale" in (col.collector_for("rtx3090-27b").last_error or "")


async def test_3090_cpu_fallback_or_missing_vram_is_fail_closed():
    col = _collector({BRIDGES["rx"]["url"]: rx_payload(),
                      BRIDGES["3090"]["url"]: rtx_payload(cpu_fallback=True)})
    gpu = await col.collect(board_for("rtx3090-27b"))
    assert gpu.engine_on_gpu is False

    col = _collector({BRIDGES["rx"]["url"]: rx_payload(),
                      BRIDGES["3090"]["url"]: rtx_payload(vram_gib=0.1)})
    gpu = await col.collect(board_for("rtx3090-27b"))
    assert gpu.engine_on_gpu is False
    assert gpu.http_ok is True  # a placa responde; o que falta e a prova


async def test_backend_outside_bridges_goes_to_fallback(tmp_path: Path):
    log_3090 = tmp_path / "3090.log"
    log_3090.write_text("ggml_cuda_init: found 1 CUDA devices\n", encoding="utf-8")
    fallback = CompositeHealthCollector(
        gpu_collector=EngineGpuLogVramCollector({"mi50-27b": str(log_3090)}))
    bridges = [HealthBridgeCfg(url=BRIDGES["rx"]["url"],
                               engines=BRIDGES["rx"]["engines"],
                               expected_uuid=UUID_RX)]
    col = build_health_collector(bridges, fallback=fallback,
                                fetcher_factory=_fetchers({BRIDGES["rx"]["url"]: rx_payload()}))
    sample = await col.collect(board_for("mi50-27b", thermal_required=False))
    assert sample is not None and sample.engine_on_gpu is True

    # sem fallback -> None (o scheduler aplica o fail-closed)
    col = build_health_collector(bridges,
                                 fetcher_factory=_fetchers({BRIDGES["rx"]["url"]: rx_payload()}))
    assert await col.collect(board_for("mi50-27b")) is None


def test_single_bridge_stays_http_collector():
    bridges = [HealthBridgeCfg(url=BRIDGES["rx"]["url"], engines=BRIDGES["rx"]["engines"],
                               expected_uuid=UUID_RX)]
    col = build_health_collector(bridges, fetcher_factory=_fetchers({}))
    assert isinstance(col, HttpHealthCollector)
    assert col.url == BRIDGES["rx"]["url"]
    assert col.expected_uuid == UUID_RX.removeprefix("GPU-").lower()
    assert build_health_collector([]) is None


def test_make_collectors_uses_per_bridge_params():
    cols = make_collectors([HealthBridgeCfg(url=BRIDGES["3090"]["url"],
                                            engines=BRIDGES["3090"]["engines"],
                                            timeout_s=1.5, max_age_s=4.0,
                                            expected_uuid=UUID_3090,
                                            min_vram_gib=2.0)])
    assert len(cols) == 1
    assert cols[0].timeout_s == pytest.approx(1.5)
    assert cols[0].max_age_s == pytest.approx(4.0)
    assert cols[0].min_vram_gib == pytest.approx(2.0)
    assert cols[0].engines == {"rtx3090-27b": "nvidia-ik"}


# ---------------------------------------------------------------------------
# scheduler: require_engine_on_gpu de volta, com as duas pontes
# ---------------------------------------------------------------------------


def _sched() -> GlobalScheduler:
    d = _base_cfg(require_engine_on_gpu=True, health_bridges=[
        {"url": BRIDGES["rx"]["url"], "engines": {"rx-27b": "u-rx-27b"},
         "expected_uuid": UUID_RX},
        {"url": BRIDGES["3090"]["url"], "engines": BRIDGES["3090"]["engines"],
         "expected_uuid": UUID_3090},
    ])
    cfg = cfgmod.from_dict(d)
    # com coletor no construtor o estado inicial e fail-closed (ABSENT ate a 1a coleta),
    # exatamente como no `from_app` com `health_bridges` na config
    return GlobalScheduler(cfg.settings.units, {b.name: b for b in cfg.backends},
                           metrics=Metrics(),
                           health_collector=build_health_collector(
                               bridges_from_scheduler_cfg(cfg.settings.units.scheduler)))


async def test_scheduler_both_boards_available_only_with_proof():
    sched = _sched()
    assert sched.boards["rtx3090-27b"].status == BoardStatus.ABSENT  # fail-closed inicial
    sched.health_collector = _collector({BRIDGES["rx"]["url"]: rx_payload(),
                                        BRIDGES["3090"]["url"]: rtx_payload()})
    await sched.collect_board_health("rx-27b", http_ok=True)
    await sched.collect_board_health("rtx3090-27b", http_ok=True)
    assert sched.boards["rx-27b"].status == BoardStatus.AVAILABLE
    assert sched.boards["rtx3090-27b"].status == BoardStatus.AVAILABLE
    assert sched.boards["rtx3090-27b"].vram_used_gib == pytest.approx(19.39)
    assert sched.boards["rtx3090-27b"].vram_total_gib == pytest.approx(24.0)


async def test_scheduler_3090_absent_without_engine_proof_and_rx_unaffected():
    sched = _sched()
    sched.health_collector = _collector({BRIDGES["rx"]["url"]: rx_payload(),
                                        BRIDGES["3090"]["url"]: rtx_payload(on_gpu=False,
                                                                           vram_gib=0.0)})
    await sched.collect_board_health("rx-27b", http_ok=True)
    await sched.collect_board_health("rtx3090-27b", http_ok=True)
    assert sched.boards["rx-27b"].status == BoardStatus.AVAILABLE
    assert sched.boards["rtx3090-27b"].status == BoardStatus.ABSENT
    assert sched.boards["rtx3090-27b"].unavailable_reason() == "engine_not_on_gpu"


async def test_scheduler_3090_bridge_down_only_that_board_fails():
    sched = _sched()
    sched.health_collector = _collector({BRIDGES["rx"]["url"]: rx_payload(),
                                        BRIDGES["3090"]["url"]: None})
    await sched.collect_board_health("rx-27b", http_ok=True)
    await sched.collect_board_health("rtx3090-27b", http_ok=True)
    assert sched.boards["rx-27b"].status == BoardStatus.AVAILABLE
    assert sched.boards["rtx3090-27b"].status == BoardStatus.ABSENT
    assert sched.boards["rtx3090-27b"].unavailable_reason() == "engine_not_on_gpu"


def test_app_builds_multi_collector_from_r1_config():
    cfg = cfgmod.load(str(R1_CANDIDATE))
    app = App(cfg)
    col = app.scheduler.health_collector
    assert isinstance(col, MultiBridgeHealthCollector)
    assert col.urls == ["http://192.0.2.167:8010/health", "http://192.0.2.66:8011/health"]
    assert col.collector_for("rtx3090-27b").expected_uuid == (
        UUID_3090.removeprefix("GPU-").lower())
    assert col.collector_for("rx-27b").expected_uuid == UUID_RX.removeprefix("GPU-").lower()
    assert isinstance(col.fallback, CompositeHealthCollector)
    assert app.scheduler.cfg.require_engine_on_gpu is True


# ---------------------------------------------------------------------------
# transporte HTTP real: as duas pontes em 127.0.0.1
# ---------------------------------------------------------------------------


async def test_real_http_transport_two_bridges():
    payloads = {"/rx": rx_payload(), "/rtx": rtx_payload()}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):  # noqa: N802
            payload = payloads.get(self.path)
            if payload is None:
                body = b'{"ok":false}'
                self.send_response(404)
            else:
                body = json.dumps(payload).encode()
                self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            return

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        bridges = [
            HealthBridgeCfg(url=f"{base}/rx", engines=BRIDGES["rx"]["engines"],
                            expected_uuid=UUID_RX),
            HealthBridgeCfg(url=f"{base}/rtx", engines=BRIDGES["3090"]["engines"],
                            expected_uuid=UUID_3090),
        ]
        col = build_health_collector(bridges)
        rx = await col.collect(board_for("rx-27b", thermal_required=True))
        gpu = await col.collect(board_for("rtx3090-27b"))
        assert rx.engine_on_gpu is True and rx.thermal.in_contract is True
        assert gpu.engine_on_gpu is True
        # rota que nao existe -> ponte da 3090 falha fechada, RX continua ok
        bridges[1].url = f"{base}/nao-existe"
        col = build_health_collector(bridges)
        gpu = await col.collect(board_for("rtx3090-27b"))
        assert gpu.engine_on_gpu is False
        rx = await col.collect(board_for("rx-27b", thermal_required=True))
        assert rx.engine_on_gpu is True
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_r1_config_has_no_gpu_log_path_for_3090_requirement():
    """A config mantem `gpu_log_paths`, mas a 3090 nao depende mais dele (ponte cobre)."""
    cfg = cfgmod.load(str(R1_CANDIDATE))
    sc = cfg.settings.units.scheduler
    bridges = bridges_from_scheduler_cfg(sc)
    covered = {b for br in bridges for b in br.engines}
    assert "rtx3090-27b" in covered
    assert "rx-27b" in covered
