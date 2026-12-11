"""Testes offline do coletor HTTP da ponte rx-host -> pool-proxy (t2151, R1a).

Cobrem: caminho feliz, fail-closed (timeout/erro/JSON/schema/ts velho/UUID/engine
ausente), fallback para backends nao cobertos pela ponte, integracao com
`GlobalScheduler.collect_board_health` e o apontamento da config `r1-candidate`.

Nada aqui fala com o rx-host: o transporte entra por `fetcher` injetado ou por um
servidor HTTP local de teste; o teste real a partir do control-host fica no RESULT.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from pool_proxy import config as cfgmod
from pool_proxy.app import App
from pool_proxy.obs.metrics import Metrics
from pool_proxy.scheduler import (
    BoardHealthSample,
    BoardState,
    BoardStatus,
    CompositeHealthCollector,
    GlobalScheduler,
    HttpHealthCollector,
    RxSysfsThermalCollector,
    ThermalState,
)

DEPLOY_DIR = Path(__file__).resolve().parents[1] / "deploy"
UUID = "GPU-2d4056c3af2f7817"
R1_CANDIDATE = DEPLOY_DIR / "config-r1-candidate.yaml"

BRIDGE_ENGINES = {"rx-27b": "u-rx-27b", "amd-block-27b": "u-hip-35b",
                  "amd-block-35b": "u-hip-35b"}


def bridge_payload(
    *,
    ts: float | None = None,
    uuid: str = UUID,
    cap_w: float = 238.0,
    avg_w: float = 223.0,
    perf: str = "manual",
    sclk_level: str = "1",
    sclk_mhz: int = 2075,
    junction_c: float = 106.0,
    engine_on_gpu: bool = True,
    vram_gib: float = 18.7,
    health_ok: bool = True,
    active: bool = True,
    journal_checked: bool = True,
    cpu_fallback: bool = False,
    schema: int = 1,
    engines: dict | None = None,
) -> dict:
    ts = time.time() if ts is None else ts
    payload_engines = engines if engines is not None else {
        "u-rx-27b": {
            "unit": "u-rx-27b", "port": 8002, "backends": ["rx-27b"],
            "active": active, "unit_state": "active" if active else "inactive",
            "sub_state": "running" if active else "dead", "main_pid": 6595,
            "pid": 6595 if active else None, "started_at": ts - 60.0, "uptime_s": 60.0,
            "health_ok": health_ok, "health_status_code": 200 if health_ok else None,
            "health_status": "ok" if health_ok else None, "health_error": None,
            "vram_gib": vram_gib, "vram_rx_gib": vram_gib,
            "vram_by_pdev_gib": {"0000:85:00.0": vram_gib},
            "vram_proven": vram_gib >= 0.5, "journal_checked": journal_checked,
            "journal_lines": 1965, "cpu_fallback": cpu_fallback if journal_checked else None,
            "on_gpu": bool(active and vram_gib >= 0.5 and journal_checked and not cpu_fallback),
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
    }
    return {
        "schema": schema,
        "source": "rx-health-bridge",
        "host": "amd-rdna3",
        "readonly": True,
        "ts": ts,
        "gpu": {
            "pci": "0000:85:00.0", "device": "0x744c", "uuid": uuid, "uuid_ok": True,
            "read_ok": True,
            "temps_c": {"edge": 85.0, "junction": junction_c, "mem": 98.0},
            "temp_max_c": junction_c, "power_cap_w": cap_w, "power_avg_w": avg_w,
            "perf_level": perf, "sclk_level": sclk_level, "sclk_mhz": sclk_mhz,
            "sclk_levels": [{"level": "0", "mhz": 500, "current": False},
                            {"level": "1", "mhz": 2075, "current": True}],
            "vram_used_gib": 18.9, "vram_total_gib": 19.98, "errors": [],
        },
        "engines": payload_engines,
        "backends": dict(BRIDGE_ENGINES),
        "ok": True,
    }


def board_for(name: str = "rx-27b", *, thermal_required: bool = True) -> BoardState:
    return BoardState(
        backend=name, units=("u-rx",), arch="hip", setup="S-MIX", product="35b",
        model="qwen3.6-35b-mhip", slots_total=2, ctx_max=262144,
        vram_total_gib=19.2, thermal=ThermalState(required=thermal_required),
    )


def collector(payload: dict | None, **kwargs) -> HttpHealthCollector:
    return HttpHealthCollector(
        "http://192.0.2.167:8010/health",
        engines=kwargs.pop("engines", BRIDGE_ENGINES),
        fetcher=lambda url, timeout: payload,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# caminho feliz
# ---------------------------------------------------------------------------


async def test_happy_path_maps_thermal_and_engine_on_gpu():
    col = collector(bridge_payload())
    b = board_for("amd-block-35b")
    # a unit u-hip-35b esta inativa no payload padrao -> fail-closed para o 35B
    sample = await col.collect(b)
    assert sample is not None
    assert sample.engine_on_gpu is False
    assert sample.thermal is not None and sample.thermal.in_contract is True

    engines = bridge_payload()["engines"]
    engines["u-hip-35b"] = dict(engines["u-rx-27b"], unit="u-hip-35b", port=8005,
                                backends=["amd-block-27b", "amd-block-35b"],
                                vram_gib=12.4, vram_rx_gib=8.2)
    payload = bridge_payload(engines=engines)
    col = collector(payload)
    sample = await col.collect(board_for("amd-block-35b"))
    assert sample.engine_on_gpu is True
    assert sample.http_ok is True
    assert sample.vram_used_gib == pytest.approx(12.4)
    assert sample.vram_total_gib == pytest.approx(19.98, abs=0.01)
    assert sample.thermal.power_cap_w == pytest.approx(238.0)
    assert sample.thermal.sclk_level == "1"
    assert sample.thermal.sclk_mhz == 2075
    assert sample.thermal.perf_level == "manual"
    assert sample.thermal.junction_c == pytest.approx(106.0)
    # nivel "1" com 2075 MHz = regime nominal atual do host (o indice do nivel varia
    # entre kernels; o contrato e o MHz/regime, nao o rotulo)
    assert sample.thermal.in_contract is True


async def test_rx_board_uses_bridge_engine_on_gpu():
    col = collector(bridge_payload())
    sample = await col.collect(board_for("rx-27b"))
    assert sample.engine_on_gpu is True
    assert sample.vram_used_gib == pytest.approx(18.7)
    assert col.last_error is None


async def test_thermal_gate_still_fails_on_bad_regime():
    col = collector(bridge_payload(cap_w=190.0))
    sample = await col.collect(board_for("rx-27b"))
    assert sample.thermal.in_contract is False
    assert "thermal_power_cap" in (sample.thermal.violation_reason() or "")

    col = collector(bridge_payload(perf="auto"))
    sample = await col.collect(board_for("rx-27b"))
    assert sample.thermal.in_contract is False
    assert "thermal_perf_level" in (sample.thermal.violation_reason() or "")


# ---------------------------------------------------------------------------
# fail-closed
# ---------------------------------------------------------------------------


def _assert_fail_closed(sample: BoardHealthSample, b: BoardState) -> None:
    assert sample is not None
    assert sample.engine_on_gpu is False
    assert sample.vram_used_gib == 0.0
    assert sample.thermal is not None
    assert sample.thermal.violation_reason() == "thermal_telemetry_missing"


async def test_fail_closed_on_unreachable_bridge():
    col = HttpHealthCollector("http://127.0.0.1:9/health", engines=BRIDGE_ENGINES)
    b = board_for("rx-27b")
    _assert_fail_closed(await col.collect(b), b)
    assert col.last_error is not None


async def test_fail_closed_on_timeout_and_exception():
    def boom(url, timeout):
        raise TimeoutError("timeout")

    col = HttpHealthCollector("http://x/health", engines=BRIDGE_ENGINES, fetcher=boom)
    b = board_for("rx-27b")
    _assert_fail_closed(await col.collect(b), b)
    assert col.last_error == "TimeoutError"


async def test_fail_closed_on_stale_timestamp():
    col = collector(bridge_payload(ts=time.time() - 60.0), max_age_s=10.0)
    b = board_for("rx-27b")
    _assert_fail_closed(await col.collect(b), b)
    assert "stale" in (col.last_error or "")

    # ts no futuro tambem e dado invalido (clock errado na ponte)
    col = collector(bridge_payload(ts=time.time() + 600.0), max_age_s=10.0)
    _assert_fail_closed(await col.collect(b), b)


async def test_fail_closed_on_bad_schema_json_and_ts():
    b = board_for("rx-27b")
    for payload, needle in (
        (bridge_payload(schema=2), "schema"),
        ({}, "schema"),
    ):
        col = collector(payload)
        _assert_fail_closed(await col.collect(b), b)
        assert needle in (col.last_error or "")

    payload = bridge_payload()
    payload.pop("ts")
    col = collector(payload)
    _assert_fail_closed(await col.collect(b), b)
    assert "ts_missing" in (col.last_error or "")

    col = HttpHealthCollector("http://x/health", engines=BRIDGE_ENGINES,
                              fetcher=lambda url, timeout: "nao e dict")
    _assert_fail_closed(await col.collect(b), b)


async def test_fail_closed_on_wrong_uuid():
    col = collector(bridge_payload(uuid="GPU-deadbeef"), expected_uuid=UUID)
    b = board_for("rx-27b")
    _assert_fail_closed(await col.collect(b), b)
    assert "uuid" in (col.last_error or "")


async def test_fail_closed_on_missing_engine_in_payload():
    payload = bridge_payload()
    payload["engines"] = {"u-hip-35b": payload["engines"]["u-hip-35b"]}
    col = collector(payload)
    b = board_for("rx-27b")
    _assert_fail_closed(await col.collect(b), b)
    assert "engine_missing" in (col.last_error or "")


async def test_on_gpu_false_when_bridge_reports_cpu_fallback_or_low_vram():
    col = collector(bridge_payload(cpu_fallback=True))
    b = board_for("rx-27b")
    sample = await col.collect(b)
    assert sample.engine_on_gpu is False
    # termica continua valida: o problema e a engine, nao a placa
    assert sample.thermal.in_contract is True

    col = collector(bridge_payload(vram_gib=0.1))
    sample = await col.collect(b)
    assert sample.engine_on_gpu is False


async def test_on_gpu_requires_collector_min_vram():
    col = collector(bridge_payload(vram_gib=1.0), min_vram_gib=2.0)
    sample = await col.collect(board_for("rx-27b"))
    assert sample.engine_on_gpu is False


async def test_not_required_thermal_returns_no_thermal():
    col = collector(bridge_payload())
    sample = await col.collect(board_for("rx-27b", thermal_required=False))
    assert sample.thermal is None
    assert sample.engine_on_gpu is True


# ---------------------------------------------------------------------------
# fallback e integracao com o scheduler
# ---------------------------------------------------------------------------


async def test_backend_outside_bridge_goes_to_fallback(tmp_path: Path):
    drm = tmp_path / "card0" / "device"
    hw = drm / "hwmon" / "hwmon0"
    hw.mkdir(parents=True)
    (drm / "device").write_text("0x744c", encoding="ascii")
    (drm / "unique_id").write_text("0x2d4056c3af2f7817", encoding="ascii")
    (hw / "power1_cap").write_text("238000000", encoding="ascii")
    (hw / "temp1_input").write_text("64000", encoding="ascii")
    (drm / "power_dpm_force_performance_level").write_text("manual", encoding="ascii")
    (drm / "pp_dpm_sclk").write_text("0: 500Mhz \n1: 2075Mhz *\n", encoding="ascii")
    log_3090 = tmp_path / "3090.log"
    log_3090.write_text("ggml_cuda_init: found 1 CUDA devices\noffloaded 65/65 layers to GPU\n",
                        encoding="utf-8")
    from pool_proxy.scheduler import EngineGpuLogVramCollector
    fallback = CompositeHealthCollector(
        gpu_collector=EngineGpuLogVramCollector({"rtx3090-27b": str(log_3090)}),
        rx_collector=RxSysfsThermalCollector(str(tmp_path), expected_uuid=UUID),
    )
    col = collector(bridge_payload(), fallback=fallback)
    sample = await col.collect(board_for("rtx3090-27b", thermal_required=False))
    assert sample.engine_on_gpu is True
    assert sample.vram_used_gib == pytest.approx(0.0)
    # backend fora do mapa e sem fallback -> None (o scheduler aplica o fail-closed)
    col_no_fb = collector(bridge_payload())
    assert await col_no_fb.collect(board_for("rtx3090-27b")) is None


def _sched(backends: list[dict], scheduler: dict) -> GlobalScheduler:
    cfg = cfgmod.from_dict({
        "models": ["local/pool"],
        "backends": backends,
        "settings": {"units": {
            "enabled": True, "default_mode": "S-MIX",
            "units": {"u-rx": {"arch": "hip", "vram_gib": 19.2, "thermal_gate": True,
                               "shared": True}},
            "products": {"27b": {"ctx_min": 131072, "prefer": ["u-rx"]},
                         "35b": {"ctx_min": 262144, "prefer": ["u-rx"]}},
            "modes": {"S-MIX": {"placements": [
                {"product": "35b", "backend": "amd-block-35b", "units": ["u-rx"], "ctx": 262144},
                {"product": "27b", "backend": "rx-27b", "units": ["u-rx"], "ctx": 131072},
            ]}},
            "scheduler": scheduler,
            "eval_interval_s": 3600.0,
        }},
    })
    return GlobalScheduler(cfg.settings.units, {b.name: b for b in cfg.backends},
                           metrics=Metrics())


async def test_scheduler_board_available_via_bridge():
    sched = _sched(
        [{"name": "rx-27b", "url": "http://127.0.0.1:1", "np": 2, "ctx_max": 131072},
         {"name": "amd-block-35b", "url": "http://127.0.0.1:2", "np": 2, "ctx_max": 262144}],
        {"enabled": True, "rx_thermal_units": ["u-rx"],
         "health_bridge_url": "http://192.0.2.167:8010/health",
         "health_bridge_engines": {"rx-27b": "u-rx-27b"},
         "health_bridge_expected_uuid": UUID},
    )
    sched.health_collector = collector(bridge_payload())
    b = sched.boards["rx-27b"]
    assert b.status == BoardStatus.ABSENT  # fail-closed ate a primeira coleta
    await sched.collect_board_health("rx-27b", http_ok=True)
    assert sched.boards["rx-27b"].status == BoardStatus.AVAILABLE
    assert sched.boards["rx-27b"].vram_used_gib == pytest.approx(18.7)
    assert sched.boards["rx-27b"].thermal.in_contract is True

    # ponte cai -> fail-closed na proxima coleta
    sched.health_collector = collector(None)
    await sched.collect_board_health("rx-27b", http_ok=True)
    assert sched.boards["rx-27b"].status == BoardStatus.ABSENT
    # fail-closed: engine tambem deixa de ser provada quando a ponte cai
    assert sched.boards["rx-27b"].unavailable_reason() == "engine_not_on_gpu"
    assert sched.boards["rx-27b"].thermal.violation_reason() == "thermal_telemetry_missing"

    # engine com fallback de CPU reportado pela ponte -> engine_not_on_gpu
    sched.health_collector = collector(bridge_payload(cpu_fallback=True))
    await sched.collect_board_health("rx-27b", http_ok=True)
    assert sched.boards["rx-27b"].status == BoardStatus.ABSENT
    assert sched.boards["rx-27b"].unavailable_reason() == "engine_not_on_gpu"

    # e a termica real da ponte reprova o regime quando o cap sai do contrato
    sched.health_collector = collector(bridge_payload(cap_w=200.0))
    await sched.collect_board_health("rx-27b", http_ok=True)
    assert "thermal_power_cap" in (sched.boards["rx-27b"].unavailable_reason() or "")


# ---------------------------------------------------------------------------
# transporte HTTP real (servidor local) e config r1-candidate
# ---------------------------------------------------------------------------


async def test_real_http_transport_against_local_bridge():
    payload = bridge_payload()
    seen: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):  # noqa: N802
            seen.append(self.path)
            if self.path == "/slow":
                time.sleep(0.3)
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
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{httpd.server_address[1]}/health"
        col = HttpHealthCollector(url, engines=BRIDGE_ENGINES, timeout_s=5.0,
                                  expected_uuid=UUID)
        sample = await col.collect(board_for("rx-27b"))
        assert sample.engine_on_gpu is True
        assert sample.thermal.in_contract is True
        assert seen == ["/health"]

        # timeout real: servidor aceita e segura a resposta alem do prazo do coletor
        col = HttpHealthCollector(f"http://127.0.0.1:{httpd.server_address[1]}/slow",
                                  engines=BRIDGE_ENGINES, timeout_s=0.05)
        b = board_for("rx-27b")
        _assert_fail_closed(await col.collect(b), b)
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_r1_candidate_config_points_to_bridge():
    """t2156/R1c: a config do R1 usa a forma MULTIPLA (rx-host :8010 + rtx3090-host :8011)."""
    cfg = cfgmod.load(str(R1_CANDIDATE))
    sc = cfg.settings.units.scheduler
    bridges = {b.url: b for b in sc.health_bridges}
    rx = bridges["http://192.0.2.167:8010/health"]
    assert rx.engines == {
        "rx-27b": "u-rx-27b",
        "amd-block-27b": "u-hip-35b",
        "amd-block-35b": "u-hip-35b",
        # t2195/FN8: a ponte do rx-host tambem cobre a engine do setup S-FN (:8003);
        # a expectativa deste teste ficou para tras no deploy da t2195 (t2196).
        "rx-flashnext": "u-rx-flashnext",
    }
    assert rx.expected_uuid == UUID
    assert rx.timeout_s == pytest.approx(2.0)
    assert rx.max_age_s == pytest.approx(10.0)
    rtx3090 = bridges["http://192.0.2.66:8011/health"]
    # t2160: engine de 35B (S-35N) entra na mesma ponte do rtx3090-host (:8001).
    assert rtx3090.engines == {"rtx3090-27b": "nvidia-ik",
                            "rtx3090-35b": "nvidia-ik-35b"}
    assert rtx3090.expected_uuid == "GPU-63063a5a-39b7-6276-8837-53730aefc19d"
    # o sysfs local continua declarado para o caso de o pool rodar na maquina da RX
    assert sc.rx_sysfs_root == "/sys/bus/pci/devices/0000:85:00.0"


def test_app_builds_http_collector_from_config():
    from pool_proxy.health_bridges import MultiBridgeHealthCollector
    cfg = cfgmod.load(str(R1_CANDIDATE))
    app = App(cfg)
    assert app.scheduler is not None
    col = app.scheduler.health_collector
    assert isinstance(col, MultiBridgeHealthCollector)
    rx = col.collector_for("rx-27b")
    assert rx.url == "http://192.0.2.167:8010/health"
    assert rx.expected_uuid == "2d4056c3af2f7817"
    assert rx.engines["amd-block-35b"] == "u-hip-35b"
    gpu = col.collector_for("rtx3090-27b")
    assert gpu.url == "http://192.0.2.66:8011/health"
    assert gpu.expected_uuid == "63063a5a-39b7-6276-8837-53730aefc19d"
    assert isinstance(col.fallback, CompositeHealthCollector)


def test_validate_rejects_bad_bridge_settings():
    base = {
        "models": ["local/pool"],
        "backends": [{"name": "rx-27b", "url": "http://127.0.0.1:1"}],
        "settings": {"units": {
            "enabled": True, "default_mode": "S-AG",
            "units": {"u-rx": {"arch": "hip", "vram_gib": 19.2}},
            "products": {"27b": {"ctx_min": 131072, "prefer": ["u-rx"]}},
            "modes": {"S-AG": {"placements": [
                {"product": "27b", "backend": "rx-27b", "units": ["u-rx"], "ctx": 131072}]}},
            "scheduler": {"enabled": True},
        }},
    }
    cfgmod.from_dict(json.loads(json.dumps(base)))  # baseline valido

    import copy
    for mutate, needle in (
        ({"health_bridge_url": "ftp://x/health"}, "http"),
        ({"health_bridge_url": "http://x/health", "health_bridge_timeout_s": 0}, "timeout"),
        ({"health_bridge_url": "http://x/health", "health_bridge_max_age_s": -1}, "max_age"),
        ({"health_bridge_url": "http://x/health",
          "health_bridge_engines": {"nao-existe": "u-rx-27b"}}, "desconhecido"),
        ({"health_bridge_engines": {"rx-27b": "u-rx-27b"}}, "health_bridge_url"),
    ):
        bad = copy.deepcopy(base)
        bad["settings"]["units"]["scheduler"].update(mutate)
        with pytest.raises(ValueError) as exc:
            cfgmod.from_dict(bad)
        assert needle in str(exc.value), (mutate, exc.value)
