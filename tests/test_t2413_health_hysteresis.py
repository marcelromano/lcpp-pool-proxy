"""t2413 item 1 — histerese do `HttpHealthCollector` (lado do pool, F-086).

Sugestao 2 da t2410: o coletor era 100 % fail-closed em `on_gpu=false`, entao **uma** amostra
sem prova (ponte reiniciando no deploy, engine subindo junto com o pool, `stale` depois de um
reboot do CT) marcava a placa `absent` e o pool dava 503 em todo cliente (a cascata de 8,5 min
da t2393/BUG-2). Agora:

* amostra **sem prova** (transporte/contrato: timeout, HTTP != 200, JSON invalido,
  `schema`/`ts`/UUID errados, engine ausente) conta para um streak por backend;
* `streak < absent_after` **e** ultima amostra boa dentro de `absent_hold_s` => devolve a
  **ultima amostra boa** (`held`) e a placa continua `available`, com log de transicao;
* streak fechado ou espera vencida => fail-closed (`absent`) com motivo e streak;
* **volta na primeira amostra boa**;
* prova **positiva** (`on_gpu=false` num payload valido) continua derrubando na hora.

Nada aqui fala com CT/GPU: o transporte entra por `fetcher` e o relogio por `clock`.
"""
from __future__ import annotations

import logging
import time

import pytest

from pool_proxy import config as cfgmod
from pool_proxy.config import HealthBridgeCfg
from pool_proxy.health_bridges import (
    MultiBridgeHealthCollector,
    bridges_from_scheduler_cfg,
    build_health_collector,
    make_collectors,
)
from pool_proxy.obs.metrics import Metrics
from pool_proxy.scheduler import BoardState, HttpHealthCollector, ThermalState

UUID_RX = "GPU-2d4056c3af2f7817"
BRIDGE_ENGINES = {"rx-27b": "u-rx-27b", "amd-block-27b": "u-hip-35b",
                  "amd-block-35b": "u-hip-35b"}


def board_for(name: str = "rx-27b") -> BoardState:
    return BoardState(
        backend=name, units=("u-rx",), arch="hip", setup="S-MIX", product="35b",
        model="qwen3.6-35b-mhip", slots_total=2, ctx_max=262144,
        vram_total_gib=19.2, thermal=ThermalState(required=True),
    )


def payload(*, ts: float | None = None, uuid: str = UUID_RX, on_gpu: bool = True,
            vram_gib: float = 18.7, health_ok: bool = True) -> dict:
    ts = time.time() if ts is None else ts
    return {
        "schema": 1, "source": "rx-health-bridge", "readonly": True, "ts": ts,
        "gpu": {
            "pci": "0000:85:00.0", "device": "0x744c", "uuid": uuid, "uuid_ok": True,
            "read_ok": True, "temps_c": {"edge": 85.0, "junction": 106.0, "mem": 98.0},
            "temp_max_c": 106.0, "power_cap_w": 238.0, "power_avg_w": 223.0,
            "perf_level": "manual", "sclk_level": "1", "sclk_mhz": 2075,
            "sclk_levels": [], "sclk_max_mhz": 2075,
            "vram_used_gib": 18.9, "vram_total_gib": 19.98, "errors": [],
        },
        "engines": {
            "u-rx-27b": {
                "unit": "u-rx-27b", "port": 8002, "backends": ["rx-27b"],
                "active": True, "unit_state": "active", "sub_state": "running",
                "pid": 6595, "started_at": ts - 60.0, "uptime_s": 60.0,
                "health_ok": health_ok, "health_status_code": 200 if health_ok else None,
                "health_status": "ok" if health_ok else None, "health_error": None,
                "vram_gib": vram_gib, "vram_rx_gib": vram_gib,
                "vram_by_pdev_gib": {"0000:85:00.0": vram_gib},
                "vram_proven": vram_gib >= 0.5, "journal_checked": True,
                "journal_state": "ok", "journal_reason": "budget",
                "journal_reads": 7, "journal_degraded_total": 1,
                "journal_failed_total": 0, "journal_bytes_last": 196608,
                "on_gpu": bool(on_gpu),
                "cpu_fallback": False if on_gpu else None,
            },
        },
        "backends": dict(BRIDGE_ENGINES),
        "ok": True,
    }


class Clock:
    """Relogio monotonico de teste (o `fetcher` tambem o usa para o `ts`)."""

    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


def collector(respostas, clock: Clock, **kwargs) -> HttpHealthCollector:
    """Coletor com uma **fila** de respostas (`None`/excecao = ponte fora do ar)."""
    fila = list(respostas)

    def fetch(url, timeout):
        item = fila.pop(0) if fila else None
        if isinstance(item, BaseException):
            raise item
        return item

    return HttpHealthCollector(
        "http://192.0.2.167:8010/health",
        engines=kwargs.pop("engines", BRIDGE_ENGINES),
        fetcher=fetch,
        clock=clock,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# 1. uma amostra sem prova NAO derruba a placa (o caso do restart/deploy)
# ---------------------------------------------------------------------------


async def test_uma_amostra_sem_prova_mantem_a_ultima_amostra_boa(caplog):
    clock = Clock()
    col = collector([payload(ts=clock()), ConnectionResetError("reset")], clock)
    b = board_for("rx-27b")

    bom = await col.collect(b)
    assert bom.engine_on_gpu is True and bom.http_ok is True
    assert col.absent_streak["rx-27b"] == 0

    caplog.set_level(logging.WARNING, logger="pool_proxy.scheduler")
    held = await col.collect(b)
    # devolve a ULTIMA AMOSTRA BOA (prova de 1 amostra atras), nao um fail-closed
    assert held.engine_on_gpu is True
    assert held.http_ok is True
    assert held.vram_used_gib == pytest.approx(18.7)
    assert held.thermal is not None and held.thermal.in_contract is True
    assert col.absent_streak["rx-27b"] == 1
    assert col.last_transition["rx-27b"]["state"] == "held"
    assert "ConnectionResetError" in col.last_transition["rx-27b"]["reason"]
    # log de transicao com motivo (nao silencio)
    assert any("mantendo a ultima amostra boa" in r.getMessage()
               for r in caplog.records)
    # e o board continua disponivel: o pool nao vira 503 numa amostra
    b.http_healthy = held.http_ok
    b.engine_on_gpu = held.engine_on_gpu
    b.thermal = held.thermal
    assert b.status.value == "available"


async def test_duas_amostras_sem_prova_seguidas_marcam_absent(caplog):
    clock = Clock()
    col = collector([payload(ts=clock()), None, TimeoutError("timeout")], clock)
    b = board_for("rx-27b")
    await col.collect(b)                                     # prova boa
    assert (await col.collect(b)).engine_on_gpu is True      # held (1/2)
    caplog.set_level(logging.WARNING, logger="pool_proxy.scheduler")
    absent = await col.collect(b)                            # streak fechou (2/2)
    assert absent.engine_on_gpu is False
    assert absent.http_ok is False
    assert absent.vram_used_gib == 0.0
    assert absent.thermal is not None
    assert absent.thermal.violation_reason() == "thermal_telemetry_missing"
    assert col.last_transition["rx-27b"]["state"] == "absent"
    assert col.last_transition["rx-27b"]["streak"] == 2
    assert "TimeoutError" in col.last_transition["rx-27b"]["reason"]
    assert any("marcada absent" in r.getMessage() for r in caplog.records)


async def test_volta_na_primeira_amostra_boa(caplog):
    clock = Clock()
    col = collector([payload(ts=clock()), None, None, payload(ts=clock())], clock)
    b = board_for("rx-27b")
    await col.collect(b)
    await col.collect(b)
    assert (await col.collect(b)).engine_on_gpu is False
    caplog.set_level(logging.INFO, logger="pool_proxy.scheduler")
    voltou = await col.collect(b)
    assert voltou.engine_on_gpu is True
    assert col.absent_streak["rx-27b"] == 0
    assert col.last_transition["rx-27b"]["state"] == "ok"
    assert any("de volta" in r.getMessage() for r in caplog.records)


async def test_espera_curta_vence_e_a_placa_cai_mesmo_com_streak_1():
    """`absent_hold_s` e' o teto da histerese: ponte morta nao fica mascarada."""
    clock = Clock()
    col = collector([payload(ts=clock()), ConnectionResetError("reset"),
                     ConnectionResetError("reset")], clock, absent_after=5,
                    absent_hold_s=45.0)
    b = board_for("rx-27b")
    await col.collect(b)
    clock.advance(10.0)
    assert (await col.collect(b)).engine_on_gpu is True       # held (1/5, 10 s)
    clock.advance(60.0)                                       # 70 s desde a boa > 45 s
    caido = await col.collect(b)
    assert caido.engine_on_gpu is False
    assert col.last_transition["rx-27b"]["state"] == "absent"
    assert col.absent_streak["rx-27b"] == 2
    assert "ConnectionResetError" in col.last_transition["rx-27b"]["reason"]


async def test_sem_amostra_boa_previa_o_fail_closed_e_imediato():
    """No arranque nao ha prova a manter: fail-closed continua na primeira amostra."""
    clock = Clock()
    col = collector([None], clock)
    b = board_for("rx-27b")
    sample = await col.collect(b)
    assert sample.engine_on_gpu is False and sample.http_ok is False
    assert col.last_transition["rx-27b"]["state"] == "absent"
    assert col.last_transition["rx-27b"]["streak"] == 1


async def test_absent_after_1_restaura_o_fail_closed_de_uma_amostra():
    clock = Clock()
    col = collector([payload(ts=clock()), None], clock, absent_after=1)
    b = board_for("rx-27b")
    await col.collect(b)
    assert (await col.collect(b)).engine_on_gpu is False
    assert col.last_transition["rx-27b"]["state"] == "absent"


# ---------------------------------------------------------------------------
# 2. prova POSITIVA nao passa por histerese
# ---------------------------------------------------------------------------


async def test_prova_positiva_de_cpu_fallback_derruba_na_hora():
    clock = Clock()
    col = collector([payload(ts=clock()), payload(ts=clock(), on_gpu=False)], clock)
    b = board_for("rx-27b")
    assert (await col.collect(b)).engine_on_gpu is True
    caido = await col.collect(b)
    assert caido.engine_on_gpu is False
    assert col.last_transition["rx-27b"]["state"] == "absent"
    assert "engine_not_on_gpu" in col.last_transition["rx-27b"]["reason"]
    assert col.absent_streak["rx-27b"] == 0      # nao e' duvida: nao ha streak


async def test_prova_positiva_invalida_a_amostra_boa_anterior():
    """Sem isso uma falha de leitura seguinte ressuscitaria uma prova que ja caiu."""
    clock = Clock()
    col = collector([payload(ts=clock()), payload(ts=clock(), on_gpu=False), None], clock)
    b = board_for("rx-27b")
    await col.collect(b)
    await col.collect(b)                          # on_gpu=false (prova positiva)
    afundou = await col.collect(b)                 # sem prova: nao pode voltar a "held"
    assert afundou.engine_on_gpu is False
    assert col.last_transition["rx-27b"]["state"] == "absent"


async def test_erros_de_contrato_entram_na_histerese():
    """`stale`/`schema`/`uuid`/`engine_missing` sao duvida (sem leitura), nao evidencia."""
    for ruim in (
        payload(ts=time.time() - 600.0),          # stale (ponte servindo cache velho)
        {**payload(), "schema": 2},
        payload(uuid="GPU-deadbeef"),
        {**payload(), "engines": {}},
    ):
        clock = Clock()
        col = collector([payload(ts=clock()), ruim], clock, expected_uuid=UUID_RX,
                        max_age_s=10.0)
        b = board_for("rx-27b")
        assert (await col.collect(b)).engine_on_gpu is True
        held = await col.collect(b)
        assert held.engine_on_gpu is True, col.last_transition
        assert held.vram_used_gib == pytest.approx(18.7)
        assert col.last_transition["rx-27b"]["state"] == "held"


# ---------------------------------------------------------------------------
# 3. por ponte: o streak de uma nao contamina a outra (R1c/t2156)
# ---------------------------------------------------------------------------


async def test_multi_bridge_isola_o_streak_por_ponte():
    clock = Clock()
    rx = payload(ts=clock())
    nv = {
        "schema": 1, "source": "rtx3090-health-bridge", "readonly": True, "ts": clock(),
        "gpu": {"uuid": "GPU-63063a5a-39b7-6276-8837-53730aefc19d", "uuid_ok": True,
                "read_ok": True, "temps_c": {"gpu": 52.0}, "temp_max_c": 52.0,
                "vram_total_gib": 24.0, "sclk_mhz": 210, "errors": []},
        "engines": {"nvidia-ik": {
            "unit": "nvidia-ik", "port": 8001, "backends": ["rtx3090-27b"], "active": True,
            "pid": 64094, "started_at": clock() - 60.0, "health_ok": True,
            "vram_gib": 19.4, "on_gpu": True, "journal_checked": True,
        }},
        "ok": True,
    }
    rx_col = collector([rx, None], clock, engines={"rx-27b": "u-rx-27b"})
    nv_col = collector([nv, nv], clock, engines={"rtx3090-27b": "nvidia-ik"})
    multi = MultiBridgeHealthCollector([rx_col, nv_col])
    amd, nvidia = board_for("rx-27b"), board_for("rtx3090-27b")
    nvidia.thermal = ThermalState(required=False)

    await multi.collect(amd)
    await multi.collect(nvidia)
    assert (await multi.collect(amd)).engine_on_gpu is True    # held so' na RX
    assert (await multi.collect(nvidia)).engine_on_gpu is True  # a 3090 segue provada
    assert rx_col.absent_streak["rx-27b"] == 1
    assert nv_col.absent_streak["rtx3090-27b"] == 0


# ---------------------------------------------------------------------------
# 4. config: knobs, defaults seguros e plumbing ate' o coletor
# ---------------------------------------------------------------------------


def test_defaults_seguros_da_histerese():
    assert HealthBridgeCfg().absent_after == 2
    assert HealthBridgeCfg().absent_hold_s == 45.0
    sc = cfgmod.SchedulerCfg()
    assert sc.health_bridge_absent_after == 2
    assert sc.health_bridge_absent_hold_s == 45.0


def test_config_por_ponte_chega_no_coletor():
    bridges = [HealthBridgeCfg(url="http://x:8010/health",
                               engines={"rx-27b": "u-rx-27b"},
                               absent_after=3, absent_hold_s=12.5)]
    col = make_collectors(bridges)[0]
    assert col.absent_after == 3
    assert col.absent_hold_s == pytest.approx(12.5)


def test_forma_antiga_de_uma_ponte_leva_os_knobs():
    sc = cfgmod.SchedulerCfg()
    sc.health_bridge_url = "http://x:8010/health"
    sc.health_bridge_engines = {"rx-27b": "u-rx-27b"}
    sc.health_bridge_absent_after = 4
    sc.health_bridge_absent_hold_s = 20.0
    bridge = bridges_from_scheduler_cfg(sc)[0]
    assert (bridge.absent_after, bridge.absent_hold_s) == (4, 20.0)
    col = build_health_collector([bridge])
    assert col.absent_after == 4 and col.absent_hold_s == pytest.approx(20.0)


@pytest.mark.parametrize("campo,valor", [
    ("absent_after", 0), ("absent_after", -1), ("absent_hold_s", -1.0),
])
def test_validacao_recusa_histerese_invalida(campo, valor):
    from pool_proxy.config import from_dict

    dados = _units_dict()
    dados["settings"]["units"]["scheduler"]["health_bridges"] = [{
        "url": "http://192.0.2.167:8010/health",
        "engines": {"rx-27b": "u-rx-27b"},
        campo: valor,
    }]
    with pytest.raises(ValueError):
        from_dict(dados)


def test_validacao_recusa_histerese_invalida_na_forma_antiga():
    from pool_proxy.config import from_dict

    dados = _units_dict()
    dados["settings"]["units"]["scheduler"]["health_bridge_url"] = "http://192.0.2.167:8010/health"
    dados["settings"]["units"]["scheduler"]["health_bridge_engines"] = {"rx-27b": "u-rx-27b"}
    dados["settings"]["units"]["scheduler"]["health_bridge_absent_after"] = 0
    with pytest.raises(ValueError):
        from_dict(dados)


def test_config_valida_aceita_a_histerese_explicita():
    from pool_proxy.config import from_dict

    dados = _units_dict()
    dados["settings"]["units"]["scheduler"]["health_bridges"] = [{
        "url": "http://192.0.2.167:8010/health",
        "engines": {"rx-27b": "u-rx-27b"},
        "absent_after": 3, "absent_hold_s": 30.0,
    }]
    cfg = from_dict(dados)
    bridge = cfg.settings.units.scheduler.health_bridges[0]
    assert (bridge.absent_after, bridge.absent_hold_s) == (3, 30.0)


def _units_dict() -> dict:
    return {
        "backends": [{"name": "rx-27b", "url": "http://127.0.0.1:8002", "np": 1}],
        "settings": {"units": {
            "enabled": True, "default_mode": "S-MIX",
            "units": {"u-rx-27b": {"arch": "hip", "vram_gib": 19.2}},
            "products": {"27b": {"ctx_min": 4096, "prefer": ["u-rx-27b"]}},
            "modes": {"S-MIX": {"placements": [{"product": "27b", "backend": "rx-27b",
                                                "units": ["u-rx-27b"], "model": "pool",
                                                "ctx": 4096}]}},
            "scheduler": {"enabled": True},
        }},
    }
