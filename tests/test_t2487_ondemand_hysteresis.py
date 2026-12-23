"""t2487 — histerese da volta do `on_demand` (anti-flap) e setup `S-INK-35`.

Replay do incidente de 29/11 (journal do control-host, 22:55-23:05Z):

   22:55:53  troca S-MIX -> S-INK (on-demand)          concluida 22:57:42 em 108,851 s
   22:58:42  troca S-INK -> S-MIX (on-demand-back)      concluida 22:59:56 em  73,962 s
   23:00:29  troca S-MIX -> S-INK (on-demand)          concluida 23:01:53 em  84,124 s
   23:02:53  troca S-INK -> S-MIX (on-demand-back)      concluida 23:04:52 em 118,362 s

O padrao dos numeros e' a prova do gatilho: cada volta comeca 60,0 s depois do FIM da ida —
`min_dwell_s` — e nunca `idle_s: 900`. A unica fonte do motivo `on-demand-back` e'
`OnDemandSetup.decide()`: qualquer pedido na fila cujo produto o setup atual nao serve e o
setup de volta serve (o 35B que o `hold` segura por `wait_s`). Um turno isolado de 35B
(Hermes) derrubava a sessao viva de Inkling (dono) e a volta era servida 74-118 s depois,
ate o cliente do Inkling repetir e pagar a ida de novo.

Este modulo prova, com relogio falso e o `GlobalScheduler` real:

1. o comportamento ANTIGO reproduzido ao segundo (60 s, `on-demand-back`), para o defeito
   nao voltar por acidente;
2. a config t2487 (persistencia + uso recente + piso entre trocas) mantem o setup sob
   demanda por >= `min_switch_interval_s` e so' volta com demanda PERSISTENTE;
3. o detector de flapping (mais de 2 trocas em 15 min) arma o cooldown de ENTRADA e o 503
   do cliente passa a dizer o tempo que falta;
4. o `S-INK-35` troca de setup sem TOCAR o par AMD do 35B (nem dreno, nem stop, nem restore
   do cofre) — o custo que o dono nao aceita pagar de novo;
5. as metricas `pool_setup_switches_total{from,to,reason}` / `pool_setup_switches_15m` /
   `pool_setup_flap_total`.
"""
from __future__ import annotations

import asyncio

import pytest

from pool_proxy import config as cfgmod
from pool_proxy.obs.metrics import SETUP_FLAP_MAX, SETUP_FLAP_WINDOW_S, Metrics
from pool_proxy.ondemand import OnDemandSetup
from pool_proxy.scheduler import BoardHealthSample, GlobalScheduler, ThermalState
from pool_proxy.units import EndpointFacts

from test_t2160_setups import (FakeClock, FakeProbe, GGUF_27B, GGUF_35B_IQ4, Health, Park,
                               V4)

GGUF_INK = "/models/inkling-2-mini-q4km/model.gguf"


class ParkInk(Park):
    """O parque duplo com a engine do Inkling na 3090 (`:8001`, unit `nvidia-ik-inkling`)."""

    def __init__(self, clock: FakeClock, **kw) -> None:
        super().__init__(clock, **kw)
        self.ready["rtx3090-inkling"] = False
        self.facts["rtx3090-inkling"] = EndpointFacts(
            model_path=GGUF_INK, gguf_sha256="e" * 64, state_contract=dict(V4),
            ctx_slot=131072, np=2,
        )


#: Perfis: `S-INK` (o de producao hoje, t2317) e `S-INK-35` (o da t2487). O 27B so' existe
#: no `S-MIX`/`S-AG`; `S-INK` o leva para a RX solo (o que derruba o 35B) e `S-INK-35` o
#: deixa indisponivel para preservar o par AMD.
def _modes() -> dict:
    return {
        "S-AG": {"block": True, "placements": [
            {"product": "27b", "backend": "rtx3090-27b", "units": ["u-3090"],
             "model": "mi50-27b", "ctx": 131072},
            {"product": "27b", "backend": "rx-27b", "units": ["u-rx"],
             "model": "qwen3.8-27b-rx", "ctx": 131072},
        ]},
        "S-MIX": {"block": True, "placements": [
            {"product": "27b", "backend": "rtx3090-27b", "units": ["u-3090"],
             "model": "mi50-27b", "ctx": 131072},
            {"product": "35b", "backend": "amd-block-35b", "units": ["u-rx", "u-mi50"],
             "model": "qwen3.6-35b-mhip", "ctx": 262144},
        ]},
        "S-INK": {"block": True, "placements": [
            {"product": "inkling", "backend": "rtx3090-inkling", "units": ["u-3090"],
             "model": "inkling-2-mini", "ctx": 131072},
            {"product": "27b", "backend": "rx-27b", "units": ["u-rx"],
             "model": "qwen3.8-27b-rx", "ctx": 131072},
        ]},
        "S-INK-35": {"block": True, "placements": [
            {"product": "inkling", "backend": "rtx3090-inkling", "units": ["u-3090"],
             "model": "inkling-2-mini", "ctx": 131072},
            {"product": "35b", "backend": "amd-block-35b", "units": ["u-rx", "u-mi50"],
             "model": "qwen3.6-35b-mhip", "ctx": 262144},
        ]},
    }


#: Perfil da t2317 (nenhuma histerese). Desde a F-239/t2514 os tres campos nascem `AUTO`
#: (em `hold: false` isso VIRA histerese); para fixar o comportamento antigo a config
#: escreve `0` neles — e' o rollback explicito.
INK_OLD = {"product": "inkling", "setup": "S-INK", "back_setup": "S-MIX", "hold": False,
           "retry_after_s": 300, "demand_ttl_s": 900, "wait_s": 900, "dwell_s": 0,
           "defer_max_s": 120, "min_dwell_s": 60, "idle_s": 900,
           "back_demand_persist_s": 0, "back_min_idle_s": 0, "min_switch_interval_s": 0}

#: Perfil do candidato t2487 (t2493: hoje esta' em `deploy/config-t2318-combined.yaml`).
INK_NEW = {**INK_OLD, "setup": "S-INK-35", "back_demand_persist_s": 120,
           "back_min_idle_s": 120, "min_switch_interval_s": 300,
           "flap_window_s": 900, "flap_max_switches": 2, "flap_cooldown_s": 600}


def make_cfg(profiles: list[dict]) -> cfgmod.Config:
    raw = {
        "models": ["local/pool", "qwen3.8-27b", "qwen3.6-35b", "inkling-2-mini"],
        "backends": [
            {"name": "rtx3090-27b", "url": "http://127.0.0.1:8001", "np": 2,
             "ctx_max": 131072, "kv_unified_ctx": 131072, "prefill_tps": 630,
             "decode_tps": 65, "engine_id": "e-3090-27", "engine_owner": "pool-proxy",
             "handoff_model_path": GGUF_27B, "handoff_gguf_path": GGUF_27B},
            {"name": "rx-27b", "url": "http://127.0.0.1:8002", "np": 2, "ctx_max": 131072,
             "kv_unified_ctx": 131072, "prefill_tps": 700, "decode_tps": 56,
             "engine_id": "e-rx-27", "engine_owner": "pool-proxy",
             "handoff_model_path": GGUF_27B, "handoff_gguf_path": GGUF_27B},
            {"name": "amd-block-35b", "url": "http://127.0.0.1:8005", "np": 2,
             "ctx_max": 262144, "prefill_tps": 1270, "decode_tps": 108,
             "engine_id": "e-amd-35", "engine_owner": "pool-proxy",
             "handoff_model_path": GGUF_35B_IQ4, "handoff_gguf_path": GGUF_35B_IQ4},
            {"name": "rtx3090-inkling", "url": "http://127.0.0.1:8001", "np": 2,
             "ctx_max": 131072, "prefill_tps": 900, "decode_tps": 44,
             "engine_id": "e-3090-ink", "engine_owner": "pool-proxy",
             "handoff_model_path": GGUF_INK, "handoff_gguf_path": GGUF_INK},
        ],
        "settings": {
            "units": {
                "enabled": True,
                "default_mode": "S-MIX",
                "units": {
                    "u-3090": {"arch": "cuda", "vram_gib": 23.5, "host": "rtx3090"},
                    "u-rx": {"arch": "hip", "vram_gib": 19.2, "host": "rx"},
                    "u-mi50": {"arch": "hip", "vram_gib": 15.4, "host": "mi50"},
                },
                "products": {
                    "27b": {"ctx_min": 131072, "prefer": ["u-3090", "u-rx", "u-mi50"],
                            "models": ["local/pool", "qwen3.8-27b"]},
                    "35b": {"ctx_min": 262144, "prefer": ["u-rx", "u-mi50"],
                            "models": ["qwen3.6-35b"]},
                    "inkling": {"ctx_min": 131072, "prefer": ["u-3090"],
                                "models": ["inkling-2-mini"]},
                },
                "modes": _modes(),
                "actuator": {"enabled": True, "engines": {
                    "rtx3090-27b": {"host": "engine-rtx3090", "unit": "nvidia-ik"},
                    "rx-27b": {"host": "engine-rx", "unit": "u-rx-27b"},
                    "amd-block-35b": {"host": "engine-rx", "unit": "u-hip-35b"},
                    "rtx3090-inkling": {"host": "engine-rtx3090", "unit": "nvidia-ik-inkling"},
                }},
                "handoff": {"enabled": True, "min_tokens": 8192, "state_version": 4,
                            "cache_type_k": "q8_0", "cache_type_v": "q4_0"},
                "scheduler": {"enabled": True, "interactive_timeout_s": 5.0,
                              "migration_saturation_wait_s": 0.2},
                "on_demand": {"enabled": True, "profiles": profiles},
                "drain_timeout_s": 5.0,
                "eval_interval_s": 3600.0,
            }
        },
    }
    return cfgmod.from_dict(raw)


def make_sched(profiles=None, *, metrics=None):
    clock = FakeClock()
    park = ParkInk(clock)
    cfg = make_cfg(profiles if profiles is not None else [INK_NEW])
    sched = GlobalScheduler(
        cfg.settings.units, {b.name: b for b in cfg.backends}, ops=park, transport=park,
        clock=clock.now, sleep=clock.sleep, host_probe=FakeProbe(),
        health_collector=Health(), metrics=metrics,
    )
    thermal = ThermalState(required=True, power_cap_w=238.0, sclk_mhz=2075,
                           sclk_level="2", perf_level="manual")
    for b in sched.boards.values():
        sched.update_board_health(b.backend, BoardHealthSample(
            http_ok=True, engine_on_gpu=True,
            thermal=thermal if b.thermal.required else None))
    return sched, park, clock, cfg


async def queue_request(sched, product: str, sid: str = "s1"):
    """Enfileira um pedido com o prazo que o pool daria (fila global, sem relogio real)."""
    fut = asyncio.ensure_future(sched.submit(
        sid, product, 20000, 64, timeout_s=sched.queue_budget_s(product)))
    await asyncio.sleep(0)
    await sched._dispatch_pending()
    return fut


# ---------------------------------------------------------------------------
# 1. o defeito, ao segundo
# ---------------------------------------------------------------------------


async def test_replay_do_incidente_com_a_politica_antiga():
    """Com a config da t2317 a volta sai em `min_dwell_s` (60 s) e `idle_s` nao conta."""
    sched, park, clock, _cfg = make_sched([INK_OLD])
    park.ready["amd-block-35b"] = True

    # 22:55:53 — a demanda de Inkling (503 registrado) troca o setup; 22:57:42 conclui.
    assert await sched.switch_setup("S-INK", "on-demand") is True
    trip_start = clock.t
    assert sched.on_demand.decide() is None            # min_dwell_s (60 s) ainda

    # 22:58:0x — um turno de 35B (Hermes) chega e fica na fila (o `hold` segura 900 s).
    req35 = await queue_request(sched, "35b", "hermes")
    assert req35.done() is False

    clock.t = trip_start + 59
    assert sched.on_demand.decide() is None
    clock.t = trip_start + 60                          # 22:58:42 no journal
    assert sched.on_demand.decide() == ("S-MIX", "on-demand-back")
    # e o `idle_s: 900` do perfil nem e' consultado: `decide` so' chega nele 840 s depois
    assert sched.on_demand.snapshot()["idle_s"] == 900.0
    req35.cancel()
    await asyncio.gather(req35, return_exceptions=True)


async def test_sem_histerese_o_ciclo_se_repete():
    """Ida -> 60 s -> volta -> ida: o padrao do journal (4 trocas em 9 min)."""
    sched, park, clock, _cfg = make_sched([INK_OLD])
    park.ready["amd-block-35b"] = True
    trocas, t = [], clock.t
    for _ in range(2):
        assert await sched.switch_setup("S-INK", "on-demand") is True
        trocas.append(("S-INK", round(clock.t - t, 1)))
        req35 = await queue_request(sched, "35b", f"h{len(trocas)}")
        clock.t += 60
        assert sched.on_demand.decide() == ("S-MIX", "on-demand-back")
        assert await sched.switch_setup("S-MIX", "on-demand-back") is True
        trocas.append(("S-MIX", round(clock.t - t, 1)))
        t = clock.t
        req35.cancel()
        await asyncio.gather(req35, return_exceptions=True)
    assert [s for s, _ in trocas] == ["S-INK", "S-MIX", "S-INK", "S-MIX"]


# ---------------------------------------------------------------------------
# 2. a histerese da t2487
# ---------------------------------------------------------------------------


async def test_histerese_segura_o_setup_ate_o_piso_entre_trocas():
    """Persistencia (120 s) + uso recente (120 s) + piso (300 s): volta so' no piso."""
    sched, park, clock, _cfg = make_sched()
    park.ready["amd-block-35b"] = True
    assert await sched.switch_setup("S-INK-35", "on-demand") is True
    t0 = clock.t

    # o dono esta' usando o Inkling: uso recente conta (note_use do submit/release).
    clock.t = t0 + 5
    sched.on_demand.note_use("inkling")
    # demanda do 27B (produto que o S-INK-35 nao tem) chega aos 10 s e fica na fila.
    clock.t = t0 + 10
    req27 = await queue_request(sched, "27b", "dono-27b")
    assert req27.done() is False                      # espera a troca, nao leva 503

    for dt in (60, 100, 129, 130, 200, 299):          # persistencia/uso ja' vencidos
        clock.t = t0 + dt
        assert sched.on_demand.decide() is None, dt    # o piso de 300 s ainda manda
    clock.t = t0 + 300
    assert sched.on_demand.decide() == ("S-MIX", "on-demand-back")
    req27.cancel()
    await asyncio.gather(req27, return_exceptions=True)


async def test_histerese_nao_derruba_sessao_viva_por_um_turno_isolado():
    """Demanda que aparece e some (turno isolado) nao paga a volta."""
    sched, park, clock, _cfg = make_sched()
    park.ready["amd-block-35b"] = True
    assert await sched.switch_setup("S-INK-35", "on-demand") is True
    t0 = clock.t
    clock.t = t0 + 5
    req27 = await queue_request(sched, "27b", "turno-curto")
    req27.cancel()
    await asyncio.gather(req27, return_exceptions=True)
    for dt in range(60, 400, 20):
        clock.t = t0 + dt
        assert sched.on_demand.decide() is None
    clock.t = t0 + 900
    assert sched.on_demand.decide() == ("S-MIX", "on-demand-idle")   # so' o idle_s
    assert sched.on_demand.snapshot()["back_demand_age_s"] is None


async def test_o_piso_vale_nas_duas_direcoes():
    """Depois da IDA, a VOLTA espera 300 s; depois da VOLTA, a ida espera 300 s."""
    sched, park, clock, _cfg = make_sched()
    park.ready["amd-block-35b"] = True
    assert await sched.switch_setup("S-INK-35", "manual") is True
    t0 = clock.t
    # demanda do 27B (produto que so' o S-MIX serve) numa sessao do dono
    req27 = await queue_request(sched, "27b", "dono")
    clock.t = t0 + 299
    assert sched.on_demand.decide() is None            # piso de 300 s desde a ida
    clock.t = t0 + 301
    assert sched.on_demand.decide() == ("S-MIX", "on-demand-back")
    assert await sched.switch_setup("S-MIX", "on-demand-back") is True
    t1 = clock.t
    req27.cancel()
    await asyncio.gather(req27, return_exceptions=True)
    # agora o cliente do Inkling repete (503): a ENTRADA espera o mesmo piso.
    assert sched.on_demand.note_demand("inkling") is True
    for dt in (10, 120, 299):
        clock.t = t1 + dt
        assert sched.on_demand.decide() is None, dt
    clock.t = t1 + 301
    assert sched.on_demand.decide() == ("S-INK-35", "on-demand")


# ---------------------------------------------------------------------------
# 3. flapping: deteccao, cooldown e o 503 que diz a verdade
# ---------------------------------------------------------------------------


async def test_flapping_arma_cooldown_de_entrada():
    metrics = Metrics()
    sched, park, clock, _cfg = make_sched(metrics=metrics)
    park.ready["amd-block-35b"] = True
    od = sched.on_demand

    # 3 trocas dentro da janela de 15 min = flapping (limite 2).
    for alvo in ("S-INK-35", "S-MIX", "S-INK-35"):
        assert await sched.switch_setup(alvo, "manual") is True
        clock.t += 10
    snap = od.snapshot()
    assert snap["switches_in_window"] == 3 and snap["flapping"] is True
    assert snap["flap_cooldown_left_s"] > 500
    # o episodio vai para a metrica (alerta `pool_setup_flap_total{profile="inkling"}`)
    assert metrics.scheduler_setup_flaps["inkling"] == 1

    # a PRODUCAO volta a ser dona do parque (troca manual nao e' politica) e a ENTRADA no
    # setup sob demanda fica bloqueada; o 503 diz o tempo que falta do cooldown.
    t_flap = clock.t
    assert await sched.switch_setup("S-MIX", "on-demand-back") is True
    clock.t = t_flap + 10
    assert od.warmup_retry_after("inkling") is not None
    wait = od.retry_after_for("inkling")
    assert wait > 300                                   # `retry_after_s` nao basta
    for dt in range(20, 600, 60):
        clock.t = t_flap + dt
        assert od.decide() is None, dt                  # cooldown de 600 s
        assert od.warmup_retry_after("inkling") is not None
    # passada a janela de 15 min (e o cooldown), a entrada volta a ser pedida.
    clock.t = t_flap + 920
    assert od.snapshot()["flapping"] is False
    assert od.note_demand("inkling") is True            # o cliente repetiu
    assert od.decide() == ("S-INK-35", "on-demand")


async def test_metricas_de_flapping():
    m = Metrics()
    now = 1000.0
    for i, (frm, to, reason) in enumerate((
            ("S-MIX", "S-INK-35", "on-demand"),
            ("S-INK-35", "S-MIX", "on-demand-back"),
            ("S-MIX", "S-INK-35", "on-demand"))):
        m.scheduler_setup_switch(frm, to, "ok", reason, now=now + i * 60)
    assert m.scheduler_setup_switches_in_window(now + 120) == 3
    assert m.scheduler_setup_flaps["S-MIX->S-INK-35"] == 1
    text = m.render({})
    assert "pool_setup_switches_total{from=\"S-INK-35\",to=\"S-MIX\",reason=\"on-demand-back\"} 1" in text
    assert "# TYPE pool_setup_switches_15m gauge" in text
    assert "pool_setup_flap_total{profile=\"S-MIX->S-INK-35\"} 1" in text
    # o mesmo evento por motivo e a gauge da janela
    m2 = Metrics()
    m2.scheduler_setup_switch("S-MIX", "S-INK-35", "ok", "on-demand", now=now)
    m2.scheduler_setup_switch("S-INK-35", "S-MIX", "drain_timeout", "on-demand-back", now=now)
    assert m2.scheduler_setup_switch_reasons[("S-MIX", "S-INK-35", "on-demand")] == 1
    assert m2.scheduler_setup_switches_in_window(now) == 1     # falha nao e' troca
    # a janela esquece: a gauge volta a 0 depois de 15 min
    assert m2.scheduler_setup_switches_in_window(now + SETUP_FLAP_WINDOW_S + 1) == 0
    assert SETUP_FLAP_MAX == 2


# ---------------------------------------------------------------------------
# 4. S-INK-35: nao paga a conta no 35B
# ---------------------------------------------------------------------------


async def test_sink35_nao_toca_o_par_amd_do_35b():
    sched, park, _clock, _cfg = make_sched()
    park.ready["amd-block-35b"] = True
    # no S-MIX: um turno de 35B residente
    lease = await sched.submit("s35", "35b", 24000, 64)
    assert lease.board == "amd-block-35b"
    await sched.complete_turn(lease, 24064)
    lease.release()
    park.events.clear()

    assert await sched.switch_setup("S-INK-35", "on-demand") is True
    # o par AMD fica: nenhum dreno, nenhum stop, nenhum restore do cofre.
    assert ("drain", "amd-block-35b") not in park.events
    assert ("deactivate", "amd-block-35b") not in park.events
    assert ("activate", "amd-block-35b") not in park.events
    assert not any(ev[0].startswith("restore") for ev in park.events)
    # a 3090 e' que troca (27B -> Inkling), e o 27B vai para o cofre (nao migra p/ RX).
    assert ("deactivate", "rtx3090-27b") in park.events
    assert ("activate", "rtx3090-inkling") in park.events
    assert ("activate", "rx-27b") not in park.events          # nao paga a RX solo
    assert sched.serves_product("35b") and sched.serves_product("inkling")
    assert not sched.serves_product("27b")
    # a volta e' simetrica: 35B intocado de novo.
    park.events.clear()
    assert await sched.switch_setup("S-MIX", "on-demand-back") is True
    assert ("drain", "amd-block-35b") not in park.events
    assert ("deactivate", "amd-block-35b") not in park.events


async def test_27b_espera_a_troca_no_sink35_em_vez_de_503():
    sched, park, _clock, _cfg = make_sched()
    park.ready["amd-block-35b"] = True
    assert await sched.switch_setup("S-INK-35", "manual") is True
    assert sched.queue_budget_s("27b") == 900.0     # entra no par que troca: espera
    assert sched.on_demand.holds("27b") is True
    assert sched.on_demand.holds("inkling") is False  # o produto do perfil: 503+Retry-After


# ---------------------------------------------------------------------------
# 5. bordas que NAO podem mudar (0 = comportamento da t2317)
# ---------------------------------------------------------------------------


def test_zero_escrito_e_o_rollback_para_a_politica_antiga():
    """`0` ESCRITO (nao o default) desliga a histerese: o perfil carrega como na t2317.

    F-239/t2514: o default dos tres campos virou `AUTO` (em `hold: false` vira histerese);
    o desligamento explicito continua sendo `0` — e' o rollback de uma folha.
    """
    cfg = make_cfg([INK_OLD])
    prof = cfg.settings.units.on_demand.profiles[0]
    assert prof.back_demand_persist_s == 0.0 and prof.back_min_idle_s == 0.0
    assert prof.min_switch_interval_s == 0.0 and prof.flap_cooldown_s == 0.0
    assert prof.flap_window_s == 900.0 and prof.flap_max_switches == 2
    # e o `AUTO` (default) no MESMO perfil vira histerese (a regra nova)
    automatico = make_cfg([{k: v for k, v in INK_OLD.items()
                            if not k.endswith(("_persist_s", "_idle_s", "_interval_s"))}])
    auto = automatico.settings.units.on_demand.profiles[0]
    assert (auto.back_demand_persist_s, auto.back_min_idle_s,
            auto.min_switch_interval_s) == (120.0, 60.0, 300.0)


@pytest.mark.parametrize("patch, trecho", [
    # `-1` e' o AUTO (F-239/t2514); o invalido e' qualquer outro negativo.
    ({"back_demand_persist_s": -5}, "back_demand_persist_s"),
    ({"back_min_idle_s": -2}, "back_min_idle_s"),
    ({"min_switch_interval_s": -0.5}, "min_switch_interval_s"),
    ({"flap_cooldown_s": -1}, "flap_cooldown_s"),
    ({"flap_window_s": -1}, "flap_window_s"),
    ({"flap_max_switches": 0}, "flap_max_switches"),
    ({"flap_max_switches": "2"}, "flap_max_switches"),
])
def test_validacao_recusa_histerese_invalida(patch, trecho):
    with pytest.raises(ValueError, match=trecho):
        make_cfg([{**INK_NEW, **patch}])


async def test_retry_after_sem_cooldown_e_o_do_perfil():
    """Sem cooldown, o `Retry-After` continua sendo o `retry_after_s` da config (300)."""
    sched, _park, _clock, _cfg = make_sched()
    od = sched.on_demand
    assert od.retry_after_for("inkling") == 300
    prof = OnDemandSetup(od.profiles[0].cfg, sched, clock=lambda: 0.0)
    assert prof.retry_after_now() == 300
