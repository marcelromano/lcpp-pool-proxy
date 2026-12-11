"""fila-pool-switch (09/12) — alavancas do tempo de troca + ativacao controlada do traffic.

A: piso so' da ENTRADA, `Retry-After` estimado, prefetch cedo com demanda bloqueada e a
recusa `hold: false` chegando a sombra do traffic. C: custo de troca por par no cooldown
do traffic e o fallback automatico para o `on_demand` dormente por erros medidos pela
espera do cliente. Tudo opt-in: com as chaves no default o comportamento e' o anterior.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from pool_proxy import config as cfgmod
from pool_proxy.config import OnDemandSetupCfg
from pool_proxy.obs.metrics import Metrics
from pool_proxy.ondemand import OnDemandSet, OnDemandSetup

from bench.fakes import FakeClock
from test_t2941_traffic_policy import (PERFIS_YAML, S_MIX, S_Q4, Bancada, FakeSched, _cfg,
                                       _raw, _so)


# ---------------------------------------------------------------------------
# A. on_demand
# ---------------------------------------------------------------------------


class OdSched(FakeSched):
    """Scheduler falso com o que o `OnDemandSetup` le (fila, placas, prefetch)."""

    def __init__(self, setup: str = S_MIX) -> None:
        super().__init__(setup)
        self.units_cfg.default_mode = S_MIX
        self.boards: dict = {}
        self.prefetched: list[str] = []
        self.traffic = None

    def prefetch_setup(self, target: str) -> int:
        self.prefetched.append(target)
        return 2


def _od(**over) -> tuple[OnDemandSetup, OdSched, FakeClock]:
    base = dict(enabled=True, product="qwen4", setup=S_Q4, back_setup=S_MIX, hold=False,
                retry_after_s=300, min_dwell_s=60, min_switch_interval_s=300,
                flap_window_s=900, flap_max_switches=2, flap_cooldown_s=600)
    base.update(over)
    clock = FakeClock()
    sched = OdSched()
    return OnDemandSetup(OnDemandSetupCfg(**base), sched, clock=clock.now), sched, clock


def _volta(prof: OnDemandSetup, sched: OdSched) -> None:
    """A volta `on-demand-back` terminou agora (o parque esta' no S-MIX)."""
    sched.setup = S_MIX
    prof.note_switch(S_MIX, S_Q4)


def test_piso_de_entrada_default_e_o_piso_comum():
    prof, sched, clock = _od()
    _volta(prof, sched)
    clock.t += 10
    prof.note_demand("qwen4")
    clock.t += 150                       # 160 s depois da volta: piso de 300 s segura
    assert prof.decide() is None
    assert sched.prefetched == []        # prefetch cedo desligado por default


def test_piso_de_entrada_curto_libera_a_entrada_e_aquece_o_gguf_uma_vez():
    """Replay de 09/12 19:19:52 -> 19:24:52: com entrada de 120 s o Qwen4 entra em ~120 s."""
    prof, sched, clock = _od(entry_min_switch_interval_s=120, prefetch_on_hold=True)
    _volta(prof, sched)
    clock.t += 20
    prof.note_demand("qwen4")
    clock.t += 40
    assert prof.decide() is None and sched.prefetched == [S_Q4]
    clock.t += 30
    assert prof.decide() is None and sched.prefetched == [S_Q4]     # uma vez por episodio
    clock.t += 31                        # 121 s depois da volta
    assert prof.decide() == (S_Q4, "on-demand")
    # a VOLTA continua com o piso cheio
    assert prof._floor_s(False) == 300.0


def test_retry_after_estimado_piso_mais_mediana():
    prof, sched, clock = _od(entry_min_switch_interval_s=120, retry_after_estimate=True,
                             switch_estimate_s=90)
    assert prof.retry_after_now() == 90           # sem piso: so' a estimativa
    _volta(prof, sched)
    clock.t += 20
    assert prof.retry_after_now() == 100 + 90     # 100 s de piso + 90 s de troca
    # duracoes medidas substituem a estimativa declarada (mediana)
    for dur in (80.0, 85.0, 95.0):
        prof._last_decision = {"setup": S_Q4, "at": clock.t, "outcome": "pending"}
        clock.t += dur
        sched.setup = S_Q4
        prof.note_switch(S_Q4, S_MIX)
    assert prof.switch_estimate() == 85.0
    clock.t += 1000
    prof._switch_at.clear()
    assert prof.retry_after_now() == 85


def test_retry_after_estimado_respeita_piso_minimo_teto_e_flap():
    prof, _sched, clock = _od(retry_after_estimate=True, switch_estimate_s=1,
                              retry_after_min_s=15)
    assert prof.retry_after_now() == 15
    prof2, _s2, _c2 = _od(retry_after_estimate=True, switch_estimate_s=900)
    assert prof2.retry_after_now() == 300                     # teto = retry_after_s
    prof2._flap_until = prof2.clock() + 500
    assert prof2.retry_after_now() == 500                     # cooldown de flapping vence


def test_retry_after_fixo_sem_a_flag():
    prof, sched, clock = _od()
    _volta(prof, sched)
    assert prof.retry_after_now() == 300


def test_recusa_hold_false_chega_a_sombra_do_traffic():
    clock = FakeClock()
    sched = OdSched()
    vistos: list[str] = []
    sched.traffic = SimpleNamespace(note_demand=lambda p: vistos.append(p) or True)
    sched.serves_product = lambda p: False
    ods = OnDemandSet([OnDemandSetupCfg(enabled=True, product="qwen4", setup=S_Q4,
                                        back_setup=S_MIX, hold=False, retry_after_s=300)],
                      sched, clock=clock.now)
    assert ods.warmup_retry_after("qwen4") == 300
    assert vistos == ["qwen4"]


def test_validacao_recusa_piso_de_entrada_negativo():
    od = {"enabled": True, "profiles": [{"enabled": True, "product": "qwen4", "setup": S_Q4,
                                         "back_setup": S_MIX,
                                         "entry_min_switch_interval_s": -5}]}
    with pytest.raises(ValueError, match="entry_min_switch_interval_s"):
        cfgmod.from_dict(_raw(traffic={"profiles": PERFIS_YAML}, policy="mode",
                              extra={"on_demand": od}))


# ---------------------------------------------------------------------------
# C2. custo de troca por par no cooldown do traffic
# ---------------------------------------------------------------------------


def test_cooldown_proporcional_ao_custo_do_par():
    b = Bancada(S_MIX, cfg=_cfg(cooldown_s=900.0, cooldown_cost_mult=3.0,
                                cooldown_min_s=120.0,
                                switch_cost_s={"S-MIX>S-Q4": 88.0, "S-Q4>S-MIX": 55.0}))
    assert b.pol.cooldown_for(S_MIX, S_Q4) == 264.0
    assert b.pol.cooldown_for(S_Q4, S_MIX) == 165.0
    assert b.pol.cooldown_for(S_MIX, "S-AG") == 900.0          # sem custo: o fixo
    sem = Bancada(S_MIX, cfg=_cfg(cooldown_s=900.0, switch_cost_s={"S-MIX>S-Q4": 88.0}))
    assert sem.pol.cooldown_for(S_MIX, S_Q4) == 900.0          # mult 0 = desligado


def test_cooldown_por_custo_deixa_voltar_antes_do_fixo():
    cfg = _cfg(cooldown_s=900.0, cooldown_cost_mult=3.0, cooldown_min_s=120.0,
               switch_cost_s={"S-MIX>S-Q4": 88.0, "S-Q4>S-MIX": 55.0})
    b = Bancada(S_MIX, cfg=cfg)
    b.corre(120, _so("qwen4"))
    assert b.switches == [(S_MIX, S_Q4)]
    b.corre(400, _so("35b"))
    assert b.switches[-1] == (S_Q4, S_MIX)


# ---------------------------------------------------------------------------
# C3. ativacao controlada: erros medidos pela espera -> fallback para on_demand
# ---------------------------------------------------------------------------


def _ativa(**over):
    base = dict(fallback_on_demand=True, fallback_misses=2, miss_wait_s=60.0,
                cooldown_s=10_000.0)
    base.update(over)
    return Bancada(S_MIX, cfg=_cfg(**base))


def test_erros_seguidos_suspendem_o_modo_ativo():
    b = _ativa()
    # a politica troca para o S-Q4 uma vez; depois o cooldown enorme a impede de voltar
    b.corre(30, _so("qwen4"))
    assert b.sched.setup == S_Q4 and not b.pol.shadow
    for episodio in range(2):
        b.pol.note_demand("35b")                 # o 35B leva 503 e espera
        b.corre(70)
        b.pol._unserved_since.pop("35b", None)   # o cliente desistiu; novo episodio
    snap = b.pol.snapshot()
    assert snap["misses_total"] == 2 and snap["degraded"] is True
    assert b.pol.shadow is True                  # vira sombra: on_demand reassume


def test_demanda_servida_no_prazo_zera_os_erros():
    b = _ativa()
    b.corre(30, _so("qwen4"))
    b.pol.note_demand("35b")
    b.corre(70)                                  # 1 erro
    assert b.pol._misses == 1
    b.pol.note_demand("27b")
    b.sched.setup = S_MIX
    b.pol.note_switch(S_MIX)                     # 27b servido no prazo
    assert b.pol._misses == 0


def test_fallback_religa_depois_de_recover_s():
    b = _ativa(fallback_recover_s=300.0)
    b.pol._degraded_at = b.clock.now()
    assert b.pol.shadow is True
    b.clock.t += 301
    assert b.pol.shadow is False


def test_sem_fallback_nao_conta_erro():
    b = Bancada(S_MIX, cfg=_cfg(cooldown_s=10_000.0))
    b.corre(30, _so("qwen4"))
    b.pol.note_demand("35b")
    b.corre(400)
    assert b.pol._misses_total == 0 and b.pol.shadow is False


def test_validacao_active_com_on_demand_so_com_fallback():
    od = {"enabled": True, "profiles": [{"enabled": True, "product": "qwen4", "setup": S_Q4,
                                         "back_setup": S_MIX}]}
    with pytest.raises(ValueError, match="dono unico"):
        cfgmod.from_dict(_raw(traffic={"profiles": PERFIS_YAML, "mode": "active"},
                              policy="traffic", extra={"on_demand": od}))
    cfg = cfgmod.from_dict(_raw(traffic={"profiles": PERFIS_YAML, "mode": "active",
                                         "fallback_on_demand": True},
                                policy="traffic", extra={"on_demand": od}))
    assert cfg.settings.units.traffic.fallback_on_demand is True
