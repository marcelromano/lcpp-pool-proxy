"""F-239/t2514 — histerese por DEFAULT em perfil `hold: false` (a regra da t2487 vira padrao).

A t2487 entregou os tres campos (`back_demand_persist_s`, `back_min_idle_s`,
`min_switch_interval_s`) com default 0 — inerte, para nao mexer no `flashnext` que ja'
existia. Mas um perfil `hold: false` (o cliente aceita `503 + Retry-After`) nunca deveria
voltar em `min_dwell_s`: o custo da troca (74-118 s medidos em 29/11) nao cabe no prazo que
ele mesmo promete. Quem esquecer de declarar as chaves paga o incidente de novo.

Agora o default e' **auto** (`-1`): num perfil `hold: false`,
`back_demand_persist_s = 2 * min_dwell_s`, `back_min_idle_s = min_dwell_s` e
`min_switch_interval_s = retry_after_s`; num perfil `hold: true` resolve para 0 (nada muda).
Valor ESCRITO sempre vence, inclusive `0` (o desligamento explicito).
"""
from __future__ import annotations

import pytest

from pool_proxy import config as cfgmod
from pool_proxy.config.schema import OnDemandSetupCfg

from test_t2487_ondemand_hysteresis import queue_request


def _prof(**over) -> OnDemandSetupCfg:
    base = {"enabled": True, "product": "inkling", "setup": "S-INK", "back_setup": "S-MIX"}
    base.update(over)
    return OnDemandSetupCfg(**base)


# ---------------------------------------------------------------------------
# 1. a regra do default
# ---------------------------------------------------------------------------


def test_hold_false_nasce_com_histerese():
    """Sem nenhuma chave de histerese: 2x/1x o `min_dwell_s` e o piso = `Retry-After`."""
    prof = _prof(hold=False, min_dwell_s=60, retry_after_s=300)
    assert prof.back_demand_persist_s == pytest.approx(120.0)
    assert prof.back_min_idle_s == pytest.approx(60.0)
    assert prof.min_switch_interval_s == pytest.approx(300.0)


def test_hold_false_acompanha_o_perfil_que_ele_mesmo_declara():
    prof = _prof(hold=False, min_dwell_s=15, retry_after_s=45)
    assert (prof.back_demand_persist_s, prof.back_min_idle_s,
            prof.min_switch_interval_s) == (30.0, 15.0, 45.0)


def test_hold_true_continua_sem_histerese():
    """O `flashnext` (hold: true) nao muda de comportamento: 0 em tudo, como na t2317."""
    prof = _prof(min_dwell_s=60, retry_after_s=30)
    assert prof.hold is True
    assert (prof.back_demand_persist_s, prof.back_min_idle_s,
            prof.min_switch_interval_s) == (0.0, 0.0, 0.0)


def test_valor_escrito_vence_inclusive_zero():
    prof = _prof(hold=False, min_dwell_s=60, retry_after_s=300,
                 back_demand_persist_s=0, back_min_idle_s=0, min_switch_interval_s=0)
    assert (prof.back_demand_persist_s, prof.back_min_idle_s,
            prof.min_switch_interval_s) == (0.0, 0.0, 0.0)


def test_valor_escrito_parcial_mistura_com_o_auto():
    prof = _prof(hold=False, min_dwell_s=60, retry_after_s=300, back_min_idle_s=10)
    assert prof.back_demand_persist_s == pytest.approx(120.0)     # auto
    assert prof.back_min_idle_s == pytest.approx(10.0)            # escrito
    assert prof.min_switch_interval_s == pytest.approx(300.0)     # auto


def test_config_do_parser_aplica_o_mesmo_default():
    """O `from_dict` (parser real) tem de produzir o mesmo objeto, nao so o dataclass."""
    cfg = cfgmod.from_dict({
        "backends": [{"name": "a", "url": "http://127.0.0.1:1"}],
        "settings": {"units": {"on_demand": {"enabled": False, "profiles": [
            {"product": "inkling", "setup": "S-INK", "hold": False, "min_dwell_s": 40,
             "retry_after_s": 90},
        ]}}},
    })
    prof = cfg.settings.units.on_demand.profiles[0]
    assert prof.back_demand_persist_s == pytest.approx(80.0)
    assert prof.back_min_idle_s == pytest.approx(40.0)
    assert prof.min_switch_interval_s == pytest.approx(90.0)


def test_valor_negativo_que_nao_e_auto_reprova():
    with pytest.raises(ValueError, match="back_demand_persist_s"):
        cfgmod.from_dict({
            "backends": [{"name": "a", "url": "http://127.0.0.1:1"}],
            "settings": {"units": {"on_demand": {"enabled": False, "profiles": [
                {"product": "inkling", "setup": "S-INK", "hold": False,
                 "min_switch_interval_s": -5},
            ]}}},
        })


def test_config_combinada_nao_muda_o_que_ja_estava_escrito():
    """A config viva declara a histerese do `inkling` e nada para o `flashnext`."""
    from pathlib import Path

    raiz = Path(__file__).resolve().parents[1]
    cfg = cfgmod.load(str(raiz / "deploy" / "config-t2318-combined.yaml"))
    por_produto = {p.product: p for p in cfg.settings.units.on_demand.profiles}
    ink = por_produto["inkling"]
    # t2689 (incidente do Inkling no Hermes, 04/12): o cliente real ignora `Retry-After`
    # (repetiu 9 vezes em 77 s durante uma troca de 118 s) e a volta por demanda saia 131 s
    # depois do ultimo uso do Inkling com `back_min_idle_s: 120` — 120 s nao e' "sessao viva"
    # para chat. `hold: true` + 600 s de ociosidade + 600 s de piso entre trocas.
    assert ink.hold is True
    assert ink.back_demand_persist_s == pytest.approx(120.0)
    assert ink.back_min_idle_s == pytest.approx(600.0)
    assert ink.min_switch_interval_s == pytest.approx(600.0)
    fn = por_produto["flashnext"]
    assert fn.hold is True
    assert (fn.back_demand_persist_s, fn.back_min_idle_s, fn.min_switch_interval_s) == (
        0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# 2. comportamento: o default segura a volta (relogio falso + scheduler real)
# ---------------------------------------------------------------------------


#: Perfil `hold: false` SEM nenhuma chave de histerese (o caso que a F-239 protege).
INK_AUTO = {"product": "inkling", "setup": "S-INK-35", "back_setup": "S-MIX",
            "hold": False, "retry_after_s": 300, "demand_ttl_s": 900, "wait_s": 900,
            "dwell_s": 0, "defer_max_s": 120, "min_dwell_s": 60, "idle_s": 900}


@pytest.mark.asyncio
async def test_default_segura_a_volta_ate_a_persistencia():
    from test_t2487_ondemand_hysteresis import make_sched

    sched, park, clock, _cfg = make_sched([INK_AUTO])
    park.ready["amd-block-35b"] = True
    prof = sched.on_demand.profiles[0]
    # o default entrou em vigor (nada escrito na config)
    assert (prof.cfg.back_demand_persist_s, prof.cfg.back_min_idle_s,
            prof.cfg.min_switch_interval_s) == (120.0, 60.0, 300.0)

    assert await sched.switch_setup("S-INK-35", "on-demand") is True
    t0 = clock.t
    # demanda do 27B (produto que o S-INK-35 nao serve) chega aos 5 s e fica na fila
    clock.t = t0 + 5
    req = await queue_request(sched, "27b", "dono")
    assert req.done() is False
    for dt in (61, 100, 124, 200, 299):
        clock.t = t0 + dt
        assert sched.on_demand.decide() is None, dt      # 60/120 s nao bastam: piso 300
    clock.t = t0 + 300
    assert sched.on_demand.decide() == ("S-MIX", "on-demand-back")
    req.cancel()
    await __import__("asyncio").gather(req, return_exceptions=True)
