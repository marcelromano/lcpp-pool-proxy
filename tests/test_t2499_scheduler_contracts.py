"""t2499 — contrato proprio de `migration` (S8) e `setup` (S9), sem `App` (sug. 2 da onda 2).

`migration.py` e `setup.py` sao os dois donos de **risco alto** da onda 2: o plano manda
verifica-los com a suite inteira, e um revert de passo so' era verificavel em 5-6 min. Aqui
eles tem o contrato do proprio mixin, com duplos e nenhum servidor:

* **superficie**: os metodos publicos/donos que o `GlobalScheduler` expoe (um metodo que
  some, muda de nome ou muda de assinatura reprova na hora);
* **vocabulario**: `MigrationTrigger`, `MigrationOutcome`, `MigrationPlan`/`MigrationResult`
  (campos) e `ProductContract` — o que `confirm_migration`, `/stats` e os testes leem;
* **decisao barata** (pura, sem placa): `contract_for` (defaults por produto e
  `per_product`), `plan_migration` recusando sessao desconhecida e o caminho
  `no_kv_persist` (cold fallback x recusa); `serves_product`, `setup_modes`,
  `switch_setup` recusando setup desconhecido e no-op no mesmo setup, e
  `start_setup_switch` (202 aceito / troca em andamento / setup desconhecido).

O que **nao** esta aqui de proposito: drain/migra/recarrega/readmite de verdade, rollback e
save/restore v4 — esses tem testes proprios (`test_t2160_setups`, `test_t2198_on_demand`,
`test_state_contract*`, `test_t2098_units`) e mexem em placa, engine falsa e cofre.
"""
from __future__ import annotations

import asyncio
import inspect
from types import SimpleNamespace

import pytest

from pool_proxy.scheduler.migration import (
    MigrationMixin,
    MigrationOutcome,
    MigrationPlan,
    MigrationRejected,
    MigrationResult,
    MigrationTrigger,
    ProductContract,
)
from pool_proxy.scheduler.setup import SetupMixin


# ------------------------------------------------------------------------ duplos do mixin
class _Sched(MigrationMixin, SetupMixin):
    """Os dois mixins sem `App`: so' os atributos que as decisões baratas leem."""

    def __init__(self, **kw):
        handoff = SimpleNamespace(
            family="mainline-v1.0.0+fork", kv_layout="upstream-v1.0.0-rotation",
            state_version=4, state_versions_aceitos=[4], cache_type_k="q8_0",
            cache_type_v="q8_0", per_product={})
        self.units_cfg = SimpleNamespace(
            handoff=handoff,
            modes={"S-AG": {}, "S-MIX": {}, "S-35N": {}},
            default_mode="S-AG",
        )
        self.cfg = SimpleNamespace(allow_cold_fallback=True)
        self.boards = {}
        self.setup = "S-AG"
        self.switching = None
        self._switch_tasks = set()
        self.last_switch = None
        self.clock = lambda: 100.0
        self.vault = SimpleNamespace(get=lambda sid: None)
        self._snapshot_belongs_to = lambda rec, sid: True
        for k, v in kw.items():
            setattr(self, k, v)


def test_a_superficie_dos_dois_donos_nao_se_move():
    migracao = {n for n, _ in inspect.getmembers(MigrationMixin, inspect.isfunction)}
    assert {"contract_for", "_facts_for", "plan_migration", "execute_migration",
            "_execute_migration", "_record_migration", "confirm_migration"} <= migracao
    setup = {n for n, _ in inspect.getmembers(SetupMixin, inspect.isfunction)}
    assert {"serves_product", "setup_modes", "start_setup_switch", "_run_setup_switch",
            "switch_setup", "_setup_serves_product", "_kept_ready", "_can_activate"} <= setup


def test_o_vocabulario_da_migracao_e_contrato():
    assert [t.value for t in MigrationTrigger]
    assert [o.value for o in MigrationOutcome]
    assert {"session_id", "product", "source_board", "target_board", "source_slot",
            "target_slot", "tokens", "trigger", "mode", "compatibility",
            "cold_fallback_reason"} <= set(MigrationPlan.__dataclass_fields__)
    assert {"plan", "outcome", "save_s", "transfer_s", "restore_s", "total_s",
            "bytes_transferred", "tokens_migrated", "tokens_saved",
            "cold_fallback_reason", "error"} <= set(MigrationResult.__dataclass_fields__)
    assert {"product", "family", "kv_layout", "state_version", "state_versions_aceitos",
            "cache_type_k", "cache_type_v", "allow_cold_fallback",
            "versions", "accepts"} <= (
        set(ProductContract.__dataclass_fields__) | set(dir(ProductContract)))
    # o veredito de compatibilidade tem a forma que `/stats` e `confirm_migration` leem
    plano = MigrationPlan(session_id="s", product="35b", source_board=None,
                          target_board=None, source_slot=None, target_slot=None, tokens=0,
                          trigger=MigrationTrigger.SETUP_SWITCH, mode="cold_fallback",
                          compatibility=SimpleNamespace(compatible=False, reason="x"))
    assert plano.cold_fallback_reason == "" and plano.mode == "cold_fallback"


# ------------------------------------------------------------------ contract_for (puro)
def test_contract_for_default_do_35b_sem_per_product():
    pc = _Sched().contract_for("35b")
    assert (pc.product, pc.state_version, pc.cache_type_k, pc.cache_type_v) == (
        "35b", 4, "q8_0", "q8_0")
    assert pc.accepts(4) and not pc.accepts(3)


def test_contract_for_usa_per_product_quando_declarado():
    sched = _Sched()
    sched.units_cfg.handoff.per_product["27b"] = SimpleNamespace(
        family="mainline-v1.0.0+fork", kv_layout="upstream-v1.0.0-rotation",
        state_version=4, state_versions_aceitos=[4], cache_type_k="q8_0",
        cache_type_v="q4_0", allow_cold_fallback=False, handoff_max_tokens=250000)
    pc = sched.contract_for("27b")
    assert pc.cache_type_v == "q4_0" and pc.allow_cold_fallback is False
    assert pc.handoff_max_tokens == 250000
    # e o `35b`, sem entrada propria, cai no default do parque
    assert sched.contract_for("35b").cache_type_v == "q8_0"


# ------------------------------------------------------- plan_migration: recusa e cold fallback
async def test_plan_migration_recusa_sessao_desconhecida():
    with pytest.raises(MigrationRejected):
        await _Sched().plan_migration("sessao-que-nao-existe", "3090",
                                      MigrationTrigger.SETUP_SWITCH)


async def test_plan_migration_de_sessao_privada_e_cold_fallback():
    rec = SimpleNamespace(product="35b", board="3090", slot=0, tokens=4096,
                          no_kv_persist=True)
    sched = _Sched(vault=SimpleNamespace(get=lambda sid: rec))
    plano = await sched.plan_migration("s1", None, MigrationTrigger.SETUP_SWITCH)
    assert plano.mode == "cold_fallback"
    assert plano.cold_fallback_reason == "no_kv_persist"
    assert plano.compatibility.compatible is False


async def test_plan_migration_de_sessao_privada_sem_cold_fallback_e_recusa():
    rec = SimpleNamespace(product="35b", board="3090", slot=0, tokens=4096,
                          no_kv_persist=True)
    sched = _Sched(vault=SimpleNamespace(get=lambda sid: rec))
    sched.cfg.allow_cold_fallback = False
    with pytest.raises(MigrationRejected):
        await sched.plan_migration("s1", None, MigrationTrigger.SETUP_SWITCH)


# --------------------------------------------------------------- setup: as decisoes baratas
def test_serves_product_e_setup_modes():
    sched = _Sched()
    sched.boards = {"a": SimpleNamespace(product="35b"), "b": SimpleNamespace(product="27b")}
    assert sched.serves_product("35b") and not sched.serves_product("inkling")
    assert sched.setup_modes() == ["S-35N", "S-AG", "S-MIX"]      # sorted, como sempre foi


async def test_switch_setup_recusa_setup_desconhecido_e_e_noop_no_mesmo():
    sched = _Sched()
    with pytest.raises(ValueError):
        await sched.switch_setup("S-NAO-EXISTE")
    assert await sched.switch_setup("S-AG") is True               # mesmo setup: nada a fazer


async def test_start_setup_switch_aceita_e_devolve_o_estado(monkeypatch):
    sched = _Sched()

    async def _fake_switch(target, reason, *, pin=False):
        return True

    monkeypatch.setattr(sched, "_run_setup_switch", _fake_switch)
    estado = sched.start_setup_switch("S-MIX", reason="teste")
    assert estado == {"accepted": True, "from": "S-AG", "to": "S-MIX", "reason": "teste"}
    await asyncio.gather(*sched._switch_tasks)


async def test_start_setup_switch_recusa_setup_desconhecido_e_troca_em_andamento():
    sched = _Sched()
    with pytest.raises(ValueError):
        sched.start_setup_switch("S-NAO-EXISTE")
    sched.switching = "S-MIX"
    with pytest.raises(RuntimeError):
        sched.start_setup_switch("S-35N")
