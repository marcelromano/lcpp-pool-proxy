"""Regression tests for F-936 follow-ups (t3018): a/b/c from the F-936 risk review."""
import asyncio
import copy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from pool_proxy.units import UnitRouter
from test_f870_modular import live_cfg  # noqa: F401
from test_f936_modular_slots import MIXED, Q4, make


# --- (a) units.py importa Iterable explicitamente --------------------------

def test_a_units_imports_iterable_explicitly():
    from pool_proxy import units
    assert units.Iterable is not None
    # Nao depende do `from __future__ import annotations`: o nome existe em runtime.
    src = open(units.__file__, encoding="utf-8").read()
    assert "from collections.abc import Iterable" in src


# --- (b) troca que morre no dreno/migracao registra custo -------------------

@pytest.mark.parametrize("exc_factory", [
    lambda: RuntimeError("migration boom"),
    lambda: asyncio.CancelledError(),
])
@pytest.mark.parametrize("hook", ["plan_migration", "execute_migration"])
async def test_b_switch_cost_noted_on_drain_migration_failure(live_cfg, monkeypatch,
                                                              hook, exc_factory):
    sch, _, _ = make(live_cfg, enabled=False, running={"rtx3090-27b", "rx-27b"})
    sch.vault.sessions_on = lambda b: (
        [SimpleNamespace(session_id="s1", product="27b", tokens=100)] if b == "rtx3090-27b" else []
    )

    async def boom(*_args, **_kwargs):
        raise exc_factory()

    if hook == "execute_migration":
        monkeypatch.setattr(sch, "plan_migration", AsyncMock(return_value=SimpleNamespace(
            mode="park", target_board=None)))
    monkeypatch.setattr(sch, hook, boom)

    with pytest.raises((RuntimeError, asyncio.CancelledError)):
        await sch.switch_setup("S-Q4", reason="manual")

    cost = sch.switch_cost_snapshot()
    assert cost["switches"] == 1 and cost["failed"] == 1 and cost["ok"] == 0
    assert cost["last_s"] is not None and cost["last_s"] >= 0
    # flags de placa limpos continuam valendo (t3017 B2)
    assert sch.switching is None


# --- (c) boot com engine carregando: modular re-tenta e limpa broken -------

def _boot_router(live_cfg, running):
    """Router marcado broken_boot, como quando sync_physical falha no boot."""
    units_cfg = copy.deepcopy(live_cfg.settings.units)
    units_cfg.scheduler.modular_slots = True
    park = SimpleNamespace(controls_engines=True,
                           physical_inventory=AsyncMock(return_value=set(running)))
    router = UnitRouter(units_cfg, park)
    router.broken = True
    router.broken_boot = True
    return router, park


@pytest.mark.parametrize("fail_first", [False, True])
async def test_c_modular_tick_retries_boot_broken_until_exact_proof(live_cfg, fail_first):
    sch, park, clock = make(live_cfg, enabled=True, running=Q4)
    sch.modular.last_setup = "S-Q4"
    router, _probe = _boot_router(live_cfg, set(Q4))
    sch.unit_router = router
    sch.ops = park          # reconcile exige controls_engines no ops do scheduler
    router.ops = park       # sync_physical le o inventory do SEU ops
    park.physical_inventory = AsyncMock(return_value=set(Q4))

    if fail_first:
        # inventory ainda nao prova ocupacao -> broken Boot permanece
        park.physical_inventory = AsyncMock(return_value=None)

    await clock.sleep(10)
    p1 = await sch.modular.tick()
    if fail_first:
        assert "unknown_or_excluded_occupancy" in p1.held
        assert router.broken is True
    else:
        # prova exata ja disponivel: broken limpo no proprio tick
        assert router.broken is False
        assert "unknown_or_excluded_occupancy" not in p1.held

    # F-984: uma sonda que falha agenda a proxima para `mode_fail_backoff_s`;
    # avancar o relogio virtual 10 s (valor antigo do teste) nao prova mais nada.
    backoff = float(sch.units_cfg.mode_fail_backoff_s)
    if fail_first:
        assert sch._phys_reconcile_next_at == clock.now() + backoff
    else:
        assert sch._phys_reconcile_next_at == 0.0

    # engine pronta: mesma prova (/health via sync_physical) limpa o broken
    park.physical_inventory = AsyncMock(return_value=set(Q4))
    await clock.sleep(backoff)
    p2 = await sch.modular.tick()
    assert router.broken is False
    assert router.broken_boot is False
    assert "unknown_or_excluded_occupancy" not in p2.held


async def test_c_reconcile_accepts_boot_broken_without_actuation_uncertain(live_cfg):
    sch, park, _ = make(live_cfg, enabled=True, running=Q4)
    assert getattr(sch, "actuation_uncertain", False) is False
    router, _probe = _boot_router(live_cfg, set(Q4))
    sch.unit_router = router
    sch.ops = park
    router.ops = park
    sch.sync_from_units = lambda: None

    assert await sch.reconcile_physical_occupancy() is True
    assert router.broken is False and router.broken_boot is False


async def test_c_boot_broken_stays_broken_when_inventory_unprovable(live_cfg):
    sch, park, _ = make(live_cfg, enabled=True, running=Q4)
    router, _probe = _boot_router(live_cfg, set(Q4))
    sch.unit_router = router
    sch.ops = park
    router.ops = park
    park.physical_inventory = AsyncMock(return_value=None)

    assert await sch.reconcile_physical_occupancy() is False
    assert router.broken is True


async def test_c_f984_backoff_counts_probes_and_recovers_after_delay(live_cfg):
    """F-984: N ticks rapidos -> 1 sonda; apos o backoff, sonda limpa broken/broken_boot."""
    sch, park, clock = make(live_cfg, enabled=True, running=Q4)
    router, _probe = _boot_router(live_cfg, set(Q4))
    sch.unit_router = router
    sch.ops = park
    router.ops = park
    sch.sync_from_units = lambda: None

    probes = 0
    original = router.sync_physical

    async def counted():
        nonlocal probes
        probes += 1
        return await original()

    router.sync_physical = counted
    park.physical_inventory = AsyncMock(return_value=None)

    backoff = float(sch.units_cfg.mode_fail_backoff_s)
    eval_interval = float(sch.modular.cfg.eval_interval_s)
    for _ in range(8):                      # 40 s virtuais, bem dentro do backoff
        await clock.sleep(eval_interval)
        await sch.modular.tick()
    assert probes == 1
    assert router.broken is True and router.broken_boot is True

    park.physical_inventory = AsyncMock(return_value=set(Q4))
    await clock.sleep(backoff)
    plan = await sch.modular.tick()
    assert probes == 2
    assert router.broken is False and router.broken_boot is False
    assert "unknown_or_excluded_occupancy" not in plan.held
