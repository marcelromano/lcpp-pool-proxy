"""Regression tests for F-936 second-round review fixes (t3017)."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from pool_proxy.units import PoolParkOps, UnitRouter, UnitState
from test_f870_modular import live_cfg  # noqa: F401
from test_f936_modular_slots import MIXED, Q4, make


@pytest.mark.parametrize("mode", ["drain_timeout", "drain_failed", "window_during_fence"])
async def test_b1_modular_off_gpu_window_never_leaves_draining(live_cfg, monkeypatch, mode):
    sch, park, clock = make(live_cfg, enabled=False, running={"rtx3090-27b", "rx-27b"})
    assert sch.setup == "S-AG"
    blocked = {"u-rx"} if mode != "window_during_fence" else set()
    monkeypatch.setattr(sch.gpu_windows, "blocked", lambda units: bool(blocked.intersection(units)))

    if mode == "window_during_fence":
        async def fence():
            blocked.add("u-rx")
            return True

        sch.before_setup_switch = fence

    if mode in ("drain_timeout", "window_during_fence"):
        sch.boards["rtx3090-27b"].inflight = 1
        expected_reason = "drain_timeout"
    else:
        park.drain = AsyncMock(return_value=False)
        expected_reason = "drain_failed"

    ok = await sch.switch_setup("S-Q4", reason="gpu-window-failover", drain_timeout_s=0.05)
    assert ok is False
    assert sch.last_refusal is not None and sch.last_refusal.reason == expected_reason
    assert sch.switching is None
    for bname in ("rx-27b", "rtx3090-27b"):
        assert sch.boards[bname].draining is False
        assert sch.boards[bname].switching is False


@pytest.mark.parametrize("hook", ["plan_migration", "execute_migration"])
@pytest.mark.parametrize("exc_factory", [
    lambda: RuntimeError("migration boom"),
    lambda: asyncio.CancelledError(),
])
async def test_b2_migration_exception_or_cancel_clears_board_flags(live_cfg, monkeypatch, hook, exc_factory):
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

    assert sch.switching is None
    for bname in ("rx-27b", "rtx3090-27b"):
        assert sch.boards[bname].draining is False
        assert sch.boards[bname].switching is False


async def test_ca_exact_occupancy_requires_health_proof(live_cfg):
    cfg = live_cfg.settings.units
    sch, park, _ = make(live_cfg, running=MIXED)
    park.ready["amd-block-35b"] = False
    assert sch.unit_router.sync(MIXED, exact=True) is None
    assert sch.unit_router.broken is True

    # Boot adoption via PoolParkOps.backend_healthy actively probes /health
    states = {"rtx3090-q4": UnitState.ACTIVE, "amd-block-35b": UnitState.ACTIVE}
    health_ok = {"rtx3090-q4": True, "amd-block-35b": False}
    pool_states = {
        b: SimpleNamespace(healthy=True, paused=False, operation_blocked=False, name=b)
        for b in states
    }

    async def fake_check(st):
        st.healthy = health_ok[st.name]
        return SimpleNamespace(ok=st.healthy)

    ops = PoolParkOps.__new__(PoolParkOps)
    ops.app = SimpleNamespace(pool=SimpleNamespace(states=pool_states), _check=fake_check)
    ops.actuator = SimpleNamespace(
        enabled=True,
        cfg=cfg.actuator,
        state=AsyncMock(side_effect=lambda b: states.get(b, UnitState.STOPPED)),
    )

    router = UnitRouter(cfg, ops)
    assert await router.sync_physical() is None
    assert router.broken is True

    health_ok["amd-block-35b"] = True
    assert await router.sync_physical() == "modular:amd-block-35b,rtx3090-q4"
    assert router.broken is False


async def test_cb_reconcile_physical_occupancy_uses_switch_lock_and_rechecks(live_cfg):
    sch, park, _ = make(live_cfg, running=Q4)
    sch.actuation_uncertain = True

    entered = asyncio.Event()
    release = asyncio.Event()

    async def slow_sync():
        entered.set()
        await release.wait()
        sch.switching = "S-MIX"
        return "S-Q4"

    sch.unit_router.sync_physical = slow_sync

    # Held _switch_lock blocks reconcile until released
    await sch._switch_lock.acquire()
    task = asyncio.create_task(sch.reconcile_physical_occupancy())
    await asyncio.sleep(0.01)
    assert not entered.is_set()
    sch._switch_lock.release()

    await entered.wait()
    release.set()
    assert await task is False
    assert sch.actuation_uncertain is True


async def test_cc_modular_tick_shadow_does_not_reconcile(live_cfg):
    sch, park, clock = make(live_cfg, running=Q4)
    sch.modular.cfg.mode = "shadow"
    sch.actuation_uncertain = True
    probes = 0
    original = sch.unit_router.sync_physical

    async def counted():
        nonlocal probes
        probes += 1
        return await original()

    sch.unit_router.sync_physical = counted

    await clock.sleep(10)
    await sch.modular.tick()
    assert probes == 0                      # F-984: sombra nao gera sonda nenhuma
    assert sch.actuation_uncertain is True


async def test_cf_f984_uncertain_rapid_ticks_probe_once(live_cfg):
    """F-984: `actuation_uncertain` usa o mesmo backoff de `broken_boot`."""
    sch, park, clock = make(live_cfg, running=Q4)
    sch.actuation_uncertain = True
    probes = 0
    original = sch.unit_router.sync_physical

    async def counted():
        nonlocal probes
        probes += 1
        return await original()

    sch.unit_router.sync_physical = counted
    park.physical_inventory = AsyncMock(return_value=None)

    backoff = float(sch.units_cfg.mode_fail_backoff_s)
    eval_interval = float(sch.modular.cfg.eval_interval_s)
    for _ in range(8):
        await clock.sleep(eval_interval)
        await sch.modular.tick()
    assert probes == 1
    assert sch.actuation_uncertain is True

    park.physical_inventory = AsyncMock(return_value=set(Q4))
    await clock.sleep(backoff)
    plan = await sch.modular.tick()
    assert probes == 2
    assert sch.actuation_uncertain is False
    assert "physical_reconciled" in plan.held


@pytest.mark.parametrize("bad_state", [UnitState.FAILED, UnitState.NOT_FOUND])
async def test_cd_sync_physical_fail_closed_on_shared_rx_mi50_failed(live_cfg, bad_state):
    cfg = live_cfg.settings.units
    states = {
        "rtx3090-q4": UnitState.ACTIVE,
        "amd-block-q4": UnitState.ACTIVE,
        "mi50-inkling": bad_state,
    }
    ops = SimpleNamespace(
        controls_engines=True,
        actuator=SimpleNamespace(
            cfg=cfg.actuator,
            state=AsyncMock(side_effect=lambda b: states.get(b, UnitState.STOPPED)),
        ),
    )
    ops.physical_inventory = lambda involved=None: PoolParkOps.physical_inventory(ops, involved=involved)

    assert await PoolParkOps.physical_inventory(ops) is None
    router = UnitRouter(cfg, ops)
    assert await router.sync_physical() is None
    assert router.broken is True
