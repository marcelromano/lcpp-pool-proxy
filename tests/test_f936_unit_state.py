"""CPU-only proof and ACK failure tests for F-936/P1."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from pool_proxy.config import load
from pool_proxy.units import ActuationUncertain, EngineActuator, PoolParkOps, UnitRouter, UnitState
from test_t2160_setups import make_cfg, make_sched
from test_t2841_setup_fast import FakeActuator, _ops, _pool


@pytest.mark.parametrize(("rc", "text", "expected"), [
    (0, "stopped", UnitState.STOPPED), (0, "active", UnitState.ACTIVE),
    (255, "stopped", UnitState.UNKNOWN), (None, "", UnitState.UNKNOWN),
    (1, "", UnitState.UNKNOWN), (0, "", UnitState.UNKNOWN),
])
async def test_state_requires_transport_and_exact_proof(monkeypatch, rc, text, expected):
    actuator = EngineActuator(make_cfg().settings.units.actuator)
    run = AsyncMock(return_value=(rc, text))
    monkeypatch.setattr(actuator, "_execute", run)
    assert await actuator.state("rx-27b") is expected
    run.assert_awaited_once_with("state", "rx-27b")


@pytest.mark.parametrize("state", [UnitState.UNKNOWN, UnitState.ACTIVE, UnitState.STOPPED])
async def test_strict_stop_does_not_publish_unproved_absence(state):
    pool = _pool("b1")
    pool.mark_ok(pool.states["b1"])
    actuator = FakeActuator()
    actuator.cfg.stop_timeout_s = 0
    actuator.state = AsyncMock(return_value=state)
    ops = _ops(pool, actuator)
    ops.strict_unit_state = True
    if state is UnitState.STOPPED:
        await ops.deactivate("b1")
    else:
        with pytest.raises(ActuationUncertain, match="confirmacao de parada"):
            await ops.deactivate("b1")
    assert pool.states["b1"].healthy is (state is not UnitState.STOPPED)


@pytest.mark.parametrize("failed_action", ["start", "stop"])
async def test_lost_ack_blocks_rollback_and_later_start(monkeypatch, failed_action):
    sched, park, _ = make_sched()
    park.strict_unit_state = True
    stop = park.deactivate
    start = park.activate

    async def deactivate(backend):
        await stop(backend)
        if failed_action == "stop":
            raise ActuationUncertain("lost stop ACK")

    async def activate(backend, model):
        await start(backend, model)
        raise ActuationUncertain("lost start ACK")

    monkeypatch.setattr(park, "deactivate", deactivate)
    monkeypatch.setattr(park, "activate", activate)
    assert not await sched.switch_setup("S-35N")
    assert sched.last_refusal.reason == "physical_state_unknown"
    assert sched.setup == "S-AG"
    calls = list(park.events)
    starts = [b for event, b, *_ in calls if event == "activate"]
    assert starts == ([] if failed_action == "stop" else ["rtx3090-35b"])
    assert not await sched.switch_setup("S-35N")
    assert park.events == calls


async def test_boot_adopts_exact_anonymous_occupancy_and_refuses_unknown():
    cfg = make_cfg().settings.units
    states = {"rtx3090-35b": UnitState.ACTIVE, "amd-block-35b": UnitState.ACTIVE}
    ops = SimpleNamespace(controls_engines=True,
                          actuator=SimpleNamespace(cfg=cfg.actuator,
                              state=AsyncMock(side_effect=lambda b:
                                  states.get(b, UnitState.STOPPED))))
    async def inventory():
        return await PoolParkOps.physical_inventory(ops)
    ops.physical_inventory = inventory
    router = UnitRouter(cfg, ops)
    name = await router.sync_physical()
    assert name not in cfg.modes
    assert {p.backend for p in router.runtime_modes[name].placements} == set(states)
    # Same physical input on a fresh process, no stored setup name.
    assert await UnitRouter(cfg, ops).sync_physical() == name
    states["rx-27b"] = UnitState.ACTIVE
    assert await UnitRouter(cfg, ops).sync_physical() is None  # overlaps AMD block
    states["rx-27b"] = UnitState.UNKNOWN
    router = UnitRouter(cfg, ops)
    assert await router.sync_physical() is None
    assert router.broken


def test_production_config_slots_on_and_s_q4_boot_adoption():
    combined = Path(__file__).resolve().parents[1] / "deploy" / "config-t2318-combined.yaml"
    cfg = load(str(combined)).settings.units
    assert cfg.scheduler.modular_slots is True  # ativado 12/12
    router = UnitRouter(cfg, object())
    assert router.sync({"rtx3090-q4", "amd-block-q4"}, exact=True) == "S-Q4"
    assert router.sync({"rtx3090-q4", "amd-block-35b"}, exact=True) == (
        "modular:amd-block-35b,rtx3090-q4")
    assert router.sync({"rtx3090-q4", "amd-block-35b", "mi50-inkling"}, exact=True) is None
