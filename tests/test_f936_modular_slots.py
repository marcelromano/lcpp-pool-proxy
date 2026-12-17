"""F-936 slot actuation with fake park, fake GPU fences and a virtual clock."""
from types import SimpleNamespace
from unittest.mock import AsyncMock
import copy

import pytest

from bench.fakes import FakeClock, FakePark
from pool_proxy.modular import ProductDemand, ParkState, plan
from pool_proxy.scheduler import GlobalScheduler
from pool_proxy.units import ActuationUncertain, UnitRouter
from test_f870_modular import live_cfg  # noqa: F401

Q4 = {"amd-block-q4", "rtx3090-q4"}
MIXED = {"amd-block-35b", "rtx3090-q4"}


class Park(FakePark):
    strict_unit_state = True
    controls_engines = True
    fail = ""

    async def physical_inventory(self):
        return self.running_backends()

    async def prefetch(self, backend):
        return True

    async def deactivate(self, backend):
        await super().deactivate(backend)
        if self.fail == "stop":
            raise ActuationUncertain("lost ACK")

    async def activate(self, backend, model=""):
        if self.fail == "start":
            raise ActuationUncertain("failed start")
        await super().activate(backend, model)


def make(live_cfg, *, enabled=True, running=Q4):
    units = copy.deepcopy(live_cfg.settings.units)
    units.scheduler.modular_slots = enabled
    clock = FakeClock()
    park = Park(running=running, backends=units.actuator.engines)
    router = UnitRouter(units, park)
    router.sync(running, exact=enabled)
    sch = GlobalScheduler(units, {b.name: b for b in live_cfg.backends},
                          unit_router=router, ops=park, clock=clock.now, sleep=clock.sleep)
    sch.sync_from_units()
    sch.gpu_windows.refresh = AsyncMock()
    sch.gpu_windows.blocked = lambda units: False
    sch.modular.last_setup = sch.setup
    return sch, park, clock


def demand_35(sch, clock):
    sch.queue.append(SimpleNamespace(product="35b", enqueued_at=clock.now() - 120,
                                      prompt_tokens=100, max_tokens=100))


def actions(park):
    return [(a, b) for a, b, *_ in park.events if a in ("deactivate", "activate")]


async def test_demand_swaps_only_amd_then_returns_by_idle(live_cfg):
    sch, park, clock = make(live_cfg)
    assert sch.setup == "S-Q4"
    kept = sch.boards["rtx3090-q4"]
    demand_35(sch, clock)
    # Do not dispatch the synthetic queue record; the production transaction still
    # runs drain, per-unit actuation, board publication and updates the setup identity.
    sch._dispatch_pending = lambda: clock.sleep(0)
    p = await sch.modular.tick()
    assert p.named is None and p.reason == "demand"
    assert sch.setup.startswith("modular:") and set(sch.boards) == MIXED
    assert sch.boards["rtx3090-q4"] is kept
    assert actions(park) == [("deactivate", "amd-block-q4"), ("activate", "amd-block-35b")]
    sch.queue.clear()
    idle = sch.modular.cfg.slots["par"].idle_s
    await clock.sleep(idle - 1)
    assert not (await sch.modular.tick()).switch
    await clock.sleep(5)
    p = await sch.modular.tick()
    assert p.reason == "idle_base" and sch.setup == "S-Q4"
    assert set(sch.boards) == Q4 and sch.boards["rtx3090-q4"] is kept
    assert actions(park)[2:] == [("deactivate", "amd-block-35b"), ("activate", "amd-block-q4")]
    assert sch.modular.snapshot()["non_base_age_s"] is None


@pytest.mark.parametrize("failure", ["start", "stop"])
async def test_slot_failure_never_publishes_or_rolls_back(live_cfg, failure):
    sch, park, clock = make(live_cfg)
    park.fail = failure
    demand_35(sch, clock)
    p = await sch.modular.tick()
    assert "physical_state_unknown" in p.held
    assert sch.setup == "S-Q4" and set(sch.boards) == Q4
    assert actions(park) == [("deactivate", "amd-block-q4")]
    await clock.sleep(10)
    await sch.modular.tick()
    assert actions(park) == [("deactivate", "amd-block-q4")]


async def test_flag_off_retains_named_only_behavior(live_cfg):
    sch, park, clock = make(live_cfg, enabled=False)
    demand_35(sch, clock)
    p = await sch.modular.tick()
    assert p.named is None and "sem_combinacao_nomeada" in p.held
    assert not actions(park)


async def test_boot_mixed_idle_waits_for_fence(live_cfg, monkeypatch):
    sch, park, clock = make(live_cfg, running=MIXED)
    fenced = {"u-mi50"}
    monkeypatch.setattr(sch.gpu_windows, "blocked", lambda units: bool(fenced.intersection(units)))
    await sch.modular.tick()
    await clock.sleep(1000)
    p = await sch.modular.tick()
    assert "idle_base_fenced" in p.held and not actions(park)
    fenced.clear()
    await clock.sleep(5)
    assert (await sch.modular.tick()).reason == "idle_base"
    assert sch.setup == "S-Q4"


def test_base_is_configurable(live_cfg):
    sch, _, _ = make(live_cfg)
    cfg = sch.modular.cfg
    cfg.base = "S-MIX"
    p = plan(cfg, ParkState(assign=cfg.named["S-Q4"], demand={"35b": ProductDemand()}), 1000)
    assert p.reason == "idle_base" and p.named == "S-MIX"


async def test_unexpected_physical_occupant_refuses_before_any_stop(live_cfg):
    sch, park, clock = make(live_cfg)
    park.ready["mi50-inkling"] = True
    demand_35(sch, clock)
    p = await sch.modular.tick()
    assert "physical_state_unknown" in p.held and sch.actuation_uncertain
    assert not actions(park)


def test_excluded_media_and_physical_overlap_never_resolve(live_cfg):
    from pool_proxy.modular import Plan
    from pool_proxy.scheduler.modular_slots import target_placements

    sch, _, _ = make(live_cfg)
    for target in ({"3090": "comfyui-3090", "par": "amd-block-35b"},
                   {"mi50": "mi50-inkling", "par": "amd-block-35b"},
                   {"3090": "rtx3090-inkling", "rx": "rx-inkling", "mi50": "mi50-inkling"}):
        assert target_placements(sch.units_cfg, sch.modular.cfg,
                                 Plan(target=target, current={})) is None
