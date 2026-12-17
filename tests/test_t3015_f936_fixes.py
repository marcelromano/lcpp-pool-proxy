"""Regression tests for F-936 risk-review fixes (t3015)."""
from types import SimpleNamespace
from unittest.mock import AsyncMock
import logging

import pytest

from pool_proxy.config.media import parse_media
from pool_proxy.media.service import MediaService
from pool_proxy.modular import ParkState, ProductDemand, plan
from pool_proxy.units import EngineActuator, PoolParkOps, UnitRouter, UnitState
from test_f106_media import comfy_cfg
from test_f870_modular import live_cfg  # noqa: F401
from test_f936_modular_slots import MIXED, Q4, actions, demand_35, make
from test_t2160_setups import make_cfg


async def test_1_actuation_uncertain_recovers_via_physical_inventory(live_cfg):
    sch, park, clock = make(live_cfg)
    park.fail = "stop"
    demand_35(sch, clock)
    sch._dispatch_pending = lambda: clock.sleep(0)

    p = await sch.modular.tick()
    assert "physical_state_unknown" in p.held
    assert sch.actuation_uncertain is True
    assert sch.boards["amd-block-q4"].draining is True
    assert actions(park) == [("deactivate", "amd-block-q4")]

    # Physical inventory still unknown -> remains locked
    park.physical_inventory = AsyncMock(return_value=None)
    await clock.sleep(10)
    p2 = await sch.modular.tick()
    assert "physical_state_unknown" in p2.held
    assert sch.actuation_uncertain is True

    # Physical inventory proves exact occupancy -> clears lock without rollback
    park.fail = ""
    park.physical_inventory = lambda: _async_val(park.running_backends())
    # F-984: a sonda anterior falhou e agendou a proxima para mode_fail_backoff_s;
    # o antigo sleep(10) nao alcancava o backoff. Assertivas seguem as mesmas.
    await clock.sleep(float(sch.units_cfg.mode_fail_backoff_s))
    p3 = await sch.modular.tick()
    assert "physical_reconciled" in p3.held
    assert sch.actuation_uncertain is False
    assert sch.setup == "modular:rtx3090-q4"
    assert set(sch.boards) == {"rtx3090-q4"}
    assert sch.boards["rtx3090-q4"].draining is False
    assert actions(park) == [("deactivate", "amd-block-q4")]

    # Next tick actuates normally
    await clock.sleep(10)
    p4 = await sch.modular.tick()
    assert p4.reason == "demand"
    assert set(sch.boards) == MIXED


async def _async_val(v):
    return v


@pytest.mark.parametrize(("rc", "text", "expected"), [
    (0, "failed", UnitState.FAILED),
    (0, "not-found", UnitState.NOT_FOUND),
])
async def test_2_failed_and_not_found_outside_plan_do_not_break_inventory(
    live_cfg, monkeypatch, caplog, rc, text, expected
):
    cfg = live_cfg.settings.units
    actuator = EngineActuator(cfg.actuator)
    monkeypatch.setattr(actuator, "_execute", AsyncMock(return_value=(rc, text)))
    assert await actuator.state("rx-27b") is expected

    states = {
        "rtx3090-35b": UnitState.ACTIVE,
        "amd-block-35b": UnitState.ACTIVE,
        "rx-flashnext": expected,
    }
    ops = SimpleNamespace(
        controls_engines=True,
        actuator=SimpleNamespace(
            cfg=cfg.actuator,
            state=AsyncMock(side_effect=lambda b: states.get(b, UnitState.STOPPED)),
        ),
    )
    with caplog.at_level(logging.WARNING, logger="pool_proxy.units"):
        inv = await PoolParkOps.physical_inventory(
            ops, involved={"rtx3090-35b", "amd-block-35b", "rx-27b"}
        )
    assert inv == {"rtx3090-35b", "amd-block-35b"}
    assert "rx-flashnext" in caplog.text

    # In-plan failed/not-found still returns None
    states["rx-27b"] = expected
    assert await PoolParkOps.physical_inventory(
        ops, involved={"rtx3090-35b", "amd-block-35b", "rx-27b"}
    ) is None

    # Boot adoption without involved is fail-closed when a shared RX/MI50 unit is failed/not-found
    states["rx-27b"] = UnitState.STOPPED
    ops.physical_inventory = lambda: PoolParkOps.physical_inventory(ops)
    router = UnitRouter(cfg, ops)
    mode = await router.sync_physical()
    assert mode is None and router.broken


async def test_3_boot_all_stopped_adopts_empty_and_starts_base(live_cfg):
    sch, park, clock = make(live_cfg, running=set())
    assert sch.setup == "modular:"
    assert not sch.unit_router.broken
    assert not getattr(sch, "actuation_uncertain", False)

    await clock.sleep(10)
    p = await sch.modular.tick()
    assert p.reason == "idle_base"
    assert sch.setup == "S-Q4"
    assert set(sch.boards) == Q4
    assert {b for a, b in actions(park) if a == "activate"} == Q4


def test_4_anonymous_modular_mode_works_for_offload_and_media(live_cfg):
    from pool_proxy.gpu_windows import GpuWindows

    sch, _, _ = make(live_cfg, running=MIXED)
    assert sch.setup == "modular:amd-block-35b,rtx3090-q4"
    assert sch.setup not in sch.units_cfg.modes

    # Offload placement check resolves mode_cfg from runtime_modes
    gw = sch.gpu_windows
    p_offload = next(p for p in sch.placements_for_setup(sch.setup) if p.backend == "amd-block-35b")
    p_offload = SimpleNamespace(
        product=p_offload.product, backend=p_offload.backend, units=list(p_offload.units),
        model=p_offload.model, offload=True, working_set_mib=100.0, ctx=p_offload.ctx,
    )
    gw._elig.clear()
    sch.unit_router.admission.check = lambda pl: (True, "ok")
    assert gw._eligible(p_offload) is True

    # Media exclusive gate recognizes runtime_modes without 3090 conflict
    sch.ops.ready["rx-27b"] = True
    sch.unit_router.sync({"rx-27b"}, exact=True)
    sch.sync_from_units()
    assert sch.setup == "modular:rx-27b"
    raw = comfy_cfg("http://fake")
    raw["products"]["imagem"]["setups"] = ["S-Q4"]
    raw["cards"] = {"u-3090": 4600}
    mcfg = parse_media(raw, known_units={"u-3090"})
    app = SimpleNamespace(
        cfg=SimpleNamespace(settings=SimpleNamespace(media=mcfg, units=SimpleNamespace(actuator=None))),
        _started=True,
        scheduler=sch,
    )
    svc = MediaService.from_app(app)
    demand = svc.backends["comfyui-3090"].demand()
    assert svc.broker.check(demand) is None

    # When 3090 is occupied by modular runtime mode, exclusive media is refused
    sch.unit_router.sync(MIXED, exact=True)
    sch.sync_from_units()
    assert svc.broker.check(demand).reason == "setup"


async def test_5a_idle_base_does_not_overwrite_demand_under_hysteresis(live_cfg):
    sch, _, _ = make(live_cfg, running=MIXED)
    cfg = sch.modular.cfg
    now = 2000.0
    st = ParkState(
        assign={"par": "amd-block-35b", "3090": "rtx3090-q4"},
        entered_at=0.0,
        last_switch_end={"u-mi50": now - 5.0},  # par/S-Q4 is under hysteresis
        demand={
            "35b": ProductDemand(idle_s=1000.0),
            "inkling": ProductDemand(queued=10, waiting_s=600.0),
        },
    )
    p = plan(cfg, st, now)
    assert p.reason == "demand"
    assert p.target.get("3090") == "rtx3090-inkling"
    assert "idle_base_fenced" not in p.held


async def test_5b_draining_is_marked_before_before_setup_switch_await(live_cfg):
    sch, _, _ = make(live_cfg)
    observed = {}

    async def hook():
        observed["draining"] = sch.boards["amd-block-q4"].draining
        observed["switching"] = sch.boards["amd-block-q4"].switching
        return False

    sch.before_setup_switch = hook
    ok = await sch.switch_setup("S-35N")
    assert ok is False
    assert observed == {"draining": True, "switching": True}
    assert sch.boards["amd-block-q4"].draining is False
    assert sch.boards["amd-block-q4"].switching is False


async def test_6_gpu_window_after_proved_stop_does_not_set_actuation_uncertain(live_cfg, monkeypatch):
    sch, park, clock = make(live_cfg)
    demand_35(sch, clock)
    sch._dispatch_pending = lambda: clock.sleep(0)

    fenced = set()
    monkeypatch.setattr(sch.gpu_windows, "blocked", lambda units: bool(fenced.intersection(units)))
    orig_deactivate = park.deactivate

    async def deactivate_then_window(backend):
        await orig_deactivate(backend)
        fenced.add("u-mi50")  # gpu-run opens after deactivate proved STOPPED

    monkeypatch.setattr(park, "deactivate", deactivate_then_window)
    p = await sch.modular.tick()
    assert "gpu_window" in p.held
    assert getattr(sch, "actuation_uncertain", False) is False
    assert sch.last_refusal.reason == "gpu_window"
    assert sch.setup == "modular:rtx3090-q4"
    assert actions(park) == [("deactivate", "amd-block-q4")]
