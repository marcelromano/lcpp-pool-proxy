"""F-864 scoped decision using the real on-demand policy and a virtual clock."""
import asyncio
from dataclasses import replace

import pytest

from pool_proxy.f864_switch import CooperativeSwitch

from pool_proxy.config import OnDemandSetupCfg
from pool_proxy.f864_plan import SOURCES, decide
from pool_proxy.ondemand import OnDemandSetup
from test_t2272_gpu_windows import setup


def fixture():
    scheduler, park, clock, _ = setup()
    scheduler.cfg.gpu_queue_sources = dict(SOURCES)
    mix = scheduler.units_cfg.modes["S-MIX"]
    scheduler.units_cfg.modes["S-Q4"] = replace(
        mix, placements=[replace(p, product="qwen4") for p in mix.placements])
    profile = OnDemandSetup(OnDemandSetupCfg(
        enabled=True, product="qwen4", setup="S-Q4", back_setup="S-MIX",
        dwell_s=4, idle_s=10, min_dwell_s=5,
    ), scheduler, clock=clock.now)
    proofs = {"u-3090": "nv:221:123", "u-rx": "amd:229:123"}
    queues = {
        "u-3090": {"board": "backend-at", "tickets": [{"id": "nv", "pid": 221, "state": "running"}],
                   "retention": {"id": "nv", "state": "retained"}},
        "u-rx": {"board": "rx", "tickets": [{"id": "amd", "pid": 229, "state": "running"}],
                 "retention": {"id": "amd", "state": "retained"}},
        "u-backend-e": {"board": "backend-e", "tickets": []},
    }
    assert profile.note_demand("qwen4")
    return scheduler, park, clock, profile, queues, proofs


def test_cooperative_decision_requires_both_helpers_and_third_source():
    scheduler, park, clock, profile, queues, proofs = fixture()
    assert decide(scheduler, profile, queues, proofs) is None
    clock.t += 5
    assert decide(scheduler, profile, queues, proofs) == ("S-Q4", "on-demand")
    assert profile._last_decision is None
    assert scheduler.setup == "S-MIX"
    assert not park.events

    for inherited in (None, {"board": "backend-e", "tickets": "invalid"},
                      {"board": "backend-e", "tickets": [{"state": "waiting"}]}):
        assert decide(scheduler, profile, {**queues, "u-backend-e": inherited}, proofs) is None
    assert decide(scheduler, profile, queues, {**proofs, "u-rx": "amd:230:123"}) is None

    scheduler.setup = "S-Q4"
    profile.note_switch("S-Q4", "S-MIX")
    assert decide(scheduler, profile, queues, proofs) is None
    clock.t += 20
    assert decide(scheduler, profile, queues, proofs) == ("S-MIX", "on-demand-idle")
    assert decide(scheduler, profile, {**queues, "u-backend-e": None}, proofs) is None
    assert not park.events


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("cancel", [False, True])
async def test_switch_drains_before_lost_ack_and_requires_both_restores_and_observer(reverse, cancel):
    scheduler, park, clock, profile, queues, proofs = fixture()
    clock.t += 5
    mix = scheduler.units_cfg.modes["S-MIX"]
    scheduler.units_cfg.modes["S-Q4"] = replace(mix, placements=[
        replace(p, product="qwen4", backend=b) for p, b in zip(
            mix.placements, ("backend-cd", "backend-d"))])
    target = "S-MIX" if reverse else "S-Q4"
    events = []
    evidence = {}

    async def fetch(unit):
        return queues[unit]

    async def drain(backend, timeout):
        events.append(("drain", backend))
        return True

    async def stop(backend, *, actuation):
        await actuation("stop", backend)

    async def bridge(source, action, identity, unit):
        events.append((action, source, unit))  # effect happened; ACK never arrived
        if cancel:
            raise asyncio.CancelledError
        raise ConnectionError("lost ACK")

    async def recovered(source, identity):
        return evidence.get(source)

    scheduler.gpu_windows.fetch = fetch
    park.drain = drain
    park.deactivate = stop
    scope = CooperativeSwitch(scheduler, profile, proofs, bridge, recovered)
    if reverse:
        async def activate(backend, model, *, actuation):
            return None

        async def ack(*args):
            return {"ok": True, "identity": args[2]}

        park.activate = activate
        scope.bridge = ack
        assert await scheduler.switch_f864("S-Q4", scope)
        profile.note_switch("S-Q4", "S-MIX")
        clock.t += 20
        events.clear()
        scope.bridge = bridge
    observer = queues["u-backend-e"]
    queues["u-backend-e"] = None
    assert not await scheduler.switch_f864(target, scope)
    assert scheduler.last_refusal.reason == "cooperative_scope_fenced"
    assert scheduler.last_refusal.status == 409
    assert not events
    queues["u-backend-e"] = observer
    if cancel:
        with pytest.raises(asyncio.CancelledError):
            await scheduler.switch_f864(target, scope)
    else:
        assert not await scheduler.switch_f864(target, scope)
        assert scheduler.last_refusal.reason == "cooperative_recovery_required"
    assert [event[0] for event in events] == ["drain", "drain", "stop"]
    assert scope.failed and scheduler.setup == ("S-Q4" if reverse else "S-MIX")
    assert scheduler.switching is None
    assert all(not b.draining and not b.switching for b in scheduler.boards.values())
    assert not await scope.confirm_recovery()
    for source, unit in (("u-3090", "backend-ae"), ("u-rx", "backend-ch")):
        evidence[source] = {"identity": proofs[source], "unit": unit, "healthy": True}
        queues[source].update(tickets=[], retention=None)
        queues["u-backend-e"] = None
        assert not await scope.confirm_recovery()
    queues["u-backend-e"] = observer
    assert await scope.confirm_recovery()
    assert not await scheduler.switch_f864(target, scope)
    assert [event[0] for event in events] == ["drain", "drain", "stop"]


@pytest.mark.asyncio
async def test_restricted_ssh_only_uses_the_installed_forced_command(monkeypatch):
    import asyncio
    import json
    from types import SimpleNamespace
    from pool_proxy.f864_switch import BACKENDS
    from pool_proxy.f864_transport import RestrictedSSH

    hosts = {"u-3090": "root@example.com", "u-rx": "root@example.net"}
    engines = {backend: SimpleNamespace(host=hosts[source], unit=unit)
               for backend, (source, unit) in BACKENDS.items()}
    config = SimpleNamespace(enabled=True, engines=engines, action_timeout_s=5,
                             command=["ssh", "-o", "BatchMode=yes", "{host}", "unit", "{action}", "{unit}"])
    transport = RestrictedSSH(SimpleNamespace(units_cfg=SimpleNamespace(actuator=config)))
    traces = []

    async def launch(*argv, **kwargs):
        traces.append(argv)
        result = {"identity": "sample:42:7", "state": "running", "ok": True}

        async def communicate():
            return json.dumps(result).encode(), b""

        return SimpleNamespace(communicate=communicate, returncode=0)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    proof = await transport.snapshot("u-3090", "sample")
    await transport.action("u-3090", "stop", proof, "backend-ae")
    await transport.recovery("u-3090", proof)
    with pytest.raises(ValueError):
        await transport.action("u-backend-e", "stop", proof, "backend-ae")
    assert [argv[3:] for argv in traces] == [
        (hosts["u-3090"], "f864", "sample", "snapshot"),
        (hosts["u-3090"], "f864", "sample", "stop", "sample:42:7", "backend-ae"),
        (hosts["u-3090"], "f864-proof", "sample:42:7"),
    ]
