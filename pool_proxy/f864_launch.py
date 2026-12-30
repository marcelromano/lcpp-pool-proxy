"""Bounded F-864 launcher for the pool process, without an external route.

The application must supply a probe that is authorized for this fenced scope.
An ordinary pool chat request remains fenced, including during this trial.
"""
import asyncio
from contextlib import suppress
from dataclasses import asdict, dataclass
import secrets

from .f864_plan import SOURCES
from .f864_switch import CooperativeSwitch, HOME
from .f864_transport import RestrictedSSH
from .scheduler import SetupSwitchRefused


OWNER_CLOSE_TIMEOUT_S = 300
OWNER_TERM_GRACE_S = 5


async def finish_owners(ssh, identities, owners):
    """Close via the native restore; reap local SSH even on a partial launch."""
    try:
        async with asyncio.timeout(OWNER_CLOSE_TIMEOUT_S):
            await asyncio.gather(*(ssh.close(source, identity) for source, identity in identities.items()),
                                 return_exceptions=True)
            await asyncio.gather(*(owner.wait() for owner in owners.values()))
        return True
    except TimeoutError:
        return False
    finally:
        live = [owner for owner in owners.values() if owner.returncode is None]
        if live:
            for owner in live:
                with suppress(ProcessLookupError):
                    owner.terminate()
            try:
                async with asyncio.timeout(OWNER_TERM_GRACE_S):
                    await asyncio.gather(*(owner.wait() for owner in live))
            except TimeoutError:
                pass
            finally:
                for owner in live:
                    if owner.returncode is None:
                        with suppress(ProcessLookupError):
                            owner.kill()
                await asyncio.gather(*(owner.wait() for owner in live))


@dataclass
class Leg:
    cycle: int
    source: str
    target: str
    planner_s: float | None = None
    switch_s: float | None = None
    ttft_s: float | None = None
    error: str | None = None
    refusal_reason: str | None = None
    http_status: int | None = None
    retry_after_s: int | None = None


async def run_trial(scheduler, probe, *, cycles, transport=None):
    """Acquire and close the two native windows, returning a JSON-ready matrix.

    `probe(target, scope)` must finish as soon as it sees the first SSE token.
    The caller is responsible for explicitly authorizing access to this function.
    """
    if cycles not in (1, 5):
        raise ValueError("F-864 only supports one round trip or the five-cycle matrix")
    lock = getattr(scheduler, "_f864_launch_lock", None)
    if lock is None:
        lock = scheduler._f864_launch_lock = asyncio.Lock()
    if lock.locked():
        raise RuntimeError("F-864 session already active")
    async with lock:
        return await _run(scheduler, probe, cycles, transport or RestrictedSSH(scheduler))


async def _run(scheduler, probe, cycles, ssh):
    if (scheduler.setup != "S-MIX" or scheduler.switching is not None
            or scheduler.cfg.gpu_queue_sources != SOURCES or scheduler.on_demand is None):
        raise RuntimeError("F-864 requires stable S-MIX and three queue sources")
    profile = scheduler.on_demand.for_product("qwen4")
    if profile is None:
        raise RuntimeError("F-864 needs the installed Qwen4 policy")
    nonce = secrets.token_hex(12)
    matrix, owners, identities = [], {}, {}
    scope = CooperativeSwitch(scheduler, profile, identities, ssh.action, ssh.recovery)
    queues = await scope.queues()
    if any(not isinstance(queues[u], dict) or queues[u].get("board") != source
           or queues[u].get("tickets") != [] or queues[u].get("retention") is not None
           or (u in HOME and "retention" not in queues[u]) for u, source in SOURCES.items()):
        raise RuntimeError("F-864 queue busy, unreadable, or missing retention telemetry")
    error = None
    proved = False
    leg = None
    try:
        seconds = 2400 if cycles == 1 else 5400
        async with asyncio.timeout(seconds):
            for source in HOME:
                owners[source] = await ssh.launch(source, nonce, seconds)
            async with asyncio.timeout(120):
                while set(identities) != set(HOME):
                    queues = await scope.queues()
                    if not observer_clear(queues):
                        raise RuntimeError("F-864 observer fenced")
                    for source in HOME.keys() - identities.keys():
                        if owners[source].returncode is not None:
                            raise RuntimeError("F-864 native launch exited")
                        payload = queues[source]
                        if not isinstance(payload, dict) or payload.get("board") != SOURCES[source]:
                            raise RuntimeError("F-864 native queue unreadable")
                        rows = payload.get("tickets")
                        if not isinstance(rows, list):
                            raise RuntimeError("F-864 native queue unreadable")
                        for row in rows:
                            if (not isinstance(row, dict) or not isinstance(row.get("id"), str)
                                    or not row["id"].endswith("-f864-" + nonce)):
                                raise RuntimeError("F-864 competing ticket")
                        if (len(rows) == 1 and rows[0].get("state") == "running"
                                and payload.get("retention") == {"id": rows[0]["id"], "state": "retained"}):
                            try:
                                identities[source] = await ssh.snapshot(source, rows[0]["id"])
                            except ConnectionError:
                                # Marker may precede creation of the helper socket.
                                continue
                    if set(identities) != set(HOME):
                        await scheduler.sleep(.25)
            scope = CooperativeSwitch(scheduler, profile, identities, ssh.action, ssh.recovery)
            for cycle in range(1, cycles + 1):
                for source, target in (("S-MIX", "S-Q4"), ("S-Q4", "S-MIX")):
                    leg = Leg(cycle, source, target)
                    matrix.append(leg)
                    if source == "S-MIX" and not profile.note_demand("qwen4"):
                        raise RuntimeError("F-864 demand refused")
                    start = scheduler.clock()
                    while True:
                        if not await scope.confirm_target():
                            raise RuntimeError("F-864 scope fenced")
                        decision = await scope.decision()
                        if decision is not None:
                            if decision[0] != target:
                                raise RuntimeError("F-864 planner selected another setup")
                            break
                        await scheduler.sleep(.25)
                    leg.planner_s = scheduler.clock() - start
                    start = scheduler.clock()
                    if not await scheduler.switch_f864(target, scope):
                        leg.switch_s = scheduler.clock() - start
                        refusal = scheduler.last_refusal
                        if refusal is not None:
                            raise refusal
                        raise SetupSwitchRefused("cooperative_switch_unconfirmed", status=503)
                    leg.switch_s = scheduler.clock() - start
                    start = scheduler.clock()
                    await probe(target, scope)
                    leg.ttft_s = scheduler.clock() - start
                    leg = None
    except Exception as exc:
        error = type(exc).__name__
        if leg is not None:
            leg.error = error
            leg.http_status = getattr(exc, "status", None)
            if isinstance(exc, SetupSwitchRefused):
                leg.refusal_reason = exc.reason
                leg.retry_after_s = exc.retry_after or None
            else:
                leg.retry_after_s = getattr(exc, "retry_after_s", None)
    finally:
        # A lost action ACK never becomes a second actuation. Close is only a
        # request to exit and hand off to the native restore; its ACK is not proof.
        try:
            finished = await finish_owners(ssh, identities, owners)
            proved = finished and set(identities) == set(HOME) and await scope.confirm_closed()
        except Exception:
            proved = False
    return {"nonce": nonce, "cycles": cycles, "matrix": [asdict(item) for item in matrix],
            "closed_verified": proved, "error": error, "identities": dict(identities)}


def observer_clear(queues):
    observer = queues.get("u-backend-e")
    return (isinstance(observer, dict) and observer.get("board") == "backend-e"
            and observer.get("tickets") == [] and observer.get("retention") is None)
