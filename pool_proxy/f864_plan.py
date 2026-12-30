"""Synchronous scoped decision for F-864; no scheduler or actuator mutation.

The caller must refresh all three queue sources and independently authenticate
both helper incarnations immediately before calling. No HTTP route uses this yet.
"""
from copy import copy


ACTUATORS = {"u-3090": "backend-at", "u-rx": "rx"}
OBSERVER = "u-backend-e"
SOURCES = {**ACTUATORS, OBSERVER: "backend-e"}


def authorized(scheduler, queues, proofs):
    if (scheduler.cfg.gpu_queue_sources != SOURCES or set(queues) != set(SOURCES)
            or set(proofs) != set(ACTUATORS)):
        return False
    for unit, board in SOURCES.items():
        payload = queues[unit]
        if not isinstance(payload, dict) or payload.get("board") != board:
            return False
        tickets = payload.get("tickets")
        if unit == OBSERVER:
            if tickets != [] or payload.get("retention") is not None:
                return False
            continue
        identity = proofs[unit]
        if not isinstance(identity, str):
            return False
        parts = identity.split(":")
        if (len(parts) != 3 or not parts[0] or not parts[1].isascii()
                or not parts[1].isdecimal() or len(parts[1]) > 10
                or int(parts[1]) < 2 or not parts[2].isascii() or not parts[2].isdecimal()):
            return False
        ticket, pid, _ = parts
        if (payload.get("retention") != {"id": ticket, "state": "retained"}
                or not isinstance(tickets, list) or len(tickets) != 1
                or not isinstance(tickets[0], dict) or tickets[0].get("id") != ticket
                or tickets[0].get("pid") != int(pid) or tickets[0].get("state") != "running"
                or tickets[0].get("kind", "broad") != "broad"):
            return False
    return True


def decide(scheduler, profile, queues, proofs):
    """Return the real on-demand decision, or None when the scope is fenced."""
    if (not authorized(scheduler, queues, proofs) or profile.scheduler is not scheduler
            or profile.cfg.product != "qwen4" or profile.cfg.setup != "S-Q4"
            or profile.back != "S-MIX" or scheduler.setup not in {"S-MIX", "S-Q4"}):
        return None

    def blocked(target):
        placements = scheduler.placements_for_setup(target)
        return not placements or any(not p.units or not set(p.units) <= SOURCES.keys()
                                     for p in placements)

    # Reuse the live policy and timing state without publishing a decision,
    # changing its history, or running prefetch on this speculative path.
    isolated = copy(profile)
    isolated._switch_at = profile._switch_at.copy()
    decision = isolated._decide(entry_blocked=blocked, prefetch=False)
    if decision is None or decision[0] not in {"S-Q4", "S-MIX"} or blocked(decision[0]):
        return None
    return decision
