"""Opt-in S-Q4 dispatch policy; compatibility and slot ownership stay in the scheduler."""
from __future__ import annotations

from .boards import BoardStatus
from .migration import MigrationTrigger


def note_observed_decode(rec, product, tokens):
    if rec is None or rec.product != product or rec.no_kv_persist:
        return
    previous = rec.expected_decode_tokens
    rec.expected_decode_tokens = (float(tokens) if previous is None
                                  else 0.75 * previous + 0.25 * tokens)


def expected_decode(q, rec):
    observed = rec.expected_decode_tokens if rec is not None and rec.product == q.product else None
    # Cold-start prior, not the advertised client ceiling. A later successful turn replaces it.
    return min(q.max_tokens, max(1.0, observed if observed is not None else 256.0))


def _reuse_hint(sched, q, board, slot):
    if board.slot_sessions.get(slot) == q.session_id and board.slot_tokens.get(slot, 0) > 0:
        return min(q.prompt_tokens, board.slot_tokens[slot])
    rec = sched.vault.get(q.session_id)
    if (sched.transport is None or rec is None or rec.product != q.product
            or q.no_kv_persist or rec.no_kv_persist or not rec.tokens):
        return 0
    # A hint only: dispatch still validates layout, version and actual reuse.
    cold = sched.vault_cold
    parked = sched._snapshot_belongs_to(rec, q.session_id) or (
        rec.v4_snapshot is None and cold is not None and cold.active()
        and isinstance(rec.v4_cold, dict) and rec.v4_cold.get("session_id") in (None, q.session_id))
    return min(q.prompt_tokens, rec.tokens) if parked else 0


def prefer_cache_dispatch(sched, ordered, now):
    """Break ties within the legacy winner's priority and physical board only."""
    first = ordered[0]
    rank, req, board, *_ = first
    if not sched.cfg.qwen4_pressure_balance or req.product != "qwen4":
        return first
    peers = [item for item in ordered if item[0][0] == rank[0] and item[2] is board]
    if len(peers) <= board.slots_free:
        return first
    warm, overdue = [], []
    first_reuse = 0
    for item in peers:
        _, q, b, slot, *_ = item
        reuse = _reuse_hint(sched, q, b, slot)
        if item is first:
            first_reuse = reuse
        if reuse > 0:
            warm.append((q.prompt_tokens - reuse, item))
        elif now - q.enqueued_at >= sched.cfg.batch_max_wait_boost_s:
            overdue.append(item)
    if warm and overdue:
        # Oldest admissible cold turn wins at the boundary, even if the legacy
        # per-session round-robin would otherwise keep putting warm turns first.
        return min(overdue, key=lambda item: (item[1].enqueued_at, item[1].enq_seq,
                                              item[1].request_id))
    if warm and not first_reuse:
        fresh, best = min(warm, key=lambda entry: entry[0])
        if fresh < req.prompt_tokens:
            return best
    return first


def choose_pressure(sched, q, candidates, rec, now):
    cfg = sched.cfg
    previous = rec.board if rec is not None and rec.product == q.product else None
    last_active_at = float(getattr(rec, "last_active_at", 0.0) or 0.0) if rec is not None else 0.0
    affinity_expired = (now - last_active_at) >= cfg.qwen4_affinity_idle_s if previous else False
    observed = cfg.qwen4_observed_decode
    decode = expected_decode(q, rec) if observed else q.max_tokens
    no_history = (previous is None and (rec is None or rec.product != q.product
                  or not (rec.dispatch_count or rec.tokens or rec.v4_snapshot or rec.v4_cold)))
    slots, details = {}, {}
    for b in sched.boards.values():
        if b.product != q.product:
            continue
        name = b.backend
        service = (q.prompt_tokens / max(1.0, float(b.prefill_tps or 0.0))
                   + decode / max(1.0, float(b.decode_tps or 0.0)))
        # One request-sized wave per slot, weighted by occupied slots and backlog.
        # This estimates contention even with a free slot; it is not an engine ETA.
        wait = service * (b.slots_occupied + b.queued) / max(1, int(b.slots_total or 1))
        reason = None
        if name in q.exclude:
            reason = "excluded"
        elif sched._ctx_outgrown(b, q):
            reason = "ctx_insufficient"
        elif b not in candidates:
            reason = b.unavailable_reason() or ("full" if not b.slots_free else "admission_guard")
        else:
            victim_rank = sched._victim_rank(b)
            slot = b.pick_slot_for(q.session_id, victim_rank=victim_rank,
                                   prefer_slot=sched._snapshot_origin_slot(b, q.session_id))
            if slot is None:
                reason = "no_admissible_slot"
                q.blocked_reason = sched._blocked_reason(b, q.session_id) or q.blocked_reason
            else:
                estimate = (victim_rank(slot) if victim_rank is not None
                            and b.slot_sessions.get(slot) not in (None, q.session_id) else None)
                slots[name] = (b, slot, estimate)
        details[name] = {"wait_s": wait, "service_s": service, "free": b.slots_free, "reason": reason}
    if not slots:
        return None

    # Prefer the snapshot origin on equally loaded boards. This is a placement hint only:
    # the dispatch path still verifies ownership, layout/version and actual cache reuse.
    origin = None
    if (observed and previous is None and rec is not None and rec.product == q.product
            and not q.no_kv_persist and not rec.no_kv_persist
            and (sched._snapshot_belongs_to(rec, q.session_id) or rec.v4_cold is not None)):
        origin = rec.v4_origin.get("backend")

    def rank(name):
        b, slot, estimate = slots[name]
        prefer = sched._product_prefer(q.product)
        preference = min((i for i, unit in enumerate(prefer) if unit in b.units), default=len(prefer))
        # Idle tie-breaker: keep active affinity on ties (e.g. free 3090 vs free pair).
        keep_tie = 0 if (name == previous and not affinity_expired) else 1
        needs_park = (sched.virt.applies(name, q.product)
                      and b.slot_sessions.get(slot) not in (None, q.session_id))
        # For sessionless/new turns, avoid a park if any usable slot is free to
        # reclaim. If every candidate parks, compare pressure plus the round-trip IO.
        parks = bool(estimate and estimate[0] >= 2)
        park_s = 0.0
        if no_history and parks:
            bucket, size = estimate
            nbytes = size if bucket == 2 else sched.virt.kv_bytes(size, q.product)
            profile = cfg.virtual_slots.profile
            park_s = sched.virt.park_s(nbytes, profile) + sched.virt.restore_s(nbytes, profile)
        details[name]["park_s"] = park_s
        return (no_history and parks, details[name]["wait_s"] + park_s, keep_tie,
                parks if no_history else needs_park, name != origin, -b.slots_free,
                details[name]["service_s"], preference, name)

    best = min(slots, key=rank)
    chosen, reason = best, "lowest_pressure"
    if previous in slots:
        board, slot, _ = slots[previous]
        slot_tokens = float(board.slot_tokens.get(slot) or 0.0)
        estimated_reuse = min(q.prompt_tokens, slot_tokens) if (
            board.slot_sessions.get(slot) == q.session_id) else 0.0
        benefit = estimated_reuse / max(1.0, float(board.prefill_tps or 0.0))
        wait = details[previous]["wait_s"]
        wait_gain = max(0.0, wait - details[best]["wait_s"])
        details[previous]["kv_benefit_s"] = benefit
        if observed and benefit > 0 and (best == previous
                                        or benefit > wait_gain + cfg.qwen4_affinity_hysteresis_s):
            # A free resident slot is admissible now; modeled contention is not a hard ETA.
            # Do not discard useful resident KV just because the idle TTL or proxy wait expired.
            chosen, reason = previous, "resident_kv_pays_wait"
        elif affinity_expired:
            reason = "affinity_expired"
        elif (wait >= cfg.qwen4_spillover_wait_s or (
              best != previous and benefit <= wait_gain + cfg.qwen4_affinity_hysteresis_s)) and best != previous:
            reason = ("affinity_wait_limit" if wait >= cfg.qwen4_spillover_wait_s
                      else "kv_below_retention_margin")
        elif benefit > wait_gain:
            # Retention needs a margin; after a switch only the new incumbent
            # can claim resident reuse. The hard wait ceiling overrides it.
            chosen, reason = previous, "resident_kv_pays_wait"
        else:
            reason = "kv_does_not_pay_wait"
    elif previous in details:
        if (details[previous]["reason"] == "full"
                and not affinity_expired
                and (now - float(getattr(q, "enqueued_at", now) or now)) < cfg.migration_saturation_wait_s):
            return None
        reason = "affinity_" + details[previous]["reason"]

    board, slot, _ = slots[chosen]
    trigger = None
    if previous and previous != chosen:
        old = sched.boards.get(previous)
        if previous in q.exclude or (old and old.status == BoardStatus.DRAINING):
            trigger = MigrationTrigger.DRAIN
        elif old is None:
            trigger = MigrationTrigger.SETUP_SWITCH
            if previous not in details:
                reason = "setup_switch"
        elif old.status == BoardStatus.ABSENT:
            trigger = MigrationTrigger.BOARD_DOWN
        elif sched._ctx_outgrown(old, q):
            trigger = MigrationTrigger.CTX_OUTGROWN
        else:
            trigger = MigrationTrigger.PRESSURE
    elif not previous and rec is not None and sched._snapshot_belongs_to(rec, q.session_id):
        trigger = MigrationTrigger.SETUP_SWITCH
    for name, item in details.items():
        if item["reason"] is None:
            item["reason"] = "chosen" if name == chosen else "higher_pressure_or_kv_tradeoff"
    return board, slot, trigger, (reason, details)
