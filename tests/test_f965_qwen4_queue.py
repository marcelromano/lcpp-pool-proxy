"""F-965 policy regressions at the real dispatch decision point (no IO)."""
import asyncio

import pytest

from pool_proxy.scheduler.queue import Priority, QueuedRequest
from pool_proxy.virtual_slots import VirtualSlotPolicy
from test_f937_pressure_dispatch import fixture as pressure_fixture


def enqueue(sched, sid, tokens, at, *, priority=Priority.INTERACTIVE):
    req = QueuedRequest(sid, sid, "qwen4", tokens, 64, priority, at, at + 120,
                        None, asyncio.get_running_loop().create_future())
    sched.queue.append(req)
    return req


@pytest.mark.asyncio
@pytest.mark.parametrize("other_tokens", [0, 100, 8192])
async def test_new_turn_prices_victim_across_boards(other_tokens):
    sched, clock, amd, rtx = pressure_fixture()
    cfg = sched.cfg.virtual_slots
    cfg.enabled = True
    cfg.min_park_tokens = 4096
    cfg.kv_bytes_products = {"qwen4": {"bytes_per_token": 15_000}}
    sched.virt = VirtualSlotPolicy(cfg)
    amd.slot_busy.clear()
    amd.slots_total = 1
    amd.slot_tokens[0] = 131_087
    sched.vault.get("sid").v4_bytes = 2_015_600_356  # measured victim size
    if other_tokens:
        rtx.mark_slot_used(0, "other", other_tokens)
    rtx.queued = 1  # pressure alone would send the new turn to AMD
    now = clock.now()
    req = enqueue(sched, "one-shot", 100, now)

    assert sched._choose_dispatch(now)[1] is rtx
    _, details = req.pressure_decision
    assert details[amd.backend]["wait_s"] < details[rtx.backend]["wait_s"]
    assert details[amd.backend]["park_s"] == pytest.approx(
        2_015.600356 * (1 / cfg.save_mbps + 1 / cfg.restore_mbps))
    if other_tokens < cfg.min_park_tokens:
        assert details[rtx.backend]["park_s"] == 0
    else:
        assert details[rtx.backend]["park_s"] > 0
        assert details[rtx.backend]["wait_s"] + details[rtx.backend]["park_s"] < details[amd.backend]["park_s"]


@pytest.mark.asyncio
@pytest.mark.parametrize("case,expected", [
    ("resident", "sid"), ("hot", "sid"), ("wrong_owner", "cold"),
    ("other_board", "cold"), ("higher_priority", "cold"), ("flag_off", "cold"),
    ("small_cold", "cold"), ("aged", "cold"),
])
async def test_cache_preference_respects_priority_capacity_and_wait(case, expected):
    sched, clock, amd, rtx = pressure_fixture(enabled=case != "flag_off")
    rec = sched.vault.get("sid")
    amd.slot_tokens[0] = 120_000
    rtx.http_healthy = False
    if case in ("hot", "wrong_owner"):
        amd.clear_slot(0)
        rec.board = rec.slot = None
        rec.tokens = 120_000
        rec.v4_snapshot = {"session_id": "other" if case == "wrong_owner" else "sid"}
    elif case == "other_board":
        rtx.mark_slot_used(0, "sid", 120_000)
        amd.clear_slot(0)
        rec.board = None
    if case == "aged":
        sched._session_serve_seq["cold"] = 9  # aging beats a better legacy serve sequence
    now = clock.now() + 60
    limit = sched.cfg.batch_max_wait_boost_s
    cold = enqueue(sched, "cold", 16 if case == "small_cold" else 120_000,
                   now - (limit if case == "aged" else limit - 1))
    enqueue(sched, "sid", 120_064, now - 1,
            priority=Priority.AGENTIC_BATCH if case == "higher_priority" else Priority.INTERACTIVE)
    amd.slot_busy.add(0)
    assert sched._choose_dispatch(now) is None
    amd.slot_busy.remove(0)  # last slot opens; both turns can now use it

    assert sched._choose_dispatch(now)[0].session_id == expected
    if case in ("resident", "hot"):
        assert sched._choose_dispatch(cold.enqueued_at + limit)[0] is cold
        amd.slot_busy.clear()  # no contention: legacy ordering is preserved
        assert sched._choose_dispatch(now)[0] is cold
