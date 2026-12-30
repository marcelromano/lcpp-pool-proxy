"""CPU-only regressions at the actual global queue decision point."""
import asyncio
import logging

import pytest

from pool_proxy.scheduler.boards import BoardState
from pool_proxy.scheduler.migration import MigrationTrigger
from pool_proxy.scheduler.queue import CtxUnreachable, Priority, QueuedRequest
from test_r0_scheduler import make_sched


def fixture(enabled=True):
    sched, _, clock, _, _ = make_sched(scheduler_over={"qwen4_pressure_balance": enabled})
    amd = BoardState("backend-d", ("u-rx", "u-backend-e"), "hip", "S-Q4", "qwen4", "qwen4",
                     slots_total=2, ctx_max=262144, prefill_tps=1000)
    rtx = BoardState("backend-cd", ("u-3090",), "cuda", "S-Q4", "qwen4", "qwen4",
                     ctx_max=262144, prefill_tps=1000)
    sched.boards.clear()
    sched.boards.update({b.backend: b for b in (amd, rtx)})
    rec = sched.vault.ensure("sid", "qwen4", clock.now())
    rec.board, rec.slot = amd.backend, 0
    amd.slot_sessions[0] = rec.session_id
    amd.slot_tokens[0] = 10
    amd.slot_busy.add(1)
    return sched, clock, amd, rtx


@pytest.mark.asyncio
@pytest.mark.parametrize("case,expected,reason", [
    ("off", "amd", None),
    ("small_reuse", "rtx", "kv_below_retention_margin"),
    ("margin", "rtx", "kv_below_retention_margin"),
    ("reuse", "amd", "resident_kv_pays_wait"),
    ("expired", "rtx", "affinity_expired"),
    ("wait_limit", "rtx", "affinity_wait_limit"),
    ("full", "rtx", "affinity_full"),
    ("unhealthy", "amd", "resident_kv_pays_wait"),
    ("context", "amd", "resident_kv_pays_wait"),
])
async def test_dispatch_reassesses_resident_affinity(case, expected, reason):
    sched, clock, amd, rtx = fixture(enabled=case != "off")
    if case not in ("small_reuse", "off"):
        amd.slot_tokens[0] = 2000
    if case == "margin":
        amd.slot_tokens[0] = 1300
    if case == "expired":
        sched.vault.get("sid").last_active_at = clock.now() - sched.cfg.qwen4_affinity_idle_s
    if case == "wait_limit":
        sched.cfg.qwen4_spillover_wait_s = 1
    if case == "full":
        amd.slot_busy.add(0)
    if case == "unhealthy":
        rtx.http_healthy = False
    if case == "context":
        rtx.ctx_max = 2001
    now = clock.now()
    q = QueuedRequest("r1", "sid", "qwen4", 2000, 2, Priority.INTERACTIVE, now,
                      now + 30, None, asyncio.get_running_loop().create_future())
    sched.queue.append(q)
    if case == "full":
        assert sched._choose_dispatch(now) is None
        now = now + sched.cfg.migration_saturation_wait_s
    pick = sched._choose_dispatch(now)
    assert pick[1] is (amd if expected == "amd" else rtx)
    assert pick[3] == (expected == "rtx")
    assert (q.prompt_tokens, q.max_tokens) == (2000, 2)
    if reason is None:
        assert q.pressure_decision is None
    else:
        assert q.pressure_decision[0] == reason
        details = q.pressure_decision[1]
        assert details[pick[1].backend]["reason"] == "chosen"
        if case in ("unhealthy", "context"):
            assert details[rtx.backend]["reason"] == (
                "health_down" if case == "unhealthy" else "ctx_insufficient")


@pytest.mark.asyncio
async def test_idle_q4_prefers_lower_service_then_spreads_concurrent_session():
    sched, clock, amd, rtx = fixture()
    amd.slot_busy.clear()
    amd.slot_sessions.clear()
    amd.slot_tokens.clear()
    rtx.slot_busy.clear()
    rtx.slot_sessions.clear()
    rtx.slot_tokens.clear()
    amd.slots_total = 1  # égalise le nombre de slots libres pour tester le service_s
    sched.vault.get("sid").board = sched.vault.get("sid").slot = None
    sched.cfg.qwen4_pressure_balance = True
    amd.prefill_tps, amd.decode_tps = 1310, 80
    rtx.prefill_tps, rtx.decode_tps = 1600, 116
    now = clock.now()
    first = QueuedRequest("r1", "new-1", "qwen4", 2000, 32, Priority.INTERACTIVE, now,
                          now + 30, None, asyncio.get_running_loop().create_future())
    sched.vault.ensure("new-1", "qwen4", now)
    choice1 = __import__("pool_proxy.scheduler.pressure", fromlist=["choose_pressure"]).choose_pressure(
        sched, first, [amd, rtx], sched.vault.get("new-1"), now)
    assert choice1[0] is rtx, choice1[3]
    assert choice1[3][1][rtx.backend]["service_s"] < choice1[3][1][amd.backend]["service_s"]

    # Once the 3090 slot is occupied, the concurrent request is placed on the free AMD pair.
    rtx.slot_busy.add(0)
    second = QueuedRequest("r2", "new-2", "qwen4", 2000, 32, Priority.INTERACTIVE, now,
                           now + 30, None, asyncio.get_running_loop().create_future())
    sched.vault.ensure("new-2", "qwen4", now)
    choice2 = __import__("pool_proxy.scheduler.pressure", fromlist=["choose_pressure"]).choose_pressure(
        sched, second, [amd], sched.vault.get("new-2"), now)
    assert choice2[0] is amd


@pytest.mark.asyncio
async def test_s_q4_request_over_contract_is_rejected():
    sched, _, _, _ = fixture()
    with pytest.raises(CtxUnreachable, match="262144") as exc:
        await sched.submit(session_id="sid", product="qwen4", prompt_tokens=262144, max_tokens=1)
    assert exc.value.reason == "ctx_insufficient"


@pytest.mark.asyncio
async def test_none_metadata_coerced_without_crashing_dispatch():
    sched, clock, amd, _ = fixture()
    rec = sched.vault.get("sid")
    rec.last_active_at = None
    amd.prefill_tps = None
    amd.decode_tps = None
    amd.slot_tokens[0] = None
    now = clock.now()
    q = QueuedRequest("r1", "sid", "qwen4", 2000, 2, Priority.INTERACTIVE, now,
                      now + 30, None, asyncio.get_running_loop().create_future())
    sched.queue.append(q)
    pick = sched._choose_dispatch(now)
    assert pick is not None


@pytest.mark.asyncio
async def test_choose_pressure_exception_falls_back_to_legacy_and_logs(monkeypatch, caplog):
    sched, clock, amd, _ = fixture()

    def boom(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr("pool_proxy.scheduler.queue.choose_pressure", boom)
    now = clock.now()
    q = QueuedRequest("r1", "sid", "qwen4", 2000, 2, Priority.INTERACTIVE, now,
                      now + 30, None, asyncio.get_running_loop().create_future())
    sched.queue.append(q)
    with caplog.at_level(logging.ERROR, logger="pool_proxy.scheduler"):
        pick = sched._choose_dispatch(now)
    assert pick is not None
    assert pick[1] is amd
    assert q.pressure_decision is None
    assert "choose_pressure failed" in caplog.text


@pytest.mark.asyncio
async def test_net_wait_hysteresis_retains_kv_when_both_boards_loaded():
    sched, clock, amd, rtx = fixture()
    # Both boards have wait ~2.0s (rtx slightly lower), net gain is small (< 0.5s).
    amd.decode_tps = 1000
    rtx.decode_tps = 1000
    rtx.slots_total = 2
    rtx.slot_busy.add(1)
    amd.queued = 1
    amd.slot_tokens[0] = 1000  # benefit = 1.0s (< wait_prev=3.0s, but > net_wait=1.0s? wait: 1.0 > 0.0+0.5)
    # Wait: amd service = 2.002s, wait_amd = 2.002*(1+1)/2 = 2.002s; wait_rtx = 2.002*1/2 = 1.001s;
    # net_wait = 1.001s; with benefit=1.6s (> 1.001 + 0.5, < wait_amd=2.002), net hysteresis retains amd.
    amd.slot_tokens[0] = 1600
    now = clock.now()
    q = QueuedRequest("r1", "sid", "qwen4", 2000, 2, Priority.INTERACTIVE, now,
                      now + 30, None, asyncio.get_running_loop().create_future())
    sched.queue.append(q)
    pick = sched._choose_dispatch(now)
    assert pick[1] is amd
    assert pick[3] is False
    assert q.pressure_decision[0] == "resident_kv_pays_wait"


@pytest.mark.asyncio
async def test_idle_tie_does_not_migrate_from_free_3090_for_slots_free():
    sched, clock, amd, rtx = fixture()
    amd.slot_busy.clear()
    amd.slot_sessions.clear()
    amd.slot_tokens.clear()
    rec = sched.vault.get("sid")
    rec.board, rec.slot = rtx.backend, 0
    rtx.slot_sessions[0] = rec.session_id
    rtx.slot_tokens[0] = 100  # small benefit <= 0.5s hysteresis
    now = clock.now()
    q = QueuedRequest("r1", "sid", "qwen4", 2000, 2, Priority.INTERACTIVE, now,
                      now + 30, None, asyncio.get_running_loop().create_future())
    sched.queue.append(q)
    pick = sched._choose_dispatch(now)
    assert pick[1] is rtx
    assert pick[3] is False


@pytest.mark.asyncio
async def test_setup_switch_trigger_when_previous_board_left_boards():
    sched, clock, amd, rtx = fixture()
    sched.boards.pop(amd.backend)
    now = clock.now()
    q = QueuedRequest("r1", "sid", "qwen4", 2000, 2, Priority.INTERACTIVE, now,
                      now + 30, None, asyncio.get_running_loop().create_future())
    sched.queue.append(q)
    pick = sched._choose_dispatch(now)
    assert pick[1] is rtx
    assert pick[3] is True
    assert pick[4] == MigrationTrigger.SETUP_SWITCH
    assert q.pressure_decision[0] == "setup_switch"


@pytest.mark.asyncio
async def test_observed_decode_retains_resident_kv_without_relaxing_context():
    sched, clock, amd, rtx = fixture()
    sched.cfg.qwen4_observed_decode = True
    amd.slot_tokens[0] = 40_000
    amd.decode_tps = rtx.decode_tps = 40
    now = clock.now()
    rec = sched.vault.get('sid')
    rec.last_active_at = now - sched.cfg.qwen4_affinity_idle_s - 1
    q = QueuedRequest('r1', 'sid', 'qwen4', 40_000, 60_000, Priority.AGENTIC_BATCH,
                      now, now + 120, None, asyncio.get_running_loop().create_future())
    sched.queue.append(q)
    assert sched._choose_dispatch(now)[1] is amd
    assert q.pressure_decision[0] == 'resident_kv_pays_wait'
    assert q.pressure_decision[1][amd.backend]['wait_s'] == pytest.approx(23.2)
    assert q.max_tokens == 60_000
    sched.cfg.qwen4_observed_decode = False
    assert sched._choose_dispatch(now)[1] is rtx
    assert q.pressure_decision[1][amd.backend]['wait_s'] == pytest.approx(770)


@pytest.mark.asyncio
async def test_completed_turn_updates_decode_estimate_without_using_client_ceiling():
    sched, _, _, _ = fixture()
    lease = await sched.submit(session_id='sid', product='qwen4', prompt_tokens=100,
                               max_tokens=50_000)
    try:
        sched.note_turn_decode(lease, 20)
        await sched.complete_turn(lease, 120, save_checkpoint=False)
        sched.note_turn_decode(lease, 40)
        await sched.complete_turn(lease, 140, save_checkpoint=False)
        rec = sched.vault.get('sid')
        assert rec.expected_decode_tokens == 25
        assert sched.boards[lease.board].slot_tokens[lease.slot] == 140
    finally:
        lease.release()


@pytest.mark.asyncio
async def test_parked_snapshots_prefer_origin_on_pressure_tie():
    sched, clock, amd, rtx = fixture()
    sched.cfg.qwen4_observed_decode = True
    amd.slot_busy.clear()
    amd.slot_sessions.clear()
    amd.slot_tokens.clear()
    rec = sched.vault.get('sid')
    rec.board = rec.slot = None
    rec.v4_cold = {'path': 'test'}
    rec.v4_origin = {'backend': rtx.backend}
    now = clock.now()
    q = QueuedRequest('r1', 'sid', 'qwen4', 100, 100, Priority.AGENTIC_BATCH,
                      now, now + 120, None, asyncio.get_running_loop().create_future())
    sched.queue.append(q)
    assert sched._choose_dispatch(now)[1] is rtx
    q.no_kv_persist = True
    assert sched._choose_dispatch(now)[1] is amd


@pytest.mark.parametrize('product,low,old,flag,expected', [
    ('qwen4', True, None, 0, None),
    ('qwen4', True, None, 300, 300),
    ('qwen4', True, None, 60, 120),
    ('qwen4', True, 480, 300, 480),
    ('qwen4', False, None, 300, None),
    ('35b', True, None, 300, None),
])
def test_only_agentic_qwen4_gets_extended_queue_budget(product, low, old, flag, expected):
    from types import SimpleNamespace as NS
    from pool_proxy.routing.admission import AdmissionMixin

    app = AdmissionMixin()
    app.cfg = NS(settings=NS(queue_timeout_s=120, units=NS(scheduler=NS(qwen4_agentic_queue_s=flag))))
    assert app._scheduled_queue_budget(product, low, old) == expected


@pytest.mark.parametrize('product,flag,headers,tokens,messages,low,expected', [
    ('qwen4', 300, {}, 50, [], False, False),
    ('qwen4', 300, {'x-session-id': 's'}, 50, [], False, True),
    ('qwen4', 300, {}, 8192, [], False, True),
    ('qwen4', 300, {}, 50, [{'role': 'tool'}], False, True),
    ('qwen4', 300, {'x-pool-priority': 'normal'}, 9000, [], False, False),
    ('qwen4', 0, {'x-session-id': 's'}, 9000, [], False, False),
    ('35b', 300, {'x-session-id': 's'}, 9000, [], False, False),
    ('35b', 300, {}, 50, [], True, True),
])
def test_infer_agentic_lane_without_priority(product, flag, headers, tokens, messages, low,
                                              expected):
    from types import SimpleNamespace as NS
    from pool_proxy.routing.admission import AdmissionMixin

    app = AdmissionMixin()
    app.cfg = NS(settings=NS(low_priority_header='x-pool-priority',
                             units=NS(scheduler=NS(qwen4_agentic_queue_s=flag))))
    info = NS(est_prompt_tokens=tokens, messages=messages)
    assert app._scheduled_agentic(NS(headers=headers), info, product, low) is expected


async def test_scheduler_rejection_log_is_opaque_and_reports_seat_cap(caplog):
    import logging
    from types import SimpleNamespace as NS
    from pool_proxy.routing.admission import AdmissionMixin
    from pool_proxy.scheduler import Priority, QueueTimeoutError

    async def submit(*args, **kwargs):
        assert kwargs['priority'] == Priority.AGENTIC_BATCH
        assert kwargs['timeout_s'] == 17
        raise QueueTimeoutError('private session')

    app = AdmissionMixin()
    app.scheduler = NS(submit=submit)
    app.cfg = NS(settings=NS(units=NS(scheduler=NS())))
    app.clock = NS(now=lambda: 18.0)
    with caplog.at_level(logging.INFO, logger='pool_proxy'):
        response, retry = await app._dispatch_scheduled(
            None, None, None, NS(est_prompt_tokens=9000, max_tokens=100), product='qwen4',
            session_id='private session', prio=Priority.AGENTIC_BATCH, req_id='private client ID',
            exclude=set(), on_demand_wait=17, protected=False, seats=None, started=1, seat_cap=17,
            log_id='private client ID')
    assert response.headers['X-Pool-Reason'] == 'queue_timeout' and not retry
    assert 'product=qwen4 lane=AGENTIC_BATCH reason=queue_timeout' in caplog.text
    assert 'timeout_s=17 seat_cap_s=17 elapsed_s=17.000' in caplog.text
    assert 'private' not in caplog.text
