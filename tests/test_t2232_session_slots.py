"""Session/slot regression on CPU, including a real loopback /slots backend."""
import asyncio
import importlib.util
from pathlib import Path

import aiohttp
import pytest

path = Path(__file__).resolve().parents[1] / 'bench/replay_t2228.py'
spec = importlib.util.spec_from_file_location('replay_t2232', path)
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


@pytest.mark.asyncio
@pytest.mark.parametrize('other_resident', [False, True])
@pytest.mark.parametrize('slot_pick', ['proxy', 'engine'])
async def test_busy_own_slot_waits_instead_of_crossing(other_resident, slot_pick):
    sched = await replay.make_scheduler()
    board = sched.boards['rx-flashnext']
    board.slot_pick = slot_pick
    board.mark_slot_used(0, 's1', 23258)
    if other_resident:
        board.mark_slot_used(1, 's3', 11838)
    board.slot_busy.add(0)
    # Before t2232 this returns slot 1, stealing s3 or duplicating s1.
    assert board.pick_slot_for('s1') == (None if slot_pick == 'proxy' else 1)
    board.slot_busy.clear()
    assert board.pick_slot_for('s1') == 0


@pytest.mark.asyncio
async def test_overlapping_arrivals_do_not_overwrite_other_live_session():
    sched = await replay.make_scheduler()
    runner, url = await replay.start_fake()
    try:
        async with aiohttp.ClientSession() as client:
            a = await sched.submit('s1', 'flashnext', 23258, 48)
            b = await sched.submit('s3', 'flashnext', 11838, 48)
            assert (a.slot, b.slot) == (0, 1)
            await replay.forward(client, url, a, 's1', 23258)
            await replay.forward(client, url, b, 's3', 11838)
            await sched.complete_turn(a, 23306)
            await sched.complete_turn(b, 11886)
            b.release()  # s3 idle, s1 still holds its lease/post-response work
            retry = asyncio.create_task(sched.submit('s1', 'flashnext', 23374, 48))
            await asyncio.sleep(0)  # let submit enqueue; not a timing-based wait
            assert not retry.done()  # old code returns slot 1 immediately
            async with client.get(url + '/slots') as r:
                slots = await r.json()
            assert [s['session'] for s in slots] == ['s1', 's3']
            a.release()
            again = await asyncio.wait_for(retry, 2)
            try:
                assert again.slot == 0
                result = await replay.forward(client, url, again, 's1', 23374)
                assert result['timings']['cache_n'] > 0
            finally:
                again.release()
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_first_lease_reservation_serializes_before_owner_binding():
    sched = await replay.make_scheduler()
    entered, proceed = asyncio.Event(), asyncio.Event()
    finalize = sched._finalize_dispatch

    async def delayed(req, *args):
        if req.session_id == 's1' and not entered.is_set():
            entered.set()
            await proceed.wait()
        return await finalize(req, *args)

    sched._finalize_dispatch = delayed
    first = asyncio.create_task(sched.submit('s1', 'flashnext', 16000, 48))
    await asyncio.wait_for(entered.wait(), 2)
    retry = asyncio.create_task(sched.submit('s1', 'flashnext', 16001, 48))
    await asyncio.sleep(0)
    assert not retry.done()
    proceed.set()
    a = await asyncio.wait_for(first, 2)
    a.release()
    b = await asyncio.wait_for(retry, 2)
    assert b.slot == a.slot == 0
    b.release()


@pytest.mark.asyncio
@pytest.mark.parametrize('before_binding', [False, True])
async def test_engine_same_fallback_prefix_dispatches_concurrently(before_binding):
    from pool_proxy.config import Settings
    from pool_proxy.router import RequestInfo
    from pool_proxy.sessions import LowSessions

    sched = await replay.make_scheduler()
    board = sched.boards['rx-flashnext']
    board.slot_pick = 'engine'
    body = {'messages': [{'role': 'user', 'content': 'shared client prefix'}]}
    sid = LowSessions.sid(RequestInfo.from_body(body, Settings()))
    entered, proceed = asyncio.Event(), asyncio.Event()
    finalize = sched._finalize_dispatch

    async def delayed(req, *args):
        if before_binding and not entered.is_set():
            entered.set()
            await proceed.wait()
        return await finalize(req, *args)

    sched._finalize_dispatch = delayed
    first = asyncio.create_task(sched.submit(sid, 'flashnext', 16000, 48))
    leases = []
    try:
        if before_binding:
            await asyncio.wait_for(entered.wait(), 2)
        else:
            leases.append(await asyncio.wait_for(asyncio.shield(first), 2))
        # The second request must finish admission without releasing the first.
        second = await asyncio.wait_for(sched.submit(sid, 'flashnext', 16000, 48), 2)
        leases.append(second)
        assert board.inflight == 2
        assert board.slot_busy == {0, 1}
        proceed.set()
        if before_binding:
            leases.append(await asyncio.wait_for(asyncio.shield(first), 2))
        assert {lease.slot for lease in leases} == {0, 1}
    finally:
        proceed.set()
        if not first.done():
            first.cancel()
            await asyncio.gather(first, return_exceptions=True)
        for lease in leases:
            lease.release()


@pytest.mark.asyncio
async def test_proxy_same_prefix_different_products_do_not_serialize():
    sched = await replay.make_scheduler()
    # Isolate the admission guard from the older cross-product vault affinity
    # policy by holding the first request before owner binding.
    entered, proceed = asyncio.Event(), asyncio.Event()
    finalize = sched._finalize_dispatch

    async def delayed(req, *args):
        if req.product == 'flashnext':
            entered.set()
            await proceed.wait()
        return await finalize(req, *args)

    sched._finalize_dispatch = delayed
    first = asyncio.create_task(sched.submit('shared-prefix', 'flashnext', 16000, 48))
    leases = []
    try:
        await asyncio.wait_for(entered.wait(), 2)
        other = await asyncio.wait_for(sched.submit('shared-prefix', '27b', 16000, 48), 2)
        leases.append(other)
        assert sum(b.inflight for b in sched.boards.values()) == 2
        proceed.set()
        leases.append(await asyncio.wait_for(asyncio.shield(first), 2))
        assert len({lease.board for lease in leases}) == 2
        assert all(sched.boards[lease.board].slot_pick == 'proxy' for lease in leases)
    finally:
        proceed.set()
        if not first.done():
            first.cancel()
            await asyncio.gather(first, return_exceptions=True)
        for lease in leases:
            lease.release()


def test_fallback_session_prefix_is_stable_and_distinct():
    from pool_proxy.config import Settings
    from pool_proxy.router import RequestInfo
    from pool_proxy.sessions import LowSessions
    def info(sid, turn=False):
        messages = [{'role': 'system', 'content': 'same model'},
                    {'role': 'user', 'content': sid}]
        if turn:
            messages += [{'role': 'assistant', 'content': 'reply'},
                         {'role': 'user', 'content': 'next'}]
        return RequestInfo.from_body({'messages': messages}, Settings())
    assert LowSessions.sid(info('s1')) == LowSessions.sid(info('s1', True))
    assert LowSessions.sid(info('s1')) != LowSessions.sid(info('s3'))


@pytest.mark.asyncio
async def test_empty_own_and_idle_lru_policy():
    sched = await replay.make_scheduler()
    a = await sched.submit('s1', 'flashnext', 16000, 48)
    a.release()
    b = await sched.submit('s3', 'flashnext', 8000, 48)
    b.release()
    assert (a.slot, b.slot) == (0, 1)  # empty wins over another resident
    a = await sched.submit('s1', 'flashnext', 16001, 48)
    a.release()
    assert a.slot == 0  # own wins, makes s3 the idle LRU
    c = await sched.submit('third', 'flashnext', 8000, 48)
    try:
        assert c.slot == 1
        victim = sched.vault.get('s3')
        assert not sched._session_resident(victim)
        assert sched.boards[c.board].slot_sessions == {0: 's1', 1: 'third'}
    finally:
        c.release()


@pytest.mark.asyncio
async def test_replay_recorded_sweep_zero_improper_cold_reuse():
    result = await replay.replay()
    assert result['requests'] == 12
    assert result['warm_turns'] == 8
    assert result['improper_cold_reuse'] == 0
