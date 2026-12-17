import asyncio
import time

import pytest
from conftest import Fake

AUTH = {'Authorization': 'Bearer maintenance-test-only'}
MSG = [{'role': 'user', 'content': 'hello'}]


async def command(p, action='drain', **body):
    async with p.http.post(p.url + '/pool/' + action, headers=AUTH,
                           json={'backend': 'a', 'wait_s': .3, 'ttl_s': 2, **body}) as r:
        return r.status, await r.json()


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv('POOL_DRAIN_KEY', 'maintenance-test-only')


async def test_auth_fail_closed(env, monkeypatch):
    p = await env([Fake('a')], [{}])
    for headers in ({}, {'Authorization': 'Bearer wrong'}):
        async with p.http.post(p.url + '/pool/drain', headers=headers, json={'backend': 'a'}) as r:
            assert r.status == 401
    monkeypatch.delenv('POOL_DRAIN_KEY')
    assert (await command(p))[0] == 401
    assert not p.app.pool.states['a'].paused


async def test_drain_fallback_resume_and_stats(env):
    p = await env([Fake('a'), Fake('b')], [{}, {}])
    code, body = await command(p)
    assert code == 200 and body['drained'] and body['paused']
    assert (await p.chat(MSG))[1] == 'b'
    async with p.http.get(p.url + '/stats') as r:
        assert (await r.json())['drain']['a']['paused']
    assert (await command(p, 'resume'))[0] == 200
    assert (await command(p, 'resume'))[0] == 200
    assert not p.app.pool.states['a'].paused


async def test_low_uses_alternative(env):
    p = await env([Fake('a'), Fake('b')], [{}, {}], low_idle_s=0, low_poll_s=.01)
    assert (await command(p))[0] == 200
    assert (await p.chat(MSG, headers={'x-pool-priority': 'low'}))[1] == 'b'


async def test_race_between_route_and_acquire_uses_alternative(env):
    p = await env([Fake('a'), Fake('b')], [{}, {}])
    original = p.app.pool.acquire
    async def acquire(st, **kw):
        if st.cfg.name == 'a':
            st.drain_until = time.monotonic() + 2
        return await original(st, **kw)
    p.app.pool.acquire = acquire
    assert (await p.chat(MSG))[1] == 'b'
    assert not p.app.pool.states['a'].inflight


async def test_inflight_not_cancelled(env):
    f = Fake('a', delay=.2)
    p = await env([f], [{}])
    running = asyncio.create_task(p.chat(MSG))
    while not f.active:
        await asyncio.sleep(.005)
    task = asyncio.create_task(command(p, wait_s=.8))
    await asyncio.sleep(.03)
    assert not task.done()
    assert (await running)[0] == 200
    assert (await task)[0] == 200
    assert not f.disconnected.is_set()


async def test_queue_until_resume(env):
    p = await env([Fake('a')], [{}])
    assert (await command(p))[0] == 200
    waiting = asyncio.create_task(p.chat(MSG))
    await asyncio.sleep(.05)
    assert not waiting.done()
    await command(p, 'resume')
    assert (await waiting)[0] == 200


async def test_ttl_auto_resume(env):
    p = await env([Fake('a')], [{}])
    assert (await command(p, ttl_s=1))[0] == 200
    assert (await p.chat(MSG))[0] == 200
    assert not p.app.pool.states['a'].paused


@pytest.mark.parametrize('field', ['operation_blocked', 'dirty_fenced', 'handoff_busy'])
async def test_fences_are_not_cleared(env, field):
    p = await env([Fake('a')], [{}])
    st = p.app.pool.states['a']
    setattr(st, field, True)
    assert (await command(p, wait_s=.03))[0] == 409
    assert getattr(st, field)
    await command(p, 'resume')
    assert getattr(st, field)
    setattr(st, field, False)
    await asyncio.sleep(.06)


async def test_writer_and_dirty_flush(env):
    p = await env([Fake('a')], [{}])
    st = p.app.pool.states['a']
    writer = st.snapshot_done = asyncio.get_running_loop().create_future()
    st.slot_dirty[0] = object()
    async def flush(state, slots, **kw):
        assert writer.done()
        state.slot_dirty.clear()
    p.app._flush_dirty = flush
    task = asyncio.create_task(command(p))
    await asyncio.sleep(.03)
    assert not task.done() and st.slot_dirty
    writer.set_result(None)
    assert (await task)[0] == 200


async def test_engine_selector_and_validation(env):
    p = await env([Fake('a'), Fake('b')], [{}, {}])
    assert (await command(p, backend=None, engine_id='engine-a'))[0] == 200
    for body in ({'backend': 'missing'}, {'engine_id': 'engine-b'}, {'ttl_s': float('inf')},
                 {'wait_s': 3}, {'backend': None}, {'ttl_s': -1}):
        assert (await command(p, **body))[0] == 400


@pytest.mark.parametrize('state', ['pending', 'published', 'ack_pending', 'stale_epoch'])
async def test_persistent_ledger_blocks_ready(env, state):
    p = await env([Fake('a')], [{}])
    st = p.app.pool.states['a']
    client = p.app.cold_handoff.client_for_st(st)
    with client._db() as db:
        db.execute("INSERT INTO operations(op_id,owner,seq,epoch,action,payload,payload_hash,state,updated) "
                   "VALUES ('test-op',?,1,'epoch','save','{}','hash',?,?)",
                   (client.owner, state, time.time()))
    code, body = await command(p, wait_s=.03)
    assert code == 409 and 'slotops_' + state in body['blockers']
    with client._db() as db:
        assert db.execute("SELECT state FROM operations WHERE op_id='test-op'").fetchone()[0] == state
        db.execute("UPDATE operations SET state='acked' WHERE op_id='test-op'")
    await asyncio.sleep(.06)
    assert (await command(p))[0] == 200


@pytest.mark.parametrize('epoch', ['old', 'new'])
async def test_drain_retires_only_proven_old_epoch(env, monkeypatch, caplog, epoch):
    from pool_proxy.slotops import CAPABILITY

    p = await env([Fake('a')], [{}])
    st = p.app.pool.states['a']
    handoff = p.app.cold_handoff
    client = handoff.client_for_st(st)
    filename = 'private-slot.bin'
    owner = client.engine_owner or client.owner
    op_id, *_ = client._record('old', 1, 'save', 0, filename,
                               {'id_slot': 0, 'filename': filename}, engine_owner=owner)
    with client._db() as db:
        db.execute("UPDATE operations SET state='stale_epoch' WHERE op_id=?", (op_id,))
    cleaned = []

    async def capability(state, method, path, body):
        assert (state, method, path) == (st, 'GET', '/slot-operations')
        return {'capability': CAPABILITY, 'supported': True, 'engine_id': client.engine_id,
                'engine_epoch': epoch, 'owner': owner, 'next_seq': 2,
                'actions': ['save', 'restore', 'erase']}

    monkeypatch.setattr(handoff, '_raw_req', capability)
    monkeypatch.setattr(handoff, 'cleanup', cleaned.append)
    code, body = await command(p)
    with client._db() as db:
        row = db.execute('SELECT state FROM operations WHERE op_id=?', (op_id,)).fetchone()
    if epoch == 'new':
        assert code == 200 and row[0] == 'aborted_epoch' and cleaned == [filename]
    else:
        assert code == 409 and row[0] == 'stale_epoch' and not cleaned
        assert body['blockers'] == ['slotops_stale_epoch']
        assert 'slotops_stale_epoch' in caplog.text
        assert filename not in str(body) and filename not in caplog.text
        await command(p, 'resume')


async def test_409_reports_multiple_blockers(env):
    p = await env([Fake('a')], [{}])
    st = p.app.pool.states['a']
    st.snapshot_done = asyncio.get_running_loop().create_future()
    st.slot_dirty[0] = object()
    st.handoff_busy = True
    code, body = await command(p, wait_s=.03)
    assert code == 409 and body['blockers'] == ['handoff_busy', 'slot_dirty', 'snapshot_pending']
    await command(p, 'resume')
    st.snapshot_done.set_result(None)


async def test_disconnect_does_not_cancel_writer(env):
    p = await env([Fake('a')], [{}])
    st = p.app.pool.states['a']
    writer = st.snapshot_done = asyncio.get_running_loop().create_future()
    task = asyncio.create_task(command(p))
    await asyncio.sleep(.03)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not writer.cancelled()
    writer.set_result(None)
    await asyncio.sleep(.08)
    assert p.app._drain_jobs['a'].result() is True


async def test_mode_recovery_waiter_rechecks_maintenance():
    from pool_proxy.modes import ModeManager
    manager = object.__new__(ModeManager)
    paused = False
    manager.maintenance_paused = lambda: paused
    manager._lifecycle_target = None
    manager.mode = 'm35'
    manager._lock = asyncio.Lock()
    await manager._lock.acquire()
    task = asyncio.create_task(manager.recover())
    await asyncio.sleep(.01)
    paused = True
    manager._lock.release()
    await task  # no ctl/_apply: must return before touching an engine
    assert await manager.switch('m27') is False


async def test_reserved_before_drain_cannot_acquire(env):
    from pool_proxy.routing import QueueTimeout
    p = await env([Fake('a')], [{}])
    st = p.app.pool.states['a']
    st.queued += 1
    assert (await command(p, wait_s=.02))[0] == 409
    with pytest.raises(QueueTimeout):
        await p.app.pool.acquire(st)
    assert st.inflight == 0 and st.queued == 0
    assert st.sem._value == st.cfg.np
    await asyncio.sleep(.06)
