import asyncio
from types import SimpleNamespace

import pytest

from test_contention import prepared, release, MESSAGES, NEXT, setup_pair
from pool_proxy.postsave import PostResponseSaves
from pool_proxy.router import RequestInfo


@pytest.mark.parametrize('stream', [False, True])
async def test_http_response_finishes_before_save_and_immediate_turn_waits_only_current(setup_pair, tmp_path, monkeypatch, stream):
    p, a, b, source = await prepared(setup_pair, tmp_path)
    release(p, source)
    started, resume = asyncio.Event(), asyncio.Event()
    original = p.app.contention.save
    calls = []
    async def paused(*args):
        calls.append('save')
        started.set()
        await resume.wait()
        return await original(*args)
    monkeypatch.setattr(p.app.contention, 'save', paused)
    first = asyncio.create_task(p.chat(NEXT, body={'stream': stream}))
    await asyncio.wait_for(started.wait(), 2)
    assert (await asyncio.wait_for(first, .5))[0] == 200  # EOF while writer still paused
    assert source.inflight == 1 and source.slot_busy == {0}
    following = NEXT + [{'role':'assistant','content':'next'}, {'role':'user','content':'immediate'}]
    before = len(a.requests)
    second = asyncio.create_task(p.chat(following))
    await asyncio.sleep(.03)
    assert not second.done() and len(a.requests) == before
    assert len(calls) == 1
    resume.set()
    assert (await asyncio.wait_for(second, 2))[0] == 200
    await p.app.contention.postsaves.drain()
    assert source.inflight == 0 and not source.slot_busy
    assert p.app.contention.postsaves.wait_seconds >= .02


async def test_backend_admission_waits_writer_even_if_np2_has_free_permit(setup_pair, tmp_path, monkeypatch):
    p, a, b, source = await prepared(setup_pair, tmp_path, np=2)
    release(p, source)
    started, resume = asyncio.Event(), asyncio.Event()
    original = p.app.contention.save
    async def paused(*args):
        started.set()
        await resume.wait()
        await original(*args)
    monkeypatch.setattr(p.app.contention, 'save', paused)
    assert (await p.chat(NEXT))[0] == 200
    await asyncio.wait_for(started.wait(), 2)
    assert source.sem._value == 1
    before = len(a.requests)
    second = asyncio.create_task(p.chat([{'role':'user','content':'short unrelated'}]))
    await asyncio.sleep(.03)
    assert not second.done() and len(a.requests) == before
    resume.set()
    assert (await asyncio.wait_for(second, 2))[0] == 200
    await p.app.contention.postsaves.drain()
    assert source.inflight == 0


async def test_partial_new_version_never_published_and_only_one_physical_save(setup_pair, tmp_path, monkeypatch):
    p, a, b, source = await prepared(setup_pair, tmp_path)
    release(p, source)
    old = next(iter(p.app.sessions.entries.values()))
    started, resume = asyncio.Event(), asyncio.Event()
    original = a.apply_action
    writers = []
    async def partial(action, body):
        if action == 'save':
            writers.append(body['filename'])
            (a.directory / body['filename']).write_bytes(b'partial-unpublished')
            started.set()
            await resume.wait()
        return await original(action, body)
    monkeypatch.setattr(a, 'apply_action', partial)
    assert (await p.chat(NEXT))[0] == 200
    await asyncio.wait_for(started.wait(), 2)
    info = RequestInfo.from_body({'model':'pool','messages':NEXT}, p.app.cfg.settings)
    entry = p.app.sessions.pin_lookup(info)
    assert entry is old and entry['file'] != writers[0]
    assert (a.directory / old['file']).read_bytes() == b'state'
    assert (a.directory / writers[0]).read_bytes() == b'partial-unpublished'
    assert await p.app.sessions.save(source, info, 0) is None  # no queue or second HTTP writer
    assert len(writers) == 1
    p.app.sessions.unpin(entry)
    resume.set()
    await p.app.contention.postsaves.drain()
    new = next(iter(p.app.sessions.entries.values()))
    assert new['file'] == writers[0] and new['file'] != old['file']
    assert not (a.directory / old['file']).exists()


async def test_failed_new_save_keeps_previous_snapshot(setup_pair, tmp_path):
    p, a, b, source = await prepared(setup_pair, tmp_path)
    release(p, source)
    old = next(iter(p.app.sessions.entries.values()))
    a.fail = 'save'
    assert (await p.chat(NEXT))[0] == 200
    await p.app.contention.postsaves.drain()
    assert next(iter(p.app.sessions.entries.values())) is old
    assert (a.directory / old['file']).read_bytes() == b'state'


@pytest.mark.parametrize('path', ['cold', 'contention'])
async def test_handoff_response_flushes_and_background_holds_only_one_destination_slot(setup_pair, tmp_path, monkeypatch, path):
    if path == 'contention':
        p, a, b, source = await prepared(setup_pair, tmp_path, np=2)
        messages, reason = NEXT, 'contention_handoff'
    else:
        p, a, b = await setup_pair(np=2)
        s = p.app.cfg.settings
        s.low_session = True
        s.low_session_save_from = ['3090','mi50']
        s.low_session_min_tokens = 8192
        s.low_session_min_free_bytes = 0
        s.contention_handoff = True
        s.contention_disable_file = str(tmp_path/'off')
        for engine in (a,b):
            engine.tokens = list(range(10000))
            engine.prefilled = engine.tokens
        messages, reason, source = MESSAGES, 'handoff', None
    started, resume = asyncio.Event(), asyncio.Event()
    original = p.app.contention.save
    async def paused(*args):
        started.set()
        await resume.wait()
        await original(*args)
    monkeypatch.setattr(p.app.contention, 'save', paused)
    task = asyncio.create_task(p.chat(messages))
    try:
        await asyncio.wait_for(started.wait(), 10)
        assert (await asyncio.wait_for(task, 5))[0:3] == (200,'mi50',reason)
        target = p.app.pool.states['mi50']
        assert target.inflight == 1 and target.sem._value == 1 and target.slot_busy == {0}
        assert target.snapshot_done is not None
    finally:
        resume.set()
        await p.app.contention.postsaves.drain()
        if source is not None:
            release(p, source)
    assert target.inflight == 0 and target.sem._value == 2 and not target.slot_busy


async def test_low_post_response_writer_releases_low_accounting(setup_pair, tmp_path, monkeypatch):
    p, a, b, source = await prepared(setup_pair, tmp_path)
    release(p, source)
    p.app.cfg.settings.low_idle_s = 0
    started, resume = asyncio.Event(), asyncio.Event()
    original = p.app.contention.save
    async def paused(*args):
        started.set()
        await resume.wait()
        await original(*args)
    monkeypatch.setattr(p.app.contention, 'save', paused)
    task = asyncio.create_task(p.chat(NEXT, headers={p.app.cfg.settings.low_priority_header:'low'}))
    try:
        await asyncio.wait_for(started.wait(), 2)
        assert (await asyncio.wait_for(task,.5))[0:3] == (200,'3090','low')
        assert source.inflight == source.low_inflight == 1
    finally:
        resume.set()
        await p.app.contention.postsaves.drain()
    assert source.inflight == source.low_inflight == 0 and not source.slot_busy


async def test_low_disk_skips_new_save_without_evicting_previous_version(setup_pair, tmp_path, monkeypatch):
    p, a, b, source = await prepared(setup_pair, tmp_path)
    release(p, source)
    old = next(iter(p.app.sessions.entries.values()))
    p.app.cfg.settings.low_session_min_free_bytes = 1
    monkeypatch.setattr(p.app.sessions, '_free', lambda: 0)
    before = sum(event[0] == 'save' for event in a.events)
    assert (await p.chat(NEXT))[0] == 200
    await p.app.contention.postsaves.drain()
    assert next(iter(p.app.sessions.entries.values())) is old
    assert (a.directory / old['file']).read_bytes() == b'state'
    assert sum(event[0] == 'save' for event in a.events) == before


class Response:
    def __init__(self, events, fail=False):
        self.events, self.fail = events, fail
    async def prepare(self, request):
        self.events.append('prepare')
    async def write_eof(self):
        self.events.append('eof')
        if self.fail:
            raise ConnectionResetError()


def manager():
    events, gate = [], asyncio.Event()
    async def save(st, info, slot):
        events.append('save')
        await gate.wait()
    owner = SimpleNamespace(enabled=lambda:True,
        s=SimpleNamespace(low_session_save_from=['backend']),
        app=SimpleNamespace(sessions=SimpleNamespace(sid=lambda info:info.sid)), save=save)
    st = SimpleNamespace(cfg=SimpleNamespace(name='backend',handoff_state_format='fmt'), queued=0, snapshot_done=None, slot_dirty={})
    return PostResponseSaves(owner), st, SimpleNamespace(sid='session',est_prompt_tokens=8192), events, gate


async def test_flush_before_writer_no_backend_save_queue_and_shutdown_drains():
    mgr, st, info, events, gate = manager()
    assert await mgr.defer({},Response(events),st,info,0,lambda:events.append('release'))
    assert events == ['prepare','eof']
    await asyncio.sleep(0)
    assert events == ['prepare','eof','save']
    assert not await mgr.defer({},Response(events),st,info,1,lambda:None)
    assert mgr.started == 1 and mgr.skipped == 1
    draining = asyncio.create_task(mgr.drain())
    await asyncio.sleep(0)
    assert not draining.done()
    gate.set()
    await draining
    assert events[-1] == 'release' and not mgr.jobs and st.snapshot_done is None


async def test_short_sessions_do_not_schedule_or_flush_and_failed_flush_does_not_save():
    mgr, st, info, events, gate = manager()
    info.est_prompt_tokens = 8191
    assert not await mgr.defer({},Response(events),st,info,0,lambda:None)
    assert not events and not mgr.jobs
    info.est_prompt_tokens = 8192
    with pytest.raises(ConnectionResetError):
        await mgr.defer({},Response(events,fail=True),st,info,0,lambda:None)
    assert not mgr.jobs and st.snapshot_done is None and 'save' not in events


async def test_cancelled_next_turn_does_not_cancel_current_writer():
    mgr, st, info, events, gate = manager()
    assert await mgr.defer({},Response(events),st,info,0,lambda:events.append('release'))
    waiting = asyncio.create_task(mgr.wait_for_session(info))
    await asyncio.sleep(0)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    assert st.snapshot_done is not None and not st.snapshot_done.cancelled()
    gate.set()
    await mgr.drain()
    assert events[-1] == 'release' and not mgr.jobs


async def test_other_inflight_client_prevents_new_background_save():
    mgr, st, info, events, gate = manager()
    st.inflight = 2  # current completed response owns one permit; another client still decodes
    assert not await mgr.defer({},Response(events),st,info,0,lambda:None)
    assert not mgr.jobs and not events
    st.inflight = 1
    assert await mgr.defer({},Response(events),st,info,0,lambda:None)
    gate.set()
    await mgr.drain()


async def test_legacy_dirty_save_not_inserted_ahead_of_client_after_enabling(setup_pair, tmp_path):
    p, a, b, source = await prepared(setup_pair, tmp_path)
    release(p, source)
    old = next(iter(p.app.sessions.entries.values()))
    info = RequestInfo.from_body({'model':'pool','messages':NEXT},p.app.cfg.settings)
    source.slot_dirty[0] = info
    before = sum(event[0] == 'save' for event in a.events)
    await p.app._flush_dirty(source,[0])
    assert not source.slot_dirty
    # t1628 coordinator decision: preserving dirty supersedes the old skip
    # policy. A client may wait for this save; it may not erase unpersisted KV.
    assert sum(event[0] == 'save' for event in a.events) == before + 1
    new = next(iter(p.app.sessions.entries.values()))
    assert new is not old
    assert (a.directory / new['file']).exists()


async def test_priority_survives_probe_gap_so_no_second_writer_leapfrogs_client():
    mgr, st, info, events, gate = manager()
    assert await mgr.defer({},Response(events),st,info,0,lambda:None)
    ticket = mgr.priority(info)
    waiting = asyncio.create_task(ticket.wait())
    gate.set()
    await waiting
    assert not mgr.jobs and mgr.waiters[st.cfg.name] == 1
    # The first writer ended, but this client still probes/routes before admission.
    assert not await mgr.defer({},Response(events),st,info,0,lambda:None)
    ticket.release()  # what successful Pool.acquire does, before forwarding
    assert await mgr.defer({},Response(events),st,info,0,lambda:None)
    await mgr.drain()


async def test_unrelated_model_does_not_wait_for_same_message_hash_on_ineligible_backend():
    mgr, st, info, events, gate = manager()
    info.model = '27b'
    assert await mgr.defer({},Response(events),st,info,0,lambda:None)
    mgr.owner.app.pool = SimpleNamespace(_affinity_lookup=lambda info:'backend',
                                         _eligible=lambda info,exclude:[])
    other = SimpleNamespace(sid=info.sid,model='35b',est_prompt_tokens=8192)
    ticket = mgr.priority(other)
    assert not ticket.jobs and not ticket.names
    await ticket.wait()
    ticket.release()
    assert st.snapshot_done is not None and not st.snapshot_done.done()
    gate.set()
    await mgr.drain()


async def test_waiting_request_prioritized_over_new_save():
    mgr, st, info, events, gate = manager()
    st.queued = 1
    assert not await mgr.defer({},Response(events),st,info,0,lambda:None)
    assert not events and not mgr.jobs
