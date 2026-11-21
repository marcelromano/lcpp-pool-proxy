import asyncio

import pytest

from test_handoff import setup_pair  # noqa: F401 - production HTTP slot-operation fixture
from pool_proxy.router import RequestInfo


MESSAGES = [{"role": "system", "content": "unique session"},
            {"role": "user", "content": "x" * 40000}]
NEXT = MESSAGES + [{"role": "assistant", "content": "answer"},
                   {"role": "user", "content": "next turn"}]


async def prepared(setup_pair, tmp_path, np=1):
    p, a, b = await setup_pair(np=np)
    s = p.app.cfg.settings
    s.handoff_enabled = False
    s.low_session = True
    s.low_session_save_from = ["3090", "mi50"]
    s.low_session_min_tokens = 8192
    s.low_session_min_free_bytes = 0
    s.contention_handoff = True
    s.contention_disable_file = str(tmp_path / "off")
    for engine in (a, b):
        engine.tokens = list(range(10000))
        engine.prefilled = engine.tokens
    assert (await p.chat(MESSAGES))[0:3] == (200, "3090", "long_cold")
    await p.app.contention.postsaves.drain()
    assert len(p.app.sessions.entries) == 1
    source = p.app.pool.states["3090"]
    for _ in range(np):
        await source.sem.acquire()
        source.inflight += 1
    return p, a, b, source


def release(p, source):
    for _ in range(source.cfg.np):
        p.app.pool.release(source, None)


async def test_contention_handoff_trigger(setup_pair, tmp_path):
    p, a, b, source = await prepared(setup_pair, tmp_path)
    try:
        status, backend, reason, _ = await p.chat(NEXT)
        assert (status, backend, reason) == (200, "mi50", "contention_handoff")
        assert any(event[0] == "restore" for event in b.events)
        payload = b.requests[-1]["body"]
        assert payload["messages"] == NEXT
        assert payload["id_slot"] == 0 and payload["cache_prompt"] is True
        assert not any(event[0] == "prefill" for event in b.events)
        assert source.inflight == source.cfg.np  # no access to occupied source
        await p.app.contention.postsaves.drain()
        assert p.app.pool.states["mi50"].inflight == 0
    finally:
        release(p, source)


async def test_contention_handoff_fallback_on_corrupt_file(setup_pair, tmp_path):
    p, a, b, source = await prepared(setup_pair, tmp_path)
    entry = next(iter(p.app.sessions.entries.values()))
    (a.directory / entry["file"]).write_bytes(b"corrupt")
    # Terminal engine rejection, not an ambiguous timeout. No leaked permit.
    b.fail = "restore"
    p.app.cfg.settings.affinity_max_wait_s = 0
    p.app.cfg.settings.spill_after_s = 0
    try:
        result = await p.chat(NEXT)
        assert result[0:2] == (200, "mi50")
        assert result[2] != "contention_handoff"
        assert p.app.metrics.handoffs["contention_fallback"] == 1
        await p.app.contention.postsaves.drain()
        assert not p.app.pool.states["mi50"].handoff_busy
        assert p.app.pool.states["mi50"].inflight == 0
    finally:
        release(p, source)


async def test_session_file_lost_after_indexing_skips_restore_without_terminal_failure(setup_pair, tmp_path):
    p, a, b, source = await prepared(setup_pair, tmp_path)
    e = next(iter(p.app.sessions.entries.values()))
    (a.directory / e['file']).unlink()  # tmpfs loss after an earlier completed save
    info = RequestInfo.from_body({'model': 'pool', 'messages': NEXT}, p.app.cfg.settings)
    try:
        assert not await p.app.sessions.restore_into(p.app.pool.states['mi50'], e, 0)
        assert p.app.sessions.lookup(info) is None
        assert not any(event[0] == 'restore' for event in b.events)
        assert not p.app.cold_handoff.operations_for(source).published_entries()
    finally:
        release(p, source)


async def test_contention_decode_error_before_response_falls_back(setup_pair, tmp_path):
    p, a, b, source = await prepared(setup_pair, tmp_path)
    b.fail = "decode"
    body = {"model": "pool", "messages": NEXT}
    info = RequestInfo.from_body(body, p.app.cfg.settings)
    try:
        assert await p.app.contention.attempt({}, b"", body, info) is None
        assert p.app.pool._affinity_lookup(info) == "3090"
        assert p.app.pool.states["mi50"].inflight == 0
        assert p.app.metrics.handoffs["contention_fallback"] == 1
    finally:
        release(p, source)


async def test_contention_affinity_updated(setup_pair, tmp_path):
    p, a, b, source = await prepared(setup_pair, tmp_path)
    try:
        assert (await p.chat(NEXT))[2] == "contention_handoff"
        before = sum(event[0] == "restore" for event in b.events)
        following = NEXT + [{"role": "assistant", "content": "second"},
                            {"role": "user", "content": "third"}]
        assert (await p.chat(following))[0:3] == (200, "mi50", "affinity")
        assert sum(event[0] == "restore" for event in b.events) == before
        info = RequestInfo.from_body({"model": "pool", "messages": following}, p.app.cfg.settings)
        assert p.app.pool._affinity_lookup(info) == "mi50"
    finally:
        release(p, source)


@pytest.mark.parametrize("condition", ["off", "missing", "short", "target_busy", "source_not_full"])
async def test_contention_no_trigger(setup_pair, tmp_path, condition):
    p, a, b, source = await prepared(setup_pair, tmp_path)
    target = p.app.pool.states["mi50"]
    info = RequestInfo.from_body({"model": "pool", "messages": NEXT}, p.app.cfg.settings)
    if condition == "off":
        (tmp_path / "off").touch()
    elif condition == "missing":
        p.app.sessions.entries.clear()
    elif condition == "short":
        info.est_prompt_tokens = 8191
    elif condition == "target_busy":
        target.inflight = 1
    else:
        release(p, source)
    try:
        assert await p.app.contention.attempt({}, b"", {"model": "pool", "messages": NEXT}, info) is None
        assert not any(event[0] == "restore" for event in b.events)
    finally:
        target.inflight = 0
        if condition != "source_not_full":
            release(p, source)


async def test_snapshot_each_turn_and_lru_real_sidecars(setup_pair, tmp_path):
    p, a, b, source = await prepared(setup_pair, tmp_path)
    release(p, source)
    old = next(iter(p.app.sessions.entries.values()))
    assert old["size"] == 14  # main file + .dft + .ckpt
    assert (await p.chat(NEXT))[0] == 200
    await p.app.contention.postsaves.drain()
    new = next(iter(p.app.sessions.entries.values()))
    assert new["file"] != old["file"]
    assert not (a.directory / old["file"]).exists()
    p.app.cfg.settings.low_session_max_bytes = 1
    p.app.sessions._gc()
    assert not p.app.sessions.entries
    assert not list(a.directory.glob("sess-*"))


async def test_contention_reserves_np2_and_releases(setup_pair, tmp_path):
    p, a, b, source = await prepared(setup_pair, tmp_path, np=2)
    try:
        assert (await p.chat(NEXT))[2] == "contention_handoff"
        await p.app.contention.postsaves.drain()
        target = p.app.pool.states["mi50"]
        assert target.inflight == 0 and target.sem._value == 2
    finally:
        release(p, source)


async def test_snapshot_failure_does_not_fail_turn(setup_pair, tmp_path):
    p, a, b, source = await prepared(setup_pair, tmp_path)
    release(p, source)
    a.fail = "save"
    assert (await p.chat(NEXT))[0] == 200
    await p.app.contention.postsaves.drain()
    assert source.inflight == 0 and not source.slot_busy


async def test_concurrent_contention_only_one_restore(setup_pair, tmp_path, monkeypatch):
    p, a, b, source = await prepared(setup_pair, tmp_path)
    started, resume = asyncio.Event(), asyncio.Event()
    original = p.app.sessions.restore_into

    async def paused(*args):
        started.set()
        await resume.wait()
        return await original(*args)

    monkeypatch.setattr(p.app.sessions, "restore_into", paused)
    first = asyncio.create_task(p.chat(NEXT))
    try:
        await asyncio.wait_for(started.wait(), 2)
        info = RequestInfo.from_body({"model": "pool", "messages": NEXT}, p.app.cfg.settings)
        assert await p.app.contention.attempt({}, b"", {"messages": NEXT}, info) is None
        resume.set()
        assert (await first)[2] == "contention_handoff"
        assert sum(event[0] == "restore" for event in b.events) == 1
    finally:
        resume.set()
        await first
        release(p, source)


async def test_cancelled_unknown_writer_keeps_permits_and_snapshot_pin_safe(setup_pair, tmp_path, monkeypatch):
    p, a, b, source = await prepared(setup_pair, tmp_path)
    target = p.app.pool.states["mi50"]
    started = asyncio.Event()
    client = p.app.cold_handoff.operations_for(target)

    async def unknown_writer(st, entry, slot):
        client._record(b.engine_epoch, 1, "restore", slot, entry["file"],
                       {"filename": entry["file"]}, engine_owner="pool-proxy")
        started.set()
        await asyncio.Future()

    monkeypatch.setattr(p.app.sessions, "restore_into", unknown_writer)
    body = {"model": "pool", "messages": NEXT}
    info = RequestInfo.from_body(body, p.app.cfg.settings)
    task = asyncio.create_task(p.app.contention.attempt({}, b"", body, info))
    try:
        await asyncio.wait_for(started.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert target.inflight == target.cfg.np
        assert target.sem._value == 0
        assert target.handoff_busy and target.operation_blocked
        assert target not in p.app.pool._eligible(info, set())
        assert len(p.app.cold_handoff._quarantined_holds) == 1
        assert next(iter(p.app.sessions.entries.values()))["pins"] == 0
    finally:
        release(p, source)


async def test_contention_mode_lease_held_through_snapshot(setup_pair, tmp_path, monkeypatch):
    p, a, b, source = await prepared(setup_pair, tmp_path)
    target = p.app.pool.states["mi50"]
    from types import SimpleNamespace
    released = []
    lease = SimpleNamespace(release=lambda: released.append(True))
    called = []

    async def acquire(model, timeout):
        called.append((model, timeout))
        return lease

    target.modes = SimpleNamespace(resolve=lambda model: model, switching=None,
                                   acquire_for_handoff=acquire)
    original = p.app.contention.save

    async def checked_save(*args):
        assert not released
        return await original(*args)

    monkeypatch.setattr(p.app.contention, "save", checked_save)
    try:
        assert (await p.chat(NEXT))[2] == "contention_handoff"
        assert called == [("pool", p.app.cfg.settings.handoff_timeout_s)]
        await p.app.contention.postsaves.drain()
        assert released == [True]
    finally:
        target.modes = None
        release(p, source)


async def test_foreground_snapshot_survives_client_cancellation(setup_pair, tmp_path, monkeypatch):
    p, a, b, source = await prepared(setup_pair, tmp_path)
    release(p, source)
    started, resume = asyncio.Event(), asyncio.Event()
    original = p.app.contention.save

    async def paused_save(*args):
        started.set()
        await resume.wait()
        await original(*args)

    monkeypatch.setattr(p.app.contention, "save", paused_save)
    task = asyncio.create_task(p.chat(NEXT))
    await asyncio.wait_for(started.wait(), 2)
    # The JSON response is already complete although the snapshot is paused.
    assert (await asyncio.wait_for(task, 1))[0] == 200
    await p.http.close()
    assert source.inflight == 1 and source.sem._value == 0
    resume.set()
    await p.app.contention.postsaves.drain()
    assert source.inflight == 0 and not source.slot_busy


async def test_runtime_disable_stops_new_saves(setup_pair, tmp_path):
    p, a, b, source = await prepared(setup_pair, tmp_path)
    release(p, source)
    before = sum(event[0] == "save" for event in a.events)
    (tmp_path / "off").touch()
    assert (await p.chat(NEXT))[0] == 200
    assert sum(event[0] == "save" for event in a.events) == before
