"""Post-turn checkpoint save must outlive the request handler cancellation.

With aiohttp `handler_cancellation=True`, a client that closes the connection right
after the SSE `[DONE]`/EOF cancels the handler while `scheduler.complete_turn` is
saving the checkpoint.  The save is an independent tracked task: slot, permits and
inflight stay held until it finishes (or fails), and drain/shutdown awaits it.
"""
from __future__ import annotations

import asyncio

import aiohttp
import pytest

from pool_proxy import shutdown
from postsave_turn_support import PausedTransport, start_app

PROMPT = [{"role": "user", "content": "hello there " * 40}]


@pytest.fixture(autouse=True)
def _isolated_state(tmp_path, monkeypatch):
    monkeypatch.setenv("POOL_PROXY_STATE_DIR", str(tmp_path / "state"))


async def _stream_to_eof(url, session_id="s-postsave"):
    """Real HTTP SSE request; return after reading `[DONE]`/EOF (connection still open)."""
    body = {"model": "pool", "stream": True, "messages": PROMPT}
    client = aiohttp.ClientSession()
    resp = await client.post(url + "/v1/chat/completions", json=body,
                             headers={"x-session-id": session_id})
    data = await resp.read()
    return client, resp, data


async def _disconnect(client, resp):
    resp.close()
    await client.close()


async def _wait_until(predicate, timeout=2.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not reached")


async def test_turn_save_survives_real_disconnect_at_end_of_stream(tmp_path):
    app, runner, url, fake, tr = await start_app(tmp_path)
    try:
        client, resp, data = await _stream_to_eof(url)
        try:
            assert resp.status == 200 and b"[DONE]" in data
            await asyncio.wait_for(tr.started.wait(), 2)
            await _disconnect(client, resp)
            # Cancellation reached the handler, but the save task keeps running and
            # owns the slot/permits/inflight until it finishes.
            await asyncio.sleep(0.1)
            st = app.pool.states["a"]
            board = app.scheduler.boards["a"]
            assert tr.cancelled == 0
            assert tr.finished == 0
            assert st.inflight == 1 and st.sem._value == 0 and st.slot_busy == {0}
            assert board.inflight == 1 and board.slot_busy == {0}
            assert app.contention.postsaves.turn_tasks
            tr.gate.set()
            await asyncio.wait_for(app.contention.postsaves.drain(), 2)
            assert tr.finished == 1 and tr.cancelled == 0
            rec = app.scheduler.vault.get("s-postsave")
            assert rec is not None and rec.v4_snapshot is not None
            assert st.inflight == 0 and st.sem._value == 1 and not st.slot_busy
            assert board.inflight == 0 and not board.slot_busy
            assert not app.contention.postsaves.turn_tasks
        finally:
            tr.gate.set()
            if not client.closed:
                await _disconnect(client, resp)
    finally:
        tr.gate.set()
        await runner.cleanup()
        await fake.stop()


async def test_drain_waits_for_detached_turn_save(tmp_path):
    app, runner, url, fake, tr = await start_app(tmp_path)
    try:
        client, resp, data = await _stream_to_eof(url, "s-drain")
        try:
            assert b"[DONE]" in data
            await asyncio.wait_for(tr.started.wait(), 2)
            await _disconnect(client, resp)
            await _wait_until(lambda: len(app.contention.postsaves.turn_tasks) == 1)
            draining = asyncio.create_task(app.contention.postsaves.drain())
            await asyncio.sleep(0.1)
            assert not draining.done()
            assert app.pool.states["a"].inflight == 1
            tr.gate.set()
            await asyncio.wait_for(draining, 2)
            assert app.pool.states["a"].inflight == 0
            assert not app.contention.postsaves.turn_tasks
        finally:
            tr.gate.set()
            if not client.closed:
                await _disconnect(client, resp)
    finally:
        tr.gate.set()
        await runner.cleanup()
        await fake.stop()


async def test_turn_save_failure_still_releases_slot_permits_and_task(tmp_path):
    app, runner, url, fake, tr = await start_app(tmp_path)
    try:
        tr.fail = True
        client, resp, data = await _stream_to_eof(url, "s-fail")
        try:
            assert b"[DONE]" in data
            await asyncio.wait_for(tr.started.wait(), 2)
            await _disconnect(client, resp)
            await asyncio.sleep(0.1)
            st = app.pool.states["a"]
            assert st.inflight == 1 and st.sem._value == 0 and st.slot_busy == {0}
            tr.gate.set()
            await asyncio.wait_for(app.contention.postsaves.drain(), 2)
            assert tr.cancelled == 0
            assert st.inflight == 0 and st.sem._value == 1 and not st.slot_busy
            assert app.scheduler.boards["a"].inflight == 0
            assert not app.scheduler.boards["a"].slot_busy
            assert not app.contention.postsaves.turn_tasks
        finally:
            tr.gate.set()
            if not client.closed:
                await _disconnect(client, resp)
    finally:
        tr.gate.set()
        await runner.cleanup()
        await fake.stop()


async def test_complete_turn_exception_releases_owned_resources(tmp_path, monkeypatch):
    app, runner, url, fake, tr = await start_app(tmp_path)
    try:
        gate = asyncio.Event()
        entered = asyncio.Event()

        async def failing(lease, total_tokens):
            entered.set()
            await gate.wait()
            raise RuntimeError("complete_turn failed")

        monkeypatch.setattr(app.scheduler, "complete_turn", failing)
        client, resp, data = await _stream_to_eof(url, "s-raises")
        try:
            assert b"[DONE]" in data
            await asyncio.wait_for(entered.wait(), 2)
            await _disconnect(client, resp)
            await asyncio.sleep(0.1)
            st = app.pool.states["a"]
            assert st.inflight == 1 and st.sem._value == 0 and st.slot_busy == {0}
            gate.set()
            await asyncio.wait_for(app.contention.postsaves.drain(), 2)
            assert st.inflight == 0 and st.sem._value == 1 and not st.slot_busy
            assert app.scheduler.boards["a"].inflight == 0
            assert not app.contention.postsaves.turn_tasks
        finally:
            gate.set()
            if not client.closed:
                await _disconnect(client, resp)
    finally:
        tr.gate.set()
        await runner.cleanup()
        await fake.stop()


async def test_private_turn_never_saves_even_after_disconnect(tmp_path):
    app, runner, url, fake, tr = await start_app(tmp_path)
    try:
        body = {"model": "pool", "stream": True, "messages": PROMPT}
        client = aiohttp.ClientSession()
        resp = await client.post(url + "/v1/chat/completions", json=body,
                                 headers={"x-session-id": "s-private", "x-no-kv-persist": "1"})
        data = await resp.read()
        assert resp.status == 200 and b"[DONE]" in data
        await _disconnect(client, resp)
        await asyncio.sleep(0.1)
        assert tr.calls == 0 and not tr.started.is_set()
        assert app.contention.postsaves.turn_tasks == set()
        st = app.pool.states["a"]
        assert st.inflight == 0 and st.sem._value == 1 and not st.slot_busy
        rec = app.scheduler.vault.get("s-private")
        assert rec is None or rec.v4_snapshot is None
    finally:
        tr.gate.set()
        await runner.cleanup()
        await fake.stop()


async def test_mid_turn_abort_incomplete_response_still_does_not_save(tmp_path):
    app, runner, url, fake, tr = await start_app(tmp_path)
    fake.chunks = 100
    fake.delay = 5.0
    try:
        body = {"model": "pool", "stream": True, "messages": PROMPT}
        client = aiohttp.ClientSession()
        resp = await client.post(url + "/v1/chat/completions", json=body,
                                 headers={"x-session-id": "s-abort"})
        first = await resp.content.readany()
        assert first
        await _disconnect(client, resp)
        await asyncio.wait_for(fake.disconnected.wait(), 2)
        await _wait_until(lambda: app.pool.states["a"].inflight == 0)
        await asyncio.sleep(0.05)
        assert tr.calls == 0 and not tr.started.is_set()
        assert not app.contention.postsaves.turn_tasks
        rec = app.scheduler.vault.get("s-abort")
        assert rec is None or rec.v4_snapshot is None
        st = app.pool.states["a"]
        assert st.sem._value == 1 and not st.slot_busy
    finally:
        tr.gate.set()
        await runner.cleanup()
        await fake.stop()


async def test_repeated_detached_turn_saves_do_not_accumulate_tasks(tmp_path):
    app, runner, url, fake, tr = await start_app(tmp_path)
    try:
        for i in range(5):
            tr.started = asyncio.Event()
            tr.gate = asyncio.Event()
            client, resp, data = await _stream_to_eof(url, f"s-many-{i}")
            try:
                assert b"[DONE]" in data
                await asyncio.wait_for(tr.started.wait(), 2)
                await _disconnect(client, resp)
                await _wait_until(lambda: len(app.contention.postsaves.turn_tasks) == 1)
                tr.gate.set()
                await asyncio.wait_for(app.contention.postsaves.drain(), 2)
            finally:
                tr.gate.set()
                if not client.closed:
                    await _disconnect(client, resp)
            assert not app.contention.postsaves.turn_tasks
            assert not app.contention.postsaves.jobs
            assert app.pool.states["a"].inflight == 0
            assert app.pool.states["a"].sem._value == 1
        assert tr.finished == 5 and tr.cancelled == 0
        assert app.pool.states["a"].inflight == 0
        assert app.pool.states["a"].sem._value == 1
    finally:
        tr.gate.set()
        await runner.cleanup()
        await fake.stop()


async def test_shutdown_waits_for_detached_turn_save(tmp_path):
    app, runner, url, fake, tr = await start_app(tmp_path)
    try:
        client, resp, data = await _stream_to_eof(url, "s-shutdown")
        try:
            assert b"[DONE]" in data
            await asyncio.wait_for(tr.started.wait(), 2)
            await _disconnect(client, resp)
            await _wait_until(lambda: len(app.contention.postsaves.turn_tasks) == 1)
            stopping = asyncio.create_task(shutdown.stop(app))
            await asyncio.sleep(0.1)
            assert not stopping.done()
            assert app.pool.states["a"].inflight == 1
            tr.gate.set()
            await asyncio.wait_for(stopping, 2)
            assert app.pool.states["a"].inflight == 0
            assert app.scheduler.boards["a"].inflight == 0
            assert not app.contention.postsaves.turn_tasks
        finally:
            tr.gate.set()
            if not client.closed:
                await _disconnect(client, resp)
    finally:
        tr.gate.set()
        await runner.cleanup()
        await fake.stop()


async def test_next_turn_waits_for_detached_save_to_release_permit(tmp_path):
    app, runner, url, fake, tr = await start_app(tmp_path)
    try:
        client, resp, data = await _stream_to_eof(url, "s-wait-a")
        try:
            assert b"[DONE]" in data
            await asyncio.wait_for(tr.started.wait(), 2)
            await _disconnect(client, resp)
            await _wait_until(lambda: len(app.contention.postsaves.turn_tasks) == 1)
            before = len(fake.requests)
            second = asyncio.create_task(_stream_to_eof(url, "s-wait-b"))
            await asyncio.sleep(0.1)
            assert not second.done() and len(fake.requests) == before
            tr.gate.set()
            client2, resp2, data2 = await asyncio.wait_for(second, 3)
            try:
                assert b"[DONE]" in data2
            finally:
                await _disconnect(client2, resp2)
            await asyncio.wait_for(app.contention.postsaves.drain(), 2)
            assert tr.finished == 2 and tr.cancelled == 0
            assert app.pool.states["a"].inflight == 0 and app.pool.states["a"].sem._value == 1
        finally:
            tr.gate.set()
            if not client.closed:
                await _disconnect(client, resp)
    finally:
        tr.gate.set()
        await runner.cleanup()
        await fake.stop()
