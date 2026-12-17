from dataclasses import replace

import pytest

from test_f864_plan import fixture


@pytest.mark.asyncio
@pytest.mark.parametrize("cycles,error,http", [
    (1, "ack", False), (1, None, False), (5, None, False),
    (1, "ack", True), (1, "drain", True), (1, "redirect", True), (1, None, True), (5, None, True),
])
async def test_launcher_exports_matrix_and_closes_both_windows(cycles, error, http, monkeypatch):
    from types import SimpleNamespace
    from pool_proxy.f864_launch import run_trial
    from pool_proxy.f864_switch import HOME

    scheduler, park, clock, profile, queues, _ = fixture()
    scheduler.units_cfg.mode_fail_backoff_s = 2.5
    clock.t += 5
    mix = scheduler.units_cfg.modes["S-MIX"]
    scheduler.units_cfg.modes["S-Q4"] = replace(mix, placements=[
        replace(p, product="qwen4", backend=b) for p, b in zip(
            mix.placements, ("rtx3090-q4", "amd-block-q4"))])
    scheduler.on_demand = SimpleNamespace(for_product=lambda product: profile, note_switch=profile.note_switch)
    actions, launches, closes, waits = [], [], [], []
    for source in HOME:
        queues[source].update(tickets=[], retention=None)

    async def fetch(unit):
        return queues[unit]

    async def drain(backend, timeout):
        return error != "drain"

    async def stop(backend, *, actuation):
        await actuation("stop", backend)

    async def activate(backend, model, *, actuation):
        await actuation("start", backend)

    async def probe(target, scope):
        assert not error and target == scheduler.setup
        clock.t += 1

    class Transport:
        async def launch(self, source, nonce, seconds):
            assert seconds == (2400 if cycles == 1 else 5400)
            launches.append(source)
            ticket = f"sample-{source}-f864-{nonce}"
            queues[source].update(tickets=[{"id": ticket, "pid": 42, "state": "running"}],
                                  retention={"id": ticket, "state": "retained"})

            async def wait():
                assert source in closes
                waits.append(source)
                owner.returncode = 0
                return 0

            owner = SimpleNamespace(wait=wait, returncode=None)
            return owner

        async def snapshot(self, source, ticket):
            return ticket + ":42:7"

        async def action(self, source, action, identity, unit):
            actions.append((source, action, unit))
            if error == "ack":
                raise ConnectionError("ACK lost after action")
            return {"ok": True, "identity": identity}

        async def close(self, source, identity):
            closes.append(source)
            queues[source].update(tickets=[], retention=None)

        async def recovery(self, source, identity):
            assert source in waits
            return {"identity": identity, "unit": HOME[source], "healthy": True}

    scheduler.gpu_windows.fetch = fetch
    park.drain = drain
    park.deactivate = stop
    park.activate = activate
    if http:
        import aiohttp
        from aiohttp import web
        from aiohttp.test_utils import TestServer
        from pool_proxy import f864_launch
        from pool_proxy.engine import EngineClient
        from pool_proxy.http.setup import SetupMixin

        requested = []
        redirected = []

        async def fake_engine(request):
            assert request.headers["Authorization"] == "Bearer engine-only"
            assert request.headers["Accept"] == "text/event-stream"
            body = await request.json()
            assert body["cache_prompt"] is False and body["stream"] is True
            assert body["model"] == scheduler.setup
            requested.append(body["model"])
            if error == "redirect":
                raise web.HTTPTemporaryRedirect("/redirected")
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n')
            clock.t += 1
            await response.write(b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n')
            return response

        async def redirect_target(request):
            redirected.append(request.headers.get("Authorization"))
            return web.Response()

        upstream = web.Application()
        upstream.router.add_post("/v1/chat/completions", fake_engine)
        upstream.router.add_post("/redirected", redirect_target)
        monkeypatch.setattr(f864_launch, "RestrictedSSH", lambda sched: Transport())
        monkeypatch.setenv("POOL_SETUP_KEY", "setup-only")
        monkeypatch.setenv("FAKE_ENGINE_KEY", "engine-only")
        async with TestServer(upstream) as engine, aiohttp.ClientSession() as session:
            controller = SetupMixin()
            controller.scheduler = scheduler
            controller.session = session
            controller.engine = EngineClient(lambda: controller.session)
            controller.pool = SimpleNamespace(states={})
            for mode, backend in (("S-MIX", "amd-block-35b"), ("S-Q4", "amd-block-q4")):
                scheduler.units_cfg.modes[mode] = replace(scheduler.units_cfg.modes[mode], placements=[
                    replace(p, model=mode) if p.backend == backend else p
                    for p in scheduler.units_cfg.modes[mode].placements
                ])
                controller.pool.states[backend] = SimpleNamespace(cfg=SimpleNamespace(
                    key_env="FAKE_ENGINE_KEY", url=str(engine.make_url("/")), name=backend))
            pool = web.Application()
            pool.router.add_post("/pool/setup", controller.setup_ep)
            async with TestServer(pool) as server:
                url = server.make_url("/pool/setup")
                headers = {"X-Pool-Operation": "f864", "Authorization": "Bearer f864-only"}
                monkeypatch.delenv("POOL_F864_KEY", raising=False)
                async with session.post(url, headers=headers, json={"f864_cycles": cycles}) as reply:
                    assert reply.status == 401
                monkeypatch.setenv("POOL_F864_KEY", "f864-only")
                async with session.post(url, headers={**headers, "Authorization": "Bearer setup-only"},
                                        json={"f864_cycles": cycles}) as reply:
                    assert reply.status == 401
                async with session.post(url, headers=headers, json={"f864_cycles": True}) as reply:
                    assert reply.status == 400
                assert not launches and not requested
                async with session.post(url, headers=headers, json={"f864_cycles": cycles}) as reply:
                    assert reply.status == (503 if error else 200)
                    result = await reply.json()
        assert not redirected
        expected = ["S-Q4"] if error == "redirect" else [] if error else ["S-Q4", "S-MIX"] * cycles
        assert requested == expected
        assert set(result["identities"]) == set(HOME)
    else:
        result = await run_trial(scheduler, probe, cycles=cycles, transport=Transport())
    assert launches == waits == list(HOME)
    assert sorted(closes) == sorted(HOME)
    assert result["closed_verified"] is True
    if error == "ack":
        assert actions == [("u-rx", "stop", "u-hip-35b")]
        assert result["error"] == "SetupSwitchRefused"
        assert result["matrix"][0]["refusal_reason"] == "cooperative_recovery_required"
        assert result["matrix"][0]["http_status"] == 503
        assert result["matrix"][0]["retry_after_s"] is None
        assert len(result["matrix"]) == 1
        assert result["matrix"][0]["target"] == "S-Q4"
        assert result["matrix"][0]["ttft_s"] is None
    elif error == "drain":
        assert not actions
        assert result["matrix"][0]["refusal_reason"] == "drain_failed"
        assert result["matrix"][0]["http_status"] == 503
        assert result["matrix"][0]["retry_after_s"] == 3
    elif error == "redirect":
        assert result["matrix"][0]["http_status"] == 307
        assert result["matrix"][0]["ttft_s"] is None
    else:
        assert result["error"] is None
        assert scheduler.setup == "S-MIX"
        assert [leg["target"] for leg in result["matrix"]] == ["S-Q4", "S-MIX"] * cycles
        assert all(leg["error"] is None and leg["ttft_s"] == 1 for leg in result["matrix"])


def test_f864_requires_the_real_loopback_peer_even_with_a_valid_key(monkeypatch):
    from types import SimpleNamespace
    from pool_proxy.http.f864 import authorized

    monkeypatch.setenv("POOL_F864_KEY", "f864-only")
    request = SimpleNamespace(headers={"Authorization": "Bearer f864-only",
                                       "X-Forwarded-For": "127.0.0.1"},
                              transport=SimpleNamespace(get_extra_info=lambda name: ("192.0.2.1", 55555)))
    assert not authorized(request)


@pytest.mark.asyncio
@pytest.mark.parametrize("authenticated,term_works", [(False, True), (True, False)])
async def test_partial_launch_or_close_timeout_reaps_the_local_ssh(monkeypatch, authenticated, term_works):
    from types import SimpleNamespace
    from pool_proxy import f864_launch

    events = []

    class Owner:
        returncode = None

        async def wait(self):
            events.append("wait")
            if self.returncode is None:
                # Deterministic deadline: no real timeout sleeps.
                raise TimeoutError
            return self.returncode

        def terminate(self):
            events.append("terminate")
            if term_works:
                self.returncode = -15

        def kill(self):
            events.append("kill")
            self.returncode = -9

    async def close(*args):
        events.append("close")
        raise ConnectionError("close ACK lost")

    owner = Owner()
    identities = {"u-3090": "sample:42:7"} if authenticated else {}
    assert not await f864_launch.finish_owners(SimpleNamespace(close=close), identities, {"u-3090": owner})
    assert events[:2] == (["close", "wait"] if authenticated else ["wait", "terminate"])
    assert events.count("terminate") == 1
    assert events.count("kill") == (0 if term_works else 1)
    assert events[-1] == "wait" and owner.returncode is not None
