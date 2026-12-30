"""B4: prefill.completion_path opt-in `/v1/completions` (default `/completion` OFF)."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
import pytest
from aiohttp import web

from conftest import Fake
from pool_proxy import config as cfgmod
from pool_proxy import engine as eng
from pool_proxy.handoff import ColdHandoff
from pool_proxy.strata import prefill_path_for, prefill_request


class PrefillFake(Fake):
    """Engine falsa que registra o caminho/corpo do prefill."""

    def __init__(self, name="a", **kw):
        super().__init__(name, **kw)
        self.prefill_calls: list[tuple] = []

    def extra_routes(self, app):
        app.router.add_post("/completion", self._complete)
        app.router.add_post("/v1/completions", self._complete)

    async def _complete(self, request):
        body = await request.json()
        self.prefill_calls.append((request.path, body))
        return web.json_response({"content": ""})


def test_prefill_request_mapeia_corpo_por_caminho():
    assert prefill_request("/completion", [1, 2], 0) == (
        "/completion", {"prompt": [1, 2], "n_predict": 0, "cache_prompt": True, "id_slot": 0})
    assert prefill_request("/v1/completions", [1, 2], 3) == (
        "/v1/completions", {"prompt": [1, 2], "max_tokens": 0, "cache_prompt": True, "id_slot": 3})


async def test_engine_client_completion_respeita_path():
    fake = PrefillFake("a")
    await fake.start()
    session = aiohttp.ClientSession()
    try:
        client = eng.EngineClient(lambda: session)
        target = eng.Target(url=fake.url)
        await client.completion(target, {"prompt": [1], "max_tokens": 0, "cache_prompt": True,
                                         "id_slot": 0}, path="/v1/completions")
        await client.completion(target, {"prompt": [2], "n_predict": 0, "cache_prompt": True,
                                         "id_slot": 1})
        assert [p for p, _ in fake.prefill_calls] == ["/v1/completions", "/completion"]
        assert fake.prefill_calls[0][1]["max_tokens"] == 0
        assert fake.prefill_calls[1][1]["n_predict"] == 0
    finally:
        await session.close()
        await fake.stop()


@pytest.mark.parametrize("path,expected_body", [
    ("/v1/completions", {"prompt": [11, 12], "max_tokens": 0, "cache_prompt": True, "id_slot": 2}),
    ("/completion", {"prompt": [11, 12], "n_predict": 0, "cache_prompt": True, "id_slot": 2}),
])
async def test_handoff_source_leg_usa_prefill_por_backend(path, expected_body):
    fake = PrefillFake("a")
    await fake.start()
    session = aiohttp.ClientSession()
    try:
        client = eng.EngineClient(lambda: session)
        ch = object.__new__(ColdHandoff)
        ch.app = SimpleNamespace(engine=client, _flush_dirty=AsyncMock(), kv_privacy=None)
        ch.s = SimpleNamespace(handoff_timeout_s=2.0)
        ch.model_of = lambda st: None
        saved_calls = []

        async def req(st, method, op_path, body=None, timeout=None, metadata=None):
            saved_calls.append((op_path, body))
            return {"n_saved": 2, "n_written": 128}

        ch.req = req
        source = SimpleNamespace(cfg=SimpleNamespace(name="src", url=fake.url, key_env="",
                                                    prefill_completion_path=path))
        written = await ch._source_leg_run(source, "f.bin", [11, 12], 2)
        assert written == 128
        assert fake.prefill_calls == [(path, expected_body)]
        assert saved_calls == [("/slots/2?action=save", {"filename": "f.bin"})]
    finally:
        await session.close()
        await fake.stop()


def test_swap35_prefill_path_por_backend_e_validacao():
    def app_with(path):
        return SimpleNamespace(pool=SimpleNamespace(states={
            "a": SimpleNamespace(cfg=SimpleNamespace(prefill_completion_path=path))}))

    assert prefill_path_for(app_with("/v1/completions"), "a") == "/v1/completions"
    assert prefill_path_for(app_with("/completion"), "a") == "/completion"
    assert prefill_path_for(SimpleNamespace(pool=None), "a") == "/completion"

    good = cfgmod.from_dict({"backends": [
        {"name": "a", "url": "http://x", "prefill_completion_path": "/v1/completions"},
        {"name": "b", "url": "http://y"}]})
    assert good.backends[0].prefill_completion_path == "/v1/completions"
    assert good.backends[1].prefill_completion_path == "/completion"
    with pytest.raises(ValueError):
        cfgmod.from_dict({"backends": [{"name": "a", "url": "http://x",
                                        "prefill_completion_path": "/v1/completion"}]})
