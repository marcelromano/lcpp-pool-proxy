"""B1: dialeto Strata opt-in por backend no probe/tokenizacao (default OFF)."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
from aiohttp import web

from conftest import Fake
from pool_proxy import engine as eng
from pool_proxy.handoff import ColdHandoff
from pool_proxy.strata import token_count, token_ids
from pool_proxy.swap35 import CtlError, Swap35


class StrataTokFake(Fake):
    """Strata falsa: sem /apply-template nem input_tokens; /tokenize aceita messages."""

    def __init__(self, name="a", count=None, **kw):
        super().__init__(name, **kw)
        self.calls: list[tuple] = []
        self.native_count = count

    def extra_routes(self, app):
        app.router.add_get("/slots", self._slots)
        app.router.add_post("/tokenize", self._tokenize)
        app.router.add_post("/apply-template", self._missing)
        app.router.add_post("/v1/chat/completions/input_tokens", self._missing)

    async def _slots(self, request):
        return web.json_response([{"id": 0, "is_processing": False, "n_cached_tokens": 0,
                                   "n_prompt_tokens": 0}])

    async def _missing(self, request):
        self.calls.append(("404", request.path))
        return web.json_response({"error": {"message": "not found"}}, status=404)

    def _count(self, body):
        if self.native_count is not None:
            return self.native_count
        return sum(len(str(m.get("content", ""))) for m in body["messages"]) + 3

    async def _tokenize(self, request):
        body = await request.json()
        self.calls.append(("tokenize", request.path, body))
        if "messages" not in body:
            return web.json_response({"error": {"message": "messages required"}}, status=400)
        n = self._count(body)
        return web.json_response({"count": n, "tokens": list(range(n)), "max_model_len": 4096})


class LlamaTokFake(StrataTokFake):
    """llama.cpp falso: /apply-template + /tokenize(content) como o pool historico."""

    def extra_routes(self, app):
        app.router.add_get("/slots", self._slots)
        app.router.add_post("/apply-template", self._apply)
        app.router.add_post("/tokenize", self._tok_content)
        app.router.add_post("/v1/chat/completions/input_tokens", self._missing)

    async def _apply(self, request):
        body = await request.json()
        self.calls.append(("apply", body))
        prompt = "".join(str(m.get("content", "")) for m in body["messages"])
        return web.json_response({"prompt": prompt})

    async def _tok_content(self, request):
        body = await request.json()
        self.calls.append(("tokenize", request.path, body))
        if not isinstance(body.get("content"), str):
            return web.json_response({"error": {"message": "content required"}}, status=400)
        ids = [ord(c) for c in body["content"]]
        return web.json_response({"ids": ids, "tokens": ids, "prefix_hash_block": 256})


def _msgs(text="hello"):
    return [{"role": "user", "content": text}]


def test_token_count_e_ids():
    assert token_count({"count": 7, "tokens": [1, 2]}) == 7
    assert token_count({"tokens": [1, 2, 3]}) == 3
    assert token_count({"ids": [4, 5]}) == 2
    assert token_count({"count": True, "tokens": []}) == 0
    assert token_count(None) == 0
    assert token_ids({"tokens": [1, 2, 3]}) == [1, 2, 3]
    assert token_ids({"ids": [4, 5]}) == [4, 5]
    assert token_ids({"tokens": [1, "x"]}) is None
    assert token_ids({}) is None


async def test_probe_usa_tokenize_nativo_no_strata(env):
    a = StrataTokFake("a")
    p = await env([a], [{"strata_dialect": True}], probe_slots_ttl_s=0)
    res = await p.app.probe.analyze([p.app.pool.states["a"]], {"messages": _msgs("hello")})
    assert res.prompt_tokens == len("hello") + 3
    native = [c for c in a.calls if c[0] == "tokenize"]
    assert len(native) == 1 and native[0][1] == "/tokenize"
    assert native[0][2]["messages"] == _msgs("hello")
    assert any(c == ("404", "/apply-template") for c in a.calls)


async def test_probe_default_off_nao_usa_nativo(env):
    a = StrataTokFake("a")
    p = await env([a], [{}], probe_slots_ttl_s=0)
    res = await p.app.probe.analyze([p.app.pool.states["a"]], {"messages": _msgs("hello")})
    assert res.prompt_tokens is None
    assert not [c for c in a.calls if c[0] == "tokenize"]
    assert any(c == ("404", "/apply-template") for c in a.calls)


async def test_probe_llama_continua_apply_template_mesmo_com_flag(env):
    a = LlamaTokFake("a")
    p = await env([a], [{"strata_dialect": True}], probe_slots_ttl_s=0)
    res = await p.app.probe.analyze([p.app.pool.states["a"]], {"messages": _msgs("abc")})
    assert res.prompt_tokens == 3
    native = [c for c in a.calls if c[0] == "tokenize"]
    assert len(native) == 1 and native[0][1] == "/tokenize"
    assert native[0][2]["content"] == "abc"          # caminho llama historico
    assert any(c[0] == "apply" for c in a.calls)


async def test_handoff_tokens_usa_nativo_quando_apply_template_404():
    a = StrataTokFake("a")
    await a.start()
    session = aiohttp.ClientSession()
    try:
        ch = object.__new__(ColdHandoff)
        ch.app = SimpleNamespace(engine=eng.EngineClient(lambda: session))
        ch.s = SimpleNamespace(handoff_timeout_s=2.0)
        ch.model_of = lambda st: None
        st = SimpleNamespace(cfg=SimpleNamespace(name="a", url=a.url, key_env="",
                                                 strata_dialect=True))
        tokens = await ch.tokens(st, {"messages": _msgs("hi")})
        assert tokens == list(range(len("hi") + 3))
    finally:
        await session.close()
        await a.stop()


async def test_swap35_tokens_usa_nativo_quando_apply_template_404():
    obj = object.__new__(Swap35)
    obj.s = SimpleNamespace(source="src", target="dst", router_model="m", tokens_timeout_s=2.0)
    obj.app = SimpleNamespace(
        pool=SimpleNamespace(states={"src": SimpleNamespace(
            cfg=SimpleNamespace(strata_dialect=True))}), modes={})
    calls = []

    async def engine(method, path, body=None, timeout=None):
        calls.append((path, body))
        if path == "/apply-template":
            raise CtlError("HTTP 404", status=404)
        assert path == "/tokenize"
        return {"count": 3, "tokens": [7, 8, 9]}

    obj.ctl = SimpleNamespace(engine=AsyncMock(side_effect=engine))
    tokens = await obj._tokens({"model": "x", "messages": _msgs("hi")}, source=True)
    assert tokens == [7, 8, 9]
    assert calls[0][0] == "/apply-template"
    assert calls[1][0] == "/tokenize" and calls[1][1]["messages"] == _msgs("hi")
