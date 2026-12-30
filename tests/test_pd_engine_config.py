"""S2: cliente engine `/pd`, bloco `settings.pd` (default off) e rotas negativas."""
from __future__ import annotations

import asyncio

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from conftest import make_cfg
from pool_proxy import engine as eng
from pool_proxy.app import App
from pool_proxy.config import validate as cfgvalidate
from pool_proxy.pd_policy import corpo_post


def _cfg(backends, **settings):
    return make_cfg(backends, **settings)


async def _client(server_url):
    session = aiohttp.ClientSession()
    st = _cfg([{"name": "a", "url": server_url}]).backends[0]
    from pool_proxy.routing.pool import Pool
    state = Pool(_cfg([{"name": "a", "url": server_url}])).states["a"]
    return session, state, eng.EngineClient(lambda: session, timeouts=eng.Timeouts(pd=0.2))


@pytest.fixture
async def pd_stub():
    """Engine falsa minima com `/pd` contando chamadas e configurando respostas."""
    state = {
        "status": 200,
        "body": {
            "effective_prompt_cap": 256, "boot_id": "b1", "n_decoding": 2,
            "n_prompting": 1, "oldest_prompt_wait_ms": 0.0,
            "itl_p50_ms": 40.0, "itl_p99_ms": 90.0, "itl_samples": 8,
            "itl_window_ms": 1000.0,
        },
        "delay": 0.0,
        "raw": None,
        "calls": [],
    }

    async def pd_handler(request):
        body = await request.read()
        state["calls"].append({
            "method": request.method, "path": request.path,
            "query": dict(request.query), "headers": dict(request.headers),
            "body": body,
        })
        if state["delay"]:
            await asyncio.sleep(state["delay"])
        if state["raw"] is not None:
            return web.Response(status=state["status"], body=state["raw"],
                                content_type="application/json")
        if state["status"] == 204:
            return web.Response(status=204)
        return web.json_response(state["body"], status=state["status"])

    app = web.Application()
    app.router.add_get("/pd", pd_handler)
    app.router.add_post("/pd", pd_handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
    try:
        yield url, state
    finally:
        await runner.cleanup()


async def test_pd_get_usa_cliente_unico_auth_e_parse_maybe(pd_stub, monkeypatch):
    url, state = pd_stub
    session, st, client = await _client(url)
    try:
        st.cfg.key_env = "PD_TEST_KEY"
        monkeypatch.setenv("PD_TEST_KEY", "secret-x")
        reply = await client.pd_get(client.target(st))
        assert reply.status == 200 and reply.ok
        assert reply.data["boot_id"] == "b1"
        call = state["calls"][-1]
        assert (call["method"], call["path"]) == ("GET", "/pd")
        assert call["headers"]["Authorization"] == "Bearer secret-x"
        # 501 e corpo invalido nao levantam excecao no cliente (quem decide e' o laco)
        state["status"] = 501
        reply = await client.pd_get(client.target(st))
        assert reply.status == 501 and not reply.ok
        state["status"] = 200
        state["raw"] = b"nao-json"
        reply = await client.pd_get(client.target(st))
        assert reply.status == 200 and reply.data is None and reply.text == "nao-json"
    finally:
        await session.close()


async def test_pd_post_envia_corpo_exato_e_aceita_204(pd_stub):
    url, state = pd_stub
    session, st, client = await _client(url)
    try:
        state["status"] = 204
        body = corpo_post(128)
        assert type(body["share"]) is int
        reply = await client.pd_post(client.target(st), body)
        assert reply.status == 204 and reply.ok
        call = state["calls"][-1]
        assert (call["method"], call["path"]) == ("POST", "/pd")
        assert call["body"].decode() == '{"mode": "static", "share": 0, "max_prompt_tok": 128}'
        state["status"] = 400
        reply = await client.pd_post(client.target(st), corpo_post(0))
        assert reply.status == 400 and not reply.ok
    finally:
        await session.close()


async def test_pd_timeout_e_classificado_sem_derrubar_sessao(pd_stub):
    url, state = pd_stub
    session, st, client = await _client(url)
    try:
        state["delay"] = 0.5
        with pytest.raises(eng.EngineFail) as exc:
            await client.pd_get(client.target(st), timeout=0.05)
        assert exc.value.kind == "timeout" and exc.value.transient
    finally:
        await session.close()


def test_settings_pd_default_desligado():
    cfg = cfgvalidate.from_dict({"backends": [{"name": "a", "url": "http://x"}]})
    pd = cfg.settings.pd
    assert pd.enabled is False
    assert pd.tick_s == 1.0 and pd.timeout_s == 0.8 and pd.recheck_s == 300.0
    assert pd.max_prompt_tok == 0 and pd.limites == {} and pd.lote_models == {}
    assert pd.share == {}
    assert pd.kill_file.endswith("pd.disabled")


@pytest.mark.parametrize("settings", [
    {"pd": {"enabled": "sim"}},
    {"pd": {"tick_s": 0}},
    {"pd": {"tick_s": True}},
    {"pd": {"timeout_s": -1}},
    {"pd": {"recheck_s": -0.1}},
    {"pd": {"max_prompt_tok": -1}},
    {"pd": {"max_prompt_tok": True}},
    {"pd": {"kill_file": ""}},
    {"pd": {"chave_nova": 1}},
    {"pd": {"limites": {"nao_existe": {"n_batch": 2048, "n_ubatch": 512}}}},
    {"pd": {"limites": {"a": {"n_batch": 512, "n_ubatch": 1024}}}},
    {"pd": {"limites": {"a": {"n_batch": 512, "n_ubatch": 0}}}},
    {"pd": {"limites": {"a": {"n_batch": 512, "n_ubatch": 512, "x": 1}}}},
    {"pd": {"limites": {"a": {"n_batch": -1, "n_ubatch": 1}}}},
    {"pd": {"max_prompt_tok": 64, "limites": {"a": {"n_batch": 2048, "n_ubatch": 512}}}},
    {"pd": {"lote_models": {"m": "primeiro"}}},
    {"pd": {"lote_models": ["m"]}},
    {"pd": {"share": 25}},
    {"pd": {"share": {"interativo": -1}}},
    {"pd": {"share": {"interativo": 96}}},
    {"pd": {"share": {"interativo": True}}},
    {"pd": {"share": {"interativo": 25.0}}},
    {"pd": {"share": {"primeiro": 25}}},
    {"pd": {"share": {"lote": "25"}}},
])
def test_settings_pd_invalido_reprova(settings):
    with pytest.raises(ValueError):
        cfgvalidate.from_dict({"backends": [{"name": "a", "url": "http://x"}],
                               "settings": settings})


def test_settings_pd_valido_aceita_limites_e_lote_models():
    cfg = cfgvalidate.from_dict({
        "backends": [{"name": "a", "url": "http://x"}],
        "settings": {"pd": {
            "enabled": False, "tick_s": 2.0, "timeout_s": 0.5, "recheck_s": 60,
            "max_prompt_tok": 128,
            "limites": {"a": {"n_batch": 2048, "n_ubatch": 512}},
            "lote_models": {"batch/27b": "lote"},
            "share": {"interativo": 25, "lote": 95},
        }},
    })
    pd = cfg.settings.pd
    assert pd.enabled is False and pd.max_prompt_tok == 128
    assert pd.limites["a"].n_batch == 2048 and pd.limites["a"].n_ubatch == 512
    assert pd.lote_models == {"batch/27b": "lote"}
    assert pd.share == {"interativo": 25, "lote": 95}


def test_pool_nao_expoe_rotas_pd():
    app = App(_cfg([{"name": "a", "url": "http://127.0.0.1:1"}]))
    built = app.build()
    tabela = {(r.method, r.resource.canonical) for r in built.router.routes()}
    assert ("GET", "/pd") not in tabela and ("POST", "/pd") not in tabela
    assert ("GET", "/pool/pd") not in tabela and ("POST", "/pool/pd") not in tabela


async def test_chat_default_off_nao_gera_trafego_pd_e_pd_no_pool_da_404():
    calls = {"pd": 0, "chat": 0}

    async def health(request):
        return web.json_response({"status": "ok"})

    async def chat_upstream(request):
        calls["chat"] += 1
        await request.read()
        return web.json_response({"choices": [{"message": {"content": "ok"}}]})

    async def pd_handler(request):
        calls["pd"] += 1
        return web.json_response({})

    upstream = web.Application()
    upstream.router.add_get("/health", health)
    upstream.router.add_post("/v1/chat/completions", chat_upstream)
    upstream.router.add_get("/pd", pd_handler)
    upstream.router.add_post("/pd", pd_handler)
    runner = web.AppRunner(upstream)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    up_url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
    cfg = _cfg([{"name": "a", "url": up_url, "np": 1}],
               probe_enabled=False, health_interval_s=3600, start_timeout_s=5)
    proxy = App(cfg)
    client = None
    try:
        async with TestClient(TestServer(proxy.build())) as client:
            r = await client.post("/v1/chat/completions",
                                  json={"model": "pool", "messages": [{"role": "user", "content": "oi"}],
                                        "max_tokens": 4})
            assert r.status == 200, await r.text()
            assert calls["chat"] == 1
            for method in ("get", "post"):
                reply = await getattr(client, method)("/pd", json={})
                assert reply.status == 404
            assert calls["pd"] == 0
    finally:
        if client is not None:
            await client.close()
        await runner.cleanup()
