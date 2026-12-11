"""S19 (RESTRUCTURE §4) — o cliente unico de engine: fio, prazos e classificacao de falha.

O que este arquivo prova (o que a S19 promete e nenhum snapshot de contrato ve):

* o **fio** de cada endpoint (metodo, caminho, query do router mode, `Authorization`);
* os **prazos** por papel saem de um lugar (`Timeouts`) e espelham o schema;
* a **falha** e' classificada num lugar (`Failure`/`EngineFail`): timeout, conexao, OS,
  protocolo e status HTTP nao se confundem, e `health()` publica o mesmo vocabulario de
  motivo que o laco de saude publicava antes;
* `capability()` tem os **tres** estados da sonda (`exp24`, `sem exp24`, `nao sei`);
* o repasse (`chat`) devolve a resposta **viva** (streaming) sem ler o corpo;
* o vocabulario do caminho de operacao de slot (`slot_op_path`/`parse_slot_op`) e' um so'.

A engine falsa e' a mesma do resto da suite (`conftest.Fake`), com as rotas de leitura
acrescentadas e um registro do que chegou ao fio.
"""
from __future__ import annotations

import asyncio
import json

import aiohttp
import pytest
from aiohttp import web

from conftest import Fake, be, make_cfg
from pool_proxy import engine as eng
from pool_proxy.routing.pool import Pool


class Spy(Fake):
    """llama-server falso que registra o pedido e deixa configurar status/atraso."""

    def __init__(self, name="a", **kw):
        super().__init__(name, **kw)
        self.seen: list[dict] = []
        self.slots_status = 200
        self.exp24 = True
        self.slots_delay = 0.0

    def extra_routes(self, app):
        app.router.add_get("/slots", self._slots)
        app.router.add_post("/tokenize", self._echo("tokenize", {"tokens": [1, 2, 3]}))
        app.router.add_post("/apply-template", self._echo("apply-template", {"prompt": "p"}))
        app.router.add_post("/completion", self._echo("completion", {"n_saved": 3}))

    def _record(self, request, body=None):
        self.seen.append({"method": request.method, "path": request.path,
                          "query": dict(request.query), "headers": dict(request.headers),
                          "body": body})

    async def _slots(self, request):
        self._record(request)
        if self.slots_delay:
            await asyncio.sleep(self.slots_delay)
        if self.slots_status != 200:
            return web.json_response({"error": "nope"}, status=self.slots_status)
        slots = [{"id": 0, "is_processing": False, "n_cached_tokens": 0}]
        if self.exp24:
            slots[0]["prefix_hash"] = ["00"]
        return web.json_response(slots)

    def _echo(self, name, payload):
        async def handler(request):
            body = await request.json()
            self._record(request, body)
            return web.json_response({**payload, "endpoint": name})
        return handler


@pytest.fixture
async def rig():
    """`(client, st, fake)` — a engine falsa no ar, a sessao e o cliente."""
    fake = await Spy("a").start()
    states = Pool(make_cfg([be(fake)])).states
    session = aiohttp.ClientSession()
    client = eng.EngineClient(lambda: session, timeouts=eng.Timeouts(slots=0.3, health=0.3,
                                                                   tokenize=1.0, handoff=2.0))
    try:
        yield client, states["a"], fake
    finally:
        await session.close()
        await fake.stop()


def _target(client, st, **kw):
    return client.target(st, **kw) if kw else client.target(st)


# ---------------------------------------------------------------- fio (rotas e cabecalhos)
async def test_slots_routed_sends_model_in_query_and_autoload_false(rig):
    client, st, fake = rig
    data = await client.slots(_target(client, st), model="pool")
    assert isinstance(data, list) and data[0]["id"] == 0
    seen = fake.seen[-1]
    assert (seen["method"], seen["path"]) == ("GET", "/slots")
    assert seen["query"] == {"autoload": "false", "model": "pool"}


async def test_completion_routed_sends_model_in_body(rig):
    client, st, fake = rig
    out = await client.completion(_target(client, st), {"prompt": "x"}, model="pool")
    assert out["endpoint"] == "completion"
    seen = fake.seen[-1]
    assert (seen["method"], seen["path"]) == ("POST", "/completion")
    assert seen["body"] == {"prompt": "x", "model": "pool"}
    assert "model" not in seen["query"]


async def test_tokenize_and_apply_template_go_through_the_same_client(rig):
    client, st, fake = rig
    assert (await client.tokenize(_target(client, st), {"content": "x"}))["tokens"] == [1, 2, 3]
    assert (await client.apply_template(_target(client, st), {"messages": []}))["prompt"] == "p"
    assert [(s["method"], s["path"]) for s in fake.seen[-2:]] == [
        ("POST", "/tokenize"), ("POST", "/apply-template")]


async def test_authorization_comes_from_the_backend_key_env(rig, monkeypatch):
    client, st, fake = rig
    monkeypatch.setenv("T2513_ENGINE_KEY", "k-123")
    st.cfg.key_env = "T2513_ENGINE_KEY"
    await client.slots(_target(client, st))
    assert fake.seen[-1]["headers"]["Authorization"] == "Bearer k-123"
    # sem `key_env` o mesmo cliente nao manda cabecalho nenhum
    st.cfg.key_env = ""
    await client.slots(_target(client, st))
    assert "Authorization" not in fake.seen[-1]["headers"]


async def test_target_strips_the_trailing_slash_once(rig):
    client, st, fake = rig
    st.cfg.url = fake.url + "/"
    await client.slots(_target(client, st))
    assert fake.seen[-1]["path"] == "/slots"


# ------------------------------------------------------------------- resposta e protocolo
async def test_props_requires_json_and_keeps_the_text(rig):
    client, st, fake = rig
    # /props nao existe na engine falsa: 404 -> `EngineFail` de status, sem levantar `KeyError`
    with pytest.raises(eng.EngineFail) as err:
        await client.props(_target(client, st))
    assert err.value.kind == "status" and err.value.status == 404
    assert err.value.failure.as_reason() == "http_404"


async def test_parse_json_requires_a_json_content_type(rig):
    client, st, fake = rig

    async def plain(request):
        return web.Response(text='{"ok": true}', content_type="text/plain")
    # engine propria (a do rig ja' subiu com as rotas de JSON)
    new = web.Application()
    new.router.add_get("/slots", plain)
    runner = web.AppRunner(new)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    st.cfg.url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
    try:
        with pytest.raises(eng.EngineFail) as err:
            await client.slots(_target(client, st))
        assert err.value.kind == "protocol"
        assert err.value.origin == "ContentTypeError"
        # `maybe` (usado pela capability) aceita o mesmo corpo e devolve o dicionario
        reply = await client.request(_target(client, st), "GET", eng.SLOTS, parse="maybe")
        assert reply.data == {"ok": True} and reply.text.startswith("{")
    finally:
        await runner.cleanup()


# ---------------------------------------------------------------------------- falha
async def test_timeout_is_classified_as_timeout(rig):
    client, st, fake = rig
    fake.slots_delay = 1.0
    with pytest.raises(eng.EngineFail) as err:
        # `capability` engole a falha e devolve "nao sei": aqui o caminho cru levanta
        await client.request(_target(client, st), "GET", eng.SLOTS, timeout=0.1, parse="maybe")
    assert err.value.kind == "timeout" and err.value.transient
    cap = await client.capability(_target(client, st), timeout=0.1)
    assert cap.known is False and cap.failure.kind == "timeout"


class Refused:
    """Sessao que recusa a conexao na hora (o Windows nao recusa 127.0.0.1:porta 1)"""

    def request(self, *a, **kw):
        raise aiohttp.ClientConnectorError(_Key(), OSError("refused"))


class _Key:
    host, port, ssl = "127.0.0.1", 9, None


async def test_refused_connection_is_a_transient_failure(rig):
    client, st, _fake = rig
    client._session = Refused
    with pytest.raises(eng.EngineFail) as err:
        await client.request(_target(client, st), "GET", eng.SLOTS, timeout=2.0, parse="maybe")
    assert err.value.kind == "connection"
    assert err.value.origin == "ClientConnectorError"
    assert err.value.transient


def test_classification_covers_every_transport_shape():
    import aiohttp as ah
    assert eng.classify(asyncio.TimeoutError()).kind == "timeout"
    assert eng.classify(asyncio.TimeoutError()).transient
    assert eng.classify(ah.ClientConnectionError("x")).kind == "connection"
    assert eng.classify(ah.ClientPayloadError("x")).kind == "client"
    assert not eng.classify(ah.ClientPayloadError("x")).transient
    assert eng.classify(ConnectionResetError()).kind == "os"
    assert eng.classify(json.JSONDecodeError("x", "doc", 0)).kind == "protocol"
    assert eng.classify(ah.ClientConnectionError("y")).origin == "ClientConnectionError"


def test_failure_reason_vocabulary_is_the_one_the_health_loop_published():
    assert eng.Failure("timeout", "TimeoutError").as_reason() == "timeout"
    assert eng.Failure("connection", "ClientConnectorError").as_reason() == "ClientConnectorError"
    assert eng.Failure("protocol", "ContentTypeError").as_reason() == "ContentTypeError"
    assert eng.Failure("status", "http_503", 503).as_reason() == "http_503"
    assert str(eng.Failure("timeout", "TimeoutError")) == "timeout:TimeoutError"


# ----------------------------------------------------------------------------- saude
async def test_health_reports_ok_and_http_status(rig):
    client, st, fake = rig
    assert (await client.health(_target(client, st))) == eng.Health(True, 200, "ok")
    fake.health_status = 503
    assert (await client.health(_target(client, st))) == eng.Health(False, 503, "http_503")


async def test_health_reports_timeout_and_exception_name(rig):
    client, st, _fake = rig

    class Slow:
        def request(self, *a, **kw):
            raise asyncio.TimeoutError()
    client._session = Slow
    assert (await client.health(_target(client, st))).reason == "timeout"

    class Dead:
        def request(self, *a, **kw):
            raise aiohttp.ClientConnectionError("refused")
    client._session = Dead
    got = await client.health(_target(client, st))
    assert got == eng.Health(False, 0, "ClientConnectionError")


# ------------------------------------------------------------------------ capability
async def test_capability_reads_exp24_once(rig):
    client, st, fake = rig
    cap = await client.capability(_target(client, st))
    assert (cap.known, cap.ok, cap.has_exp24) == (True, True, True)
    assert cap.slots[0]["id"] == 0


async def test_capability_without_exp24_is_known_false(rig):
    client, st, fake = rig
    fake.exp24 = False
    cap = await client.capability(_target(client, st))
    assert (cap.known, cap.ok, cap.has_exp24) == (True, True, False)


async def test_capability_http_error_is_known_but_not_ok(rig):
    client, st, fake = rig
    fake.slots_status = 500
    cap = await client.capability(_target(client, st))
    assert (cap.known, cap.ok) == (True, False)


# ------------------------------------------------------------------------- repasse
async def test_chat_returns_the_live_response_for_streaming(rig):
    client, st, fake = rig
    raw = json.dumps({"model": "pool", "messages": [], "stream": True}).encode()
    up = await client.chat(_target(client, st), raw, {"Content-Type": "application/json"})
    try:
        assert up.status == 200
        assert "text/event-stream" in up.headers["Content-Type"]
        chunks = []
        async for chunk in up.content.iter_any():
            chunks.append(chunk)
        body = b"".join(chunks)
        assert b"data: [DONE]" in body
    finally:
        up.close()


async def test_chat_classifies_a_refused_connection(rig):
    client, st, _fake = rig

    class RefusedPost:
        def post(self, *a, **kw):
            raise aiohttp.ClientConnectionError("refused")
    client._session = RefusedPost
    with pytest.raises(eng.EngineFail) as err:
        await client.chat(_target(client, st), b"{}", {})
    assert err.value.kind == "connection"


# ---------------------------------------------------- vocabulario da operacao de slot
def test_slot_op_path_roundtrip():
    for action in eng.SLOT_ACTIONS:
        path = eng.slot_op_path(action, 3)
        assert path == f"/slots/3?action={action}"
        assert eng.parse_slot_op(path) == (action, 3)
    assert eng.parse_slot_op("/slots") is None
    assert eng.parse_slot_op("/slots/1?action=explode") is None
    with pytest.raises(ValueError):
        eng.slot_op_path("explode", 0)


# ------------------------------------------------------------------------------ prazos
def test_timeouts_defaults_match_the_schema():
    """O default de `Timeouts` e' o default do schema: deriva reprova aqui."""
    from pool_proxy.config import schema as sc

    settings = sc.Settings()
    policy = sc.ModePolicy()
    t = eng.Timeouts()
    assert t.connect == settings.connect_timeout_s
    assert t.health == settings.health_timeout_s
    assert t.slots == settings.probe_slots_timeout_s
    assert t.tokenize == settings.probe_tokenize_timeout_s
    assert t.handoff == settings.handoff_timeout_s
    assert t.op == policy.op_timeout_s


def test_timeouts_from_settings_reads_the_live_keys():
    from pool_proxy.config import schema as sc

    s = sc.Settings(connect_timeout_s=1.5, health_timeout_s=2.5, probe_slots_timeout_s=0.4,
                    probe_tokenize_timeout_s=3.5, handoff_timeout_s=9.5)
    t = eng.Timeouts.from_settings(s)
    assert (t.connect, t.health, t.slots, t.tokenize, t.handoff) == (1.5, 2.5, 0.4, 3.5, 9.5)


async def test_the_request_uses_the_role_default_when_no_budget_is_given(rig):
    client, st, fake = rig
    fake.slots_delay = 1.0
    with pytest.raises(eng.EngineFail) as err:
        await client.slots(_target(client, st))       # role `slots` = 0.3 no rig
    assert err.value.kind == "timeout"


async def test_no_budget_means_the_session_default(rig):
    """`timeout=None` nao inventa prazo: o repasse herda o default da sessao (como antes)."""
    client, st, fake = rig
    fake.slots_delay = 0.5
    data = await client.request(_target(client, st), "GET", eng.SLOTS, parse="maybe")
    assert isinstance(data.data, list)
