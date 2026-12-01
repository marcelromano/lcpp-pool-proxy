"""t2511 #3 — o stop do processo fecha a `ClientSession` do pool, sempre.

Sintoma (journal de 27/11, 29/11 e 30/11, em **alguns** restarts):

    ERROR asyncio Unclosed client session
    client_session: <aiohttp.client.ClientSession object at 0x...>

Sem traceback (o `_stop` era uma corrente de `await`: a etapa que falhava — ou que era
cancelada no meio do desligamento — pulava as seguintes, inclusive o `session.close()`).
O `aiohttp` so' reclama no `__del__` da sessao; no stop isso vira um ERROR no journal e um
`ResourceWarning`, e o diagnostico custa uma investigacao inteira porque a mensagem nao diz
qual etapa parou.

Aqui o dono do fechamento (`App.close_session`) e' exercitado pelo caminho real do `_stop`:

* sessao fechada com todas as etapas ok (caso normal);
* sessao fechada quando **qualquer** etapa levanta (inclusive a primeira);
* sessao fechada quando uma etapa e' **cancelada**, sem engolir o cancelamento;
* `_stop` idempotente e sem sessao (App que abortou antes de cria-la);
* o detector do proprio `aiohttp` (`loop.call_exception_handler`) nao ve sessao aberta —
  e **ve** quando a sessao e' deixada aberta de proposito (o detector funciona).
"""
from __future__ import annotations

import asyncio
import gc
import logging

import aiohttp
import pytest

from conftest import make_cfg
from pool_proxy.app import App


def _app() -> App:
    """App sem parque (`units.enabled=false`): o `_stop` nao precisa de nada pronto.

    Um App real (nao um duble) e' o ponto do teste: o defeito estava na **corrente** de
    `await` do `_stop`, e um duble dele testaria o duble.
    """
    return App(make_cfg([{"name": "b1", "url": "http://127.0.0.1:9", "np": 1,
                          "prefill_tps": 500, "decode_tps": 30,
                          "engine_id": "engine-b1", "engine_owner": "pool-proxy"}]))


@pytest.fixture
async def app():
    a = _app()
    a.session = aiohttp.ClientSession()
    try:
        yield a
    finally:
        if a.session is not None and not a.session.closed:
            await a.session.close()


async def test_stop_fecha_a_sessao_no_caminho_normal(app):
    await app._stop(None)
    assert app.session is not None and app.session.closed


async def test_etapa_que_falha_nao_impede_o_fechamento(app, monkeypatch, caplog):
    """O caso do journal: uma etapa levanta e, antes, o `session.close()` nunca rodava."""

    async def explode(*_a, **_kw):
        raise RuntimeError("postsaves quebrou")

    monkeypatch.setattr(app.contention.postsaves, "drain", explode)
    with caplog.at_level(logging.ERROR, logger="pool_proxy.app"):
        await app._stop(None)          # nao propaga: shutdown nao falha por inteiro
    assert app.session.closed, "a sessao ficou aberta depois de uma etapa com erro"
    assert "postsaves" in caplog.text and "falhou" in caplog.text, (
        "o log tem que dizer QUAL etapa falhou (a mensagem do journal nao dizia)")


async def test_primeira_etapa_que_falha_ainda_fecha_a_sessao(app, monkeypatch):
    async def explode():
        raise OSError("stt nao desceu")

    monkeypatch.setattr(app.stt, "close", explode)
    await app._stop(None)
    assert app.session.closed


async def test_cancelamento_de_uma_etapa_nao_engole_o_cancelamento(app, monkeypatch):
    """Cancelamento nao e' falha: fecha a sessao e **relanca** (shutdown nao mente)."""

    async def cortado():
        raise asyncio.CancelledError()

    monkeypatch.setattr(app.swap35, "stop", cortado)
    with pytest.raises(asyncio.CancelledError):
        await app._stop(None)
    assert app.session.closed


async def test_stop_sem_sessao_e_idempotente():
    a = _app()                          # `session` ainda e' None (boot abortou antes)
    await a._stop(None)
    await a._stop(None)                 # segunda passada: nada a fechar, nada quebra
    a.session = aiohttp.ClientSession()
    await a._stop(None)
    await a._stop(None)
    assert a.session.closed


async def test_close_session_e_idempotente(app):
    await app.close_session()
    await app.close_session()
    assert app.session.closed
    # a referencia NAO e' zerada: `/stats` e o laco de saude continuam podendo ler o objeto
    assert app.session is not None


def _coletor(loop) -> tuple[list[dict], object]:
    contextos: list[dict] = []
    anterior = loop.get_exception_handler()

    def handler(_loop, ctx):
        contextos.append(dict(ctx))

    loop.set_exception_handler(handler)
    return contextos, anterior


async def test_sem_unclosed_client_session_depois_do_stop(app, recwarn):
    """O detector e' o do proprio `aiohttp` (`loop.call_exception_handler`)."""
    loop = asyncio.get_running_loop()
    contextos, anterior = _coletor(loop)
    try:
        await app._stop(None)
        sessao, app.session = app.session, None
        del sessao
        gc.collect()
    finally:
        loop.set_exception_handler(anterior)
    mensagens = [c.get("message") for c in contextos]
    assert "Unclosed client session" not in mensagens, (
        f"o stop deixou sessao aberta: {mensagens}")
    assert not [w for w in recwarn.list if "Unclosed client session" in str(w.message)]


async def test_o_detector_pega_a_sessao_deixada_aberta():
    """Contraprova: sem o `close`, o mesmo coletor acusa — o teste acima nao e' vacuo."""
    loop = asyncio.get_running_loop()
    contextos, anterior = _coletor(loop)
    try:
        with pytest.warns(ResourceWarning):
            sessao = aiohttp.ClientSession()
            del sessao
            gc.collect()
    finally:
        loop.set_exception_handler(anterior)
    assert "Unclosed client session" in [c.get("message") for c in contextos]
