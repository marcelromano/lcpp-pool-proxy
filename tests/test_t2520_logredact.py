"""t2520 #3 — nenhum valor de cabecalho de autenticacao no journal, nem em parse error.

Journal do control-host (01/12): um `curl` local com `Authorization` malformado (quebra de linha no
valor) fez o aiohttp logar

    aiohttp.server ERROR Error handling request from 127.0.0.1
    aiohttp.http_exceptions.BadHttpMessage: 400, message:
      Missing expected CR after header value:
        b'Authorization: Bearer sk-...\\nX-Fim: 1'

O texto NAO vem do nosso codigo: vem do parser do aiohttp, formatado pelo `logging` a partir
de `exc_info`. Por isso a correcao e' um `logging.Filter` (`pool_proxy/obs/logredact.py`)
instalado por `App.build()` nos loggers do aiohttp, que roda antes de qualquer handler
formatar. O que este arquivo fixa:

1. `redact()` cobre o traceback do parse error, `Bearer`/`sk-` soltos e query de chave;
2. o filtro redige `msg`, `args` e `exc_text` (o caminho que o `Formatter` usa);
3. `install()` e' idempotente e cobre `aiohttp.server`/`aiohttp.access`;
4. **ponta a ponta**: pedido HTTP cru com `Authorization` malformado contra o pool de
   verdade -> 400 no cliente e `caplog.text` sem o segredo (nem em `Missing expected CR`);
5. o caminho legitimo (cabecalho bem formado) continua logando normalmente: a redacao e'
   do valor, nao da linha.
"""
from __future__ import annotations

import asyncio
import logging

import pytest
from aiohttp.http_exceptions import BadHttpMessage

from bench import make_rig
from pool_proxy.obs import logredact

SEGREDO = "sk-t2520-SEGREDO-NAO-PODE-VAZAR"

#: Texto exato que o parser do aiohttp produz (reproduzido com aiohttp 3.14 e um socket cru;
#: ver `work/t2521/probe_redact.py`).
PARSE_ERROR = (
    "Missing expected CR after header value:\n\n"
    "    b'Authorization: Bearer " + SEGREDO + "\\nX-Fim: 1'\n"
    "                         ^"
)


# ---------------------------------------------------------------------------
# 1. `redact()`: texto -> texto sem o valor
# ---------------------------------------------------------------------------

def test_redact_cobre_o_traceback_do_parse_error():
    out = logredact.redact(PARSE_ERROR)
    assert SEGREDO not in out
    assert logredact.REDACTED in out
    assert "Missing expected CR after header value" in out


@pytest.mark.parametrize("texto", [
    "Authorization: Bearer abc123",
    "authorization: bearer abc123",
    "Authorization:abc123",
    "x-api-key: ${TEST_SECRET_005}",
    "api-key: ${TEST_SECRET_005}",
    "api_key=${TEST_SECRET_005}&x=1",
    "got Bearer tok3n-qualquer in header",
    "chave " + SEGREDO + " vazou",
    "GET /v1/chat/completions?api_key=${TEST_SECRET_005} HTTP/1.1",
    "POST /x?token=${TEST_SECRET_005}&y=2",
])
def test_redact_cobre_as_formas_do_valor(texto):
    out = logredact.redact(texto)
    assert "abc123" not in out
    assert "tok3n-qualquer" not in out
    assert SEGREDO not in out


def test_redact_nao_mexe_no_que_nao_e_segredo():
    texto = ("127.0.0.1 [01/Dec/2026:05:08:47 -0300] \"POST /v1/chat/completions "
             "HTTP/1.1\" 500 295 \"-\" \"curl/8.5.0\" modelo=27b")
    assert logredact.redact(texto) == texto
    assert logredact.redact("") == ""


# ---------------------------------------------------------------------------
# 2-3. Filtro: msg/args/exc_text e instalacao
# ---------------------------------------------------------------------------

def _formatted(record: logging.LogRecord) -> str:
    """Formata o registro como o handler de producao faria (usando `exc_text` do filtro)."""
    capturado: list[str] = []

    class _Cap(logging.Handler):
        def emit(self, rec):                 # noqa: D401 - handler de captura
            capturado.append(self.format(rec))

    handler = _Cap()
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
    handler.handle(record)
    return capturado[0] if capturado else ""


def test_filtro_redige_msg_args_e_o_traceback():
    record = logging.LogRecord("aiohttp.server", logging.ERROR, __file__, 1,
                               "Error handling request from %s", ("127.0.0.1",),
                               exc_info=(BadHttpMessage, BadHttpMessage(PARSE_ERROR), None))
    assert logredact.RedactFilter().filter(record) is True
    texto = _formatted(record)
    assert "127.0.0.1" in texto
    assert SEGREDO not in texto
    assert logredact.REDACTED in texto
    # o cabecalho legivel continua no log (para diagnostico), so' o valor sai
    assert "Missing expected CR" in texto


def test_install_e_idempotente_e_cobre_api_e_servidor():
    # estado limpo: outro teste do arquivo/da sessao pode ja' ter instalado (a ordem nao e'
    # contrato — o que se prova aqui e' que `install()` instala e nao duplica).
    for nome in logredact.TARGET_LOGGERS:
        logger = logging.getLogger(nome)
        for filtro in list(logger.filters):
            if isinstance(filtro, logredact.RedactFilter):
                logger.removeFilter(filtro)
    assert not logredact.installed()
    assert logredact.install() >= 1                       # primeira instalacao
    assert logredact.installed()                          # servers/access cobertos
    assert logredact.install() == 0                       # segunda nao duplica
    for nome in ("aiohttp.server", "aiohttp.access"):
        assert any(isinstance(f, logredact.RedactFilter)
                   for f in logging.getLogger(nome).filters), nome


# ---------------------------------------------------------------------------
# 4-5. Ponta a ponta: o App de verdade nega o segredo no journal
# ---------------------------------------------------------------------------

async def _raw_request(host: str, port: int, raw: bytes) -> bytes:
    reader, writer = await asyncio.open_connection(host, port)
    writer.write(raw)
    await writer.drain()
    data = await reader.read(4096)
    writer.close()
    return data


async def test_pedido_com_authorization_malformado_nao_vaza_no_journal(tmp_path, caplog):
    """O caso do journal de 01/12, ponta a ponta: 400 no cliente, segredo fora do log."""
    # a instalacao e' do `App.build()` (nao do teste): tirar o filtro aqui prova que o
    # caminho de producao e' quem cobre o journal — sem isso o teste passaria so' porque
    # outro teste do arquivo ja' instalou o filtro (ordem nao e' contrato).
    for nome in logredact.TARGET_LOGGERS:
        logger = logging.getLogger(nome)
        for filtro in list(logger.filters):
            if isinstance(filtro, logredact.RedactFilter):
                logger.removeFilter(filtro)
    assert not logredact.installed()
    rig = await make_rig(tmp_path, [{"name": "backend-au", "np": 2}])
    try:
        assert logredact.installed()        # `App.build()` instalou
        port = int(rig.url.rsplit(":", 1)[1])
        host = rig.url.rsplit("//", 1)[1].rsplit(":", 1)[0]
        raw = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
               b"Authorization: Bearer " + SEGREDO.encode() + b"\n"
               b"X-Fim: 1\r\nContent-Length: 2\r\n\r\n{}")
        with caplog.at_level(logging.DEBUG):
            data = await _raw_request(host, port, raw)
        assert b"400" in data.split(b"\r\n", 1)[0], data[:120]
        assert SEGREDO not in caplog.text
        # a linha que o parser produziu foi registrada (o erro nao some), so' redigida
        assert "Missing expected CR" in caplog.text or "Error handling request" in caplog.text
        assert logredact.REDACTED in caplog.text
    finally:
        await rig.stop()


async def test_cabecalho_bem_formado_nao_e_afetado(tmp_path, caplog):
    """A redacao e' do valor sensivel, nao das linhas de acesso do caminho normal."""
    rig = await make_rig(tmp_path, [{"name": "backend-au", "np": 2}])
    try:
        with caplog.at_level(logging.INFO):
            status, headers, _text = await rig.chat([{"role": "user", "content": "oi"}])
        assert status == 200
        assert logredact.REDACTED not in caplog.text
        assert "POST /v1/chat/completions" in caplog.text
    finally:
        await rig.stop()
