"""F-420/t2523 — contrato da redacao de log para as TRES formas de erro de parser.

A t2520 #3 fechou o vazamento do `Missing expected CR after header value` (o `curl` local
com `Authorization` quebrado que caiu no journal do control-host como `b'Authorization: Bearer
sk-...'`). Ficaram de fora as outras duas mensagens que o parser do aiohttp produz com o
**texto cru da linha**:

* `LineTooLong` — `Got more than 8190 bytes when reading: b'<linha>'`: a linha que estourou
  vai PARA O JOURNAL (truncada em 100 bytes pelo parser). Se ela for um cabecalho sensivel,
  o valor vaza — e' a forma mais perigosa das tres, porque o texto nao e' uma citacao de
  erro: e' o proprio conteudo do cabecalho;
* `Duplicate 'X' header found.` — hoje so' o NOME do cabecalho entra na mensagem (nada de
  valor). O contrato aqui e' o inverso dos outros dois: a redacao NAO pode comer o nome
  (e' o diagnostico) e o valor do cabecalho duplicado nunca pode aparecer, mesmo que uma
  versao futura do aiohttp passe a incluir o valor na mensagem.

Este arquivo fixa os tres com `redact()` (puro), com o `RedactFilter` (o caminho que o
`Formatter` usa) e **ponta a ponta** com socket cru contra o pool de verdade (o filtro tem
de vir do `App.build()`; removemos antes para o teste nao passar por ordem de execucao).
"""
from __future__ import annotations

import asyncio
import logging

import pytest
from aiohttp.http_exceptions import BadHttpMessage, LineTooLong

from bench import make_rig
from pool_proxy.obs import logredact

SEGREDO = "sk-t2523-SEGREDO-NAO-PODE-VAZAR"

#: As tres mensagens do parser (aiohttp 3.14), com o valor sensivel literalmente no texto.
CASOS = {
    "missing_expected_cr": (
        "Missing expected CR after header value:\n\n"
        "    b'Authorization: Bearer " + SEGREDO + "\\nX-Fim: 1'\n"
        "                         ^",
        "Missing expected CR after header value",
    ),
    "line_too_long": (
        "Got more than 8190 bytes when reading: b'Bearer " + SEGREDO + " "
        + "A" * 200 + "...'.",
        "Got more than 8190 bytes when reading",
    ),
    "duplicate_header": (
        "Duplicate 'Content-Type' header found. valor=" + SEGREDO,
        "Duplicate 'Content-Type' header found.",
    ),
}


# ---------------------------------------------------------------------------
# 1. `redact()`: as tres formas perdem o segredo e mantem o diagnostico
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("caso", sorted(CASOS))
def test_redact_cobre_as_tres_mensagens_do_parser(caso):
    texto, marcador = CASOS[caso]
    out = logredact.redact(texto)
    assert SEGREDO not in out, caso
    assert logredact.REDACTED in out, caso
    assert marcador in out, f"{caso}: a linha de diagnostico nao pode sumir"


def test_line_too_long_com_a_linha_truncada_pelo_parser():
    """O parser trunca em 100 bytes: o segredo pode ser o PEDACO que sobra na mensagem."""
    linha = b"Authorization: Bearer " + SEGREDO.encode()
    for corte in (60, 40, 30, 25):
        mensagem = str(LineTooLong(linha[:corte], 8190))
        out = logredact.redact(mensagem)
        assert "SEGREDO" not in out, corte
        assert "Got more than 8190 bytes" in out
    # cabecalho que NUNCA chega a ter o nome (o C parser reporta so' o valor)
    so_valor = str(LineTooLong(b"Bearer " + SEGREDO.encode(), 8190))
    assert SEGREDO not in logredact.redact(so_valor)


def test_duplicate_nao_redige_o_nome_do_cabecalho():
    """`Duplicate 'X'` leva o NOME (diagnostico); sem valor, o texto passa inteiro."""
    texto = "Duplicate 'Content-Type' header found."
    assert logredact.redact(texto) == texto
    assert logredact.redact("Duplicate 'host' header found.") == \
        "Duplicate 'host' header found."


def test_request_line_longa_sem_segredo_nao_e_tocada():
    """`LineTooLong` da request-line nao tem segredo: a mensagem continua legivel."""
    texto = "Got more than 8190 bytes when reading: bytearray(b'/AAAA...')."
    assert logredact.redact(texto) == texto


# ---------------------------------------------------------------------------
# 2. `RedactFilter`: o caminho que o `Formatter` usa (`exc_info`/`exc_text`)
# ---------------------------------------------------------------------------

def _formatado(record: logging.LogRecord) -> str:
    capturado: list[str] = []

    class _Cap(logging.Handler):
        def emit(self, rec):                 # noqa: D401 - handler de captura
            capturado.append(self.format(rec))

    handler = _Cap()
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
    handler.handle(record)
    return capturado[0] if capturado else ""


@pytest.mark.parametrize("caso", sorted(CASOS))
def test_filtro_redige_o_traceback_das_tres_formas(caso):
    texto, marcador = CASOS[caso]
    exc = LineTooLong(texto.encode(), 8190) if caso == "line_too_long" \
        else BadHttpMessage(texto)
    record = logging.LogRecord("aiohttp.server", logging.ERROR, __file__, 1,
                               "Error handling request from %s", ("127.0.0.1",),
                               exc_info=(type(exc), exc, None))
    assert logredact.RedactFilter().filter(record) is True
    saida = _formatado(record)
    assert SEGREDO not in saida, caso
    assert logredact.REDACTED in saida, caso
    assert marcador in saida, caso


# ---------------------------------------------------------------------------
# 3. Ponta a ponta: socket cru contra o pool de verdade
# ---------------------------------------------------------------------------

async def _raw_request(host: str, port: int, raw: bytes) -> bytes:
    reader, writer = await asyncio.open_connection(host, port)
    writer.write(raw)
    await writer.drain()
    data = await reader.read(8192)
    writer.close()
    return data


def _limpa_filtros() -> None:
    """A instalacao e' do `App.build()`: sem isso o teste passaria por ordem de execucao."""
    for nome in logredact.TARGET_LOGGERS:
        logger = logging.getLogger(nome)
        for filtro in list(logger.filters):
            if isinstance(filtro, logredact.RedactFilter):
                logger.removeFilter(filtro)


DUPLICADO = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
             b"Content-Type: application/json\r\n"
             b"Content-Type: " + SEGREDO.encode() + b"\r\n"
             b"Content-Length: 2\r\n\r\n{}")

LINHA_LONGA = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
               b"Authorization: Bearer " + SEGREDO.encode() + b" " + b"A" * 9000 + b"\r\n"
               b"Content-Length: 2\r\n\r\n{}")


@pytest.mark.parametrize("nome,raw,marcador", [
    ("duplicado", DUPLICADO, "Duplicate 'Content-Type' header found."),
    ("linha_longa", LINHA_LONGA, "Got more than"),
], ids=["duplicado", "linha_longa"])
async def test_parser_400_nao_vaza_no_journal(tmp_path, caplog, nome, raw, marcador):
    """O journal recebe o erro de parser (diagnostico) e nao o valor do cabecalho."""
    _limpa_filtros()
    assert not logredact.installed()
    rig = await make_rig(tmp_path, [{"name": "rtx3090-27b", "np": 2}])
    try:
        assert logredact.installed()        # `App.build()` instalou
        port = int(rig.url.rsplit(":", 1)[1])
        host = rig.url.rsplit("//", 1)[1].rsplit(":", 1)[0]
        with caplog.at_level(logging.DEBUG):
            data = await _raw_request(host, port, raw)
        assert b"400" in data.split(b"\r\n", 1)[0], (nome, data[:120])
        assert SEGREDO not in caplog.text, nome
        # o erro continua registrado: a redacao e' do valor, nao da linha
        assert "Error handling request" in caplog.text or marcador in caplog.text, nome
        if nome == "duplicado":
            assert marcador in caplog.text
        else:
            assert logredact.REDACTED in caplog.text
    finally:
        await rig.stop()
