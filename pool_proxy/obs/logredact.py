"""t2520 #3 — nenhum valor de cabecalho de autenticacao no journal, nem em parse error.

O caso de 01/12 (journal do control-host): um `curl` local com `Authorization` malformado (quebra
de linha no valor) e o aiohttp registrou

    aiohttp.server ERROR Error handling request from 127.0.0.1
    ...
    aiohttp.http_exceptions.BadHttpMessage: 400, message:
      Missing expected CR after header value:
        b'Authorization: Bearer sk-...\\nX-Fim: 1'
                             ^

Ou seja: o **valor do cabecalho inteiro** foi para o journal como exception do parser. Nao
adianta "nao logar o Authorization" no nosso codigo — o texto vem do parser do aiohttp,
formatado pelo `logging` a partir de `exc_info`. A camada certa e' o `logging.Filter`
instalado nos loggers do aiohttp (`pool_proxy.obs.logredact.install()` chamado por
`App.build()`), que roda **antes** de qualquer handler formatar o registro:

* `record.msg`/`record.args` (mensagem) — redigidos por padrao;
* `record.exc_text` — o traceback inteiro (e' ali que o valor aparece), gerado aqui para
  que o `Formatter` nao reformate a exception original;
* `record.stack_info`, pelo mesmo motivo.

O que e' redigido, nesta ordem:

1. `Authorization`/`x-api-key`/`api-key`/... e todo o resto do **valor** ate' o fim da
   linha/quebra/aspas (`Authorization: Bearer sk-…\\nX-Fim: 1` → `Authorization: <redacted>`);
2. `Bearer <token>` em qualquer mensagem (ex.: "got Bearer abc");
3. chaves no formato OpenAI (`sk-…`) soltas em qualquer texto;
4. segredo em query string (`?api_key=…`, `?token=…`).

Falso positivo custa um `<redacted>` no journal; falso negativo custa um segredo no
journal. Por isso a redacao e' generosa: o valor de um cabecalho sensivel vai ate' o fim
da linha, mesmo que a linha esteja malformada (que e' justamente o caso do parse error).

Nao ha' configuracao: sem segredo de cabecalho no log e' invariante de seguranca, nao
feature. O filtro e' de instalacao idempotente (chamar `install()` duas vezes nao duplica).
"""
from __future__ import annotations

import logging
import re
import traceback

#: Nomes de cabecalho cujo VALOR nunca pode aparecer (case-insensitive).
SENSITIVE_HEADERS = (
    "authorization",
    "proxy-authorization",
    "x-api-key",
    "api-key",
    "api_key",
    "apikey",
    "x-auth-token",
    "x-pool-setup-key",
    "x-pool-test-token",
    "x-pool-drain-key",
    "x-pool-key-id",
)

REDACTED = "<redacted>"

_HEADER_VALUE = re.compile(
    r"(?i)\b(" + "|".join(re.escape(h) for h in SENSITIVE_HEADERS) + r")\b"
    r"(\s*[:=]\s*)"          # separador do cabecalho (`:` no HTTP, `=` em query)
    r"([\"']?)"               # aspas de abertura, se houver (repr de bytes)
    r"[^\"'\r\n]*"            # o valor inteiro: espacos/quebras escapadas incluidas
)
_BEARER = re.compile(r"(?i)\b(bearer)\s+[^\s\"',;)]+")
_SK_KEY = re.compile(r"\bsk-[A-Za-z0-9_\-]{6,}")
_QUERY_KEY = re.compile(r"(?i)([?&](?:api[_-]?key|token|key|authorization|access_token)=)"
                        r"[^&\s\"']+")

#: Loggers onde o aiohttp escreve o parse error e a linha de acesso.
TARGET_LOGGERS = ("aiohttp.server", "aiohttp.access", "aiohttp.web", "aiohttp.client",
                  "asyncio", "")


def redact(text: str) -> str:
    """Texto sem valor de cabecalho sensivel, `Bearer`/`sk-`/query de chave."""
    if not isinstance(text, str) or not text:
        return text
    out = _HEADER_VALUE.sub(lambda m: f"{m.group(1)}{m.group(2)}{m.group(3)}{REDACTED}",
                            text)
    out = _BEARER.sub(lambda m: f"{m.group(1)} {REDACTED}", out)
    out = _SK_KEY.sub(REDACTED, out)
    out = _QUERY_KEY.sub(lambda m: f"{m.group(1)}{REDACTED}", out)
    return out


def _redact_args(args):
    if not args:
        return args
    if isinstance(args, dict):
        return {k: redact(v) if isinstance(v, str) else v for k, v in args.items()}
    if isinstance(args, tuple):
        return tuple(redact(a) if isinstance(a, str) else a for a in args)
    return args


class RedactFilter(logging.Filter):
    """Filtro de registro: redige mensagem, args e o traceback ANTES do formatter."""

    def filter(self, record: logging.LogRecord) -> bool:      # noqa: A003 - API do logging
        if isinstance(record.msg, str):
            record.msg = redact(record.msg)
        if record.args:
            record.args = _redact_args(record.args)
        if record.exc_info and not record.exc_text:
            try:
                record.exc_text = redact(
                    "".join(traceback.format_exception(*record.exc_info)))
            except Exception:                                 # noqa: BLE001 - log nunca quebra
                record.exc_text = None
        elif record.exc_text:
            record.exc_text = redact(record.exc_text)
        if record.stack_info:
            record.stack_info = redact(record.stack_info)
        return True


def install(loggers: tuple[str, ...] = TARGET_LOGGERS) -> int:
    """Instala o filtro nos loggers (idempotente). Devolve quantos loggers ganharam filtro."""
    installed = 0
    for name in loggers:
        logger = logging.getLogger(name)
        if any(isinstance(f, RedactFilter) for f in logger.filters):
            continue
        logger.addFilter(RedactFilter())
        installed += 1
    return installed


def installed(loggers: tuple[str, ...] = TARGET_LOGGERS) -> bool:
    """True quando todos os loggers alvo ja' tem o filtro (o `App.build()` usa isto)."""
    return all(any(isinstance(f, RedactFilter) for f in logging.getLogger(n).filters)
               for n in loggers)
