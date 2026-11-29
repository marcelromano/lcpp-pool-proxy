"""t2420 (F-078) — atribuicao de 401 nos caminhos de descoberta do pool.

Origem: t2396. O journal do engine dizia so `unauthorized: Invalid API Key`, sem IP, path
nem identidade da chave; toda atribuicao custava horas de leitura cruzada de pcap/log de
outros servicos. O engine do fork passou a publicar `ip`, `metodo+path` e `sha256[:12]` do
token recebido (patch `t2420-unauthorized-attrib`). Deste lado (cliente) o que faltava era
dizer **qual chave o pool mandou** e em que `engine_epoch` tentou — de novo sem nunca
imprimir a chave: so o rotulo `sha256[:12]` e o comprimento.

Um 401 aqui e' sempre diagnostico de identidade, nunca de capacidade: a descoberta falha
como antes (`StateContractError`/`HandoffError` com `status=401`), o log acrescenta a
atribuicao e o fluxo segue identico.

t2421 (F-092): o gancho estava so em `units.endpoint_facts`. Agora ele cobre TODOS os
chamadores do pool que fazem as duas leituras autenticadas — `handoff.state_contract`,
os lacos de save/restore do `modes.py` e o par de `swap35._state_pair`.
"""
from __future__ import annotations

import hashlib
import logging
import os

log = logging.getLogger("pool_proxy.authdiag")

#: rotulo usado quando nenhuma chave foi enviada (o engine distingue "sem chave" de chave errada)
NO_KEY = "none"


def fingerprint(key) -> str:
    """`sha256(chave)[:12]`, ou `"none"` quando nao houve chave. A chave nunca sai daqui."""
    if not isinstance(key, str) or not key:
        return NO_KEY
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def safe(value, limit: int = 160) -> str:
    """Bounded, sem caracteres de controle: um path/hostil nao forja linha de journal."""
    out: list[str] = []
    for ch in str(value if value is not None else ""):
        if len(out) >= limit:
            out.append("...")
            break
        out.append(ch if " " <= ch <= "~" else "?")
    return "".join(out)


def key_from_headers(headers) -> str:
    """Chave efetivamente enviada, extraida do `Authorization` de um dict de headers."""
    if not isinstance(headers, dict):
        return ""
    got = headers.get("Authorization")
    if got is None:
        got = headers.get("authorization")
    if not isinstance(got, str):
        return ""
    if got.startswith("Bearer "):
        return got[7:].strip()
    return got.strip()


def env_key(key_env: str):
    """Chave de um engine DIRETO (o pool manda a do proprio ambiente), resolvida no request.

    Devolve a string `""` quando o backend nao declara `key_env`: `fingerprint("")` e' `none`,
    que e' exatamente o que o engine distingue de "chave errada" na linha de 401.
    """
    if not key_env:
        return ""

    def resolve() -> str:
        return os.environ.get(key_env) or ""

    return resolve


def sent_key_of(ctl):
    """Chave que um cliente do pool manda (`RouterCtl.sent_key`), tolerante a fakes de teste."""
    getter = getattr(ctl, "sent_key", None)
    return getter if callable(getter) else ""


def observer(*, backend: str, key, engine_epoch=None):
    """Fecho `(method, path, exc) -> None` para o hook `observe` de `state_contract.discover`.

    `key` pode ser a string (o caso normal) ou um callable sem argumentos, quando quem
    chama so consegue resolver a chave no instante do request (env/arquivo de secrets).
    """
    def observe(method: str, path: str, exc: BaseException) -> None:
        if getattr(exc, "status", None) != 401:
            return
        sent = key() if callable(key) else key
        epoch = engine_epoch() if callable(engine_epoch) else engine_epoch
        log.warning(
            "401 atribuido: backend=%s path=%s key_sha256=%s key_len=%d engine_epoch=%s erro=%s",
            safe(backend), safe("%s %s" % (method, path), 120), fingerprint(sent),
            len(sent) if isinstance(sent, str) else 0,
            safe(epoch, 64) if epoch else "desconhecida", type(exc).__name__)
    return observe
