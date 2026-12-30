"""Entrada do servico: `argparse` + `web.run_app` (DESENHO §6/F2).

A assinatura de linha de comando **nao muda**: a unit systemd usa
`python -m pool_proxy -c <config>` (`deploy/pool-proxy.service` e o drop-in `handoff.conf`)
e `--host`/`--port` continuam opcionais, sobrepondo o que veio do YAML.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

from aiohttp import web

from . import config as cfgmod
from . import codec_backend
from . import vault_guard
from .app import App


EXIT_MEDIA_AUTH = 5


class MediaAuthConfigError(ValueError):
    """Configuracao de midia sem chave de cliente nomeada e preenchida."""


def require_media_client_key(settings, environ=None) -> None:
    """F-1145: checar a chave de cliente no arranque, nao no `from_dict`.

    Media e' a unica familia que exige a chave: os handlers nao leem `Authorization` e o
    middleware responde 403 quando `client_key_env` esta vazio. Uma config carregada sem
    ambiente continua possivel (testes, geracao de documentos); quem sobe o processo e'
    que deve falhar cedo, com nome de variavel e sem revelar o valor.
    """
    media = getattr(settings, "media", None)
    if media is None or not getattr(media, "enabled", False):
        return
    env = str(getattr(settings, "client_key_env", "") or "").strip()
    if not env:
        raise MediaAuthConfigError(
            "settings.media.enabled requires settings.client_key_env to name a variable")
    valor = (os.environ if environ is None else environ).get(env, "")
    if not str(valor).strip():
        raise MediaAuthConfigError(
            f"settings.media.enabled requires {env} to be set to a non-empty value")


def run_app_kwargs() -> dict:
    # handler_cancellation: desconexao do cliente cancela o handler mesmo sem escrita (prefill longo)
    return {"handler_cancellation": True}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="pool proxy v1")
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    return ap


def main() -> None:
    a = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    cfg = cfgmod.load(a.config)
    try:
        require_media_client_key(cfg.settings)
    except MediaAuthConfigError as exc:
        print(f"pool-proxy: {exc}", file=sys.stderr)
        raise SystemExit(EXIT_MEDIA_AUTH) from None
    # F-238/t2514: o tmpfs do cofre tem UM dono vivo por vez. Sem esta trava, uma segunda
    # instancia (staging/medicao em porta propria) herda os `handoff_*_dir` da config e
    # apaga os snapshots da outra no `prune_orphan_snapshots` (t2487 §7: 19 snapshots de
    # producao). O guard vive enquanto o processo atende; `POOL_VAULT_OWNER=0` desliga
    # (rollback sem trocar o binario: nao ha' nada a preservar num pool sem cofre).
    guard = None
    if os.environ.get("POOL_VAULT_OWNER", "1").strip() != "0":
        try:
            guard = vault_guard.acquire(cfg)
        except vault_guard.VaultOwnerConflict:
            raise SystemExit(vault_guard.EXIT_OWNER_CONFLICT) from None
    else:
        # t2522: o `/stats` diz POR QUE o guard nao esta' protegendo (nada de "ativo" falso).
        vault_guard.disable("POOL_VAULT_OWNER=0")
        logging.getLogger("pool_proxy.vault_guard").warning(
            "vault_guard: desligado por POOL_VAULT_OWNER=0; o cofre fica sem dono unico "
            "(F-238 inativo)")
    # t2786: chave de codec do frio ligada exige backend NESTE host (kernel nativo ou numpy).
    # Sem isso o `encode_file` rebaixava o `bf16` para `none` com um WARNING, o envelope saia
    # do tamanho da copia crua e o `/stats` continuava dizendo `bf16` — ligar a chave no control-host
    # era indistinguivel de nao ligar (t2785 §2.4). Agora a subida recusa (rc 4) e o `/stats`
    # publica `vault.cold.codec_backend`. `POOL_CODEC_PREFLIGHT=0` sobe mesmo assim, com ERROR
    # no journal e `ok: false` no `/stats` (degradar e' possivel; mudo, nao).
    try:
        codec_backend.preflight(cfg)
    except codec_backend.CodecNoBackend:
        raise SystemExit(codec_backend.EXIT_CODEC_NO_BACKEND) from None
    # t2401 item 2: o processo real persiste os contadores (`<estado>/counters.json`) para
    # que `pool_unit_state_ops_total` e o bloco `virtual_slots` sobrevivam ao restart.
    # `POOL_COUNTERS=0` desliga (rollback sem trocar o binario).
    persist = os.environ.get("POOL_COUNTERS", "1").strip() != "0"
    try:
        web.run_app(App(cfg, persist_counters=persist).build(),
                    host=a.host or cfg.host, port=a.port or cfg.port, **run_app_kwargs())
    finally:
        if guard is not None:
            guard.close()
