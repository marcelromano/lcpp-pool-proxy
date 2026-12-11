"""`POST /pool/vault/purge` — descarte de snapshots do cofre por filtro (t2653/F-523).

Por que um endpoint e nao um verbo no `/pool/setup`: o cofre e' do **scheduler**, tem estado
proprio (indice duravel, tier frio, historico) e a operacao que precisa dele — "troquei a
engine deste backend, jogue fora o que nao volta" — roda com o pool no ar, entre o dreno e a
promocao. Fica portanto ao lado de `/pool/drain` e `/pool/resume`, com a **mesma** chave de
manutencao (`POOL_DRAIN_KEY`): quem pode parar a placa pode descartar o cofre dela.

Regras do corpo (todas verificadas aqui, nao no scheduler):

* ao menos UMA procedencia (`backend`/`product`/`family`/`state_layout`/`state_version`/
  `older_than`) — sem filtro nao existe pedido, so' um acidente;
* `dry_run` e' o **default** (lista o que sairia, com contagem e bytes); `dry_run: false`
  executa;
* chave desconhecida = 400 (nome de campo errado nao pode virar "descarta tudo");
* `include_unknown: true` inclui o blob cuja identidade NAO pode ser provada (linha legada do
  indice, copia so' no tier frio, cabecalho ilegivel) — default `false` porque apagar o que
  nao se sabe o que e' e' a operacao que ninguem quer por acidente.
* t2921: `older_than` (`"6h"`, `"30m"`, `"2d"` ou segundos) e' o eixo de IDADE, independente
  da identidade — combinado com `backend`/`state_layout` vira "o obsoleto que ja' esta' parado
  ha' 6 h", e sozinho vira "descarta o que ninguem tocou em 6 h".
"""
from __future__ import annotations

import hmac
import os

from aiohttp import web

#: chave de manutencao: a mesma do dreno (`/pool/drain`), por decisao de escopo da t2653.
KEY_ENV = "POOL_DRAIN_KEY"


def _catalogo() -> tuple[tuple[str, ...], tuple[str, ...], int, int]:
    """`(filtros, opcoes, limite_padrao, limite_max)` do dono da politica.

    Import tardio de propósito: `pool_proxy.app` monta o `scheduler` dentro do `__init__`
    (custo de subida) e o modulo HTTP nao precisa arrastar o pacote inteiro so' para conhecer
    o nome dos campos. Uma fonte de verdade (`scheduler/vaultpurge.py`), sem acoplar a
    importacao.
    """
    from ..scheduler.vaultpurge import FILTROS, LIMITE_MAX, LIMITE_PADRAO, OPCOES
    return tuple(FILTROS), tuple(OPCOES), int(LIMITE_PADRAO), int(LIMITE_MAX)


def _idades() -> tuple:
    """Parser de `older_than` (o dono da conversao e' `scheduler/vaultpurge.py`)."""
    from ..scheduler.vaultpurge import OLDER_THAN_UNITS, parse_older_than
    return parse_older_than, tuple(sorted(OLDER_THAN_UNITS))


def authorized(request: web.Request) -> bool:
    """`Authorization: Bearer <POOL_DRAIN_KEY>`; sem chave configurada ninguem entra (401)."""
    want = os.environ.get(KEY_ENV, "")
    got = request.headers.get("Authorization", "")
    return bool(want) and hmac.compare_digest(got.encode(), ("Bearer " + want).encode())


def parse_purge_request(body) -> tuple[dict, str]:
    """Valida o corpo: ``(filtros, motivo)``; `motivo` vazio = aceito.

    Devolve o dicionario ja normalizado (strings sem espaco, `state_version` inteiro,
    `older_than` em SEGUNDOS, `limit` dentro da faixa) — o scheduler nunca ve um valor cru
    da rede.
    """
    if not isinstance(body, dict):
        return {}, "body must be a JSON object"
    filtros_aceitos, opcoes, limite_padrao, limite_max = _catalogo()
    desconhecidas = sorted(set(body) - set(filtros_aceitos) - set(opcoes))
    if desconhecidas:
        return {}, f"unknown field(s): {', '.join(desconhecidas)}"
    filtros: dict = {}
    for campo in filtros_aceitos:
        if campo not in body:
            continue
        valor = body[campo]
        if campo == "state_version":
            if type(valor) is not int or valor < 1:
                return {}, "state_version must be a positive integer"
            filtros[campo] = valor
            continue
        if campo == "older_than":
            # t2921: ACEITA `3600` (segundos) ou `"6h"`/`"30m"`/`"2d"`/`"90s"`; o valor sai
            # daqui em segundos para o corpo do `/stats` ser o mesmo em qualquer forma.
            converter, unidades = _idades()
            segundos = converter(valor)
            if segundos is None:
                return {}, ("older_than must be a positive integer of seconds or a string "
                            "like 6h/30m/2d (units: " + "/".join(u for u in unidades if u)
                            + ")")
            filtros[campo] = segundos
            continue
        if not isinstance(valor, str) or not valor.strip():
            return {}, f"{campo} must be a non-empty string"
        filtros[campo] = valor.strip()
    if not any(campo in filtros for campo in filtros_aceitos):
        return {}, ("require at least one of: backend, product, family, state_layout, "
                    "state_version, older_than")
    for opcao in ("dry_run", "include_unknown"):
        if opcao in body:
            if not isinstance(body[opcao], bool):
                return {}, f"{opcao} must be a boolean"
            filtros[opcao] = body[opcao]
    if "limit" in body:
        limite = body["limit"]
        if type(limite) is not int or not 1 <= limite <= limite_max:
            return {}, f"limit must be an integer 1..{limite_max}"
        filtros["limit"] = limite
    else:
        filtros["limit"] = limite_padrao
    return filtros, ""


class VaultPurgeEndpointMixin:
    """Rota do descarte do cofre (composicao no `App`, ao lado do dreno)."""

    async def vault_purge_ep(self, request: web.Request):
        if not authorized(request):
            return web.json_response({"error": "unauthorized"}, status=401)
        scheduler = getattr(self, "scheduler", None)
        if scheduler is None or not hasattr(scheduler, "vault_purge"):
            # Sem scheduler (unidades desligadas) nao ha' cofre: a rota nao pode mentir
            # "0 descartado" — quem chamou precisa saber que nao ha' onde descartar.
            return web.json_response(
                {"error": {"message": "scheduler disabled; no vault"}}, status=503)
        try:
            body = await request.json()
        except Exception:      # noqa: BLE001 - corpo invalido e' 400, nunca 500
            return web.json_response({"error": "invalid json"}, status=400)
        filtros, motivo = parse_purge_request(body)
        if motivo:
            return web.json_response({"error": "invalid purge request", "detail": motivo},
                                     status=400)
        apply = not filtros.get("dry_run", True)
        try:
            saida = scheduler.vault_purge(filtros, apply=apply)
        except Exception as exc:      # noqa: BLE001 - o cofre nunca derruba o pool
            return web.json_response({"error": "purge failed",
                                      "detail": type(exc).__name__}, status=500)
        if saida.get("refused"):
            # Troca de setup em curso: as sessoes estao sendo migradas/estacionadas agora.
            return web.json_response(saida, status=409)
        return web.json_response(saida)
