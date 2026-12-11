"""`GET /pool/plan` — a previsao read-only da decisao do pool (t2876, alavanca L3/t2866).

A conta mora em `pool_proxy/poolplan.py` (modulo puro, sem `aiohttp`); aqui so' fica a
borda HTTP: query string, autenticacao e os erros como DADOS.

Autenticacao: **a mesma do `/stats`** — a chave do pool (`settings.client_key_env`). O
prefixo `/pool/` inteiro escapa do middleware de chave porque cada verbo tem a sua
(`POOL_DRAIN_KEY`, `POOL_SETUP_KEY`); este caminho e' a excecao declarada em
`http/endpoints.py::_client_auth`, senao o `/plan` nasceria aberto num pool com chave.

Respostas:

* `200` + o retrato (`dry_run: true`);
* `404` + `error.message` para produto/backend/setup desconhecido — e nada de plano;
* `409` + `computed_at: null` quando o estado nao esta' reconciliado ("evidencia
  desconhecida continua desconhecida");
* `404` quando `settings.plan_endpoint: false` (kill switch de uma linha).
"""
from __future__ import annotations

from aiohttp import web

from ..poolplan import PLAN_PATH as PLAN_PATH, PlanUnavailable, UnknownProduct, build


class PlanMixin:
    @staticmethod
    def _plan_int(request: web.Request, name: str, default: int) -> int:
        """Inteiro de query string; lixo vira `default` (leitura nunca e' 400 por isso)."""
        bruto = request.rel_url.query.get(name)
        if bruto is None:
            return default
        try:
            return int(bruto)
        except (TypeError, ValueError):
            return default

    async def plan_ep(self, request: web.Request):
        """`GET /pool/plan?product=<p>[&backend=][&setup=][&tokens=][&max_tokens=]`."""
        if not bool(getattr(self.cfg.settings, "plan_endpoint", True)):
            return web.json_response(
                {"error": {"message": "plan endpoint disabled (settings.plan_endpoint)"}},
                status=404)
        scheduler = getattr(self, "scheduler", None)
        produto = str(request.rel_url.query.get("product") or "").strip()
        if not produto:
            return web.json_response(
                {"error": {"message": "campo 'product' obrigatorio"}}, status=400)
        try:
            corpo = build(
                scheduler,
                product=produto,
                backend=(request.rel_url.query.get("backend") or None),
                setup=(request.rel_url.query.get("setup") or None),
                tokens=self._plan_int(request, "tokens", 0),
                max_tokens=self._plan_int(request, "max_tokens", 512),
                reason=(request.rel_url.query.get("reason") or "manual"),
            )
        except UnknownProduct as exc:
            return web.json_response(
                {"error": {"message": str(exc), "known": exc.products},
                 "computed_at": None}, status=404)
        except PlanUnavailable as exc:
            return web.json_response(
                {"error": {"message": str(exc), "reason": exc.reason},
                 "computed_at": None}, status=409)
        return web.json_response(corpo)
