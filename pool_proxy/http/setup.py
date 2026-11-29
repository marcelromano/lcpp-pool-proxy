"""Troca de setup do parque por HTTP — `POST/GET /pool/setup` (t2160).

O setup (S-AG / S-MIX / S-35N) e um conjunto fechado de placements. A troca real e do
`GlobalScheduler.switch_setup` (drain -> migra sessoes -> para a engine que sai -> sobe a
que entra -> readmite); ela leva dezenas de segundos, entao o endpoint **aceita** (202) e
a troca corre em background. O cliente acompanha em `/stats`:

    scheduler.setup        setup ativo
    scheduler.switching    alvo da troca em andamento (null = nenhuma)
    scheduler.last_switch  {from,to,reason,ok,error,seconds,...} da ultima troca

Autenticacao: `/pool/*` esta fora do middleware de chave do pool (como `/pool/drain`), e
cada endpoint tem a sua. Aqui vale `POOL_SETUP_KEY` e, para nao exigir um segredo novo no
parque, tambem `POOL_DRAIN_KEY` (quem ja pode drenar o pool ja pode escolher o setup).
Sem nenhuma das duas no ambiente o endpoint responde 401 (fail-closed): a troca para e
sobe engine, nao e leitura.
"""
from __future__ import annotations

import hmac
import os

from aiohttp import web


class SetupMixin:
    @staticmethod
    def _setup_keys() -> tuple[str, ...]:
        return tuple(k for k in (os.environ.get("POOL_SETUP_KEY", ""),
                                 os.environ.get("POOL_DRAIN_KEY", "")) if k)

    def _setup_authorized(self, request: web.Request) -> bool:
        keys = self._setup_keys()
        if not keys:
            return False
        got = request.headers.get("Authorization", "")
        got = got[7:] if got.startswith("Bearer ") else ""
        return any(hmac.compare_digest(got.encode(), key.encode()) for key in keys)

    def _setup_state(self) -> dict:
        scheduler = getattr(self, "scheduler", None)
        units = getattr(self, "units", None)
        if scheduler is None:
            return {"enabled": False, "setup": None, "modes": [], "switching": None,
                    "last_switch": None}
        return {
            "enabled": True,
            "setup": scheduler.setup,
            "declared": scheduler.units_cfg.default_mode,
            "modes": scheduler.setup_modes(),
            "switching": scheduler.switching,
            "pinned": bool(getattr(units, "pinned", False)) if units is not None else False,
            "actuator": bool(getattr(getattr(scheduler, "ops", None), "controls_engines", False)),
            "last_switch": dict(scheduler.last_switch) if scheduler.last_switch else None,
        }

    async def setup_ep(self, request: web.Request):
        """GET = estado; POST {"setup": "...", "reason": "..."} = agenda a troca."""
        if not self._setup_authorized(request):
            return web.json_response({"error": {"message": "unauthorized"}}, status=401)
        scheduler = getattr(self, "scheduler", None)
        if scheduler is None or not scheduler.units_cfg.modes:
            return web.json_response({"error": {"message": "scheduler de unidades desligado"}},
                                     status=409)
        if request.method == "GET":
            return web.json_response(self._setup_state())
        try:
            body = await request.json()
        except Exception:      # noqa: BLE001 - corpo invalido e erro do cliente
            return web.json_response({"error": {"message": "json invalido"}}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"error": {"message": "corpo deve ser um objeto"}},
                                     status=400)
        target = str(body.get("setup") or body.get("mode") or "").strip()
        if not target:
            return web.json_response({"error": {"message": "campo 'setup' obrigatorio",
                                                "modes": scheduler.setup_modes()}}, status=400)
        reason = str(body.get("reason") or "manual").strip()[:64] or "manual"
        try:
            info = scheduler.start_setup_switch(target, reason)
        except ValueError as exc:
            return web.json_response({"error": {"message": str(exc),
                                                "modes": scheduler.setup_modes()}}, status=400)
        except RuntimeError as exc:
            return web.json_response({"error": {"message": str(exc)}},
                                     status=409, headers={"Retry-After": "5"})
        return web.json_response({**info, "state": self._setup_state()}, status=202)
