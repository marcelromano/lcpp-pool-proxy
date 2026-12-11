"""Voz como produto do pool (E1 da F-106): TTS por ladder de alias + pernas de STT.

O pedido chega com `model` = alias (`tts/kokoro-ptbr`, `stt/whisper-palavras`). O alias e'
o contrato: a cadeia e' explicita, o degrau so' desce com `fallback: true` (S1) e
clonagem nunca desce (S2, a validacao garante). Para cada degrau:

1. `admit()` — lease da placa + start da unit, com espera (`hold`) por orcamento POR
   MOTIVO (`wait_window_s`/`wait_busy_s`/`wait_s`), como o `embed.on_demand`;
2. repasse HTTP ao executor (o `estudio-voz` continua dono de torch/G2P/lexico);
3. headers `X-Pool-Media-Backend` + `X-Pool-TTS-Backend`/`X-Pool-STT-Backend`.

`hold: false` dispara o start em segundo plano e responde `503 + Retry-After` na hora.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Callable

from aiohttp import web

from ..config.media import MediaProductCfg
from .backend import ManagedBackend
from .product import ProductStats, Refusal

log = logging.getLogger("pool_proxy.media")

#: rota OpenAI por tipo e header de backend publicado
ROUTES = {"tts": "/v1/audio/speech", "stt": "/v1/audio/transcriptions"}
HEADERS = {"tts": "X-Pool-TTS-Backend", "stt": "X-Pool-STT-Backend", "comfy": "X-Pool-Image-Backend"}
QUEUE_POLL_S = 0.25


def budget_for(p: MediaProductCfg, reason: str) -> float:
    if reason == "window":
        return p.wait_window_s
    if reason in ("busy", "lease"):
        return p.wait_busy_s
    if reason == "loading":
        return p.wait_s
    return 0.0


async def admit(be: ManagedBackend, p: MediaProductCfg, *,
                clock: Callable[[], float] = time.monotonic,
                poll_s: float = QUEUE_POLL_S) -> Refusal | None:
    """Espera o backend ficar pronto dentro do orcamento do motivo vigente."""
    if be.warm:
        return None
    if not p.hold:
        why = be.refusal()
        if why is not None and why.reason != "loading":
            return why
        if why is None:
            asyncio.ensure_future(be.ensure())
        return Refusal("loading", p.retry_after_s)
    t0 = clock()
    last: Refusal | None = None
    while True:
        remaining = max(0.0, max(p.wait_s, p.wait_busy_s, p.wait_window_s) - (clock() - t0))
        try:
            why = await asyncio.wait_for(asyncio.shield(be.ensure()),
                                         timeout=max(0.05, min(remaining, p.wait_s) or 0.05))
        except asyncio.TimeoutError:
            why = Refusal("loading", p.retry_after_s)
        if why is None:
            return None
        last = why
        if clock() - t0 >= budget_for(p, why.reason):
            return last
        await asyncio.sleep(poll_s)


def refusal_response(why: Refusal, product: str, extra: dict[str, str] | None = None) -> web.Response:
    status = 429 if why.reason == "queue_full" else 503
    if why.reason == "unknown_alias":
        status = 404
    headers = {"Retry-After": str(max(1, int(why.retry_after_s))), "X-Pool-Reason": why.reason,
               "X-Pool-Media-Product": product}
    headers.update(extra or {})
    body = {"error": {"message": f"midia {product}: {why.reason}"
                      + (f" ({why.detail})" if why.detail else ""),
                      "type": "pool_media_unavailable", "code": why.reason}}
    return web.json_response(body, status=status, headers=headers)


class VoiceProduct:
    """Produto `tts` ou `stt`: alias -> cadeia de `ManagedBackend`."""

    def __init__(self, cfg: MediaProductCfg, backends: dict[str, ManagedBackend],
                 session_getter: Callable[[], Any], *,
                 clock: Callable[[], float] = time.monotonic,
                 on_demand: Callable[[str], None] | None = None) -> None:
        self.on_demand = on_demand or (lambda product: None)
        self.cfg = cfg
        self.name = cfg.name
        self.kind = cfg.kind
        self.backends = backends
        self.session_getter = session_getter
        self.clock = clock
        self.queued = 0
        self.stats_ = ProductStats()

    @property
    def route(self) -> str:
        return ROUTES[self.kind]

    def owns_model(self, model: str | None) -> bool:
        return bool(model) and model in self.cfg.aliases

    def demands(self):
        return [b.demand() for b in self._mine()]

    def _mine(self) -> list[ManagedBackend]:
        names = {bn for a in self.cfg.aliases.values() for bn in a.chain}
        return [self.backends[n] for n in sorted(names)]

    async def handle(self, request: web.Request, body: bytes, model: str) -> web.StreamResponse:
        self.stats_.requests += 1
        alias = self.cfg.aliases.get(model)
        if alias is None:
            why = Refusal("unknown_alias", 1, model)
            self.stats_.refuse(why.reason)
            return refusal_response(why, self.name)
        if self.cfg.max_queue and self.queued >= self.cfg.max_queue:
            why = Refusal("queue_full", self.cfg.retry_after_s)
            self.stats_.refuse(why.reason)
            return refusal_response(why, self.name)
        self.on_demand(self.name)
        t0 = self.clock()
        chain = alias.chain if alias.fallback else alias.chain[:1]
        last: Refusal | None = None
        tried: list[str] = []
        for i, bn in enumerate(chain):
            be = self.backends[bn]
            tried.append(bn)
            self.queued += 1
            try:
                why = await admit(be, self.cfg, clock=self.clock)
            finally:
                self.queued -= 1
            if why is not None:
                last = why
                continue
            self.stats_.wait(self.clock() - t0)
            resp = await self._forward(request, body, be, model, degrau=i)
            if resp is not None:
                return resp
            last = Refusal("unavailable", self.cfg.retry_after_s, f"{bn}: repasse falhou")
        why = last or Refusal("unavailable", self.cfg.retry_after_s)
        self.stats_.refuse(why.reason)
        return refusal_response(why, self.name, {"X-Pool-Media-Tried": ",".join(tried)})

    def _rewrite(self, request: web.Request, body: bytes, be: ManagedBackend) -> bytes:
        if not be.cfg.model or "json" not in (request.content_type or ""):
            return body
        try:
            data = json.loads(body or b"{}")
        except ValueError:
            return body
        if isinstance(data, dict):
            data["model"] = be.cfg.model
            return json.dumps(data).encode()
        return body

    async def _forward(self, request: web.Request, body: bytes, be: ManagedBackend,
                       model: str, degrau: int) -> web.StreamResponse | None:
        import aiohttp
        url = be.cfg.url.rstrip("/") + (be.cfg.path or self.route)
        headers = {"Content-Type": request.headers.get("Content-Type", "application/json")}
        be.enter()
        try:
            session = self.session_getter()
            async with session.post(url, data=self._rewrite(request, body, be), headers=headers,
                                    timeout=aiohttp.ClientTimeout(total=self.cfg.request_timeout_s),
                                    allow_redirects=False) as r:
                payload = await r.read()
                if r.status >= 500 and degrau + 1 < len(self.cfg.aliases[model].chain) \
                        and self.cfg.aliases[model].fallback:
                    log.warning("media: %s respondeu %s; descendo degrau", be.name, r.status)
                    return None
                out = web.Response(body=payload, status=r.status, headers={
                    "Content-Type": r.headers.get("Content-Type", "application/octet-stream"),
                    "X-Pool-Media-Product": self.name, "X-Pool-Media-Backend": be.name,
                    HEADERS[self.kind]: be.name, "X-Pool-Media-Degrau": str(degrau)})
                if r.status < 400:
                    self.stats_.served += 1
                    self.stats_.last_backend = be.name
                return out
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            log.warning("media: repasse a %s falhou (%s)", be.name, type(exc).__name__)
            return None
        finally:
            be.leave()

    async def fence(self, unit: str | None = None) -> bool:
        ok = True
        for be in self._mine():
            ok = await be.fence(unit) and ok
        return ok

    def stats(self) -> dict[str, Any]:
        return {"kind": self.kind, "queued": self.queued, **self.stats_.as_dict(),
                "aliases": {a: {"chain": c.chain, "fallback": c.fallback, "clone": c.clone,
                                "words": c.words} for a, c in self.cfg.aliases.items()}}

    async def close(self) -> None:
        return None
