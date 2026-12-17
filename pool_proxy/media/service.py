"""Servico de midia do pool: monta broker/backends/produtos e publica as rotas (F-106).

Inerte sem `settings.media.enabled` (o `App` nem instancia). Rotas:

* `POST /v1/audio/speech`                         — TTS (alias no `model` do JSON)
* `POST /pool/media/v1/audio/transcriptions`      — STT de midia (ex.: `words[]`), rota
  PROPRIA: a cadeia `settings.stt` continua dona de `/v1/audio/transcriptions` (§3.2.1)
* `POST /pool/media/comfy/{product}/jobs`         — 202 + job
* `GET|DELETE /pool/media/comfy/jobs/{job_id}`
* `GET /pool/media/stats`                         — produto -> backend, fila, espera, motivo
"""
from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, Callable

from aiohttp import web

from ..config.media import MediaCfg
from .backend import ManagedBackend
from .broker import LocalCardBroker, scheduler_gate
from .comfy import ComfyProduct
from .modular_bridge import MediaPresetActuator, note_demand, presets_for
from .product import Refusal
from .voice import VoiceProduct, refusal_response

STT_ROUTE = "/pool/media/v1/audio/transcriptions"
def multipart_model(body: bytes) -> str | None:
    """Campo `model` de um corpo multipart (sem consumir o stream; o corpo segue intacto)."""
    body = body or b""
    if not body.startswith(b"--"):
        return None
    crlf = b"\r\n"
    boundary = body.split(crlf, 1)[0]
    for part in body.split(boundary)[1:]:
        head, sep, value = part.partition(crlf + crlf)
        if sep and b'name="model"' in head and b"filename=" not in head:
            text = value[:-2] if value.endswith(crlf) else value
            return text.decode("utf-8", "replace").strip()[:200] or None
    return None


def make_probe(session_getter: Callable[[], Any]):
    async def probe(url: str) -> bool:
        import asyncio

        import aiohttp
        try:
            async with session_getter().get(url, timeout=aiohttp.ClientTimeout(total=2),
                                            allow_redirects=False) as r:
                return r.status == 200
        except (aiohttp.ClientError, asyncio.TimeoutError):
            return False
    return probe


def make_actuator(cfg: MediaCfg, base_actuator_cfg: Any = None):
    """Atuador `engine-ctl` com as units de midia (mesmo transporte do t2160)."""
    from ..config.schema import ActuatorCfg, ActuatorEngineCfg
    from ..units import EngineActuator
    engines = {b.name: ActuatorEngineCfg(host=b.host, unit=b.unit)
               for b in cfg.backends.values() if not b.always_on}
    base = base_actuator_cfg if base_actuator_cfg is not None else ActuatorCfg()
    act = EngineActuator(replace(base, enabled=True, engines=engines, command=list(cfg.command),
                                 action_timeout_s=cfg.action_timeout_s))
    return act.run


class MediaService:
    def __init__(self, cfg: MediaCfg, *, broker: Any, actuator, probe,
                 session_getter: Callable[[], Any], clock=None,
                 on_demand: Callable[[str], None] | None = None) -> None:
        import time
        self.cfg = cfg
        self.broker = broker
        #: `sidecar_fence` so' combina sidecars com atuador.
        self.actuator = actuator
        clock = clock or time.monotonic
        self.clock = clock
        # idle/exclusive vem do produto que usa o backend
        idle: dict[str, float] = {}
        exclusive: set[str] = set()
        for p in cfg.products.values():
            names = p.instances if p.kind == "comfy" else [bn for a in p.aliases.values() for bn in a.chain]
            for n in names:
                idle[n] = min(idle.get(n, p.idle_s), p.idle_s)
                if p.kind == "comfy":
                    exclusive.add(n)
        self.backends = {n: ManagedBackend(b, broker, actuator, probe, idle_s=idle.get(n, 300.0),
                                           exclusive=n in exclusive, clock=clock)
                         for n, b in cfg.backends.items()}
        self.products: dict[str, Any] = {}
        for name, p in cfg.products.items():
            cls = ComfyProduct if p.kind == "comfy" else VoiceProduct
            self.products[name] = cls(p, self.backends, session_getter, clock=clock,
                                      on_demand=on_demand)
            if p.kind == "comfy":
                self.products[name].card_vram = dict(getattr(broker, "exclusive_cards", cfg.cards))

    @classmethod
    def from_app(cls, app: Any) -> "MediaService":
        cfg = app.cfg.settings.media
        setups = sorted({s for p in cfg.products.values() if p.kind != "comfy" for s in p.setups})
        gate = scheduler_gate(app, setups or None)

        def retry_after(unit: str, reason: str) -> int:
            try:
                eta = app.scheduler.gpu_windows.remaining_s((unit,))
            except Exception:      # noqa: BLE001
                eta = None
            base = 10
            if reason == "window" and isinstance(eta, (int, float)) and eta >= 0:
                return max(base, int(eta) + 1)
            return base

        def demand_gate(demand):
            if not demand.exclusive:
                return gate(demand.unit)
            active = app.scheduler.setup
            runtime = getattr(getattr(app.scheduler, "unit_router", None), "runtime_modes", {})
            known = active in app.scheduler.units_cfg.modes or active in runtime
            if not any((active in p.setups or (active in runtime and bool(p.setups)))
                       and demand.owner in p.instances
                       for p in cfg.products.values() if p.kind == "comfy"):
                return "setup"
            if not known or any(
                demand.unit in placement.units
                for placement in app.scheduler.placements_for_setup(active)
            ):
                return "setup"
            return None

        broker = LocalCardBroker(scheduler_gate(app), cfg.cards, retry_after,
                                 demand_gate=demand_gate, exclusive_cards={})
        getter = lambda: app.session      # noqa: E731 - a sessao nasce no startup
        return cls(cfg, broker=broker,
                   actuator=make_actuator(cfg, app.cfg.settings.units.actuator),
                   probe=make_probe(getter), session_getter=getter, clock=app.clock.now
                   if hasattr(getattr(app, "clock", None), "now") else None,
                   on_demand=lambda product: note_demand(app, product))

    # ---- roteamento ------------------------------------------------------
    def _voice(self, kind: str, model: str | None) -> VoiceProduct | None:
        for p in self.products.values():
            if isinstance(p, VoiceProduct) and p.kind == kind and p.owns_model(model):
                return p
        return None

    async def tts(self, request: web.Request) -> web.StreamResponse:
        body = await request.read()
        try:
            model = (json.loads(body or b"{}") or {}).get("model")
        except (ValueError, AttributeError):
            model = None
        p = self._voice("tts", model)
        if p is None:
            return refusal_response(Refusal("unknown_alias", 1, str(model)), "tts")
        return await p.handle(request, body, model)

    async def stt(self, request: web.Request) -> web.StreamResponse:
        body = await request.read()
        model = (request.query.get("model") or request.headers.get("X-Pool-Media-Model")
                 or multipart_model(body))
        p = self._voice("stt", model)
        if p is None:
            return refusal_response(Refusal("unknown_alias", 1, str(model)), "stt")
        return await p.handle(request, body, model)

    async def comfy_submit(self, request: web.Request) -> web.Response:
        p = self.products.get(request.match_info["product"])
        if not isinstance(p, ComfyProduct):
            return refusal_response(Refusal("unknown_alias", 1, request.match_info["product"]), "comfy")
        try:
            data = await request.json()
        except ValueError:
            return web.json_response({"error": "json invalido"}, status=400)
        if not isinstance(data, dict) or type(data.get("priority", 0)) is not int:
            return web.json_response({"error": "objeto JSON com priority inteiro esperado"}, status=400)
        got = p.submit(str(data.get("workflow", "")), data.get("prompt") or {},
                       data.get("priority", 0))
        if isinstance(got, Refusal):
            return refusal_response(got, p.name)
        return web.json_response(got.public(), status=202,
                                 headers={"X-Pool-Job": got.id, "X-Pool-Media-Product": p.name,
                                          "Location": f"/pool/media/comfy/jobs/{got.id}"})

    def _job(self, job_id: str):
        for p in self.products.values():
            if isinstance(p, ComfyProduct) and job_id in p.jobs:
                return p, p.jobs[job_id]
        return None, None

    async def comfy_job(self, request: web.Request) -> web.Response:
        p, job = self._job(request.match_info["job_id"])
        if job is None:
            return web.json_response({"error": "job desconhecido"}, status=404)
        if request.method == "DELETE":
            ok = p.cancel(job.id)
            return web.json_response(job.public(), status=(200 if job.state == "cancelled" else 202) if ok else 409)
        return web.json_response(job.public(), headers={"X-Pool-Job": job.id})

    async def stats_ep(self, request: web.Request) -> web.Response:
        return web.json_response(self.stats())

    def add_routes(self, app: web.Application) -> None:
        if any(isinstance(p, VoiceProduct) and p.kind == "tts" for p in self.products.values()):
            app.router.add_post("/v1/audio/speech", self.tts)
        if any(isinstance(p, VoiceProduct) and p.kind == "stt" for p in self.products.values()):
            app.router.add_post(STT_ROUTE, self.stt)
        if any(isinstance(p, ComfyProduct) for p in self.products.values()):
            app.router.add_post("/pool/media/comfy/{product}/jobs", self.comfy_submit)
            app.router.add_get("/pool/media/comfy/jobs/{job_id}", self.comfy_job)
            app.router.add_delete("/pool/media/comfy/jobs/{job_id}", self.comfy_job)
        app.router.add_get("/pool/media/stats", self.stats_ep)

    # ---- interface de produto / observabilidade (E6) ------------------------
    async def fence(self, unit: str | None = None) -> bool:
        ok = True
        for p in self.products.values():
            ok = await p.fence(unit) and ok
        return ok

    @property
    def preset_actuator(self) -> MediaPresetActuator:
        """Atuador por preset para o F-870 (fase 3: combinacoes livres)."""
        return MediaPresetActuator(self)

    def modular_presets(self) -> dict[str, dict[str, Any]]:
        return presets_for(self.cfg)

    def stats(self) -> dict[str, Any]:
        return {"products": {n: p.stats() for n, p in self.products.items()},
                "modular_presets": sorted(self.modular_presets()),
                "backends": {n: b.stats() for n, b in self.backends.items()},
                "leases": self.broker.snapshot()}

    def metrics_lines(self) -> list[str]:
        out = ["# TYPE pool_media_up gauge", "# TYPE pool_media_requests_total counter",
               "# TYPE pool_media_refused_total counter", "# TYPE pool_media_wait_p50_seconds gauge"]
        for n, b in self.backends.items():
            out.append(f'pool_media_up{{backend="{n}",card="{b.card}"}} {1 if b.warm else 0}')
        for n, p in self.products.items():
            s = p.stats()
            out.append(f'pool_media_requests_total{{product="{n}"}} {s["requests"]}')
            out.append(f'pool_media_served_total{{product="{n}"}} {s["served"]}')
            for reason, c in sorted(s["refused"].items()):
                out.append(f'pool_media_refused_total{{product="{n}",reason="{reason}"}} {c}')
            if s["wait_p50_s"] is not None:
                out.append(f'pool_media_wait_p50_seconds{{product="{n}"}} {s["wait_p50_s"]}')
        return out

    def start(self) -> None:
        for p in self.products.values():
            if isinstance(p, ComfyProduct):
                p.start()

    async def close(self) -> None:
        for p in self.products.values():
            await p.close()
        for b in self.backends.values():
            await b.close()
