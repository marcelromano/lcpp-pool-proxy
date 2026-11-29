"""Tabela de rotas do pool-proxy (DESENHO §3/§6 F5).

Extraido verbatim de `App.build()`: mesmas rotas, mesmos metodos, mesmos codigos.
A superficie externa (7 rotas de texto + as de testjobs) e contrato: ver DESENHO §5.
"""
from __future__ import annotations

from aiohttp import web


class RoutesMixin:
    #: ---- rotas ---------------------------------------------------------
    def build(self) -> web.Application:
        app = web.Application(client_max_size=256 * 1024 * 1024, middlewares=[self._request_metrics, self._client_auth])
        app.router.add_post("/v1/chat/completions", self.chat)
        app.router.add_post("/v1/embeddings", self.nontext.handle)
        app.router.add_post("/v1/ocr", self.nontext.handle)
        from ..stt import OPENAI, LEGACY
        app.router.add_post(OPENAI, self.stt.handle)
        app.router.add_post(LEGACY, self.stt.handle)
        app.router.add_get("/v1/models", self.models)
        app.router.add_get("/health", self.health)
        app.router.add_get("/metrics", self.metrics_ep)
        app.router.add_get("/stats", self.stats_ep)
        # t2311: visao de residencia por sessao (`resident: vram|host|absent`). Aditiva e
        # read-only: nao muda nenhuma rota existente e nao executa save/restore.
        app.router.add_get("/slots", self.slots_ep)
        app.router.add_post("/pool/drain", self.drain_ep)
        app.router.add_post("/pool/resume", self.drain_ep)
        # t2160: troca de setup do parque (S-AG/S-MIX/S-35N) pelo scheduler.
        app.router.add_post("/pool/setup", self.setup_ep)
        app.router.add_get("/pool/setup", self.setup_ep)
        if self.testjobs is not None:
            self.testjobs.add_routes(app)
        app.on_startup.append(self._start)
        app.on_cleanup.append(self._stop)
        return app
