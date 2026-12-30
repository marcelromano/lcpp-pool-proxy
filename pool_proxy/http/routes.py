"""Tabela de rotas do pool-proxy (DESENHO §3/§6 F5).

Extraido verbatim de `App.build()`: mesmas rotas, mesmos metodos, mesmos codigos.
A superficie externa (7 rotas de texto + as de testjobs) e contrato: ver DESENHO §5.
"""
from __future__ import annotations

from aiohttp import web

from ..obs import logredact
from ..poolplan import PLAN_PATH


class RoutesMixin:
    #: ---- rotas ---------------------------------------------------------
    async def embeddings(self, request):
        """`POST /v1/embeddings`: produto sob demanda (t2654) ou repasse `nontext`.

        O `nontext` continua sendo o caminho de quem declara `nontext_routes` (o
        candidato da backend-e); o produto sob demanda so' atende os `model` do seu bloco
        (`embed.models`), que a validacao proibe de repetir em `nontext_routes`.
        """
        embed = getattr(self, "embed", None)
        if embed is not None and await embed.owns(request):
            return await embed.handle(request)
        return await self.nontext.handle(request)

    def build(self) -> web.Application:
        # t2520 #3: o parser do aiohttp escreve a linha do cabecalho inteira no traceback de
        # `BadHttpMessage` (`Missing expected CR after header value`) — inclusive o valor
        # de `Authorization`. O filtro roda antes de qualquer handler formatar (instalacao
        # idempotente; sem configuracao) e cobre tambem `aiohttp.access`.
        logredact.install()
        app = web.Application(client_max_size=256 * 1024 * 1024, middlewares=[self._request_metrics, self._client_auth])
        app.router.add_post("/v1/chat/completions", self.chat)
        # t2654: `/v1/embeddings` e' UM caminho para dois produtos: o embedder sob demanda
        # (quando o `model` do corpo e' dele) e o repasse `nontext` de sempre. O despacho e'
        # por corpo, nao por rota, para o cliente nao precisar de outro endpoint.
        app.router.add_post("/v1/embeddings", self.embeddings)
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
        # t2653/F-523: descarte de snapshots do cofre por backend/produto/familia/identidade
        # (dry-run por padrao). Autenticado pela chave do dreno (`POOL_DRAIN_KEY`).
        app.router.add_post("/pool/vault/purge", self.vault_purge_ep)
        # t2160: troca de setup do parque (S-AG/S-MIX/S-35N) pelo scheduler.
        app.router.add_post("/pool/setup", self.setup_ep)
        app.router.add_get("/pool/setup", self.setup_ep)
        # t2876/L3: previsao READ-ONLY da decisao ("o que aconteceria se eu pedisse X
        # agora"). Autenticada como o `/stats`; nao e' substituto de nenhuma rota.
        app.router.add_get(PLAN_PATH, self.plan_ep)
        if self.testjobs is not None:
            self.testjobs.add_routes(app)
        # F-106: rotas de midia so' existem com `settings.media.enabled`.
        if getattr(self, "media", None) is not None:
            self.media.add_routes(app)
        app.on_startup.append(self._start)
        app.on_cleanup.append(self._stop)
        return app
