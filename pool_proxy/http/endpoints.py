"""Endpoints de leitura e middlewares do pool-proxy (DESENHO §3/§6 F5).

Extraido verbatim de `app.py`: `/health`, `/v1/models`, `/stats`, `/metrics` e os dois
middlewares (`_request_metrics`, `_client_auth`). Nenhuma regra mudou; os corpos JSON,
codigos e o formato Prometheus sao os mesmos (consumidos por
`scripts/deploy/pp-metrics-fetch.sh`).
"""
from __future__ import annotations

import asyncio
import hmac
import os

from aiohttp import web

from .. import request_log


class EndpointsMixin:
    #: ---- middlewares ---------------------------------------------------
    @web.middleware
    async def _request_metrics(self, request: web.Request, handler):
        if request.path not in ("/v1/chat/completions", "/v1/embeddings", "/v1/ocr") or request.method != "POST":
            return await handler(request)
        route = request.path
        started = self.clock.now()
        status = "500"
        request_log.begin(request)
        try:
            response = await handler(request)
            status = str(response.status)
            return response
        except BaseException as exc:
            status = str(getattr(exc, "status", 500))
            raise
        finally:
            self.metrics._safe(self.metrics.http_request, route, status)
            self.metrics._safe(self.metrics.duration, route, self.clock.now() - started)
            request_log.finish(request, status)

    @web.middleware
    async def _client_auth(self, request: web.Request, handler):
        """Exige `Authorization: Bearer <chave>` se settings.client_key_env estiver definido (exceto /health)."""
        env = self.cfg.settings.client_key_env
        #/D7: o endpoint de jobs de teste tem chave PROPRIA (header x-pool-test-token);
        # nao aceita a chave do pool e nao e liberado por ela.
        if request.path.startswith("/pool/"):
            return await handler(request)
        if env and request.path != "/health":
            want = os.environ.get(env, "")
            got = request.headers.get("Authorization", "")
            got = got[7:] if got.startswith("Bearer ") else ""
            if not want or not hmac.compare_digest(got.encode(), want.encode()):
                return web.json_response({"error": {"message": "unauthorized"}}, status=401)
        return await handler(request)

    # ---- endpoints simples -----------------------------------------------
    async def health(self, _r):
        if not self._started or (getattr(self, 'tier_worker', None) and self.tier_worker.last_error):
            return web.json_response({'status': 'down', 'reason': self.kv_tiers_blocker or 'tier_worker_error'}, status=503)
        up = [n for n, st in self.pool.states.items() if st.healthy and not st.operation_blocked]
        body = {"status": "ok" if up else "down", "backends_up": up,
                "backends_down": [n for n in self.pool.states if n not in up]}
        return web.json_response(body, status=200 if up else 503)

    async def models(self, _r):
        return web.json_response({"object": "list", "data": [
            {"id": m, "object": "model", "owned_by": "pool-proxy"} for m in self.cfg.models]})

    async def stats_ep(self, _r):
        """Fases do save/restore + linha de orcamento (/P5+P1).

        So agregados e amostras sem chave logica (``key_class``); o nome do arquivo de
        sessao nunca sai daqui. ``?recent=N`` limita as amostras (default 20, max 100).
        """
        try:
            recent = int(_r.rel_url.query.get('recent', 20))
        except (TypeError, ValueError):
            recent = 20
        recent = max(0, min(recent, 100))
        from .drain import status
        body = {'tiers': None, 'phases': {}, 'budget': None,
                'drain': {name: status(st) for name, st in self.pool.states.items()}}
        #: as flags do P2 sao do Settings, entao aparecem SEMPRE (o D2 pode estar
        # inerte e as flags continuam auditaveis). Nenhuma delas liga nada aqui.
        body['flags'] = {'handoff_tier': bool(getattr(self.cfg.settings, 'kv_tiers_handoff', False)),
                         'prefetch': bool(getattr(self.cfg.settings, 'kv_tiers_prefetch', False)),
                         'prefetch_mode': getattr(self.cfg.settings, 'kv_tiers_prefetch_mode', None),
                         'prefetch_wait_s': getattr(self.cfg.settings, 'kv_tiers_prefetch_wait_s', 0.0),
                         'audit_retry_s': getattr(self.cfg.settings, 'kv_tiers_audit_retry_s', 0.0),
                         'audit_sweep_s': getattr(self.cfg.settings, 'kv_tiers_audit_sweep_s', 0.0)}
        if self.tiers is not None:
            body['tiers'] = {'backends': sorted(getattr(self, 'tier_backends', ())),
                             'activation_blocked': self.kv_tiers_blocker}
            try:
                phase_stats = await asyncio.to_thread(self.tiers.phase_stats, recent)
            except Exception as exc:  # /stats nunca derruba o pool
                body['error'] = type(exc).__name__
            else:
                body['phases'] = phase_stats['summary']
                body['recent'] = phase_stats['recent']
                body['budget'] = phase_stats['budget']
                body['flags'].update(phase_stats['flags'])
                body['audit'] = phase_stats.get('audit')
                body['prefetch'] = phase_stats.get('prefetch')
                body['flags']['handoff_tier'] = bool(getattr(
                    self.cfg.settings, 'kv_tiers_handoff', False))
                body['flags']['prefetch_wait_s'] = getattr(
                    self.cfg.settings, 'kv_tiers_prefetch_wait_s', 0.0)
                body['flags']['audit_retry_s'] = getattr(
                    self.cfg.settings, 'kv_tiers_audit_retry_s', 0.0)
                body['flags']['audit_sweep_s'] = getattr(
                    self.cfg.settings, 'kv_tiers_audit_sweep_s', 0.0)
        #/R7: estado do router de unidade (None quando desligado). So agregados:
        # modo do parque, produto ativo por unidade, drenos e demanda esperando.
        if getattr(self, 'units', None) is not None:
            body['units'] = self.units.snapshot()
        return web.json_response(body)

    async def metrics_ep(self, _r):
        tier_metrics = (f'pool_kv_tier_enabled {int(self.tiers is not None)}\n'
                        f'pool_kv_tier_activation_blocked {int(self.kv_tiers_blocker is not None)}\n'
                        f'pool_kv_tier_backends {len(self.tier_backends)}\n')
        if self.tiers:
            tier_metrics += await asyncio.to_thread(self.tiers.prometheus)
            tier_metrics += f'pool_kv_tier_worker_error {int(self.tier_worker.last_error is not None)}\n'
        text = self.metrics.render(self.pool.states.values()) + tier_metrics
        if self.testjobs is not None:
            text += self.testjobs.metrics.render()
        return web.Response(text=text, content_type="text/plain", charset="utf-8")
