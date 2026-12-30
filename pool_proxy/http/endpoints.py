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

from .. import key_binding
from ..obs import request_log
from ..poolplan import PLAN_PATH
from ..stt import OPENAI as STT_OPENAI, LEGACY as STT_LEGACY

#: F-1139: prefixo registrado por `media/service.py::add_routes`. Essas rotas nao tem chave
#: propria e algumas sobem engine/placa; por isso NAO entram na isencao do prefixo `/pool/`.
MEDIA_PATH_PREFIX = "/pool/media/"
_INFERENCE_PATHS = frozenset({
    "/v1/chat/completions", "/v1/embeddings", "/v1/ocr",
    STT_OPENAI, STT_LEGACY, "/v1/audio/speech",
})


def _is_inference_request(request) -> bool:
    if request.method != "POST":
        return False
    path = request.path
    if path in _INFERENCE_PATHS:
        return True
    return path.startswith(MEDIA_PATH_PREFIX) and path != MEDIA_PATH_PREFIX + "stats"


class EndpointsMixin:
    #: ---- middlewares ---------------------------------------------------
    @web.middleware
    async def _request_metrics(self, request: web.Request, handler):
        route = request.path
        stt = route in (STT_OPENAI, STT_LEGACY)
        if request.method != "POST" or (not stt and route not in
                ("/v1/chat/completions", "/v1/embeddings", "/v1/ocr")):
            return await handler(request)
        started = self.clock.now()
        status = "500"
        refusal = None
        if not stt:
            request_log.begin(request)
            # F-999: id opaco do cliente, lido no ponto real da borda HTTP. Nao e' prompt,
            # nao e' hash de conteudo e nao e' reescrito por nenhum caminho interno.
            # Alguns testes de middleware usam um Request-fake sem `.headers`: ausencia
            # de cabecalho e' `None`, nunca uma excecao na borda.
            headers = getattr(request, 'headers', None)
            request_log.request_id(request, headers.get('x-request-id') if headers else None)
        try:
            response = await handler(request)
            status = str(response.status)
            refusal = response.headers.get("X-Pool-Reason")
            return response
        except BaseException as exc:
            status = str(getattr(exc, "status", 500))
            raise
        finally:
            # SSE headers may be sent long before the handler returns (session-save
            # can still await/cancel after EOF). Cleanup cannot change the wire status.
            status = str(request.get(request_log.RESPONSE_STATUS_KEY, status))
            # t2827: motivo real da recusa no request-log (o cabecalho `X-Pool-Reason` era
            # escrito e descartado; sem ele, 503 so era classificavel cruzando o journal).
            if refusal and not stt and status[:1] in ("4", "5"):
                request_log.refusal(request, refusal)
                # F-999: classificacao da falha, derivada do MESMO rotulo de politica;
                # nao e' texto livre nem copia de mensagem de erro da engine.
                request_log.failed_reason(request, refusal)
            self.metrics._safe(self.metrics.http_request, route, status)
            self.metrics._safe(self.metrics.duration, route, self.clock.now() - started)
            if not stt:
                request_log.finish(request, status)

    @web.middleware
    async def _client_auth(self, request: web.Request, handler):
        """Exige `Authorization: Bearer <chave>` se settings.client_key_env estiver definido.

        `/health` e' sempre aberto; o prefixo `/pool/` tem chave por handler (exceto
        `/pool/plan`, que usa a do cliente), mas `/pool/media/*` usa a do cliente e e'
        recusado com 403 quando nenhuma chave de cliente foi configurada (F-1139).
        """
        env = self.cfg.settings.client_key_env
        # t1762/D7: o endpoint de jobs de teste tem chave PROPRIA (header x-pool-test-token);
        # nao aceita a chave do pool e nao e liberado por ela.
        # t2876/L3: `/pool/plan` e' LEITURA e nasce com a MESMA auth do `/stats` (a chave do
        # pool) — e' a excecao declarada ao prefixo `/pool/`, que tem uma chave por verbo.
        if request.path.startswith(MEDIA_PATH_PREFIX):
            # F-1139: fail-closed. Sem `client_key_env` configurado as rotas de midia ficam
            # inalvegaveis (403) em vez de herdarem a isencao do prefixo `/pool/`: ligar
            # `media.enabled` nao pode abrir TTS/STT/Comfy na placa sem autenticacao.
            if not env:
                return web.json_response(
                    {"error": {"message": "media endpoints require settings.client_key_env"}},
                    status=403)
        elif request.path.startswith("/pool/") and request.path != PLAN_PATH:
            return await handler(request)
        if _is_inference_request(request):
            settings = getattr(getattr(self, "cfg", None), "settings", None)
            if key_binding.settings_mode(settings) == "strict":
                ctx = key_binding.context_for(settings, getattr(request, "headers", None))
                if ctx.mode == "strict" and not ctx.scope:
                    return web.json_response(
                        {"error": {"message": "x-pool-key-id obrigatorio"}},
                        status=400, headers={"X-Pool-Reason": "key_binding"})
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
        """Fases do save/restore + linha de orcamento (t1780/P5+P1).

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
                'drain': {name: status(st) for name, st in self.pool.states.items()},
                # t2416/F-088: saude do caminho direto (sem ponte) com o MESMO vocabulario do
                # `last_transition` do coletor da ponte: `state` ok|held|absent, motivo, streak
                # e a idade da ultima amostra boa (aditivo; nenhuma chave de conteudo).
                'health': self.pool.health_snapshot()}
        # t1784: as flags do P2 sao do Settings, entao aparecem SEMPRE (o D2 pode estar
        # inerte e as flags continuam auditaveis). Nenhuma delas liga nada aqui.
        body['flags'] = {'handoff_tier': bool(getattr(self.cfg.settings, 'kv_tiers_handoff', False)),
                         # t2761: o modo exato por `prefix_hash` e' auditavel aqui (o engine pode
                         # publicar o hash e o pool continuar sem usar — default desligado).
                         'prefix_hash_exact': bool(getattr(self.cfg.settings,
                                                           'probe_prefix_hash_exact', False)),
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
        # t2098/R7: estado do router de unidade (None quando desligado). So agregados:
        # modo do parque, produto ativo por unidade, drenos e demanda esperando.
        if getattr(self, 'units', None) is not None:
            body['units'] = self.units.snapshot()
        if getattr(self, 'scheduler', None) is not None:
            body['scheduler'] = self.scheduler.snapshot()
            # t2503/F-298: o orcamento do tmpfs conferido contra o mount real na subida
            # (o `budget` do scheduler e' a conta; este bloco e' a checagem).
            extra = getattr(self, 'vault_budget', None)
            if isinstance(extra, dict):
                vault = body['scheduler'].get('vault')
                if isinstance(vault, dict):
                    budget = vault.setdefault('budget', {})
                    for key in ('mount_bytes', 'mount_free_bytes', 'mount_fits', 'mount_error'):
                        if key in extra:
                            budget[key] = extra[key]
        # t2446/F-147: bloco `stt` — config em vigor do sidecar CUDA on-demand, `warm`,
        # motivo da recusa vigente e contadores. Antes disso a unica leitura era abrir o
        # `/metrics` e cruzar com a config viva para saber se o deploy estava no ar.
        stt = getattr(self, 'stt', None)
        if stt is not None:
            try:
                body['stt'] = stt.snapshot()
            except Exception as exc:      # noqa: BLE001 - /stats nunca derruba o pool
                body['stt'] = {'error': type(exc).__name__}
        # t2654: bloco `embed` — o produto de embedding sob demanda (BGE-M3, 3090) na mesma
        # leitura: config em vigor, `warm`/`loading`, motivo da recusa vigente, portao da
        # placa e contadores por tipo/desfecho. `refusal: null` = aceitaria um pedido agora.
        embed = getattr(self, 'embed', None)
        if embed is not None:
            try:
                body['embed'] = embed.snapshot()
            except Exception as exc:      # noqa: BLE001 - /stats nunca derruba o pool
                body['embed'] = {'error': type(exc).__name__}
        # t2720/F-591: admissao por assento (P3). Bloco SEMPRE presente (a flag e' auditavel
        # desligada tambem): assentos/uso/livres por backend, recusas por capacidade (assento
        # perdido) e o ultimo teto derivado do custo real. Ver `routing/seats.py`.
        seats = getattr(self, '_seat_book', None)
        seats = seats() if callable(seats) else None
        if seats is not None:
            try:
                body['seats'] = seats.snapshot(self.pool.states, getattr(self, 'scheduler', None))
            except Exception as exc:      # noqa: BLE001 - /stats nunca derruba o pool
                body['seats'] = {'error': type(exc).__name__}
        # t2471/F-199: watchdog do `App._start`. `timed_out: true` = a subida abortou a etapa
        # `cause` no prazo `timeout_s` e o pool seguiu SEM `_started` (503 `starting`):
        # a causa do "sem bind" da t2446 numa leitura, em vez de so' no journal.
        try:
            body['startup'] = dict(getattr(self, 'startup', None) or {})
        except Exception as exc:          # noqa: BLE001
            body['startup'] = {'error': type(exc).__name__}
        return web.json_response(body)

    async def slots_ep(self, _r):
        """`resident: vram|host|absent` por sessao (t2311).

        Leitura pura e aditiva: a mesma verdade que o `/stats` agrega, mas **por sessao**
        num lugar so. Sem `?all=1` lista as sessoes conhecidas (VRAM + cofre v4); com a
        flag `virtual_slots` desligada o `resident` sai do cruzamento
        `slot_sessions` (vram) x `vault.records` (host/absent) — nada e executado aqui e
        nenhum save/restore e disparado por uma leitura.
        """
        sched = getattr(self, 'scheduler', None)
        if sched is None or not hasattr(sched, 'slots_view'):
            return web.json_response({'error': {'message': 'scheduler disabled; no slot view'}},
                                     status=503)
        body = sched.slots_view()
        body['backends'] = {
            name: {
                'slots_total': b.slots_total,
                'slots_occupied': b.slots_occupied,
                'slots_free': b.slots_free,
                'engine_epoch': b.engine_epoch,
                'slotops_epoch': b.slotops_epoch,
                'slots': {str(s): {'session_id': b.slot_sessions.get(s),
                                   'tokens': b.slot_tokens.get(s, 0)}
                          for s in range(b.slots_total)},
            }
            for name, b in sorted(sched.boards.items())
        }
        return web.json_response(body)

    async def metrics_ep(self, _r):
        # t2638: `quiet_s` dos shadows e' um RELOGIO — refeito a cada leitura, senao o
        # `pp_alert` (que le este endpoint a cada 2 min) veria sempre o valor da subida.
        sched = getattr(self, 'scheduler', None)
        if sched is not None:
            sched.publish_shadow_metrics()
        tier_metrics = (f'pool_kv_tier_enabled {int(self.tiers is not None)}\n'
                        f'pool_kv_tier_activation_blocked {int(self.kv_tiers_blocker is not None)}\n'
                        f'pool_kv_tier_backends {len(self.tier_backends)}\n')
        if self.tiers:
            tier_metrics += await asyncio.to_thread(self.tiers.prometheus)
            tier_metrics += f'pool_kv_tier_worker_error {int(self.tier_worker.last_error is not None)}\n'
        text = self.metrics.render(self.pool.states.values()) + tier_metrics
        # t2720/F-591: as series do assento (`pool_seats_total/used/free`, `pool_seat_lost_total`
        # e `pool_seat_waits_total`), publicadas tambem com a flag desligada — gauge em zero e'
        # a prova de que a serie existe antes do primeiro caso.
        seats = getattr(self, '_seat_book', None)
        seats = seats() if callable(seats) else None
        if seats is not None:
            text += seats.prometheus(self.pool.states, getattr(self, 'scheduler', None))
        if self.stt.cfg.cpu_url:
            text += self.stt.metrics()
        # t2654: metricas do embedder sob demanda (`pool_embed_up` e' o sinal do alerta).
        embed = getattr(self, 'embed', None)
        if embed is not None and embed.enabled:
            text += embed.metrics()
        if self.testjobs is not None:
            text += self.testjobs.metrics.render()
        media = getattr(self, 'media', None)
        if media is not None:
            text += "\n".join(media.metrics_lines()) + "\n"
        return web.Response(text=text, content_type="text/plain", charset="utf-8")
