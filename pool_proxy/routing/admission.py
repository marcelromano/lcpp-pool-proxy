"""Admissao do primeiro plano (RESTRUCTURE §4 S13): rota -> gate -> acquire -> forward.

`_chat_scheduled` (o caminho do `GlobalScheduler`: janela de GPU, setup sob demanda,
handoff, fila global, modo, lease, repasse, confirmacao de migracao) e `_chat_ready` (o
caminho sem scheduler: roteamento local, spill, retry por backend) mais
`_foreground_release` (devolucao do slot/lease depois da resposta).

Decisao + repasse; o relogio e' o do `App` (`clock.now`/`clock.sleep`), entao o caminho
roda com `VirtualClock` num teste. Camada `routing/`, regra do `clock.py`: nenhuma
leitura de relogio de parede nem `sleep` real. Logger `pool_proxy` (literal), preservado.
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid

from aiohttp import web

from ..engine import KvCapacity, UpstreamDown
from ..modes import ModelUnavailable
from ..obs import request_log
from ..postsave import PRIORITY_KEY
from ..routing.pool import QueueTimeout

log = logging.getLogger("pool_proxy")


def slot_payload(body: dict, *, slot: int, reuse_tokens: int, slot_pick: str = "proxy") -> dict:
    """Corpo enviado ao engine: quem escolhe o slot (t2196/FN8b).

    `slot_pick == "proxy"` (default historico) fixa `id_slot` e forca `cache_prompt: true` — e' o
    contrato dos backends com slot-ops/cofre v4 (S-MIX, handoff), onde o slot reservado pelo proxy
    e' o endereco do snapshot.

    `slot_pick == "engine"` (backend direto sem slot-ops) NAO manda `id_slot` quando o scheduler
    nao tem prova de prefixo para esta sessao (`reuse_tokens == 0`) e preserva o `cache_prompt` do
    cliente: o engine escolhe o slot por similaridade de prefixo (LCP), que e' o que o bench
    direto faz e o que sustenta o reuso com `--cache-ram`. Medido na t2195: pelo pool
    ("selected slot by id") hit 46,5 %; no direto ("selected slot by LCP similarity", f_sim 0,99)
    hit 66,5 %. Com prova de prefixo o slot e' fixado como sempre.
    """
    payload = {**body}
    if slot_pick == "engine" and reuse_tokens <= 0:
        # sem prova de prefixo o proxy nao fixa slot algum: o `id_slot` que veio do cliente (se
        # veio) fica como esta, e o `cache_prompt` do cliente e' preservado (turno frio = false).
        payload["cache_prompt"] = bool(body.get("cache_prompt", True))
        return payload
    payload["id_slot"] = slot
    payload["cache_prompt"] = True
    return payload


class AdmissionMixin:

    async def _chat_scheduled(self, request, raw, body, info, *, is_low: bool = False):
        """Roteamento pelo GlobalScheduler (R0): fila global por sessao e migracao v4."""
        # `QueueTimeout` ja' vem do topo do modulo; os tres tipos da fila global vem do
        # `scheduler/` **nesta funcao** (import tardio, como no `app.py` historico) —
        # excecao declarada da regra N3, ver `tests/test_import_boundaries.py`.
        from ..scheduler import BackpressureReject, Priority, QueueTimeoutError
        product = (self.units.product_of(info.model) if self.units is not None else None) or (
            next(iter(self.cfg.settings.units.products), "27b")
        )
        session_id = (
            request.headers.get("x-session-id")
            or self.sessions.sid(info)
            or (info.chain[0] if info.chain else f"anon-{uuid.uuid4().hex[:12]}")
        )
        # t2401 item 1: a sessao que o scheduler conhece (inclui o fallback anonimo) tambem
        # vai ao request-log — inclusive nas linhas de 503, que saem antes da admissao.
        request_log.session(request, session_id)
        # t2160: modelo que NAO EXISTE no setup ativo (ex.: 35B pedido em S-AG) e recusado
        # na hora com erro claro + Retry-After, em vez de esperar o timeout da fila global e
        # devolver "timeout na fila". A sessao do modelo que saiu do parque termina o turno
        # (dreno) e o proximo turno leva este 503; o KV dela fica no cofre ate o TTL.
        # t2198/P1: EXCECAO — produto do par `units.on_demand` (ex.: `flashnext` em S-MIX)
        # nao e recusado: espera na fila global enquanto o scheduler troca o setup e volta
        # sozinho. Quem nao e do par continua levando o 503 imediato de antes.
        # Observe native tickets before probing health or attempting handoffs.
        # t2275: read locally so a pool without scheduler (or with the integration
        # off) never dereferences `None`; `enabled` is False without gpu_queue_sources.
        windows = getattr(self.scheduler, "gpu_windows", None)
        if windows is not None and windows.enabled:
            await windows.tick(product)
            if windows.active and product not in windows.available_products():
                # t2318 (adendo do dono): o pedido que DISPARA o deslocamento espera a
                # troca em fila (segundos de load) em vez de tomar 503 na cara. Sem plano
                # possivel, 503 com o ETA da janela continua sendo a resposta certa.
                if not windows.hold_ok(product):
                    # t2395 (F-051 sug. 4): o 503 diz o motivo REAL da placa
                    # (`absent (engine_not_on_gpu)` era mascarado por "janela gpu-run" na
                    # t2393 §4) e o mesmo motivo vai no `X-Pool-Reason`.
                    refuse = self.scheduler.window_unavailable(product)
                    return web.json_response(
                        {"error": {"message": str(refuse)}},
                        status=503, headers={"Retry-After": str(refuse.retry_after_s),
                                             "X-Pool-Reason": refuse.reason or "gpu_window"})
        on_demand_wait = self._on_demand_wait_s(product)
        # t2317: perfil `hold: false` (produto `inkling`) NAO segura o cliente na fila: o pool
        # registra a demanda (a troca de setup corre em segundo plano) e responde 503 com o
        # `Retry-After` da troca. O cliente repete e encontra o setup pronto — melhor que
        # 5-10 min de conexao aberta esperando o parque tirar a producao da 3090.
        if on_demand_wait is None and self.scheduler is not None and product:
            warm = self._on_demand_warmup(product)
            if warm is not None:
                return web.json_response(
                    {"error": {"message": (
                        f"{product}: setup sob demanda subindo (troca em segundo plano); "
                        f"repita em {warm}s")}},
                    status=503, headers={"Retry-After": str(warm),
                                         "X-Pool-Reason": "gpu_window:setup_warmup"},
                )
        if (self.scheduler is not None and product and on_demand_wait is None
                and self.scheduler.switching is None
                and not self.scheduler.serves_product(product)):
            modes = ", ".join(self.scheduler.setup_modes())
            return web.json_response(
                {"error": {"message": (
                    f"modelo {info.model!r} (produto {product}) nao existe no setup ativo "
                    f"{self.scheduler.setup!r}; setups disponiveis: {modes}. "
                    f"Troque o setup com POST /pool/setup {{\"setup\": ...}} e repita.")}},
                status=503, headers={"Retry-After": "30",
                                     "X-Pool-Reason": "setup_unavailable"},
            )
        await self._probe(info, body)
        if self.testjobs is not None and not (windows is not None and windows.active):
            candidates = {st.cfg.name for st in self.pool._eligible(info, set())}
            candidates.update(
                name for name, b in self.scheduler.boards.items()
                if name in self.pool.states and b.product == product
            )
            tj_exclude, tj_resp = await self.testjobs.prod_gate(info, candidates)
            if tj_resp is not None:
                return tj_resp
        else:
            tj_exclude = set()
        if self.swap35.active:
            await self.swap35.wait_free(info)
        protected = bool(info.no_kv_persist or self.kv_privacy.session(self.sessions.sid(info)))
        if not is_low and not protected and not (windows is not None and windows.active):
            # S15: ordem unica dos planejadores de handoff (`routing/handoff_chain.py`).
            handoff_resp = await self.handoff_chain.attempt(request, raw, body, info)
            if handoff_resp is not None:
                return handoff_resp
        prio = Priority.AGENTIC_BATCH if is_low else Priority.INTERACTIVE
        req_id = (request.headers.get("x-request-id") or "").strip() or None
        # t2198/P1: produto que espera troca automatica de setup recebe prazo proprio de
        # fila (`units.on_demand.wait_s`), senao o timeout interativo de 240 s mata o turno
        # no meio de uma troca de ~300 s. Fora do par: None = prazo de sempre.
        try:
            lease = await self.scheduler.submit(
                session_id, product, info.est_prompt_tokens, info.max_tokens,
                priority=prio, request_id=req_id, exclude=tj_exclude,
                no_kv_persist=protected, require_cache_n=True,
                timeout_s=on_demand_wait,
            )
        except ValueError as exc:
            return web.json_response({"error": {"message": str(exc)}}, status=409)
        except (BackpressureReject, QueueTimeoutError) as exc:
            # t2395 (F-051 sug. 4): o motivo real da recusa vai no corpo (que ja o traz,
            # ex. `sessoes virtuais: park_failed`) **e** no header `X-Pool-Reason`.
            why = getattr(exc, "reason", "") or (
                "queue_timeout" if isinstance(exc, QueueTimeoutError) else "admission_refused")
            return web.json_response(
                {"error": {"message": f"pool indisponivel: {exc}"}},
                status=503,
                headers={"Retry-After": str(getattr(exc, "retry_after_s", 5)),
                         "X-Pool-Reason": str(why)},
            )
        st = self.pool.states[lease.board]
        # t2409 (t2401 sug. 4): a residencia DEPOIS do despacho (`_finalize_dispatch` ja rodou
        # dentro do `submit`: despejo/restore decididos). `slot_state` (admissao) + este campo
        # provam na propria linha se um `host` virou `vram` com restore.
        request_log.slot_state_after(request, self._virtual_residency(session_id))
        reason = (
            "scheduler_migrated" if lease.migrated
            else ("scheduler_affinity" if lease.cache_reuse_tokens > 0 else "scheduler")
        )
        mode_lease = None
        if st.modes is not None:
            try:
                mode_lease = await st.modes.enter(lease.model or st.modes.resolve(info.model))
            except ModelUnavailable as exc:
                self.metrics.request(st.cfg.name, "model_unavailable", 0.0)
                lease.release()
                return web.json_response(
                    {"error": {"message": f"pool indisponivel: {exc}"}},
                    status=503,
                    headers={"Retry-After": "5",
                             "X-Pool-Reason": "model_unavailable"},
                )
        st.queued += 1
        try:
            await self.pool.acquire(st, priority=request.get(PRIORITY_KEY),
                                    timeout_s=self._permit_wait_s(st, lease))
        except BaseException as exc:
            if mode_lease is not None:
                mode_lease.release()
            lease.release()
            if isinstance(exc, QueueTimeout):
                self.metrics.request(st.cfg.name, "queue_timeout", self.cfg.settings.queue_timeout_s)
                return web.json_response(
                    {"error": {"message": f"fila de {st.cfg.name} esgotada"}},
                    status=503,
                    headers={"Retry-After": "5",
                             "X-Pool-Reason": "queue_timeout"},
                )
            raise
        st.slot_busy.add(lease.slot)
        t0 = self.clock.now()
        status, ok = "error", False
        try:
            dirty_slots = [
                k for k in dict.fromkeys([lease.slot, *list(st.slot_dirty)])
                if k == lease.slot or k not in st.slot_busy
            ]
            if dirty_slots:
                await self._flush_dirty(st, dirty_slots)
            self.metrics.decision(st.cfg.name, reason)
            payload_dict = slot_payload(body, slot=lease.slot,
                                        reuse_tokens=lease.cache_reuse_tokens,
                                        slot_pick=getattr(st.cfg, "slot_pick", "proxy"))
            if st.cfg.router and lease.model:
                payload_dict["model"] = lease.model
            payload = json.dumps(payload_dict, ensure_ascii=False).encode()
            resp, status, cache_n = await self._forward(request, st, reason, payload)
            ok = True
            ok_2xx = str(status).startswith("2")
            if lease.migrated:
                self.scheduler.confirm_migration(lease, cache_n, ok=ok_2xx)
            if ok_2xx:
                self.pool.record_affinity(info, st.cfg.name)
                st.slot_sid[lease.slot] = session_id
                st.slot_seq += 1
                st.slot_used[lease.slot] = st.slot_seq
                if not info.no_kv_persist:
                    await self.scheduler.complete_turn(lease, info.est_prompt_tokens + info.max_tokens)
            return resp
        except KvCapacity as exc:
            ok = True
            status = "kv_capacity"
            if lease.migrated:
                self.scheduler.confirm_migration(lease, None, ok=False)
            return exc.resp
        except UpstreamDown as exc:
            self.pool.mark_failure(st, hard=True, reason="upstream_down")
            if lease.migrated:
                self.scheduler.confirm_migration(lease, None, ok=False)
            return web.json_response(
                {"error": {"message": f"pool indisponivel: {exc}"}},
                status=503,
                headers={"Retry-After": "5",
                         "X-Pool-Reason": "upstream_error"},
            )
        except asyncio.CancelledError:
            status = "client_cancel"
            raise
        finally:
            held, leases = [st], ([mode_lease] if mode_lease is not None else [])
            if self.tiers or self.contention.enabled():
                self.contention.retain_pending(st, held, leases)
            if held:
                st.slot_busy.discard(lease.slot)
            for item in leases:
                item.release()
            dt = self.clock.now() - t0
            for item in held:
                self.pool.release(item, dt if ok else None)
            lease.release()
            self.metrics.request(st.cfg.name, status, dt)

    async def _chat_ready(self, request, raw, body, info):
        is_low = request.headers.get(self.cfg.settings.low_priority_header, "").lower() == "low"
        if self.scheduler is not None:
            return await self._chat_scheduled(request, raw, body, info, is_low=is_low)
        if is_low:
            return await self._chat_low(request, raw, body, info)
        await self._probe(info, body)
        if self.testjobs is not None:
            # placa cedida a um job de teste: cede agora, roteia para a outra placa ou 503 com
            # Retry-After (D2). Sem job rodando isto e uma leitura de dicionario.
            candidates = {st.cfg.name for st in self.pool._eligible(info, set())}
            tj_exclude, tj_resp = await self.testjobs.prod_gate(info, candidates)
            if tj_resp is not None:
                return tj_resp
        else:
            tj_exclude = set()
        if self.swap35.active:
            # pedido que nao e o 35B espera a janela na fila curta, sem forcar troca de modo
            await self.swap35.wait_free(info)
        protected = (request.headers.get('x-no-kv-persist') == '1' or
                     self.kv_privacy.session(self.sessions.sid(info)))
        handoff_resp = None
        if not protected:
            # S15: a ordem (contention -> cold -> swap35) mora num dono so':
            # `routing/handoff_chain.py`. A cadeia le os planejadores do `App` na hora, entao
            # um duplo trocado pelo teste continua valendo.
            handoff_resp = await self.handoff_chain.attempt(request, raw, body, info)
        if handoff_resp is not None:
            return handoff_resp
        exclude: set[str] = set(tj_exclude)
        spilled = False
        kv_orig = None
        last_err = "sem backend elegivel"
        dirty_deadline = self.clock.now() + self._dirty_wait(None)
        for _ in range(self.cfg.settings.max_attempts + 1):
            dec = self.pool.route(info, exclude)
            if dec is None:
                # t1856: backend fora do roteamento SO por KV sujo (save/writer pendente ou fence)
                # nao vira 503 imediato: espera o writer terminar (ou a prova de reinicio liberar o
                # fence) ate `dirty_wait_s`.
                # Maintenance-only lack of capacity waits for resume/TTL, not a 503.
                deadline = self.clock.now() + self.cfg.settings.queue_timeout_s
                while dec is None and any(st.paused for st in self.pool.states.values()) and self.clock.now() < deadline:
                    await self.clock.sleep(.05)
                    dec = self.pool.route(info, exclude)
                if dec is None:
                    dec = await self._route_dirty_backpressure(info, exclude, dirty_deadline)
            if dec is None:
                break
            st, reason = dec
            self.metrics.decision(st.cfg.name, reason)
            self._note_affinity(info, st)
            lease = None
            if st.modes is not None:
                # demanda e espera pelo modo ANTES de ocupar um slot: com np pequeno, quem espera o
                # modelo segurando o slot impede os outros pedidos de registrarem demanda (sem troca)
                try:
                    lease = await st.modes.enter(st.modes.resolve(info.model))
                except ModelUnavailable as e:
                    last_err = str(e)
                    exclude.add(st.cfg.name)
                    self.metrics.request(st.cfg.name, "model_unavailable", 0.0)
                    continue
                finally:
                    # acquire() consumes the route reservation only after a successful mode wait.
                    if lease is None:
                        st.queued -= 1
            try:
                await self.pool.acquire(st, priority=request.get(PRIORITY_KEY))
            except asyncio.CancelledError:
                if lease is not None:
                    lease.release()
                raise
            except QueueTimeout:
                if lease is not None:
                    lease.release()
                    lease = None
                if st.paused:
                    exclude.add(st.cfg.name)
                    continue
                last_err = f"fila de {st.cfg.name} esgotada"
                self.metrics.request(st.cfg.name, "queue_timeout", self.cfg.settings.queue_timeout_s)
                if spilled or st.cfg.overflow:
                    break
                spilled = True
                dec = self.pool.spill_target(info, exclude)
                if dec is None:
                    break
                st, reason = dec
                self.metrics.decision(st.cfg.name, reason)
                try:
                    await self.pool.acquire(st, priority=request.get(PRIORITY_KEY))
                except QueueTimeout:
                    self.metrics.request(st.cfg.name, "queue_timeout", self.cfg.settings.queue_timeout_s)
                    break
            t0 = self.clock.now()
            status, ok = "error", False
            hot_slot, detached = None, None
            try:
                hot_slot = self.contention.reserve_slot(st, body, info)
                if hot_slot is not None:
                    await self._flush_dirty(st, [hot_slot])
                payload = self._with_slot(raw, body, info, st)
                if hot_slot is not None:
                    payload = json.dumps({**json.loads(payload), "id_slot": hot_slot,
                                          "cache_prompt": True}).encode()
                if lease is not None:
                    payload = self._with_model(payload, body, st.modes.resolve(info.model))
                await self._flush_dirty(st, [k for k in list(st.slot_dirty) if k not in st.slot_busy])
                resp, status, cache_n = await self._forward(request, st, reason, payload)
                ok = True
                if status.startswith("2"):
                    self.pool.record_affinity(info, st.cfg.name)
                    self.metrics.affinity_result(st.cfg.name, info.reuse.get(st.cfg.name, 0), cache_n)
                    if hot_slot is not None:
                        detached = await self.contention.postsaves.defer(
                            request, resp, st, info, hot_slot,
                            lambda st=st, slot=hot_slot, lease=lease, t=t0, status=status, ok=ok:
                            self._foreground_release(st, slot, lease, t, status, ok))
                if st.cfg.np == 1:
                    st.slot_sid = {0: self.sessions.sid(info)}
                elif hot_slot is not None:
                    # t1843: o proxy fixou o slot (contention.reserve_slot) -> sabe quem o ocupa;
                    # sem registrar, o turno seguinte caia no LRU e trocava de slot (prefill repetido).
                    sid = self.sessions.sid(info)
                    if sid is not None:
                        st.slot_sid[hot_slot] = sid
                else:
                    st.slot_sid.clear()   # nao sabemos qual slot o primeiro plano usou
                return resp
            except KvCapacity as e:
                ok = True
                status = "kv_capacity"
                if kv_orig is not None:
                    return kv_orig
                kv_orig = e.resp    # uma unica tentativa em outro backend; sem mark_failure
                exclude.add(st.cfg.name)
                continue
            except ModelUnavailable as e:
                last_err = str(e)
                exclude.add(st.cfg.name)
                status = "model_unavailable"
                continue
            except UpstreamDown as e:
                last_err = str(e)
                self.pool.mark_failure(st, hard=True, reason="upstream_down")
                exclude.add(st.cfg.name)
                status = "connect_error"
                continue
            except asyncio.CancelledError:
                status = "client_cancel"
                raise
            finally:
                if not detached:
                    self._foreground_release(st, hot_slot, lease, t0, status, ok)
        if kv_orig is not None:
            return kv_orig
        return web.json_response({"error": {"message": f"pool indisponivel: {last_err}"}}, status=503,
                                 headers={"Retry-After": "5",
                                          "X-Pool-Reason": "upstream_error"})

    def _foreground_release(self, st, slot, lease, t0, status, ok):
        held, leases = [st], [lease] if lease is not None else []
        if slot is not None:
            self.contention.retain_pending(st, held, leases)
            if held:
                st.slot_busy.discard(slot)
            st.slot_seq += 1
            st.slot_used[slot] = st.slot_seq
        for item in leases:
            item.release()
        dt = self.clock.now() - t0
        for item in held:
            self.pool.release(item, dt if ok else None)
        self.metrics.request(st.cfg.name, status, dt)
