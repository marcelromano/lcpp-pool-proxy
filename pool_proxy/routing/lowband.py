"""Faixa de baixa prioridade (RESTRUCTURE §4 S14): vaos, afinidade, deadline.

O pedido low nunca provoca troca de modo, handoff de primeiro plano nem spill: espera um
vao ate `low_wait_s`, fixa o slot por prova (probe -> `slot_sid` -> indice de sessoes ->
LRU), restaura o estado da sessao e, no parque 3090->backend-e, faz o handoff low
(`_low_handoff`) com o decode no destino. `_fit_unified` e `_need_tokens` sao o KV
unificado; `_low_session_save` e' o save pos-turno (o adiado vira `slot_dirty`, dono em
`kv/dirty.py`).

Relogio injetado (`clock.now`/`clock.sleep`); nenhuma leitura de relogio de parede nem
`sleep` real. Logger `pool_proxy` (literal), preservado.
"""
from __future__ import annotations

import asyncio
import json
import logging

from aiohttp import web

from ..engine import KvCapacity, UpstreamDown, slot_op_path
from ..kv import snapshot as snaps
from ..kv.dirty import DirtySnapshotUnavailable
from ..modes import ModelUnavailable
from ..obs import request_log
from ..postsave import PRIORITY_KEY
from .. import key_binding
from ..routing import slotselect
from ..routing.pool import BackendState, forget_dirty, mark_dirty
from ..routing.request_info import RequestInfo

log = logging.getLogger("pool_proxy")


class _LowRetry(Exception):
    """Pedido low que falhou antes de responder e ainda tem prazo: refaz a selecao."""


class LowBandMixin:

    async def _chat_low(self, request: web.Request, raw: bytes, body: dict, info: RequestInfo) -> web.StreamResponse:
        """Faixa de baixa prioridade (workers em lote): so ocupa vaos. Sem handoff, sem demanda de troca de modo,
        sem spill; espera (ate low_wait_s) em vez de falhar, inclusive com o backend fora do ar (janela de GPU)."""
        key_binding.bind_request(self, request, info)
        s = self.cfg.settings
        since = self.clock.now()
        deadline = since + s.low_wait_s
        low_ents: dict[str, list] = {}   # demanda low registrada por router (opt-in low_switch)
        await self._probe(info, body)    # prefixo reaproveitavel por backend (afinidade da faixa low)
        trace = {"since": since, "retries": 0,
                 "pd_classe": getattr(getattr(s, "pd", None), "lote_models", {}).get(info.model)
                 or "lote"}
        try:
            while True:
                try:
                    return await self._chat_low_loop(request, raw, body, info, deadline, low_ents, since, trace)
                except _LowRetry:
                    trace["retries"] += 1
                    await self.clock.sleep(s.low_poll_s)
        finally:
            for ent in low_ents.values():
                ent[2] = False
            if trace.get("backend"):
                log.info("decisao_low %s", json.dumps({
                    "backend": trace["backend"], "status": trace.get("status"), "est": info.est_prompt_tokens,
                    "exact": info.exact_tokens, "reuse": trace.get("reuse"), "owner": trace.get("owner"),
                    "cache_n": trace.get("cache_n"), "wait_s": round(trace.get("start", since) - since, 2),
                    "restored": trace.get("restored"), "restore_s": trace.get("restore_s"),
                    "handoff": trace.get("handoff"), "handoff_s": trace.get("handoff_s"),
                    "saved": trace.get("saved"), "save_s": trace.get("save_s"),
                    "svc_s": round(trace.get("svc", 0.0), 2), "retries": trace["retries"],
                    "msgs": len(info.messages)}, separators=(",", ":")))

    def _note_low_demand(self, info: RequestInfo, low_ents: dict) -> bool:
        """Registra (uma vez por router) demanda low pelo modelo fora do modo atual; True se algum router pode trocar."""
        possible = False
        for st in self.pool._eligible(info, set()):
            mgr = st.modes
            if mgr is None:
                continue
            m = mgr.resolve(info.model)
            if m is None or mgr.available(m) or not mgr.low_switch_possible(m):
                continue
            possible = True
            if st.cfg.name not in low_ents:
                low_ents[st.cfg.name] = mgr.record_low(m)
        return possible

    async def _chat_low_loop(self, request, raw, body, info, deadline, low_ents, since=None,
                             trace=None) -> web.StreamResponse:
        s = self.cfg.settings
        trace = trace if trace is not None else {}
        while True:
            now = self.clock.now()
            kv_exclude = trace.get("kv_exclude", frozenset())
            if kv_exclude and not self.pool.low_eligible(info, kv_exclude):
                return trace["kv_orig"]     # 503 kv_capacity_error sem outro backend elegivel
            if kv_exclude:
                st = self.pool.low_candidate(info, now, since, kv_exclude)
            else:
                st = self.pool.low_candidate(info, now, since)
            lease = None
            if st is not None and st.modes is not None:
                lease = st.modes.try_enter_low(st.modes.resolve(info.model))
                if lease is None:
                    st = None
            if st is not None:
                break
            if await self._release_dirty_fences():
                continue          # t1856: engine reiniciou -> fence liberado; reavalia sem esperar o poll
            switchable = self._note_low_demand(info, low_ents)
            if not switchable and self._low_model_parked(info):
                self.metrics.request("low", "low_wrong_mode", 0.0)
                return web.json_response(
                    {"error": {"message": "pool: modelo fora do modo atual do router (pedido low nao provoca troca); "
                                          "use o modelo carregado"}}, status=409)
            if now >= deadline:
                self.metrics.request("low", "low_timeout", s.low_wait_s)
                if trace.get("kv_orig") is not None:
                    return trace["kv_orig"]
                return web.json_response({"error": {"message": "pool: sem vao para pedido de baixa prioridade"}},
                                         status=503, headers={"Retry-After": "30",
                                                              "X-Pool-Reason": "low_no_slot"})
            await self.clock.sleep(s.low_poll_s)
        st.queued += 1
        st.low_inflight += 1             # reserva a vaga low antes de esperar o slot (evita dois low no mesmo vao)
        try:
            permit = await self.pool.acquire(st, priority=request.get(PRIORITY_KEY),
                                             classe=trace.get("pd_classe") or "lote")
        except BaseException:
            st.low_inflight -= 1
            raise
        self.metrics.decision(st.cfg.name, "low")
        self._note_affinity(info, st)
        eff = self.pool.low_reuse(info)
        t0 = self.clock.now()
        trace.update(backend=st.cfg.name, start=t0, reuse=eff.get(st.cfg.name, 0),
                     owner=max(eff, key=eff.get) if eff and max(eff.values()) > 0 else None)
        status, ok = "error", False
        slot = None
        detached = None
        try:
            payload = self._with_slot(raw, body, info, st)
            slot = await self._low_session_slot(st, info, trace, body, request)
            if slot is not None:
                payload = json.dumps({**json.loads(payload), "id_slot": slot, "cache_prompt": True},
                                     ensure_ascii=False).encode()
            if lease is not None:
                payload = self._with_model(payload, body, st.modes.resolve(info.model))
            self._apply_private_pending(info)       # P-012: pedido low aceito; vai ao motor
            resp, status, cache_n = await self._forward(request, st, "low", payload, retry_unavailable=True)
            trace["cache_n"] = cache_n
            ok = True
            if slot is not None:
                st.slot_sid[slot] = self.sessions.sid(info)
                st.slot_tokens[slot] = self._need_tokens(info)
                st.slot_seq += 1
                st.slot_used[slot] = st.slot_seq
            elif st.cfg.np == 1:
                st.slot_sid = {0: self.sessions.sid(info)}
            if str(status).startswith("2"):
                self.pool.record_affinity(info, st.cfg.name)
                if self.contention.enabled():
                    accepted = await self.contention.postsaves.defer(
                        request, resp, st, info, slot,
                        lambda st=st, slot=slot, lease=lease, t=t0, status=status, ok=ok, trace=trace, permit=permit:
                        self._low_release(st, slot, lease, t, status, ok, trace, post_save=True, permit=permit))
                    detached = True if accepted else None
                else:
                    # Preserve the existing low policy while the feature is OFF.
                    save = asyncio.ensure_future(self._low_session_save(st, info, slot, trace))
                    try:
                        await asyncio.shield(save)
                    except asyncio.CancelledError:
                        detached = save
                        raise
            return resp
        except KvCapacity as e:
            status = "low_kv_capacity"
            # t2720/P3: a recusa por capacidade e' assento PERDIDO tambem na faixa low (a
            # metrica e' a mesma; o comportamento de espera/retentativa desta faixa nao muda).
            seats = getattr(self, "_seat_book", None)
            seats = seats() if callable(seats) else None
            if seats is not None:
                seats.note_lost(st.cfg.name)
            if trace.get("kv_orig") is not None:
                return trace["kv_orig"]
            trace["kv_orig"] = e.resp       # uma unica tentativa em outro backend; sem mark_failure
            trace["kv_exclude"] = frozenset({st.cfg.name})
            if self.clock.now() < deadline:
                raise _LowRetry() from None
            return e.resp
        except (ModelUnavailable, UpstreamDown) as e:
            if self.clock.now() < deadline:
                # erro antes de responder (conexao, 502/503, modelo indisponivel): volta a esperar um vao; low nao falha
                # por janela de GPU nem por recarga do modelo enquanto houver prazo
                status = "low_retry"
                raise _LowRetry() from None
            status = "low_error"
            if trace.get("kv_orig") is not None:
                return trace["kv_orig"]
            return web.json_response({"error": {"message": f"pool: {e}"}}, status=503,
                                     headers={"Retry-After": "30",
                                              "X-Pool-Reason": "low_upstream_error"})
        except asyncio.CancelledError:
            if detached is None:
                status = "low_client_cancel"
            raise
        finally:
            reserved_slot = trace.pop('reserved_slot', None)
            if slot is None:
                slot = reserved_slot
            if detached is True:
                pass  # background job owns the slot, permit and lease
            elif detached is not None:
                detached.add_done_callback(
                    lambda _f, permit=permit: self._low_release(st, slot, lease, t0, status, ok, trace, permit=permit))
            else:
                self._low_release(st, slot, lease, t0, status, ok, trace, permit=permit)

    def _low_release(self, st, slot, lease, t0, status, ok, trace, post_save=False, permit=None) -> None:
        held = [permit if permit is not None else self.pool.new_permit(st, trace.get("pd_classe") or "lote")]
        leases = [lease] if lease is not None else []
        if post_save or self.tiers:
            self.contention.retain_pending(st, held, leases)
            if not held:
                # The existing quarantine reconciler releases foreground permits.
                # Convert accounting only; no permit/lease is released on uncertainty.
                st.low_inflight -= 1
        if slot is not None and held:
            st.slot_busy.discard(slot)
        for item in leases:
            item.release()
        dt = self.clock.now() - t0
        trace.update(status=status, svc=dt)
        for item in held:
            self.pool.release(item, dt if ok else None, low=True)
        self.metrics.request(st.cfg.name, status, dt)

    @staticmethod
    def _note_cold_prefill(request, trace: dict | None) -> None:
        """t2405/F-055: o motivo da restore recusada viaja em `X-Pool-Reason` (cold prefill declarado)."""
        if request is None or not trace:
            return
        reason = trace.get('restore_refused')
        if reason:
            request_log.cold_prefill_reason(request, str(reason))

    async def _low_session_slot(self, st: BackendState, info: RequestInfo, trace: dict, body: dict,
                                request=None) -> int | None:
        """Slot fixado para o pedido low (sessoes ligadas): o slot onde a sessao esta residente; senao um slot livre
        (vazio ou o menos recente), restaurando nele o estado salvo da sessao se houver. Falha no restore => prefill."""
        sess = self.sessions
        if not sess.enabled():
            await self._flush_dirty(st, [k for k in st.slot_dirty if k not in st.slot_busy])
            return None
        sid = sess.sid(info)
        if st.modes is not None and st.modes.epoch != st.slot_epoch:
            if st.slot_dirty:
                # t1856: se a engine/epoch reiniciou, o KV residente ja foi perdido. Registra a perda e
                # devolve o backend (t1628 continua valendo para engine viva: mesma epoch = fence).
                deadline = self.clock.now() + self._dirty_wait(None)
                while st.slot_dirty:
                    if await self._release_lost_dirty(st):
                        break
                    if st.snapshot_done is not None:
                        await self._wait_writer(st, deadline)
                        continue
                    if self.clock.now() < deadline:
                        await self.clock.sleep(self._dirty_poll_s(deadline))
                        continue
                    # t1628: sem prova (engine ainda fora/sem epoch) ninguem grava por cima do KV sujo.
                    st.dirty_fenced = True
                    st.operation_blocked = True
                    self.metrics.dirty_wait(st.cfg.name, "timeout")
                    raise DirtySnapshotUnavailable('dirty resident epoch changed; explicit recovery required')
            st.slot_tokens.clear()
            st.slot_sid.clear()              # modelo do router caiu/reiniciou desde o registro (2026-10-11: restart do
            st.slot_epoch = st.modes.epoch   # router deixou slot_sid dizendo "residente" com o slot vazio => 109 s)
        free = [k for k in range(st.cfg.np) if k not in st.slot_busy]
        if not free:
            # t1856: `no exclusively owned low slot` nao e 503 imediato: espera o slot ser devolvido.
            free = await self._wait_free_slot(st)
            if not free:
                raise DirtySnapshotUnavailable('no exclusively owned low slot')
        if sid is None:
            await self._flush_dirty(st, [k for k in free if k in st.slot_dirty])
            return None
        # o probe le /slots do servidor: e a verdade sobre onde o prefixo esta. O rastreamento interno (slot_sid) se
        # perde com pedidos de primeiro plano e saves desligados; 2026-10-11 04:03 ele mandou a sessao para o slot 0
        # com o prefixo (37k) no slot 1 => prefill completo de 298 s nas backend-e
        # t1890/S17: a ordem da prova (probe -> slot_sid -> indice de sessoes -> LRU) e a coleta da evidencia moram em
        # `routing/slotselect.py`, o mesmo dono do caminho de primeiro plano (contention.slot_hint). Antes, esta copia
        # exigia `reuse >= low_session_min_tokens` e, com o prefixo abaixo disso, descartava o probe E o slot_sid: o LRU
        # alternava 0,1,0,1,0 e cada turno refazia o prefill inteiro (t1843).
        choice = slotselect.choose_for(
            self, st, info, sid=sid, free=free, allow_lru=True, prefer_untracked=True)
        if choice.source == slotselect.PROBE:
            seen = choice.slot
            st.slot_busy.add(seen)
            trace['reserved_slot'] = seen
            dirty = st.slot_dirty.get(seen)
            if dirty is not None and sess.sid(dirty) != sid:
                await self._flush_dirty(st, [seen])
            st.slot_sid[seen] = sid
            await self._fit_unified(st, seen, info)
            return seen
        if choice.source == slotselect.TRACKING:
            mine = choice.slot
            st.slot_busy.add(mine)
            trace['reserved_slot'] = mine
            await self._fit_unified(st, mine, info)
            return mine
        slot = choice.slot
        st.slot_busy.add(slot)
        trace['reserved_slot'] = slot
        await self._flush_dirty(st, [slot])  # outra sessao vai sobrescrever: salva a residente se o arquivo esta atras
        st.slot_sid.pop(slot, None)
        st.slot_tokens.pop(slot, None)
        await self._fit_unified(st, slot, info)          # o conteudo antigo deixa de valer (sera sobrescrito)
        e = sess.pin_lookup(info)
        if e is None:
            await self._low_handoff(st, info, body, slot, None, trace)
            self._note_cold_prefill(request, trace)
            return slot
        t = self.clock.now()
        try:
            try:
                ok = await sess.restore_into(st, e, slot, refusal=trace)
            except Exception as ex:   # noqa: BLE001
                if self.tiers and self.tiers.busy(e['file']):
                    raise DirtySnapshotUnavailable('restore outcome unknown; no prefill over its writer') from ex
                log.info("sessao: restore falhou em %s (%s)", st.cfg.name, type(ex).__name__)
                ok = False
            trace.update(restored=e["tokens"] if ok else 0, restore_s=round(self.clock.now() - t, 2))
            # Hold the pin through any source restore that consumes this snapshot.
            await self._low_handoff(st, info, body, slot, e if ok else None, trace)
            self._note_cold_prefill(request, trace)
            return slot
        finally:
            sess.unpin(e)

    async def _low_handoff(self, st: BackendState, info: RequestInfo, body: dict, slot: int, e: dict | None,
                           trace: dict) -> bool:
        """Faixa low no destino do handoff (backend-e) sem o prefixo residente: se faltam >= low_handoff_min_tokens de
        prefill e a origem (3090) esta ociosa, a origem restaura a sessao (se houver), prefilla so o que falta, salva,
        e o estado e restaurado no slot fixado do destino; o decode fica no destino. A 3090 so fica presa no prefill.
        False => caminho normal (restore da sessao no destino ou prefill no destino)."""
        if getattr(info, 'no_kv_persist', False) or key_binding.session_private(
                self.kv_privacy, info, self.sessions.sid(info)):
            return False
        s, ch, pool = self.cfg.settings, self.cold_handoff, self.pool
        src = pool.states.get(s.handoff_source)
        if (not s.low_handoff or not s.handoff_enabled or st.cfg.name != s.handoff_target or src is None
                or info.has_image or "id_slot" in body):
            return False
        model = ch.model_of(st)
        if model and st.modes.resolve(info.model) != model:
            return False
        have = e["tokens"] if e and e.get("fmt") == st.cfg.handoff_state_format else 0
        est = info.est_prompt_tokens * (1.0 if info.exact_tokens else s.low_handoff_est_factor)
        if est - have < s.low_handoff_min_tokens:
            return False
        sid = self.sessions.sid(info)

        def free_slots():
            return [k for k in range(src.cfg.np) if k not in src.slot_busy]
        # basta UM slot livre na origem e nenhum pedido de primeiro plano nela (com np 2 a 3090 quase nunca fica toda
        # ociosa; exigir isso fazia o pedido esperar low_handoff_wait_s e prefillar frio nas backend-e do mesmo jeito)
        until = self.clock.now() + s.low_handoff_wait_s
        while (src not in pool._eligible(info, set()) or src.queued or src.handoff_busy
               or src.snapshot_done is not None or src.inflight - src.low_inflight > 0
               or src.inflight >= src.cfg.np or not free_slots()):
            if self.clock.now() >= until:
                self.metrics.handoffs["low_source_busy"] += 1
                return False
            await self.clock.sleep(0.2)
        fs = free_slots()
        mine = [k for k in fs if src.slot_sid.get(k) == sid]
        src_slot = mine[0] if mine else min(fs, key=lambda k: (k in src.slot_sid, src.slot_used.get(k, 0)))
        src.slot_busy.add(src_slot)        # sem await desde a checagem: reserva atomica do slot da origem
        await src.sem.acquire()            # inflight < np: ha permissao livre, nao suspende
        src.inflight += 1
        src.low_inflight += 1
        permit = pool.new_permit(src)
        filename = snaps.handoff_filename()
        stages: dict = {}
        progress: dict = {}
        t = self.clock.now()
        try:
            if e is not None and src.slot_sid.get(src_slot) != sid:
                await self.sessions.restore_into(src, e, src_slot, refusal=trace)   # falhou => a origem prefilla tudo
            await self._flush_dirty(src, [src_slot])
            src.slot_sid.pop(src_slot, None)
            await self._fit_unified(src, src_slot, info)
            # sem timeout externo: prepare() limita o prefill pelo orcamento derivado dos tokens exatos
            _slot, count = await ch.prepare(src, st, body, filename, stages=stages, dst_slot=slot,
                                            src_slot=src_slot, progress=progress,
                                            request_sid=sid, protected=False)
            src.slot_sid[src_slot] = sid
            src.slot_tokens[src_slot] = self._need_tokens(info)
            src.slot_seq += 1
            src.slot_used[src_slot] = src.slot_seq
            self.metrics.handoffs["low_ok"] += 1
            self.metrics.handoff_stages(stages)
            trace.update(handoff=count - 1, handoff_s=round(self.clock.now() - t, 2))
            log.info("handoff low: %d tokens, etapas %s", count - 1,
                     " ".join(f"{k}={v:.2f}s" for k, v in stages.items()))
            return True
        except Exception as ex:   # noqa: BLE001
            if self.tiers and (self.tiers.busy(filename) or st.operation_blocked):
                raise DirtySnapshotUnavailable('low handoff writer/restore is unresolved') from ex
            log.info("handoff low: falhou (%s: %s); caminho normal", type(ex).__name__, ex)
            if progress.get("src_slot") is not None and "prefill_save" in stages:
                await ch.quiesce(src, progress.get("src_slot"))   # deixa o prefixo parcial reaproveitavel (LCP)
            self.metrics.handoffs["low_fallback"] += 1
            trace.update(handoff=0, handoff_s=round(self.clock.now() - t, 2))
            return False
        finally:
            permits = [permit]
            if self.tiers:
                self.contention.retain_pending(src, permits, [])
                if not permits:
                    src.low_inflight -= 1  # quarantine releases foreground-counted permits
            for backend in permits:
                pool.release(backend, None, low=True)
            if permits:
                src.slot_busy.discard(src_slot)
            await ch.cleanup_async(filename)

    def _need_tokens(self, info: RequestInfo) -> int:
        f = 1.0 if info.exact_tokens else self.cfg.settings.low_handoff_est_factor
        return int(info.est_prompt_tokens * f) + 4096          # folga para a saida e o raciocinio

    async def _fit_unified(self, st: BackendState, slot: int, info: RequestInfo) -> None:
        """KV unificado (3090 -np 2, backend-e kv-unified): duas sessoes longas nao cabem juntas. Antes do turno, se a sessao
        somada as residentes nos outros slots passa de kv_unified_ctx, salva (se suja) e apaga as outras, das mais
        antigas para as mais novas, ate caber. Slots em uso por outro pedido ficam."""
        cap = st.cfg.kv_unified_ctx
        if cap <= 0 or st.cfg.np < 2:
            return
        need = self._need_tokens(info)
        others = sorted((k for k in st.slot_tokens if k != slot and k not in st.slot_busy),
                        key=lambda k: st.slot_used.get(k, 0))
        used = sum(v for k, v in st.slot_tokens.items() if k != slot)
        for k in others:
            if need + used <= cap:
                break
            await self._flush_dirty(st, [k])
            try:
                await self.cold_handoff.req(st, "POST", slot_op_path("erase", k), {})
            except Exception as ex:   # noqa: BLE001
                log.info("sessao: erase do slot %s em %s falhou (%s)", k, st.cfg.name, type(ex).__name__)
                raise RuntimeError("unified KV erase did not reach a verified terminal result") from ex
            used -= st.slot_tokens.pop(k, 0)
            st.slot_sid.pop(k, None)
            log.info("sessao: slot %s de %s liberado para caber %d tokens (KV unificado %d)", k, st.cfg.name, need, cap)

    async def _low_session_save(self, st: BackendState, info: RequestInfo, slot: int | None, trace: dict) -> None:
        """Depois do turno, ainda com o slot reservado: salva o KV da sessao (so backends de low_session_save_from)."""
        sess = self.sessions
        if not sess.enabled() or st.cfg.name not in self.cfg.settings.low_session_save_from:
            return
        if slot is None:
            return                # sem slot fixado nao se sabe qual slot atendeu
        privacy = getattr(self, 'kv_privacy', None)
        if (getattr(info, 'no_kv_persist', False) or
                key_binding.session_private(privacy, info, self.sessions.sid(info)) or
                (privacy and privacy.slot(st.cfg.name, slot))):
            return
        every = self.cfg.settings.low_session_save_every_tokens
        if self.contention.enabled() and info.est_prompt_tokens >= 8192:
            every = 0
        if every > 0:
            prev = sess.entries.get(sess.sid(info) or "")
            now_tok = trace.get("cache_n") or 0
            if prev and prev.get("origin_slot") == (st.cfg.name, slot) and sess.lookup(info) is prev                     and now_tok - prev["tokens"] < every:
                mark_dirty(st, slot, info)     # arquivo ainda proximo: adia; salvo antes de o slot ser sobrescrito
                trace.update(saved=-1)
                return
        mark_dirty(st, slot, info)
        t = self.clock.now()
        try:
            e = await sess.save(st, info, slot)
        except Exception as ex:   # noqa: BLE001
            log.info("sessao: save falhou em %s (%s)", st.cfg.name, type(ex).__name__)
            e = None
        if e and st.slot_dirty.get(slot) is info:
            forget_dirty(st, slot)
        trace.update(saved=e["tokens"] if e else 0, save_s=round(self.clock.now() - t, 2))
        log.info("sessao: save em %s slot %s: %s tokens em %.2fs", st.cfg.name, slot, trace["saved"], trace["save_s"])

    def _low_model_parked(self, info: RequestInfo) -> bool:
        """O modelo so existe em routers saudaveis cujo modo atual nao o serve (e nada esta trocando): esperar seria
        indefinido, porque low nunca provoca troca."""
        hosts = [st for st in self.pool._eligible(info, set()) if st.modes is not None or not st.cfg.router]
        if not hosts or any(st.modes is None for st in hosts):
            return False
        return all(st.modes.switching is None and not st.modes.broken and st.modes.mode is not None
                   and not st.modes.available(st.modes.resolve(info.model)) for st in hosts)
