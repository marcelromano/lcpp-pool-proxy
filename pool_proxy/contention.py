"""Opt-in hot handoff. Snapshots are hints, never a substitute for the full request.

The destination still receives the complete conversation: llama-server verifies its
LCP and evaluates only the delta. Never slice messages using approximate token counts.
"""
from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import time
from pathlib import Path

from . import request_log, slot_affinity
from .router import mark_dirty, forget_dirty

log = logging.getLogger("pool_proxy.contention")


class ContentionHandoff:
    def __init__(self, app):
        self.app = app
        self.s = app.cfg.settings
        from .postsave import PostResponseSaves
        self.postsaves = PostResponseSaves(self)

    async def defer_owned(self, request, response, st, info, slot, held, leases):
        owned, box = [], []
        def release():
            try:
                self.retain_pending(st, owned, box)
            finally:
                if owned:
                    st.slot_busy.discard(slot)
                for lease in box:
                    lease.release()
                for backend in owned:
                    self.app.pool.release(backend, None)
                self.app.cold_handoff._refresh_backend_busy(st)
        accepted = await self.postsaves.defer(request, response, st, info, slot, release,
                                              owned_permits=held.count(st))
        if accepted:
            # Retain exactly the saved slot's permit, not every destination slot.
            held.remove(st)
            owned.append(st)
            box.extend(leases)
            leases.clear()
            st.slot_busy.add(slot)
        return accepted

    def enabled(self):
        if not self.s.contention_handoff or not self.app.sessions.enabled():
            return False
        try:
            return not Path(self.s.contention_disable_file).exists()
        except OSError:
            return False

    def eligible_request(self, body, info):
        return (self.enabled() and info.model in self.s.handoff_models
                and info.est_prompt_tokens >= 8192 and not info.has_image
                and "id_slot" not in body)

    def reserve_slot(self, st, body, info):
        if not self.eligible_request(body, info):
            return None
        # An untracked request admitted before runtime enable may still be using
        # an arbitrary engine slot. Do not guess its slot.
        if st.inflight - 1 > len(st.slot_busy):
            return None
        free = [k for k in range(st.cfg.np) if k not in st.slot_busy]
        if not free:
            return None
        privacy = getattr(self.app, 'kv_privacy', None)
        clean = [k for k in free if not (privacy and privacy.slot(st.cfg.name, k))]
        candidates = clean if clean else free
        slot = self.slot_hint(st, info)
        if slot not in candidates:
            # Sem prova de onde o prefixo desta conversa esta: o slot menos recente e' o que
            # menos se perde. Nunca escolher um slot que ja' se sabe ocupado por ela.
            slot = slot_affinity.lru_slot(candidates, st.slot_used)
        st.slot_busy.add(slot)
        return slot

    def slot_hint(self, st, info):
        """Slot que provavelmente guarda o prefixo desta conversa (ou None).

        Sem isso o LRU alterna os slots a cada turno (t1843: `selected slot by id 0,1,0,1,0`
        no mi50-router, ~10,7k tokens de prefill repetido por turno). A ordem da prova mora
        no modulo unico `slot_affinity` (probe -> `slot_sid` -> indice de sessoes), o mesmo
        usado pelo caminho low (`App._low_session_slot`): as duas copias divergiram na t1843.
        """
        if not getattr(self.s, 'contention_slot_sticky', True):
            return None
        free = [k for k in range(st.cfg.np) if k not in st.slot_busy]
        if not free:
            return None
        sessions = getattr(self.app, 'sessions', None)
        sid = sessions.sid(info) if sessions is not None else None
        snapshot_slot = None
        if sid is not None:
            entry = sessions.lookup(info)
            if entry and entry.get('origin') == st.cfg.name:
                snapshot_slot = (entry.get('origin_slot') or (None, None))[1]
        return slot_affinity.choose_slot(
            free, name=st.cfg.name, info=info, sid=sid, slot_sid=st.slot_sid,
            slot_used=st.slot_used, snapshot_slot=snapshot_slot).slot

    async def save(self, st, info, slot):
        if slot is None or not self.enabled():
            return
        privacy = getattr(self.app, 'kv_privacy', None)
        if (getattr(info, 'no_kv_persist', False) or
                (privacy and (privacy.session(self.app.sessions.sid(info)) or privacy.slot(st.cfg.name, slot)))):
            return
        t = time.monotonic()
        mark_dirty(st, slot, info)
        e = None
        try:
            # No save-every-N optimization here: each completed long turn must
            # have a new immutable version, including any snapshot sidecars.
            e = await self.app.sessions.save(st, info, slot)
            if e and st.slot_dirty.get(slot) is info:
                forget_dirty(st, slot)
        except Exception as exc:
            log.warning("contention: snapshot failed backend=%s error=%s", st.cfg.name, type(exc).__name__)
        finally:
            try:
                tiers = getattr(self.app, 'tiers', None)
                if tiers:
                    usage = (await asyncio.to_thread(tiers.store.stats))['hot_bytes']
                else:
                    root = Path(self.s.handoff_source_dir)
                    usage = sum(p.stat().st_size for p in root.glob("sess-*") if p.is_file())
            except OSError:
                usage = -1
            log.info("contention: snapshot backend=%s slot=%s tokens=%s save_s=%.3f bytes=%s disk_bytes=%s limit_bytes=%s",
                     st.cfg.name, slot, e["tokens"] if e else 0, time.monotonic() - t,
                     e["size"] if e else 0, usage, self.s.low_session_max_bytes)

    def retain_pending(self, st, held, leases):
        """Transfer admission/lease ownership to the existing ledger reconciler.

        An HTTP timeout is NOT proof that a slot writer stopped. Reuse would race
        save/restore. The engine operation fence and persisted caller hold decide
        when the permit and mode lease can be released.
        """
        ch = self.app.cold_handoff
        client = ch.client_for_st(st)
        if client is None:
            return
        try:
            with client._db() as db:
                rows = db.execute("SELECT op_id,filename,metadata FROM operations WHERE owner=? AND state IN "
                                  "('pending','completed','failed','cancelled_before_start','published','ack_pending')",
                                  (client.owner,)).fetchall()
        except (OSError, sqlite3.Error):
            # Unknown writer state: preserve ownership, do not turn a storage
            # failure into reuse of a potentially active slot. Needs operator review.
            log.error("contention: unreadable ledger; admission retained backend=%s", st.cfg.name)
            ch.retain_quarantine(st, "contention-ledger-unavailable", held, leases, client)
            return
        for row in rows:
            metadata = json.loads(row['metadata'] or '{}')
            filename = metadata.get('_tier', {}).get('key') or row['filename']
            ch.retain_quarantine(st, filename, held, leases, client, row['op_id'])

    async def attempt(self, request, raw, body, info):
        if not self.eligible_request(body, info):
            return None
        app, pool = self.app, self.app.pool
        source = pool.states.get(pool._affinity_lookup(info))
        if source is None or source.paused or source.inflight < source.cfg.np or source.handoff_busy:
            return None
        pair = {self.s.handoff_source, self.s.handoff_target}
        if source.cfg.name not in pair:
            return None
        target = next((st for st in pool._eligible(info, set())
                       if st.cfg.name in pair and st is not source
                       and not (st.inflight or st.queued or st.handoff_busy or st.slot_busy)), None)
        if target is None:
            return None
        # Reuse the cold-handoff policy/lease: mode switches are allowed only
        # through the sole ModeManager, with its existing dwell/demand gates.
        model = target.modes.resolve(info.model) if target.modes else None
        if target.modes and target.modes.switching:
            return None
        e = app.sessions.pin_lookup(info)
        if e is None:
            app.metrics.handoffs["contention_missing"] += 1
            return None
        held, leases = [], []
        target.handoff_busy = True
        t = time.monotonic()
        try:
            # Idle -> reserve all permits without yielding. No second arrival can
            # select this backend between restore and decode.
            for _ in range(target.cfg.np):
                await target.sem.acquire()
                target.inflight += 1
                held.append(target)
            if target.modes:
                leases.append(await target.modes.acquire_for_handoff(model, self.s.handoff_timeout_s))
            slot = 0
            await app._flush_dirty(target, list(target.slot_dirty))
            target.slot_sid.clear()
            target.slot_tokens.clear()
            await app._fit_unified(target, slot, info)
            if not await app.sessions.restore_into(target, e, slot):
                app.metrics.handoffs["contention_fallback"] += 1
                return None
            payload = {**body, "id_slot": slot, "cache_prompt": True}
            if model:
                payload["model"] = model
            request_log.handoff_outcome(request, "contention_restored")
            app.metrics.decision(target.cfg.name, "contention_handoff")
            # The saved token count includes prior generated output, while the
            # index intentionally proves only the previous input-message prefix.
            # Do not demand n_saved cache hits: the template may retokenize its tail.
            resp, status, cache_n = await app._forward(
                request, target, "contention_handoff", json.dumps(payload).encode(), handoff_cache=0)
            if status.startswith("2"):
                pool.record_affinity(info, target.cfg.name)
                target.slot_sid[slot] = app.sessions.sid(info)
                await self.defer_owned(request, resp, target, info, slot, held, leases)
                app.metrics.handoffs["contention_ok"] += 1
            app.metrics.request(target.cfg.name, status, time.monotonic() - t)
            log.info("contention: backend=%s restore_tokens=%s cache_n=%s total_s=%.3f",
                     target.cfg.name, e["tokens"], cache_n, time.monotonic() - t)
            return resp
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Retrying after SSE headers would splice two responses together.
            if request.get("pool_response_started"):
                raise
            request_log.handoff_outcome(request, "contention_failed:" + type(exc).__name__)
            app.metrics.handoffs["contention_fallback"] += 1
            log.warning("contention: fallback error=%s", type(exc).__name__)
            return None
        finally:
            try:
                self.retain_pending(target, held, leases)
            finally:
                for lease in leases:
                    lease.release()
                for st in held:
                    pool.release(st, None)
                app.cold_handoff._refresh_backend_busy(target)
                app.sessions.unpin(e)
