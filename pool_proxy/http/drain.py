"""Authenticated maintenance leases. Never reset health, dirty KV or writer fences."""
from __future__ import annotations

import asyncio
import hmac
import math
import os
import time
from aiohttp import web


def status(st):
    return {"paused": st.paused, "ttl_s": max(0.0, st.drain_until - time.monotonic()),
            "inflight": st.inflight, "queued": st.queued,
            "fenced": st.operation_blocked or st.dirty_fenced}


class DrainMixin:
    def _drain_pending(self, st):
        if (st.inflight or st.queued or st.low_inflight or st.handoff_busy or st.slot_busy
                or st.operation_blocked or st.dirty_fenced
                or (st.snapshot_done is not None and not st.snapshot_done.done())):
            return True
        clients = []
        if st.modes is not None:
            if st.modes.switching or st.modes._lock.locked():
                return True
            ctl = st.modes.ctl
            if ctl.pending_operation_models():
                return True
            clients.extend(ctl._slot_operations.values())
        client = self.cold_handoff.client_for_st(st)
        if client is not None:
            clients.append(client)
        for client in clients:
            if client._lock.locked():
                return True
            with client._db() as db:
                if db.execute("SELECT 1 FROM operations WHERE owner=? AND state IN "
                              "('pending','completed','failed','cancelled_before_start',"
                              "'published','ack_pending','stale_epoch') LIMIT 1", (client.owner,)).fetchone():
                    return True
        return False

    async def _finish_drain(self, st):
        while st.paused:
            if not self._drain_pending(st):
                # Persist deferred saves through the existing ownership/ACK protocol.
                await self._flush_dirty(st, list(st.slot_dirty), wait=0.0)
                if st.paused and not st.slot_dirty and not self._drain_pending(st):
                    return True
            await asyncio.sleep(.05)
        return False

    async def drain_ep(self, request):
        want = os.environ.get('POOL_DRAIN_KEY', '')
        got = request.headers.get('Authorization', '')
        if not want or not hmac.compare_digest(got.encode(), ('Bearer ' + want).encode()):
            return web.json_response({'error': 'unauthorized'}, status=401)
        try:
            body = await request.json()
            backend, engine = body.get('backend'), body.get('engine_id')
            matches = [st for st in self.pool.states.values()
                       if (backend is None or st.cfg.name == backend)
                       and (engine is None or engine == st.cfg.engine_id
                            or engine in st.cfg.model_engine_ids.values())]
            if not (backend or engine) or len(matches) != 1:
                raise ValueError('select exactly one backend or configured engine_id')
            st = matches[0]
            ttl, wait = float(body.get('ttl_s', 3600)), float(body.get('wait_s', 300))
            if not (math.isfinite(ttl) and 1 <= ttl <= 7200
                    and math.isfinite(wait) and 0 < wait < ttl):
                raise ValueError('require 1 <= ttl_s <= 7200 and 0 < wait_s < ttl_s')
        except (ValueError, TypeError, AttributeError):
            return web.json_response({'error': 'invalid drain request'}, status=400)
        if request.path.endswith('/resume'):
            st.drain_until = 0.0  # idempotent; never releases a writer fence
            # t2154: devolve a placa ao scheduler na hora (sem esperar o tick de saude).
            # t2168: coleta saude antes de abrir a placa para detectar troca de epoch (restart).
            scheduler = getattr(self, 'scheduler', None)
            if scheduler is not None:
                await scheduler.collect_board_health(st.cfg.name, http_ok=st.healthy)
                scheduler.sync_drain_fence(st.cfg.name, False)
            return web.json_response({'backend': st.cfg.name, **status(st)})
        st.drain_until = time.monotonic() + ttl  # synchronous admission fence
        # t2154: o scheduler passa a ver a placa como `draining`, entao a sessao residente
        # migra (trigger DRAIN) em vez de levar 503 do `pool.acquire` no proximo pedido.
        scheduler = getattr(self, 'scheduler', None)
        if scheduler is not None:
            scheduler.sync_drain_fence(st.cfg.name, True)
        jobs = getattr(self, '_drain_jobs', None)
        if jobs is None:
            jobs = self._drain_jobs = {}
        task = jobs.get(st.cfg.name)
        if task is None or task.done():
            task = jobs[st.cfg.name] = asyncio.create_task(self._finish_drain(st))
            # Retrieve exceptions even when the HTTP client disconnects.
            task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)
        try:
            ready = await asyncio.wait_for(asyncio.shield(task), wait)
        except Exception:
            ready = False
        ready = bool(ready and st.paused)
        return web.json_response({'backend': st.cfg.name, 'drained': ready, **status(st)},
                                 status=200 if ready else 409)
