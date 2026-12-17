"""Authenticated maintenance leases. Never reset health, dirty KV or writer fences."""
from __future__ import annotations

import asyncio
import hmac
import logging
import math
import os
import time
from aiohttp import web

from ..kv.dirty import DirtySnapshotUnavailable

log = logging.getLogger('pool_proxy')


def status(st):
    return {"paused": st.paused, "ttl_s": max(0.0, st.drain_until - time.monotonic()),
            "inflight": st.inflight, "queued": st.queued,
            "fenced": st.operation_blocked or st.dirty_fenced}


class DrainMixin:
    def _drain_blockers(self, st):
        blockers = {field for field in ('inflight', 'queued', 'low_inflight', 'handoff_busy',
                                        'slot_busy', 'operation_blocked', 'dirty_fenced')
                    if getattr(st, field)}
        if st.snapshot_done is not None and not st.snapshot_done.done():
            blockers.add('snapshot_pending')
        clients = []
        if st.modes is not None:
            if st.modes.switching:
                blockers.add('mode_switching')
            if st.modes._lock.locked():
                blockers.add('mode_locked')
            ctl = st.modes.ctl
            if ctl.pending_operation_models():
                blockers.add('router_pending_models')
            clients.extend(ctl._slot_operations.values())
        client = self.cold_handoff.client_for_st(st)
        if client is not None:
            clients.append(client)
        for client in clients:
            if client._lock.locked():
                blockers.add('slotops_locked')
            with client._db() as db:
                rows = db.execute("SELECT DISTINCT state FROM operations WHERE owner=? AND state IN "
                                  "('pending','completed','failed','cancelled_before_start',"
                                  "'published','ack_pending','stale_epoch')", (client.owner,))
                blockers.update('slotops_' + row[0] for row in rows)
        return blockers

    def _drain_pending(self, st):
        return bool(self._drain_blockers(st))

    async def _finish_drain(self, st):
        retry_at = 0.0
        while st.paused:
            blockers = self._drain_blockers(st)
            if not blockers:
                # Persist deferred saves through the existing ownership/ACK protocol.
                try:
                    await self._flush_dirty(st, list(st.slot_dirty), wait=0.0)
                except DirtySnapshotUnavailable:
                    return False  # fail closed; leave dirty KV intact for the next request
                if st.paused and not st.slot_dirty and not self._drain_pending(st):
                    return True
            elif (blockers == {'slotops_stale_epoch'} and st.modes is None
                  and not st.cfg.router and time.monotonic() >= retry_at):
                # A stale row can outlive the in-memory handoff. Only authenticated
                # epoch change plus normal cleanup can retire it; never skip the row.
                client = self.cold_handoff.client_for_st(st)
                if client is not None:
                    async with client._lock:
                        try:
                            await client.reconcile_startup(
                                lambda method, path, body: self.cold_handoff._raw_req(st, method, path, body),
                                self.cold_handoff.cleanup, timeout_s=1.0, stale_epoch_only=True)
                        except Exception as exc:
                            log.warning('drain epoch reconciliation failed backend=%s type=%s',
                                        st.cfg.name, type(exc).__name__)
                    retry_at = time.monotonic() + 1.0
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
        outcome = 'not_ready'
        try:
            ready = await asyncio.wait_for(asyncio.shield(task), wait)
        except asyncio.TimeoutError:
            outcome, ready = 'timeout', False
        except Exception:
            outcome, ready = 'drain_error', False
        ready = bool(ready and st.paused)
        body = {'backend': st.cfg.name, 'drained': ready, **status(st)}
        if not ready:
            try:
                blockers = self._drain_blockers(st)
            except Exception:
                blockers = {'blocker_inspection_failed'}
            if st.slot_dirty:
                blockers.add('slot_dirty')
            if not st.paused:
                blockers.add('pause_ended')
            body['blockers'] = sorted(blockers or {outcome})
            log.warning('drain not ready backend=%s outcome=%s blockers=%s',
                        st.cfg.name, outcome, ','.join(body['blockers']))
        return web.json_response(body, status=200 if ready else 409)
