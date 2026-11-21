"""Explicit, low-priority nontext routes through the existing router controller.

No systemctl, alternate lifecycle controller, fallback or retry after forwarding.
"""
from __future__ import annotations

import asyncio
import json
import time

from aiohttp import web


class NonText:
    def __init__(self, app):
        self.app = app
        self.queued = 0

    async def handle(self, request):
        app, s = self.app, self.app.cfg.settings
        if not s.nontext_enabled:
            raise web.HTTPNotFound(text='nontext feature disabled')
        if not app._started or (getattr(app, 'tier_worker', None) and app.tier_worker.last_error):
            raise web.HTTPServiceUnavailable(text="startup/tier reconciliation required")
        try:
            body = await request.json()
        except (ValueError, UnicodeError):
            raise web.HTTPBadRequest(text="invalid JSON")
        if not isinstance(body, dict) or not isinstance(body.get("model"), str):
            raise web.HTTPBadRequest(text="model required")
        spec = s.nontext_routes.get(body["model"])
        if not spec or request.path not in (spec.get("route"), spec.get("upstream")):
            raise web.HTTPNotFound(text="nontext model/route not configured")
        st = app.pool.states.get(spec.get("backend"))
        model = spec.get("model")
        # Never use resolve(): its default_model fallback could send embeddings to an LLM.
        if (st is None or st.modes is None or model not in st.modes.known
                or st.modes.mode_for(model) not in st.cfg.nontext_modes
                or not st.modes.low_switch_possible(model)):
            raise web.HTTPServiceUnavailable(text="nontext lifecycle not configured")
        if self.queued >= s.nontext_max_queue:
            raise web.HTTPTooManyRequests(headers={"Retry-After": "5"})
        self.queued += 1
        ent = st.modes.record_low(model)
        lease = None
        held = False
        deadline = time.monotonic() + s.nontext_wait_s
        try:
            while time.monotonic() < deadline:
                # A long bounded queue wait may exceed the demand window. Renew
                # only expired entries; do not reset the low-switch dwell each poll.
                if ent not in st.modes._low_demand:
                    ent[2] = False
                    ent = st.modes.record_low(model)
                # First-plane demand, slot writers and handoffs always win. Admission
                # below has no await between checking and reserving the semaphore.
                if (st.healthy and not st.paused and not st.operation_blocked and not st.handoff_busy
                        and st.snapshot_done is None and not st.slot_busy
                        and st.queued == 0 and st.inflight == 0
                        and time.monotonic() - st.idle_since >= s.low_idle_s):
                    lease = st.modes.try_enter_low(model)
                    if lease is not None:
                        await st.sem.acquire()
                        st.inflight += 1
                        st.low_inflight += 1
                        held = True
                        break
                await asyncio.sleep(min(0.1, max(0, deadline - time.monotonic())))
            if not held:
                raise web.HTTPServiceUnavailable(text="nontext queue timeout", headers={"Retry-After": "5"})
            payload = json.dumps({**body, "model": model}, ensure_ascii=False).encode()
            from .app import UpstreamDown, KvCapacity
            try:
                response, _, _ = await app._forward(request, st, "nontext_low", payload,
                                                   path=spec.get("upstream", request.path))
                return response
            except UpstreamDown:
                raise web.HTTPServiceUnavailable(text="nontext upstream unavailable")
            except KvCapacity as exc:
                return exc.resp
        finally:
            ent[2] = False
            self.queued -= 1
            if held:
                app.pool.release(st, None, low=True)
            if lease is not None:
                lease.release()
