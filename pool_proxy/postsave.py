"""Post-flush snapshot ownership, one job per backend, no save queue.

Cancellation of an accepted engine writer is not safe without terminal proof.
We therefore wait for the current writer; never enqueue a second save behind it.
"""
import asyncio
import logging
import time
from dataclasses import dataclass
from aiohttp import web

from . import key_binding
from .routing.pool import mark_dirty

PRIORITY_KEY = web.AppKey('postsave_priority', object)

log = logging.getLogger('pool_proxy.postsave')


@dataclass
class Job:
    sid: str
    slot: int
    done: asyncio.Future
    model: str | None = None
    task: asyncio.Task | None = None


class PriorityTicket:
    def __init__(self, manager, jobs, names):
        self.manager, self.jobs, self.names = manager, jobs, names
        self.released = False
        for name in names:
            manager.waiters[name] = manager.waiters.get(name, 0) + 1

    async def wait(self):
        if not self.jobs:
            return
        start = time.monotonic()
        try:
            await asyncio.gather(*(asyncio.shield(job.done) for name, job in self.jobs))
        finally:
            elapsed = time.monotonic() - start
            self.manager.wait_seconds += elapsed
            log.info('postsave: next_turn_wait_s=%.6f backends=%s', elapsed, ','.join(self.names))

    def release(self):
        if not self.released:
            self.released = True
            for name in self.names:
                self.manager.waiters[name] -= 1


class PostResponseSaves:
    def __init__(self, owner):
        self._owner = owner
        self.jobs = {}
        self.turn_tasks = set()
        self.waiters = {}
        self.started = 0
        self.skipped = 0
        self.wait_seconds = 0.0

    @property
    def owner(self):
        return self._owner

    @owner.setter
    def owner(self, value):
        self._owner = value

    def track_turn(self, task):
        """Track a scheduled post-turn save so drain/shutdown waits for it."""
        self.turn_tasks.add(task)

        def _done(done):
            self.turn_tasks.discard(done)
            if not done.cancelled():
                exc = done.exception()
                if exc is not None:
                    log.warning('postsave: turn save failed error=%s', type(exc).__name__)

        task.add_done_callback(_done)
        return task

    def priority(self, info):
        # Capture only current writers, but keep admission priority through the
        # probe/routing awaits until Pool.acquire owns a permit. Otherwise a new
        # writer could leapfrog the client during its probe and add a second wait.
        sid = self.owner.app.sessions.sid(info)
        jobs = [(name, job) for name, job in self.jobs.items()
                if sid is not None and job.sid == sid and job.model == getattr(info, 'model', None)]
        names = {name for name, job in jobs}
        pool = getattr(self.owner.app, 'pool', None)
        if pool is not None:
            affinity = pool._affinity_lookup(info)
            if affinity and any(st.cfg.name == affinity for st in pool._eligible(info, set())):
                names.add(affinity)
        return PriorityTicket(self, jobs, names)

    async def wait_for_session(self, info):
        ticket = self.priority(info)
        try:
            await ticket.wait()
        finally:
            ticket.release()

    async def defer(self, request, response, st, info, slot, release, owned_permits=1):
        """Return True only after ownership has transferred to a background job.

        The placeholder is visible before flushing; a pipelined next turn cannot
        race into the slot between EOF and registration. No engine save starts
        until write_eof() has completed (JSON and SSE).
        """
        # Normal Pool.acquire releases this ticket; manual handoff admission
        # owns its permits already and releases it here before post-response work.
        ticket = request.get(PRIORITY_KEY) if request is not None else None
        if ticket is not None:
            ticket.release()
        name = st.cfg.name
        sid = self.owner.app.sessions.sid(info)
        privacy = getattr(self.owner.app, 'kv_privacy', None)
        if (getattr(info, 'no_kv_persist', False) or
                key_binding.session_private(privacy, info, sid) or
                (privacy and privacy.slot(st.cfg.name, slot))):
            return False
        if (not self.owner.enabled() or info.est_prompt_tokens < 8192 or slot is None or sid is None
                or name not in self.owner.s.low_session_save_from
                or not (st.cfg.handoff_state_format or getattr(st.cfg, 'router', False))):
            return False
        # Priority may defer persistence, never erase the obligation to persist.
        mark_dirty(st, slot, info)
        if (name in self.jobs or st.queued or self.waiters.get(name, 0)
                or getattr(st, 'inflight', owned_permits) > owned_permits):
            self.skipped += 1
            log.info('postsave: skipped backend=%s reason=writer_or_request_waiting', name)
            return False
        job = Job(sid, slot, asyncio.get_running_loop().create_future(), model=getattr(info, 'model', None))
        self.jobs[name] = job
        st.snapshot_done = job.done
        transferred = False
        try:
            # prepare/write_eof are idempotent for the SSE response already
            # flushed by _forward; for web.Response this sends its JSON body now.
            await response.prepare(request)
            request['pool_response_started'] = True
            await response.write_eof()
            request['pool_response_complete'] = True
            # Prioritize a request that arrived during response drain. The prior
            # published immutable snapshot remains valid; no save gets queued.
            if (st.queued or self.waiters.get(name, 0)
                    or getattr(st, 'inflight', owned_permits) > owned_permits):
                self.skipped += 1
                return False
            job.task = asyncio.create_task(self._run(st, info, job, release))
            transferred = True
            return True
        finally:
            if not transferred:
                self._finish(st, job)

    def _finish(self, st, job):
        if self.jobs.get(st.cfg.name) is job:
            self.jobs.pop(st.cfg.name)
        if st.snapshot_done is job.done:
            st.snapshot_done = None
        if not job.done.done():
            job.done.set_result(None)

    async def _run(self, st, info, job, release):
        self.started += 1
        try:
            await self.owner.save(st, info, job.slot)
        except BaseException:
            log.exception('postsave: writer failed backend=%s; release requires ledger proof', st.cfg.name)
        finally:
            try:
                release()  # transfers permits/lease to quarantine if writer is uncertain
            finally:
                self._finish(st, job)

    async def drain(self):
        # Shutdown does not cancel engine writers or race stop() of the ledger,
        # router lease manager, or HTTP transport.
        while True:
            current = [job.done for job in list(self.jobs.values()) if not job.done.done()]
            tasks = []
            for task in list(self.turn_tasks):
                if task.done():
                    self.turn_tasks.discard(task)
                else:
                    tasks.append(task)
            if not current and not tasks:
                return
            await asyncio.gather(*(asyncio.shield(done) for done in current),
                                 *(asyncio.shield(task) for task in tasks),
                                 return_exceptions=True)
