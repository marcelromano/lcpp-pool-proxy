"""Candidate seam for SlotOperations; no App/config wiring, deliberately HOLD.

Callbacks must implement the t1609 enforced-byte contract and validate the exact
terminal envelope before returning. Paths require an engine namespace extension:
current flat filename APIs MUST NOT silently be pointed at these directories.
"""
import asyncio
import os
from .kvtiers import Refused


async def drain_cancelled(task):
    current = asyncio.current_task()
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            if current is not None:
                current.uncancel()
        except Exception:
            break
    try:
        task.result()
    except BaseException:
        pass
    raise asyncio.CancelledError


class TierAdapter:
    def __init__(self, store, worker=None, max_save_bytes=4 * 1024**3):
        self.store, self.worker = store, worker
        self.max_save_bytes = max_save_bytes

    async def save(self, key, capability, submit_and_verify_terminal):
        contract = capability.get('save_budget_v1', {})
        ceiling = contract.get('upper_bound_bytes')
        if contract.get('enforced') is not True or type(ceiling) is not int or ceiling <= 0:
            raise Refused('no engine-enforced aggregate bound')
        if type(self.max_save_bytes) is not int or self.max_save_bytes <= 0:
            raise Refused('positive caller-chosen byte budget required')
        bound = min(ceiling, self.max_save_bytes)
        block = max(4096, os.statvfs(self.store.hot).f_frsize)
        try:
            gid, path = await asyncio.to_thread(self.store.reserve, bound + 3 * block, enforced=True)
        except Refused:
            if self.worker:
                self.worker.request(required_bytes=bound + 3 * block)
            raise
        # Caller must retain ownership and operation ledger on ANY ambiguous
        # outcome; reservations are never timed out automatically.
        async def run():
            await submit_and_verify_terminal(path / 'state.bin', max_save_bytes=bound)
            logical = sum(p.stat().st_size for p in path.iterdir() if p.is_file())
            if logical > bound:
                raise Refused('engine exceeded requested logical budget; retain reservation')
            await asyncio.to_thread(self.store.publish, gid, key, terminal_verified=True)
            if self.worker:
                self.worker.request()
            return gid
        task = asyncio.create_task(run())
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            await drain_cancelled(task)

    async def restore(self, key, submit_and_verify_terminal):
        token, path = await asyncio.to_thread(self.store.pin, key)
        async def run():
            # Direct cold read is the selected policy; no tmpfs promotion copy.
            await submit_and_verify_terminal(path)
            await asyncio.to_thread(self.store.unpin, token, terminal_verified=True)
        task = asyncio.create_task(run())
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            await drain_cancelled(task)
