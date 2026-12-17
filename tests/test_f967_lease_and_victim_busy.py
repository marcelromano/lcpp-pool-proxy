"""F-967 regressions: CancelledError lease leak in queue.py and slot_com_tarefa_em_voo -> victim_busy."""
import asyncio

import pytest

from pool_proxy.scheduler.migration import ParkStateTransport
from pool_proxy.scheduler.queue import Priority, QueuedRequest
from pool_proxy.virtual_slots import VirtualSlotPolicy, VirtualSlotRefused
from test_f937_pressure_dispatch import fixture as pressure_fixture


class _SlowCancelTransport:
    def __init__(self) -> None:
        self.save_started = asyncio.Event()
        self.allow_save_finish = asyncio.Event()

    async def endpoint_facts(self, backend: str, model: str = ""):
        return None

    async def save_v4(self, backend: str, slot: int, session_id: str, model: str = ""):
        self.save_started.set()
        await self.allow_save_finish.wait()
        return {"filename": "unit-test.bin", "bytes": 1024}, 1024, 0.01

    async def restore_v4(self, backend: str, slot: int, session_id: str, state, model: str = ""):
        return True, 0.01

    async def erase_slot(self, backend: str, slot: int, model: str = "") -> None:
        return None


class _FakeOps:
    def __init__(self, refusal: str = "slot_com_tarefa_em_voo") -> None:
        self._refusal = refusal

    async def endpoint_facts(self, backend: str, model: str = ""):
        return None

    async def save_state(self, backend: str, model: str = "", *, slot=None, session_id=None):
        return None

    def last_save_refusal(self, backend: str, slot=None) -> str:
        return self._refusal

    async def restore_state(self, backend: str, state, model: str = "", *, target_slot=None, session_id=None):
        return True

    async def erase_slot(self, backend: str, slot: int, model: str = "") -> bool:
        return True


@pytest.mark.fast
@pytest.mark.asyncio
async def test_submit_cancel_during_finalize_dispatch_releases_board_inflight():
    sched, clock, amd, rtx = pressure_fixture()
    cfg = sched.cfg.virtual_slots
    cfg.enabled = True
    sched.virt = VirtualSlotPolicy(cfg)
    transport = _SlowCancelTransport()
    sched.transport = transport

    rtx.mark_slot_used(0, "victim", 10_000)
    amd.inflight = 1
    amd.slot_busy.add(0)

    # First submitter starts _finalize_dispatch (evicting "victim" on rtx).
    # We run _dispatch_pending in a separate task so submit() is awaiting ev.wait().
    loop = asyncio.get_running_loop()
    fut = loop.create_future()
    req = QueuedRequest("r-1", "new-sess", "qwen4", 500, 64, Priority.INTERACTIVE,
                        clock.now(), clock.now() + 60, None, fut)
    sched.queue.append(req)

    # Start _dispatch_pending in a separate task (simulating another caller dispatching r-1).
    dispatch_task = asyncio.create_task(sched._dispatch_pending())
    await transport.save_started.wait()
    assert rtx.inflight == 1

    # Simulate r-1's submit() being cancelled while _finalize_dispatch is in flight.
    req.cancelled = True
    fut.cancel()
    transport.allow_save_finish.set()
    await dispatch_task

    assert rtx.inflight == 0
    assert rtx.slots_free == 1
    assert not rtx.slot_busy


@pytest.mark.fast
@pytest.mark.asyncio
async def test_finalize_dispatch_cancelled_rolls_back_board_inflight():
    sched, clock, amd, rtx = pressure_fixture()
    cfg = sched.cfg.virtual_slots
    cfg.enabled = True
    sched.virt = VirtualSlotPolicy(cfg)
    transport = _SlowCancelTransport()
    sched.transport = transport

    rtx.mark_slot_used(0, "victim", 10_000)
    amd.inflight = 1
    amd.slot_busy.add(0)

    submit_task = asyncio.create_task(
        sched.submit("new-sess", "qwen4", 500, 64, request_id="r-cancel")
    )
    await transport.save_started.wait()
    assert rtx.inflight == 1

    submit_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await submit_task

    assert rtx.inflight == 0
    assert rtx.slots_free == 1
    assert not rtx.slot_busy
    assert "r-cancel" not in sched._inflight_ids


@pytest.mark.fast
@pytest.mark.asyncio
async def test_slot_com_tarefa_em_voo_raises_victim_busy_and_retries():
    sched, clock, amd, rtx = pressure_fixture()
    cfg = sched.cfg.virtual_slots
    cfg.enabled = True
    cfg.victim_wait_s = 30.0
    cfg.victim_wait_retry_s = 2.0
    sched.virt = VirtualSlotPolicy(cfg)
    sched.transport = ParkStateTransport(_FakeOps("slot_com_tarefa_em_voo"))

    rtx.mark_slot_used(0, "victim", 10_000)
    amd.inflight = 1
    amd.slot_busy.add(0)

    with pytest.raises(VirtualSlotRefused) as exc_info:
        await sched._park_session(rtx.backend, 0, "victim", reason="eviction")
    assert exc_info.value.reason == "victim_busy"

    req = QueuedRequest("r-vw", "new-sess", "qwen4", 500, 64, Priority.INTERACTIVE,
                        clock.now(), clock.now() + 60, None,
                        asyncio.get_running_loop().create_future())
    assert sched._victim_wait_retry(req, exc_info.value) is True
    assert req in sched.queue
