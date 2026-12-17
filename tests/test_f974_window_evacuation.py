"""F-974: native window evacuation through the real scheduler/v4 park path."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from pool_proxy.scheduler.migration import ParkStateTransport
from pool_proxy.scheduler.window_evacuation import evacuate_gpu_window
from pool_proxy.testjobs_runtime import TestJobsRuntime as Runtime
from pool_proxy.units import EndpointFacts
from pool_proxy.virtual_slots import VirtualSlotPolicy
from test_f937_pressure_dispatch import fixture

pytestmark = [pytest.mark.fast, pytest.mark.asyncio]


def setup(tmp_path):
    sched, _, src, dst = fixture()
    src.units = ('u-rx',)
    sched.snapshot_dir = str(tmp_path)
    sched.cfg.virtual_slots.enabled = True
    sched.virt = VirtualSlotPolicy(sched.cfg.virtual_slots)
    # The fake engine writes its tmpfs handoff; the production park code registers it.
    facts = EndpointFacts(state_contract={'state_layout': 'test-layout'})

    async def save(backend, model, *, slot, session_id):
        path = tmp_path / f'unit-{slot}.bin'
        path.write_bytes(b'kv-state')
        return {'filename': path.name, 'bytes': path.stat().st_size}

    ops = SimpleNamespace(save_state=AsyncMock(side_effect=save),
                          endpoint_facts=AsyncMock(return_value=facts))
    sched.transport = ParkStateTransport(ops)
    sched.vault_index = Mock()
    for slot, sid in enumerate(('sid', 'private')):
        rec = sched.vault.ensure(sid, src.product)
        rec.board, rec.slot, rec.tokens = src.backend, slot, 8192
        src.slot_sessions[slot] = sid
        src.slot_tokens[slot] = rec.tokens
    src.slot_busy.clear()
    sched.mark_session_private('private')
    rows = {'u-rx': [{'id': 'window', 'state': 'running'}], 'u-3090': []}
    sched.gpu_windows.rows = rows.copy()
    sched.gpu_windows.fetch = AsyncMock(side_effect=lambda unit: {'tickets': rows[unit]})
    return sched, src, dst, ops, facts, rows


async def test_native_endpoint_parks_only_persistable_kv(tmp_path):
    sched, src, _, ops, facts, _ = setup(tmp_path)
    runtime = SimpleNamespace(app=SimpleNamespace(scheduler=sched), auth_ok=lambda _: True)
    req = SimpleNamespace(json=AsyncMock(return_value={'unit': 'u-rx', 'ticket': 'window'}))
    response = await Runtime.ep_gpu_window_evacuate(runtime, req)
    assert response.status == 200
    assert response.text == '{"parked": 1, "reason": "saved"}'
    ops.save_state.assert_awaited_once_with(src.backend, src.model, slot=0, session_id='sid')
    rec = sched.vault.get('sid')
    assert rec.board is rec.slot is None
    assert rec.v4_owner == 'sid' and rec.v4_facts is facts and rec.v4_layout == 'test-layout'
    assert rec.v4_bytes == 8 and sched.virtual_residency('sid') == 'host'
    assert sched.vault_index.put.call_args.args == (rec,)
    assert src.slot_sessions == {0: None, 1: 'private'}
    assert sched.vault.get('private').v4_snapshot is None
    assert not src.slot_busy and not sched._window_evacuating and not sched._inflight_sessions


async def test_second_window_after_fence_is_detected_before_save(tmp_path):
    sched, _, _, ops, _, rows = setup(tmp_path)
    rows['u-3090'] = [{'id': 'other', 'state': 'running'}]
    result = await evacuate_gpu_window(sched, 'u-rx', 'window',
                                       asyncio.get_running_loop().time() + 8)
    assert result == {'parked': 0, 'reason': 'not_single_window'}
    assert sched.gpu_windows.fetch.await_count == 2
    ops.save_state.assert_not_called()


async def test_failed_save_preserves_resident_ownership(tmp_path):
    sched, src, _, ops, _, _ = setup(tmp_path)
    sched.cfg.virtual_slots.refuse_on_save_failure = False
    ops.save_state.side_effect = None
    ops.save_state.return_value = None
    result = await evacuate_gpu_window(sched, 'u-rx', 'window',
                                       asyncio.get_running_loop().time() + 8)
    assert result == {'parked': 0, 'reason': 'save_refused'}
    assert sched.vault.get('sid').board == src.backend
    assert src.slot_sessions[0] == 'sid' and not src.slot_busy
    assert not sched._window_evacuating and not sched._inflight_sessions


@pytest.mark.parametrize('case,reason', [
    ('both', 'not_single_window'), ('unknown', 'not_single_window'),
    ('unhealthy', 'no_healthy_destination'), ('budget', 'budget'),
])
async def test_skip_does_not_initiate_slotops_or_wait_for_slots(tmp_path, case, reason):
    sched, src, dst, ops, _, rows = setup(tmp_path)
    if case == 'both':
        rows['u-3090'] = [{'id': 'other', 'state': 'running'}]
    elif case == 'unknown':
        rows['u-3090'] = None
    elif case == 'unhealthy':
        dst.http_healthy = False
    sched.gpu_windows.rows = rows.copy()
    budget = 0.1 if case == 'budget' else 8
    result = await evacuate_gpu_window(sched, 'u-rx', 'window',
                                       asyncio.get_running_loop().time() + budget)
    if case != 'budget':
        sched.gpu_windows.fetch.assert_not_called()
    assert result == {'parked': 0, 'reason': reason}
    ops.save_state.assert_not_called()
    ops.endpoint_facts.assert_not_called()
    sched.vault_index.put.assert_not_called()
    assert src.slot_sessions == {0: 'sid', 1: 'private'}
    assert not src.slot_busy and not sched._window_evacuating and not sched._inflight_sessions
