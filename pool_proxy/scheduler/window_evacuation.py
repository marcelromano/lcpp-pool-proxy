"""Best-effort v4 evacuation before a native gpu-run ticket stops its engine."""

import asyncio

from ..virtual_slots import VirtualSlotRefused


def _skip(sched, unit: str, ticket: str) -> str:
    windows = sched.gpu_windows
    blocked = [u for u in windows.rows if windows.blocked((u,))]
    if blocked != [unit] or not any(
        r.get('id') == ticket and r.get('state') == 'running'
        for r in (windows.rows.get(unit) or ())
    ):
        return 'not_single_window'
    if sched.switching or not any(
        len(b.units) == 1 and b.units[0] != unit and not windows.blocked(b.units)
        and b.health_reconciled and b.healthy and not b.draining and not b.switching
        for b in sched.boards.values()
    ):
        return 'no_healthy_destination'
    return ''


async def evacuate_gpu_window(sched, unit: str, ticket: str, deadline: float) -> dict:
    """Park idle resident KV only; never wait for traffic or another window."""
    # The mandatory window fence just refreshed these queues. A negative answer
    # is free to skip; a positive answer must be revalidated before touching KV.
    if (reason := _skip(sched, unit, ticket)):
        return {'parked': 0, 'reason': reason}
    parked = 0
    loop = asyncio.get_running_loop()
    try:
        async with asyncio.timeout_at(deadline):
            await sched.gpu_windows.refresh(force=True)
            if (reason := _skip(sched, unit, ticket)):
                return {'parked': 0, 'reason': reason}
            for board in list(sched.boards.values()):
                if (unit not in board.units or not board.healthy or board.switching
                        or not sched.virt.applies(board.backend, board.product)):
                    continue
                for slot, sid in list(board.slot_sessions.items()):
                    if (stop := _skip(sched, unit, ticket)):
                        return {'parked': parked, 'reason': stop}
                    rec = sched.vault.get(sid) if sid else None
                    if (rec is None or rec.no_kv_persist or not rec.tokens
                            or rec.board != board.backend or rec.slot != slot
                            or board.slot_sessions.get(slot) != sid or slot in board.slot_busy
                            or sid in sched._inflight_sessions
                            or sched.boards.get(board.backend) is not board):
                        continue
                    need = max(sched._vault_need_bytes(rec), sched.virt.kv_bytes(
                        max(rec.tokens, board.slot_tokens.get(slot, 0)), rec.product))
                    # Leave headroom for /slots, endpoint facts and publication.
                    if sched.virt.park_s(need) + 0.5 >= deadline - loop.time():
                        reason = 'budget'
                        continue
                    board.slot_busy.add(slot)
                    sched._inflight_sessions[sid] = 1
                    sched._window_evacuating.add(sid)
                    try:
                        if await sched._park_session(board.backend, slot, sid, board.model,
                                                     reason='gpu_window', need_bytes=need):
                            if board.slot_sessions.get(slot) == sid:
                                board.clear_slot(slot)
                            parked += 1
                    except VirtualSlotRefused:
                        reason = 'save_refused'
                    finally:
                        sched._window_evacuating.discard(sid)
                        sched._inflight_sessions.pop(sid, None)
                        board.slot_busy.discard(slot)
                        sched._notify_waiters()
    except TimeoutError:
        reason = 'budget'
    return {'parked': parked, 'reason': reason or ('saved' if parked else 'no_eligible_kv')}
