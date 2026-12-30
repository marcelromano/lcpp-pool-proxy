"""F-995: restart previsivel por janela gpu-run nao pode apagar o KV residente.

O incidente F-971b (15/12 01:43Z) relancou `backend-ci` com ticket gpu-run ativo:
`slotops_epoch_changed` limpou 1 slot e contou `1 cold`, embora a sessao estivesse
residente e com save/restore v4 compativel. Aqui a janela e' observada pela fila
nativa do gpu-run e a epoch antiga/nova e' deterministica (relogio falso).
"""
from __future__ import annotations

import pytest

from pool_proxy.scheduler import BoardHealthSample, GlobalScheduler, MigrationOutcome, Priority
from pool_proxy.units import EndpointFacts
from tests.test_r0_scheduler import (
    FakeClock, FakeParkAndTransport, FakeProbe, GGUF_27B, V4, make_scheduler_cfg,
)

pytestmark = [pytest.mark.fast, pytest.mark.asyncio]


def _facts(epoch: str) -> EndpointFacts:
    return EndpointFacts(
        model_path=GGUF_27B, gguf_sha256="sha-27b", state_contract=V4,
        ctx_slot=131072, np=2, cache_type_k="q8_0", cache_type_v="q4_0",
        engine_epoch=epoch,
    )


def _setup(tmp_path, *, unit: str = "u-rx"):
    clock = FakeClock()
    ops = FakeParkAndTransport(clock)
    board = "rx-27b"
    ops.facts[board] = _facts("epoch-antiga")
    cfg = make_scheduler_cfg(default_mode="M-sep", scheduler_over={
        "checkpoint_on_turn": True, "rx_thermal_gate": False,
        "require_engine_on_gpu": True,
    })
    # GpuWindows le a config na construcao: fontes tem que existir antes do scheduler.
    cfg.settings.units.scheduler.gpu_queue_sources = {unit: "rx"}
    cfg.settings.units.scheduler.gpu_window_poll_s = 0.0
    sched = GlobalScheduler(
        cfg.settings.units, {b.name: b for b in cfg.backends}, ops=ops, transport=ops,
        host_probe=FakeProbe(), clock=clock.now, sleep=clock.sleep,
        snapshot_dir=str(tmp_path),
    )
    sched.update_board_health("backend-au", BoardHealthSample(
        http_ok=False, engine_on_gpu=False))
    sched.boards[board].units = (unit,)
    sched.boards[board].slotops_epoch = "epoch-antiga"
    sched.update_board_health(board, BoardHealthSample(
        http_ok=True, engine_on_gpu=True, vram_used_gib=18.0, vram_total_gib=20.0,
        engine_epoch="ep-1"))
    # Fila observada: vazia no inicio; o ticket abre depois da sessao ficar residente.
    rows = {unit: []}
    async def fetch(name):
        return {"tickets": rows.get(name, [])}
    sched.gpu_windows.fetch = fetch
    rows["_ticket"] = [{"id": "ticket-f971b", "state": "running", "kind": "fine",
                        "age_s": 1.0, "max_s": 60.0}]
    return clock, ops, sched, board, rows


async def _refresh(sched):
    await sched.gpu_windows.refresh(force=True)


async def _resident_session(sched, board, *, checkpoint: bool = True):
    lease = await sched.submit("sess-q4", "27b", 12000, 32, priority=Priority.INTERACTIVE)
    assert lease.board == board
    await sched.complete_turn(lease, 12032, save_checkpoint=checkpoint)
    slot = lease.slot
    lease.release()
    assert sched.boards[board].slot_sessions[slot] == "sess-q4"
    assert (sched.vault.get("sess-q4").v4_snapshot is not None) is checkpoint
    return slot


async def _epoch_change(sched, board, rows, ops, *, window: bool = True):
    if window:
        rows["u-rx"] = rows.pop("_ticket")
    else:
        rows.pop("_ticket", None)
    await _refresh(sched)
    assert sched.gpu_windows.ticket_held(sched.boards[board].units) is window
    ops.facts[board] = _facts("epoch-divergente" if not window else "epoch-nova")
    return await sched._facts_for(board, sched.boards[board].model)


@pytest.mark.parametrize("checkpoint", [False, True])
async def test_epoch_change_inside_gpu_window_parks_resident_kv(tmp_path, checkpoint):
    clock, ops, sched, board, rows = _setup(tmp_path)
    slot = await _resident_session(sched, board, checkpoint=checkpoint)
    saves = sum(1 for e in ops.events if e[0] == "save_v4")

    # restarted engine + janela ainda aberta: mesmo padrao de F-971b (slotops).
    facts = await _epoch_change(sched, board, rows, ops)
    assert facts.engine_epoch == "epoch-nova"

    rec = sched.vault.get("sess-q4")
    assert sched.boards[board].slot_sessions[slot] is None
    assert rec.board is None and rec.slot is None
    assert rec.v4_snapshot is not None
    assert rec.cold_fallback_reason == ""
    # save v4 executado ANTES de limpar o slot (a sessao vai para o cofre, nao cold).
    assert sum(1 for e in ops.events if e[0] == "save_v4") == saves + (0 if checkpoint else 1)
    assert not any(m.outcome == MigrationOutcome.COLD_FALLBACK
                   for m in sched.migration_history)

    # Proximo turno restaura quente do cofre (a janela ja' fechou).
    rows["u-rx"] = []
    await _refresh(sched)
    restores = sum(1 for e in ops.events if e[0] == "restore_v4")
    lease2 = await sched.submit("sess-q4", "27b", 12032, 32)
    assert lease2.migrated is True
    assert lease2.migration_result.outcome == MigrationOutcome.WARM_V4
    assert sum(1 for e in ops.events if e[0] == "restore_v4") == restores + 1
    sched.confirm_migration(lease2, 12032, ok=True)
    lease2.release()


@pytest.mark.parametrize("case", ["no_window", "unreadable_queue", "other_unit"])
async def test_epoch_change_outside_observed_window_stays_fail_closed(tmp_path, case):
    clock, ops, sched, board, rows = _setup(tmp_path, unit="u-rx")
    slot = await _resident_session(sched, board, checkpoint=False)

    if case == "no_window":
        rows["u-rx"] = []
    elif case == "unreadable_queue":
        rows["u-rx"] = None
    else:
        # ticket so' na unidade alheia nao autoriza preservacao nesta placa
        rows["u-3090"] = rows["_ticket"]
    saves = sum(1 for e in ops.events if e[0] == "save_v4")
    await _epoch_change(sched, board, rows, ops, window=False)
    rec = sched.vault.get("sess-q4")
    assert sched.boards[board].slot_sessions[slot] is None
    assert rec.board is rec.slot is None
    assert rec.v4_snapshot is None
    # Fora da janela: mesmo comportamento anterior (sem save na invalidation).
    assert sum(1 for e in ops.events if e[0] == "save_v4") == saves


async def test_health_epoch_change_inside_window_parks_resident_kv(tmp_path):
    """Mesma protecao quando a epoch vem da ponte de saude (pid:started_at)."""
    clock, ops, sched, board, rows = _setup(tmp_path)
    slot = await _resident_session(sched, board, checkpoint=False)
    rows["u-rx"] = rows.pop("_ticket")
    await _refresh(sched)
    assert sched.gpu_windows.ticket_held(sched.boards[board].units)

    sched.update_board_health(board, BoardHealthSample(
        http_ok=True, engine_on_gpu=True, vram_used_gib=18.0, vram_total_gib=20.0,
        engine_epoch="health-epoch-nova"))
    # O caminho de saude e' sincrono; o save roda no proximo turno do event loop.
    import asyncio
    await asyncio.sleep(0)
    await asyncio.sleep(0)

    rec = sched.vault.get("sess-q4")
    assert sched.boards[board].slot_sessions[slot] is None
    assert rec.board is None and rec.slot is None
    assert rec.v4_snapshot is not None
    assert any(e[0] == "save_v4" and e[2] == slot for e in ops.events)
