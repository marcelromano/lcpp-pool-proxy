"""t1856: unidade da saida do fence de KV sujo por epoch da engine (decisao (c)).

A reproducao do 503 imediato (decisao (a)) vive em `test_t1856_repro.py`, que so' usa interfaces
que ja existiam antes da t1856.
"""
import logging

import pytest

from pool_proxy.router import RequestInfo, forget_dirty, mark_dirty
from test_t1856_repro import direto, info_of  # noqa: F401  (fixture direto)


def fenced(p, eng, epoch="fake-epoch"):
    st = p.app.pool.states[eng.name]
    info = info_of(p)
    st.engine_epoch = epoch
    mark_dirty(st, 0, info)
    st.dirty_epoch[0] = epoch
    st.dirty_fenced = True
    st.operation_blocked = True
    return st, info


async def test_fence_released_when_engine_epoch_changed_and_old_snapshot_kept(direto, caplog):
    p, eng = direto
    st = p.app.pool.states[eng.name]
    info = info_of(p)
    await p.app.sessions.save(st, info, 0)          # snapshot anterior em disco (serve de restore)
    old = next(iter(p.app.sessions.entries.values()))
    st, info = fenced(p, eng, epoch="fake-epoch")
    eng.engine_epoch = "restarted-epoch"            # o processo da engine reiniciou
    saves_before = sum(1 for e in eng.events if e[0] == "save")
    with caplog.at_level(logging.WARNING, logger="pool_proxy"):
        assert await p.app._release_lost_dirty(st) is True
    assert not st.dirty_fenced and not st.operation_blocked
    assert not st.slot_dirty and not st.dirty_epoch
    assert st.engine_epoch == "restarted-epoch"
    assert (eng.directory / old["file"]).exists()   # snapshot anterior preservado para restore
    assert sum(1 for e in eng.events if e[0] == "save") == saves_before   # nao salva por cima
    assert any("KV residente perdido" in r.getMessage() and old["sid"] in r.getMessage()
               for r in caplog.records)
    assert p.app.metrics.dirty_fences[(eng.name, "engine_epoch_changed")] == 1


async def test_fence_stays_when_the_engine_is_alive_same_epoch(direto, caplog):
    p, eng = direto
    st, info = fenced(p, eng, epoch="fake-epoch")
    assert await p.app._release_lost_dirty(st) is False     # t1628: engine viva, dirty preservado
    assert st.dirty_fenced and st.operation_blocked
    assert st.slot_dirty.get(0) is info
    assert not any("KV residente perdido" in r.getMessage() for r in caplog.records)


async def test_fence_release_kill_switch(direto):
    p, eng = direto
    st, info = fenced(p, eng, epoch="fake-epoch")
    eng.engine_epoch = "restarted-epoch"
    p.app.cfg.settings.fence_epoch_exit = False
    assert await p.app._release_lost_dirty(st) is False
    assert st.dirty_fenced and st.slot_dirty


async def test_fence_stays_when_engine_epoch_is_unknown(direto):
    """Engine sem contrato de slot-operations (capability 404): sem prova nao se libera nada."""
    import aiohttp
    p, eng = direto

    async def sem_capability(_request):
        return aiohttp.web.json_response({"error": "unsupported"}, status=404)
    eng.capability = sem_capability
    st, info = fenced(p, eng, epoch="fake-epoch")
    assert await p.app._release_lost_dirty(st) is False
    assert st.dirty_fenced and st.slot_dirty


async def test_fence_stays_while_a_terminal_writer_is_pending(direto):
    """Writer/quarentena pendente (`handoff_busy`) nao e' prova de perda: fence fica."""
    p, eng = direto
    st, info = fenced(p, eng, epoch="fake-epoch")
    eng.engine_epoch = "restarted-epoch"
    st.handoff_busy = True
    assert await p.app._release_lost_dirty(st) is False
    assert st.dirty_fenced and st.slot_dirty


async def test_mark_and_forget_dirty_keep_the_epoch_of_that_turn(direto):
    p, eng = direto
    st = p.app.pool.states[eng.name]
    info = info_of(p)
    st.engine_epoch = "e1"
    mark_dirty(st, 0, info)
    assert st.dirty_epoch[0] == "e1"
    st.engine_epoch = "e2"
    mark_dirty(st, 0, info)
    assert st.dirty_epoch[0] == "e2"      # a epoch que importa e' a do momento em que sujou
    forget_dirty(st, 0)
    assert 0 not in st.slot_dirty and 0 not in st.dirty_epoch
