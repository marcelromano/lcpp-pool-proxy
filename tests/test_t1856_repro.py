"""t1856 (reproducao): 503 imediato por KV sujo em trafego real, sem usar API nova.

Este modulo usa SO' interfaces que ja existiam antes da t1856 (`_low_session_slot`, `_flush_dirty`,
`p.chat`, `st.slot_dirty`, `st.operation_blocked`, `st.snapshot_done`). Rodado contra a arvore
anterior ele reproduz o 503 imediato do journal (12/11 15:36-15:41); contra a arvore da t1856 ele
prova a espera com teto, a liberacao do fence por epoch e a preservacao do dirty (t1628).

Cenarios do journal:
1. `local/pool` (low) com um slot ainda reservado  -> `dirty snapshot unavailable` em ~0,5 s;
2. writer pos-resposta (save adiado) em andamento -> save concorrente recusado -> 503 imediato;
3. `mi50-router` parado/religado por janela gpu-run -> `mark_failure`/epoch deixam
   `dirty_fenced`+`operation_blocked` ligados; todo pedido de primeiro plano leva 503 imediato
   mesmo depois do backend voltar ao ar (nada limpa o fence ate reiniciar o pool-proxy).
"""
import asyncio
import time

import pytest

from conftest import Proxy, be, make_cfg
from pool_proxy.app import App, DirtySnapshotUnavailable
from pool_proxy.router import RequestInfo
from test_handoff import SlotEngine, setup_pair  # noqa: F401  (fixture setup_pair)

U = [{"role": "user", "content": "oi"}]
OUTRA = [{"role": "system", "content": "sessao t1856"},
         {"role": "user", "content": "z" * 40000}]


@pytest.fixture
async def direto(tmp_path):
    """Backend direto unico (3090) com contrato de slot-operations e sessoes low ligadas."""
    src = tmp_path / "slots"
    src.mkdir()
    eng = await SlotEngine("3090", src).start()
    eng.prefilled = list(range(10000))
    cfg = make_cfg([be(eng, np=1, prefill_tps=1000, handoff_state_format="mainline-q8-q4")],
                   probe_enabled=False, handoff_enabled=False,
                   handoff_source_dir=str(src), handoff_target_dir=str(src),
                   low_session=True, low_session_save_from=["3090"], low_session_min_tokens=8192,
                   low_session_min_free_bytes=0, queue_timeout_s=5)
    # A config da t1856 e' aplicada por atributo para este modulo rodar tambem na arvore anterior.
    cfg.settings.dirty_wait_s, cfg.settings.dirty_poll_s = 2.0, 0.02
    p = await Proxy(App(cfg)).start()
    yield p, eng
    await p.stop()
    await eng.stop()


def info_of(p, messages=None):
    return RequestInfo.from_body({"model": "pool", "messages": messages or OUTRA}, p.app.cfg.settings)


def fenced(p, eng, epoch="fake-epoch"):
    """Estado do journal: slot sujo marcado numa epoch + fence ligado pelo mark_failure/epoch.

    Sem API nova: escreve os dicionarios/flags direto no BackendState (o que `mark_failure` e
    `_low_session_slot` faziam na producao)."""
    st = p.app.pool.states[eng.name]
    info = info_of(p)
    st.engine_epoch = epoch                      # epoch vista quando o slot ficou sujo
    st.slot_dirty[0] = info
    if not hasattr(st, "dirty_epoch"):           # arvore anterior: o campo nasceu na t1856
        st.dirty_epoch = {}
    st.dirty_epoch[0] = epoch
    st.slot_tokens[0] = info.est_prompt_tokens
    st.dirty_fenced = True
    st.operation_blocked = True
    return st, info


# ---- 1. `no exclusively owned low slot` espera em vez de 503 imediato -------------------------

async def test_low_slot_busy_waits_for_the_slot_instead_of_immediate_503(setup_pair, tmp_path):
    from test_contention import NEXT, prepared, release
    p, a, b, source = await prepared(setup_pair, tmp_path)      # np=1 nas duas placas
    release(p, source)
    p.app.cfg.settings.dirty_wait_s = 5.0
    p.app.cfg.settings.dirty_poll_s = 0.02
    target = p.app.pool.states["mi50"]
    target.slot_busy.add(0)                                     # slot reservado por outro pedido
    info = RequestInfo.from_body({"model": "pool", "messages": NEXT}, p.app.cfg.settings)
    t0 = time.monotonic()
    task = asyncio.create_task(p.app._low_session_slot(target, info, {}, {}))
    await asyncio.sleep(0.15)
    assert not task.done()             # antes da t1856: 503 imediato (`no exclusively owned low slot`)
    target.slot_busy.discard(0)
    assert await asyncio.wait_for(task, 5) == 0
    assert time.monotonic() - t0 >= 0.15


async def test_low_slot_busy_still_503_after_the_cap(setup_pair, tmp_path):
    from test_contention import NEXT, prepared, release
    p, a, b, source = await prepared(setup_pair, tmp_path)
    release(p, source)
    s = p.app.cfg.settings
    s.dirty_wait_s, s.dirty_poll_s = 0.3, 0.02
    target = p.app.pool.states["mi50"]
    target.slot_busy.add(0)
    info = RequestInfo.from_body({"model": "pool", "messages": NEXT}, p.app.cfg.settings)
    t0 = time.monotonic()
    with pytest.raises(DirtySnapshotUnavailable) as err:
        await p.app._low_session_slot(target, info, {}, {})
    assert "exclusively owned" in str(err.value)
    assert time.monotonic() - t0 >= 0.28


async def test_dirty_wait_zero_keeps_the_old_immediate_503(setup_pair, tmp_path):
    """Kill switch: `dirty_wait_s: 0` volta ao comportamento anterior."""
    from test_contention import NEXT, prepared, release
    p, a, b, source = await prepared(setup_pair, tmp_path)
    release(p, source)
    p.app.cfg.settings.dirty_wait_s = 0.0
    target = p.app.pool.states["mi50"]
    target.slot_busy.add(0)
    info = RequestInfo.from_body({"model": "pool", "messages": NEXT}, p.app.cfg.settings)
    t0 = time.monotonic()
    with pytest.raises(DirtySnapshotUnavailable):
        await p.app._low_session_slot(target, info, {}, {})
    assert time.monotonic() - t0 < 0.3


# ---- 2. save em andamento / writer pendente -------------------------------------------------

async def test_flush_waits_for_the_post_response_writer_then_saves(direto):
    p, eng = direto
    st = p.app.pool.states[eng.name]
    info = info_of(p)
    st.engine_epoch = "fake-epoch"
    st.slot_dirty[0] = info
    if not hasattr(st, "dirty_epoch"):
        st.dirty_epoch = {}
    st.dirty_epoch[0] = "fake-epoch"
    job = asyncio.get_running_loop().create_future()
    st.snapshot_done = job

    async def writer():
        await asyncio.sleep(0.2)
        st.snapshot_done = None
        job.set_result(None)
    asyncio.create_task(writer())
    t0 = time.monotonic()
    await p.app._flush_dirty(st, [0])
    assert time.monotonic() - t0 >= 0.18       # esperou o writer (antes: save concorrente/503)
    assert 0 not in st.slot_dirty
    assert any(e[0] == "save" for e in eng.events)


# ---- 3. fence de KV sujo: espera, prova de epoch e t1628 ------------------------------------

async def test_foreground_request_waiting_for_fence_release_gets_200(direto):
    """Backend fenced por slot sujo de uma engine que reiniciou: em vez de 503 imediato, libera."""
    p, eng = direto
    st, info = fenced(p, eng, epoch="fake-epoch")
    eng.engine_epoch = "restarted-epoch"        # a janela gpu-run parou/religou a engine
    t0 = time.monotonic()
    status, backend, reason, _ = await p.chat(U)
    assert (status, backend) == (200, eng.name)
    assert time.monotonic() - t0 < 2.0
    assert not st.operation_blocked and not st.dirty_fenced


async def test_foreground_request_waits_cap_then_503_when_loss_is_unproven(direto):
    """Mesma epoch (engine viva): espera o teto e devolve 503 — o dirty NAO e' descartado (t1628)."""
    p, eng = direto
    st, info = fenced(p, eng, epoch="fake-epoch")
    p.app.cfg.settings.dirty_wait_s = 0.3
    t0 = time.monotonic()
    status, backend, reason, _ = await p.chat(U)
    assert (status, backend) == (503, None)
    assert time.monotonic() - t0 >= 0.28
    assert st.dirty_fenced and st.slot_dirty.get(0) is info


async def test_flush_fenced_unproven_raises_only_after_the_cap(direto):
    p, eng = direto
    st, info = fenced(p, eng, epoch="fake-epoch")
    p.app.cfg.settings.dirty_wait_s = 0.25
    t0 = time.monotonic()
    with pytest.raises(DirtySnapshotUnavailable):
        await p.app._flush_dirty(st, [0])
    assert time.monotonic() - t0 >= 0.2
    assert st.slot_dirty.get(0) is info


async def test_epoch_change_with_dirty_low_slot_waits_before_503(direto):
    """`_low_session_slot`: epoch do router mudou com slot sujo -> espera antes do 503."""
    from types import SimpleNamespace
    p, eng = direto
    st, info = fenced(p, eng, epoch="fake-epoch")
    st.slot_epoch = 0
    st.modes = SimpleNamespace(epoch=7, resolve=lambda model: None, modes={"m": ()}, mode="m")
    st.cfg.router = True
    p.app.cfg.settings.dirty_wait_s = 0.2
    t0 = time.monotonic()
    with pytest.raises(DirtySnapshotUnavailable):
        await p.app._low_session_slot(st, info, {}, {})
    assert time.monotonic() - t0 >= 0.15
    assert st.slot_dirty.get(0) is info
    assert st.dirty_fenced and st.operation_blocked     # t1628: sem prova, ninguem grava por cima
