"""t1780 — P5 (fases do save/restore), P1 (copia em voo + orcamento) e P3 (prefixo quente).

CPU puro, sem GPU e sem engine: mede o *pool* (ledger D2/corretor de espaco) e o
transporte do numero que a engine ja devolve no envelope terminal.

    PYTHONPATH=. python3 -m pytest tests/test_t1780_tier_phases.py -q
"""
import json
import logging
import os
import time
from pathlib import Path

import pytest

# F-274/t2518: `kvtiers` importa `fcntl` (POSIX). Sem ele o arquivo NAO COLETAVA e a suite
# inteira era interrompida por um erro de import — `importorskip` troca isso por um skip com
# motivo, e o marcador `plugin` (tests/conftest.py::PLUGIN_FILES) continua valendo.
pytest.importorskip("fcntl")
from pool_proxy.kvtier_ledger import LedgerTierAdapter
from pool_proxy.kvtier_phase import (PhaseClock, PhaseRecorder, engine_timings, key_class,
                                     percentile, phase)
from pool_proxy.kvtier_worker import TierWorker
from pool_proxy.kvtiers import FILES, HotBudgetRefused, Refused, TierStore
from threads_probe import registrar

CAP = 1024 * 1024


def make_store(root, **kw):
    kw.setdefault('cold_cap', 8 * CAP)
    store = TierStore(Path(root) / 'hot', Path(root) / 'cold', cap=kw.pop('cap', CAP),
                      margin=0, **kw)
    # F-449/t2529: a auditoria assincrona sobe uma thread `kvtier-audit` por store;
    # registrada aqui, a fixture autouse do `tests/threads_probe.py` a fecha no fim do
    # teste (sem isso ela ficava varrendo a fila pelo resto da suite).
    registrar(store)
    return store


def save(store, key='session', fill=b'x', mb=1):
    gid, stage = store.reserve(mb * CAP if False else 16384, enforced=True)
    for name in FILES:
        (stage / name).write_bytes(fill * 1024 * mb)
    store.publish(gid, key, terminal_verified=True)
    return gid


@pytest.fixture()
def root(tmp_path):
    return str(tmp_path)


# ------------------------------------------------------------------ P5: fases
def test_restore_phases_resolve_verify_pin_measured(root):
    """O restore mede resolve (head), verify (sha256 do trio) e pin, com total de parede."""
    store = make_store(root)
    save(store)
    adapter = LedgerTierAdapter(store)
    recorder = adapter.phases
    with PhaseClock() as clock:
        token, path = store.pin('session')
    store.unpin(token, terminal_verified=True)
    sample = recorder.record('restore', 'ok', clock.snapshot(), key='sess-abc.bin')
    assert {'resolve', 'verify', 'pin', 'total'} <= set(sample['phases'])
    assert sample['phases']['total'] >= 0
    assert sample['phases']['unaccounted'] >= 0
    assert sample['key_class'] == 'session'
    summary = recorder.summary()['restore']
    assert summary['total']['n'] == 1
    assert summary['verify']['max'] > 0, 'o sha256 do trio tem de aparecer como fase propria'


def test_phase_clock_outside_context_is_noop(root):
    with phase('nada'):
        time.sleep(0)
    assert PhaseClock().snapshot()['total'] >= 0


def test_recorder_ring_and_percentiles():
    recorder = PhaseRecorder(capacity=3, emit_log=False)
    for value in range(5):
        recorder.record('save', 'ok', {'reserve': float(value), 'total': float(value)})
    assert len(recorder.samples) == 3, 'anel limitado por capacity'
    assert [s['phases']['total'] for s in recorder.samples] == [2.0, 3.0, 4.0]
    agg = recorder.summary()['save']['total']
    assert agg['n'] == 5 and agg['max'] == 4.0 and agg['p50'] == 2.0
    assert percentile([], 0.5) == 0.0 and percentile([7.0], 0.95) == 7.0


def test_key_class_never_exposes_session_name():
    assert key_class('sess-abc123.bin') == 'session'
    assert key_class('pp-backend-j.bin') == 'slot'
    assert key_class('t1670-normal-backend-e') == 'generation'
    recorded = PhaseRecorder(capacity=2, emit_log=False).record(
        'restore', 'ok', {'total': 1.0}, key='sess-abc123.bin')
    assert 'abc123' not in json.dumps(recorded)


def test_engine_timings_reads_restore_ms_and_new_phases():
    terminal = {'status': 'completed', 'result': {
        'n_read': 1234, 'n_restored': 10,
        'timings': {'restore_ms': 140.831, 'phases': {'open': 0.4, 'read': 100.0,
                                                      'apply': 40.0, 'sync': 0.4}}}}
    engine_ms, n_bytes, phases = engine_timings(terminal)
    assert engine_ms == pytest.approx(140.831) and n_bytes == 1234
    assert phases['read'] == 100.0
    # engine antiga: so restore_ms, sem inventar fases
    assert engine_timings({'result': {'timings': {'restore_ms': 1.0}}})[2] == {}
    # save: t_ms/n_written
    assert engine_timings({'result': {'t_ms': 12.0, 'n_written': 99}})[:2] == (12.0, 99)
    assert engine_timings(None) == (None, None, {})


def test_demote_phases_copy_verify_rename(root):
    store = make_store(root)
    save(store)
    recorder = PhaseRecorder(capacity=5, emit_log=False)
    with PhaseClock() as clock:
        assert store.demote_one() is not None
    recorder.record('demote', 'ok', clock.snapshot())
    phases = recorder.samples[0]['phases']
    assert {'copy', 'verify', 'rename', 'total'} <= set(phases)


def test_structured_log_line_emitted(root, caplog):
    store = make_store(root, budget_log=True)
    recorder = PhaseRecorder(capacity=5, emit_log=True)
    with caplog.at_level(logging.INFO, logger='pool_proxy.kvtier_phase'):
        recorder.record('restore', 'ok', {'total': 1.0}, key='sess-x.bin')
    assert any('tier_phases' in rec.getMessage() for rec in caplog.records)
    with caplog.at_level(logging.INFO, logger='pool_proxy.kvtiers'):
        store.budget(reason='test')
    assert any('tier_budget' in rec.getMessage() and '"identity_ok":true' in rec.getMessage()
               for rec in caplog.records)


class FakeSlotOps:
    """Só o suficiente de SlotOperations para exercitar o registro de fases."""

    def __init__(self, adapter):
        self.tier_adapter = adapter
        self.engine_id = 'backend-h'

    from pool_proxy.slotops import SlotOperations as _SO
    _execute_tier = _SO._execute_tier
    _record_phases = _SO._record_phases


@pytest.mark.asyncio
async def test_execute_tier_records_phases_and_engine_ms(root, monkeypatch):
    store = make_store(root)
    save(store)
    adapter = LedgerTierAdapter(store)
    ops = FakeSlotOps(adapter)

    async def inner(request, action, slot, key, body=None, *, publish=None, metadata=None):
        clock = None
        from pool_proxy.kvtier_phase import current_clock
        clock = current_clock()
        clock.terminal = {'status': 'completed', 'result': {
            'n_read': 4096, 'timings': {'restore_ms': 140.8}}}
        clock.generation = 'a' * 32
        with phase('submit'):
            time.sleep(0.002)
        return {'n_read': 4096}

    monkeypatch.setattr(ops, '_execute_tier_inner', inner, raising=False)
    result = await ops._execute_tier(None, 'restore', 0, 'session')
    assert result == {'n_read': 4096}
    sample = adapter.phases.samples[-1]
    assert sample['action'] == 'restore' and sample['outcome'] == 'ok'
    assert sample['engine_ms'] == pytest.approx(140.8)
    assert sample['n_bytes'] == 4096
    assert sample['phases']['submit'] >= 1.0
    assert sample['generation'] == 'a' * 32


@pytest.mark.asyncio
async def test_execute_tier_records_error_without_raising_instrumentation(root, monkeypatch):
    store = make_store(root)
    adapter = LedgerTierAdapter(store)
    ops = FakeSlotOps(adapter)

    async def inner(*a, **kw):
        raise Refused('boom')

    monkeypatch.setattr(ops, '_execute_tier_inner', inner, raising=False)
    with pytest.raises(Refused):
        await ops._execute_tier(None, 'save', 0, 'session')
    assert adapter.phases.samples[-1]['outcome'] == 'error'
    assert adapter.phases.samples[-1]['error'] == 'Refused'


# --------------------------------------------------- P1: copia em voo + orcamento
def test_budget_line_identity_and_ledger_match(root):
    store = make_store(root)
    save(store, 'session')
    line = store.budget(reason='test')
    assert line['pool'] == CAP
    assert line['skeleton_pinned'] + line['recent_hot'] + line['reserved'] + line['free'] == CAP
    assert line['identity_ok'] is True
    assert line['ledger_match'] is True, 'ledger tem de concordar com usage(hot)'
    assert line['evidence_inflight'] == 0 and line['copy_staging_bytes'] == 0
    assert line['inflight_accounting'] is False and line['prefix_protect'] is False


def test_budget_transient_is_not_a_false_alarm(root):
    """Geracao em transito continua contada em E: o orcamento nao acusa bug onde nao ha."""
    store = make_store(root)
    gid = save(store, 'session')
    assert store.budget()['ledger_match'] is True
    with store.lock() as db:
        db.execute("UPDATE generations SET state='copying' WHERE id=?", (gid,))
        db.commit()
        line = store.budget_locked(db, reason='copying')
    assert line['inflight_transient'] == 1 and line['evidence_inflight'] > 0
    assert line['identity_ok'] is True
    assert line['ledger_match'] is True
    assert line['unaccounted_bytes'] == 0


def test_budget_orphan_bytes_break_the_identity(root):
    """Bytes no tmpfs que o ledger nao explica tem de aparecer na linha (alarme real)."""
    store = make_store(root)
    save(store, 'session')
    (store.hot / 'orphan.bin').write_bytes(b'z' * 8192)
    line = store.budget(reason='orphan')
    assert line['ledger_match'] is False
    assert line['identity_ok'] is False
    assert line['unaccounted_bytes'] >= 8192


def test_inflight_credit_only_with_flag(root):
    store = make_store(root)
    gid = save(store, 'session')
    hot_used = store.budget()['hot_used']
    with store.lock() as db:
        db.execute("UPDATE generations SET state='copying', used=? WHERE id=?", (400000, gid))
        db.commit()
    want = 400000
    shortfall_off, inflight = store.demand_shortfall(want)
    assert inflight == 400000
    assert shortfall_off == max(0, want - (CAP - hot_used))
    store.inflight_accounting = True
    with_flag, inflight = store.demand_shortfall(want)
    assert inflight == 400000
    assert with_flag == max(0, shortfall_off - 400000)


def test_hard_verdict_ignores_inflight_even_with_flag(root):
    store = make_store(root, inflight_accounting=True)
    gid = save(store, 'session')
    hot_used = store.budget()['hot_used']
    with store.lock() as db:
        db.execute("UPDATE generations SET state='copying', used=? WHERE id=?", (CAP, gid))
        db.commit()
    # O espaco 'em voo' nao pode admitir um save: veredito duro = free real.
    with pytest.raises(HotBudgetRefused):
        store.reserve(CAP - hot_used + 4096, enforced=True)
    # e o que cabia de verdade continua cabendo
    if CAP - hot_used > 8192:
        store.reserve(CAP - hot_used - 8192, enforced=True)


def test_settle_inflight_returns_when_nothing_in_flight(root):
    store = make_store(root)
    save(store, 'session')
    assert store.settle_inflight(0.2) is True
    with store.lock() as db:
        db.execute("UPDATE generations SET state='copying'")
        db.commit()
    started = time.monotonic()
    assert store.settle_inflight(0.15) is False
    assert time.monotonic() - started >= 0.1


@pytest.mark.asyncio
async def test_worker_settles_instead_of_amplifying_demotion(root, monkeypatch):
    store = make_store(root, inflight_accounting=True)
    save(store, 'session')
    calls = {'demote': 0, 'settle': 0}

    def fake_stats():
        return {'hot_bytes': CAP, 'cold_bytes': 0, 'reserved_bytes': 0, 'pins': 0,
                'inflight_bytes': CAP // 2, 'budget': {}, 'states': {'hot': 1}}

    def fake_demote():
        calls['demote'] += 1
        return 'gid'

    def fake_settle(timeout_s=1.0, **kw):
        calls['settle'] += 1
        worker.stopping = True
        worker.event.set()
        return True

    async def fake_demote_async():
        calls['demote'] += 1
        worker.stopping = True
        return 'gid'

    monkeypatch.setattr(store, 'stats', fake_stats)
    monkeypatch.setattr(store, 'demote_one', fake_demote)
    monkeypatch.setattr(store, 'demote_async', fake_demote_async)
    monkeypatch.setattr(store, 'settle_inflight', fake_settle)
    monkeypatch.setattr(store, 'expire_retention', lambda *a, **k: [])
    worker = TierWorker(store, low_water_bytes=600000, interval_s=0.05,
                        recorder=PhaseRecorder(emit_log=False))
    worker.event.set()
    worker.idle.clear()
    await worker.run()  # uma volta: evento setado
    assert calls['settle'] >= 1, 'copia em voo cobre o deficit: settle, nao demotion extra'
    assert calls['demote'] == 0


@pytest.mark.asyncio
async def test_worker_without_flag_keeps_asking_for_demotion(root, monkeypatch):
    store = make_store(root)  # flag off
    save(store, 'session')
    calls = {'demote': 0}

    def fake_stats():
        return {'hot_bytes': CAP, 'cold_bytes': 0, 'reserved_bytes': 0, 'pins': 0,
                'inflight_bytes': CAP // 2, 'budget': {}, 'states': {'hot': 1}}

    async def fake_demote_async():
        calls['demote'] += 1
        worker.stopping = True
        return None  # backpressure explicita: worker para

    monkeypatch.setattr(store, 'stats', fake_stats)
    monkeypatch.setattr(store, 'demote_async', fake_demote_async)
    monkeypatch.setattr(store, 'expire_retention', lambda *a, **k: [])
    worker = TierWorker(store, low_water_bytes=CAP // 4, interval_s=0.05)
    worker.event.set()
    worker.idle.clear()
    worker.required = CAP // 2 + 1
    await worker.run()
    assert calls['demote'] == 1


# ------------------------------------------------------------ P3: prefixo quente
def _two_keys(store):
    oldest = save(store, 'sess-a.bin', fill=b'a')
    newest = save(store, 't1670-normal', fill=b'n')
    with store.lock() as db:
        db.execute('UPDATE generations SET atime=? WHERE id=?', (1, oldest))
        db.execute('UPDATE generations SET atime=? WHERE id=?', (time.time_ns(), newest))
        db.commit()
    return oldest, newest


def test_prefix_protect_off_demotes_oldest_head(root):
    store = make_store(root)
    oldest, newest = _two_keys(store)
    assert store.demote_one() == oldest


def test_prefix_protect_on_spares_recent_head_first_pass(root):
    store = make_store(root, prefix_protect=True)
    oldest, newest = _two_keys(store)
    # Protegido = head com atime recente; 'oldest' e head, mas antigo -> demotavel.
    assert store.demote_one() == oldest, 'primeiro passo demove o nao-protegido'
    # Agora so sobra o head protegido (recente): o segundo passo NAO quebra o espaco.
    assert store.demote_one() == newest


def test_prefix_protect_second_pass_logs_passthrough(root, caplog):
    store = make_store(root, prefix_protect=True)
    gid = save(store, 'sess-a.bin')
    with store.lock() as db:
        db.execute('UPDATE generations SET atime=? WHERE id=?', (time.time_ns(), gid))
        db.commit()
    with caplog.at_level(logging.INFO, logger='pool_proxy.kvtiers'):
        assert store.demote_one() == gid
    assert any('tier_prefix_spare_passthrough' in rec.getMessage() for rec in caplog.records)


def test_prefix_protect_ignores_stale_and_non_head(root):
    store = make_store(root, prefix_protect=True)
    oldest, newest = _two_keys(store)
    with store.lock() as db:
        db.execute('UPDATE generations SET atime=? WHERE id=?', (time.time_ns(), oldest))
        db.execute('DELETE FROM heads WHERE generation=?', (oldest,))
        db.commit()
    # atime recente mas sem head: nao e prefixo de nada -> demotavel com a flag ligada.
    assert store.demote_one() == oldest


def test_prefix_protect_pressure_skips_both_passes(root):
    store = make_store(root, prefix_protect=True)
    gid = save(store, 'sess-a.bin')
    with store.lock() as db:
        db.execute('UPDATE generations SET atime=? WHERE id=?', (time.time_ns(), gid))
        db.commit()
    assert store.demote_one(pressure=True) == gid


def test_flags_default_off_on_store_and_settings():
    from pool_proxy.config import Settings
    s = Settings()
    assert s.kv_tiers_inflight_accounting is False
    assert s.kv_tiers_prefix_protect is False
    assert s.kv_tiers_prefix_spare_age_s == 3600
    assert s.kv_tiers_phase_log is True
