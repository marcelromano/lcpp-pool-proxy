"""t1784 — P2 do handoff 27B (tier no restore + pre-busca do trio) e as dividas da t1782.

Cobre, com a CPU do control-host e sem engine:

* **(a)** ``kv_tiers_handoff`` (default OFF): o restore do handoff de texto deixa de ser
  caminho flat legado e passa a ser ``execute_tier`` (resolve+pin+verify+commit) quando
  origem E destino estao no D2; sem head do tier o handoff falha FECHADO.
* **(b)** ``kv_tiers_prefetch`` (default OFF): leitura antecipada do trio para o page
  cache (``pagecache``) ou tambem copia residente em tmpfs (``tmpfs``), enquanto o
  pedido espera; a aplicacao no slot continua o MESMO arquivo, sem mudanca.
* **(c)** dividas da t1782: ``ctime_ns`` no ``stat_snapshot``, retry+varredura da fila
  de auditoria e demotion do ``expire_retention`` fora do flock.

    PYTHONPATH=. python3 -m pytest tests/test_t1784_handoff_tier_prefetch.py -q
"""
import asyncio
import json
import os
import threading
import time
from pathlib import Path

import pytest

from pool_proxy.config import Settings, from_dict
# F-274/t2518: `kvtiers` importa `fcntl` (POSIX). Sem ele o arquivo NAO COLETAVA e a suite
# inteira era interrompida por um erro de import — `importorskip` troca isso por um skip com
# motivo, e o marcador `plugin` (tests/conftest.py::PLUGIN_FILES) continua valendo.
pytest.importorskip("fcntl")
from pool_proxy.handoff import ColdHandoff, HandoffError
from pool_proxy.kvtier_ledger import LedgerTierAdapter
from pool_proxy.kvtier_phase import PhaseClock
from pool_proxy.kvtier_prefetch import PrefetchJob, TrioPrefetcher
from pool_proxy.kvtiers import FILES, Refused, TierStore, stat_snapshot
from threads_probe import registrar

CAP = 32 * 1024 * 1024
MIB = 1024 * 1024


def make_store(root, **kw):
    kw.setdefault('cold_cap', 64 * MIB)
    store = TierStore(Path(root) / 'hot', Path(root) / 'cold', cap=kw.pop('cap', CAP),
                      margin=0, **kw)
    # F-449/t2529: a auditoria assincrona sobe uma thread `kvtier-audit` por store;
    # registrada aqui, a fixture autouse do `tests/threads_probe.py` a fecha no fim do
    # teste (sem isso ela ficava varrendo a fila pelo resto da suite).
    registrar(store)
    return store


def save(store, key='session', fill=b'x', size=1024):
    gid, stage = store.reserve(3 * size + 3 * 4096, enforced=True)
    for name in FILES:
        (stage / name).write_bytes(fill * size)
    store.publish(gid, key, terminal_verified=True)
    return gid


@pytest.fixture()
def root(tmp_path):
    return str(tmp_path)


# =====================================================================  flags
def test_new_flags_default_off_and_config_validates(root):
    s = Settings()
    assert s.kv_tiers_handoff is False
    assert s.kv_tiers_prefetch is False
    assert s.kv_tiers_prefetch_mode == 'pagecache'
    assert s.kv_tiers_prefetch_wait_s == 0.0
    assert s.kv_tiers_audit_retry_s > 0 and s.kv_tiers_audit_sweep_s > 0
    store = make_store(root)
    assert store.prefetch is None and store.prefetch_trio('nope') is None
    assert store.wait_prefetch(None) is True and store.stop_prefetch(0.1) is True
    base = {'backends': [{'name': 'b', 'url': 'http://x', 'engine_id': 'e', 'engine_owner': 'o'}]}
    bad = dict(base, settings={'kv_tiers_prefetch_mode': 'disco'})
    with pytest.raises(ValueError):
        from_dict(bad)
    ok = dict(base, settings={'kv_tiers_handoff': True, 'kv_tiers_prefetch': True,
                              'kv_tiers_prefetch_mode': 'tmpfs'})
    cfg = from_dict(ok)
    assert cfg.settings.kv_tiers_handoff and cfg.settings.kv_tiers_prefetch_mode == 'tmpfs'


# ========================================================= (c1) ctime no stat
def test_stat_snapshot_identity_includes_ctime(root):
    store = make_store(root)
    gid = save(store, 'sess-a.bin')
    snap = stat_snapshot(store.path(store.hot, gid))
    for name, ident in snap.items():
        st = (store.path(store.hot, gid) / name).stat()
        assert len(ident) == 4
        assert ident[0] == st.st_size and ident[1] == st.st_ino
        assert ident[2] == st.st_mtime_ns and ident[3] == st.st_ctime_ns


def test_legacy_three_field_snapshot_still_matches_and_is_upgraded(root):
    """Snapshot da t1782 (sem ctime): vale, e o pin seguinte regrava com ctime."""
    store = make_store(root, stat_verify=True)
    gid = save(store, 'sess-a.bin')
    directory = store.path(store.hot, gid)
    legacy = {name: ident[:3] for name, ident in stat_snapshot(directory).items()}
    with store.lock() as db:
        db.execute('UPDATE generation_stats SET stat=? WHERE generation=?',
                   (json.dumps(legacy, sort_keys=True), gid))
    token, path = store.pin('sess-a.bin')
    store.unpin(token, terminal_verified=True)
    assert store.last_verify['mode'] == 'stat'
    with store.lock() as db:
        stored = json.loads(db.execute('SELECT stat FROM generation_stats WHERE generation=?',
                                       (gid,)).fetchone()[0])
    assert all(len(ident) == 4 for ident in stored.values()), 'upgrade para 4 campos'


def test_ctime_catches_rewrite_that_restores_mtime(root):
    """Divida da t1782: reescrever o conteudo e restaurar o mtime nao engana mais o stat."""
    store = make_store(root, stat_verify=True)
    gid = save(store, 'sess-a.bin', fill=b'a')
    member = store.path(store.hot, gid) / 'state.bin'
    st = member.stat()
    member.write_bytes(b'b' * st.st_size)
    os.utime(member, ns=(st.st_atime_ns, st.st_mtime_ns))  # mtime volta; ctime nao
    with pytest.raises(Refused):
        store.pin('sess-a.bin')
    with store.lock() as db:
        reason = db.execute('SELECT reason FROM corrupt_generations WHERE generation=?',
                            (gid,)).fetchone()[0]
        audit = db.execute("SELECT count(*) FROM tier_audit WHERE action='verify_mismatch'").fetchone()[0]
    assert reason == 'stat_mismatch' and audit == 1
    assert store.stats()['corrupt_generations'] == 1


# ============================================ (c2) retry + varredura da auditoria
def _digest_script(monkeypatch, outcomes):
    """digest que falha/segue conforme um roteiro de resultados (um por chamada)."""
    import pool_proxy.kvtiers as kv
    real = kv.digest
    calls = {'n': 0}

    def fake(path):
        calls['n'] += 1
        step = outcomes[min(calls['n'] - 1, len(outcomes) - 1)]
        if step == 'boom':
            raise OSError('transient read error')
        return real(path)

    monkeypatch.setattr(kv, 'digest', fake)
    return calls


def test_audit_retries_a_transient_error(root, monkeypatch):
    store = make_store(root, stat_verify=True, audit_retry_s=0.02)
    save(store, 'sess-a.bin')
    _digest_script(monkeypatch, ['boom', 'ok'])
    token, _path = store.pin('sess-a.bin')
    store.unpin(token, terminal_verified=True)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and store.audit.counts['ok'] == 0:
        time.sleep(0.02)
    counts = store.audit.counts
    assert counts['ok'] == 1, counts
    assert counts['error'] >= 1 and counts['retried'] >= 1, counts
    assert store.stats()['corrupt_generations'] == 0, 'erro transitorio nao quarentena'


def test_audit_sweep_requeues_a_dropped_job(root, monkeypatch):
    """Fila de 1: o terceiro job e descartado e o sweep o reenfileira (divida da t1782)."""
    store = make_store(root, stat_verify=True, audit_queue=1, audit_retry_s=0.02)
    entered, release = threading.Event(), threading.Event()
    import pool_proxy.kvtiers as kv
    real = kv.digest

    def slow(path):
        if not release.is_set():
            entered.set()
            release.wait(15)
        return real(path)

    gids = [save(store, 'sess-%d.bin' % i) for i in range(3)]
    monkeypatch.setattr(kv, 'digest', slow)
    for i, gid in enumerate(gids):
        with store.lock() as db:
            row = db.execute('SELECT manifest FROM generations WHERE id=?', (gid,)).fetchone()
        directory = store.path(store.hot, gid)
        store.audit.submit(gid, directory, row['manifest'], 'hot', 'sess-%d.bin' % i)
    assert entered.wait(5), 'o primeiro job tem de estar na thread'
    assert store.audit.counts['dropped'] >= 1, 'fila de 1 descarta com 3 jobs'
    release.set()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and store.audit.counts['ok'] < 3:
        time.sleep(0.02)
    counts = store.audit.counts
    assert counts['ok'] == 3, counts
    assert counts['dropped'] >= 1 and counts['retried'] >= 1, counts


def test_audit_sweep_reaudits_an_approved_generation(root):
    """O sweep reaudita uma geracao ja' aprovada (>= 2 vereditos 'ok'), com espera por PRAZO.

    t2527: a espera era so' pelo primeiro `swept`; o segundo veredito podia chegar depois e o
    teste virava flake com o CT carregado (o sweep e' 0,05 s). Agora a condicao que o teste
    afirma e' a que ele espera, com prazo unico.
    """
    store = make_store(root, stat_verify=True, audit_sweep_s=0.05, audit_retry_s=0.02)
    gid = save(store, 'sess-a.bin')
    token, _path = store.pin('sess-a.bin')
    store.unpin(token, terminal_verified=True)

    def oks() -> int:
        return [s['outcome'] for s in store.audit.recent if s['generation'] == gid].count('ok')

    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and (store.audit.counts['swept'] < 1 or oks() < 2):
        time.sleep(0.02)
    assert store.audit.counts['swept'] >= 1
    assert oks() >= 2, f"sweep nao reauditou (ok={oks()}, counts={store.audit.counts})"
    assert store.stats()['corrupt_generations'] == 0


def test_audit_mismatch_is_not_retried(root, monkeypatch):
    store = make_store(root, stat_verify=True, audit_retry_s=0.02)
    gid = save(store, 'sess-a.bin', fill=b'a')
    member = store.path(store.hot, gid) / 'state.bin'
    member.write_bytes(b'b' * member.stat().st_size)
    with store.lock() as db:  # forja a identidade: so o hash pega
        db.execute('UPDATE generation_stats SET stat=? WHERE generation=?',
                   (json.dumps(stat_snapshot(member.parent), sort_keys=True), gid))
    token, _path = store.pin('sess-a.bin')
    store.unpin(token, terminal_verified=True)
    assert store.wait_audit(10) is True
    assert store.audit.counts['mismatch'] == 1
    assert store.wait_audit(1) is True
    assert store.audit.counts['retried'] == 0, 'quarentena e veredito, nao erro transitorio'


# ============================== (c3) expire_retention fora do flock na demotion
def _blocked_expire(store, entered, release, sink):
    def fault(name):
        if name == 'copy_fsynced':
            entered.set()
            release.wait(15)
    store.fault = fault

    def run():
        try:
            sink.append(store.expire_retention())
        except BaseException as exc:  # pragma: no cover
            sink.append(exc)

    t = threading.Thread(target=run)
    t.start()
    return t


def test_expire_retention_flag_off_keeps_the_copy_under_the_flock(root):
    store = make_store(root, hot_ttl_s=1, cold_ttl_s=0)
    other = save(store, 'sess-other.bin')
    with store.lock() as db:
        db.execute('UPDATE generations SET atime=? WHERE id=?', (0, other))
    entered, release, sink = threading.Event(), threading.Event(), []
    t = _blocked_expire(store, entered, release, sink)
    try:
        assert entered.wait(10)
        with pytest.raises(Exception):
            store.lock(nonblocking=True).__enter__()
    finally:
        release.set()
        t.join(20)
    assert isinstance(sink[0], dict) and sink[0]['demoted_hot']


def test_expire_retention_outside_lock_does_not_hold_the_ledger(root):
    store = make_store(root, hot_ttl_s=1, cold_ttl_s=0, demote_outside_lock=True,
                       stat_verify=True)
    other = save(store, 'sess-other.bin')
    with store.lock() as db:
        db.execute('UPDATE generations SET atime=? WHERE id=?', (0, other))
    entered, release, sink = threading.Event(), threading.Event(), []
    t = _blocked_expire(store, entered, release, sink)
    try:
        assert entered.wait(10)
        # a copia esta em voo FORA do flock: o ledger responde na hora
        with store.lock() as db:
            assert db.execute('SELECT count(*) FROM generations').fetchone()[0] >= 1
        assert store.stats()['states'].get('copying') == 1
        token, path = store.pin('sess-other.bin')  # pin alheio nao espera o fsync
        assert path.parent == store.path(store.hot, other)
        store.unpin(token, terminal_verified=True)
    finally:
        release.set()
        t.join(20)
    actions = sink[0]
    assert isinstance(actions, dict), actions
    assert actions['demoted_hot'] == [other]
    with store.lock() as db:
        state = db.execute('SELECT state FROM generations WHERE id=?', (other,)).fetchone()[0]
        stats = db.execute('SELECT tier FROM generation_stats WHERE generation=?',
                           (other,)).fetchone()
    assert state == 'cold' and stats['tier'] == 'cold'
    budget = store.stats()['budget']
    assert budget['identity_ok'] is True and budget['ledger_match'] is True


def test_expire_retention_skips_pinned_generations_in_both_modes(root):
    for flag in (False, True):
        store = make_store(os.path.join(root, str(flag)), hot_ttl_s=1, cold_ttl_s=0,
                           demote_outside_lock=flag)
        gid = save(store, 'sess-pinned.bin')
        token, _path = store.pin('sess-pinned.bin')
        with store.lock() as db:
            db.execute('UPDATE generations SET atime=? WHERE id=?', (0, gid))
        actions = store.expire_retention()
        assert actions['demoted_hot'] == [], 'pin vivo nunca e demovido'
        store.unpin(token, terminal_verified=True)
        actions = store.expire_retention()
        assert actions['demoted_hot'] == [gid]
        assert store.stats()['states'].get('cold') == 1


# ================================================= (b) pre-busca do trio
class _FakeStore:
    hot = Path('.')
    cold = Path('.')


def _prefetcher(store=None, **kw):
    kw.setdefault('chunk_bytes', 256 * 1024)
    return TrioPrefetcher(store or _FakeStore(), **kw)


def test_prefetch_pagecache_reads_every_member(root):
    store = make_store(root, prefetch=True)
    gid = save(store, 'sess-a.bin', size=200 * 1024)
    job = store.prefetch_trio('sess-a.bin')
    assert isinstance(job, PrefetchJob)
    assert job.wait(10) and job.outcome == 'ok'
    assert job.bytes == job.total == 3 * 200 * 1024
    assert job.tier == 'hot' and job.generation == gid
    sample = store.prefetch_stats()['recent'][-1]
    assert sample['generation'] == gid and sample['mb_s'] > 0
    assert 'sess-a' not in json.dumps(sample), 'nunca a chave logica no log'
    assert store.prefetch.counts['ok'] == 1
    assert store.stop_prefetch(5) is True


def test_prefetch_does_not_change_the_file_the_engine_reads(root):
    store = make_store(root, prefetch=True, stat_verify=True)
    adapter = LedgerTierAdapter(store)
    gid = save(store, 'sess-a.bin', size=64 * 1024)
    before = store.path(store.hot, gid) / 'state.bin'
    job = adapter.prefetch('sess-a.bin')
    assert adapter.prefetch_enabled and job.wait(10)
    token, path = store.pin('sess-a.bin')
    assert path == before, 'a aplicacao no slot continua o MESMO arquivo'
    store.unpin(token, terminal_verified=True)
    assert store.last_verify['mode'] == 'stat'
    assert store.wait_audit(10) is True and store.audit.counts['ok'] == 1


def test_prefetch_tmpfs_materializes_and_releases(root):
    store = make_store(root, prefetch=True, prefetch_mode='tmpfs', stat_verify=False)
    gid = save(store, 'sess-a.bin', size=128 * 1024)
    job = store.prefetch_trio('sess-a.bin')
    assert job.wait(10) and job.outcome == 'ok'
    assert job.scratch is not None and job.scratch.is_dir()
    for name in FILES:
        assert (job.scratch / name).stat().st_size == 128 * 1024
    assert store.prefetch.release_after(job) is True
    assert not job.scratch.exists(), 'a copia tmpfs nao fica orfa'
    assert store.prefetch.counts['ok'] == 1


def test_prefetch_release_after_waits_for_a_running_job(root):
    store = make_store(root, prefetch=True, prefetch_mode='tmpfs')
    gid = save(store, 'sess-a.bin', size=3 * MIB)
    job = store.prefetch_trio('sess-a.bin')
    assert store.prefetch.release_after(job) is True  # pode ainda estar lendo
    assert job.wait(20)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and job.scratch is not None and job.scratch.exists():
        time.sleep(0.02)
    assert job.scratch is None or not job.scratch.exists(), 'liberado no settle'


def test_prefetch_absent_and_too_big_are_silent(root):
    store = make_store(root, prefetch=True, prefetch_max_bytes=1024)
    gid = save(store, 'sess-a.bin', size=8 * 1024)
    job = store.prefetch_trio('sess-a.bin')
    assert job.outcome == 'too_big' and job.total > 1024
    assert store.prefetch.counts['too_big'] == 1
    (store.path(store.hot, gid) / 'state.bin').unlink()
    job = store.prefetch_trio('sess-a.bin')
    assert job.outcome == 'absent' or job.wait(5)
    assert store.prefetch_trio('nao-existe') is None
    assert store.prefetch.counts['absent'] >= 1


def test_prefetch_of_a_cold_generation_reads_the_cold_copy(root):
    store = make_store(root, prefetch=True, demote_outside_lock=True)
    gid = save(store, 'sess-a.bin', size=32 * 1024)
    assert store.demote_one(pressure=True) == gid
    with store.lock() as db:
        db.execute('UPDATE generations SET state=? WHERE id=?', ('cold', gid))
    job = store.prefetch_trio('sess-a.bin')
    assert job.wait(10) and job.outcome == 'ok'
    assert job.tier == 'cold' and Path(job.directory) == store.path(store.cold, gid)


def test_prefetch_is_idempotent_and_bounded(root):
    fetcher = _prefetcher()
    big = Path(root) / 'trio'
    big.mkdir()
    for name in FILES:
        (big / name).write_bytes(b'z' * (256 * 1024))
    first = fetcher.submit('k', big, FILES, generation='a' * 32)
    second = fetcher.submit('k', big, FILES, generation='a' * 32)
    assert second is first and fetcher.counts['reused'] == 1
    assert first.wait(10) and first.bytes == 3 * 256 * 1024
    assert fetcher.stop(5) is True


# ============================================ (a) handoff 27B pelo tier
class _StubClient:
    def __init__(self):
        self.tier_adapter = None
        self.calls = []

    async def execute(self, request, action, slot, filename, body=None, *, publish=None, metadata=None):
        self.calls.append(('execute', action, filename))
        return {'n_restored': 7}

    async def execute_tier(self, request, action, slot, key, body=None, *, publish=None, metadata=None):
        self.calls.append(('execute_tier', action, key, (metadata or {}).get('_none')))
        return {'n_restored': 7}


class _StubTarget:
    def __init__(self, name='mi50-router'):
        class Cfg:
            pass
        self.cfg = Cfg()
        self.cfg.name = name
        self.cfg.router = False
        self.cfg.np = 2
        self.cfg.handoff_model = ''
        self.cfg.url = 'http://127.0.0.1:1'


class _StubApp:
    def __init__(self, adapters):
        self._adapters = adapters
        self.tiers = None
        self.kv_privacy = None
        self.modes = {}

    def tiers_for(self, name):
        return self._adapters.get(name)

    async def _flush_dirty(self, st, slots):
        return None


def _handoff(app, *, flag=True):
    h = ColdHandoff.__new__(ColdHandoff)
    h.app = app
    h.s = Settings(kv_tiers_handoff=flag)
    h.slot_operations = {}
    h.sessions = None
    return h


def test_tier_handoff_needs_the_flag_and_both_adapters(root):
    store = make_store(root)
    adapter = LedgerTierAdapter(store)
    target, source = _StubTarget('mi50-router'), _StubTarget('rtx3090-27b')
    both = _StubApp({'mi50-router': adapter, 'rtx3090-27b': adapter})
    one = _StubApp({'mi50-router': adapter})
    none = _StubApp({})
    assert _handoff(both).tier_handoff_ready(source, target) is True
    assert _handoff(both, flag=False).tier_handoff_ready(source, target) is False
    assert _handoff(one).tier_handoff_ready(source, target) is False, 'estado misto e proibido'
    assert _handoff(none).tier_handoff_ready(source, target) is False


def test_restore_goes_through_execute_tier_only_when_requested(root):
    store = make_store(root)
    adapter = LedgerTierAdapter(store)
    target = _StubTarget()
    app = _StubApp({'mi50-router': adapter})
    h = _handoff(app)
    client = _StubClient()
    h.slot_operations[target.cfg.name] = client

    async def run(tier):
        return await h.req(target, 'POST', '/slots/1?action=restore',
                           {'filename': 'pp-handoff-' + 'a' * 32 + '.bin'},
                           tier_restore=tier)

    asyncio.run(run(True))
    assert client.calls[-1][:2] == ('execute_tier', 'restore')
    asyncio.run(run(False))
    assert client.calls[-1][:2] == ('execute', 'restore')


def test_tier_restore_without_adapter_fails_closed(root):
    target = _StubTarget()
    app = _StubApp({})
    h = _handoff(app)
    client = _StubClient()
    h.slot_operations[target.cfg.name] = client

    async def run():
        return await h.req(target, 'POST', '/slots/1?action=restore',
                           {'filename': 'pp-handoff-' + 'b' * 32 + '.bin'},
                           tier_restore=True)

    with pytest.raises(HandoffError):
        asyncio.run(run())
    assert all(call[0] != 'execute' for call in client.calls), 'nao cai no flat por engano'


def test_prepare_tier_handoff_fails_closed_without_a_head(root):
    store = make_store(root, prefetch=True)
    adapter = LedgerTierAdapter(store)
    target = _StubTarget()
    app = _StubApp({'mi50-router': adapter})
    h = _handoff(app)

    async def run(filename, written):
        return await h._tier_handoff_prepare(target, filename, written)

    with pytest.raises(HandoffError):
        asyncio.run(run('pp-handoff-' + 'c' * 32 + '.bin', 1024))
    gid = save(store, 'pp-handoff-' + 'd' * 32 + '.bin', size=2048)
    with pytest.raises(HandoffError):
        asyncio.run(run('pp-handoff-' + 'd' * 32 + '.bin', 1)), 'tamanho divergente'
    item, job = asyncio.run(run('pp-handoff-' + 'd' * 32 + '.bin', 2048))
    assert item['generation'] == gid and item['main_size'] == 2048
    assert job is not None and job.wait(10)
    assert asyncio.run(h._tier_handoff_release(target, job)) is True


# ==================================================== gaugas de /metrics /stats
def test_metrics_expose_the_new_gauges(root):
    store = make_store(root, stat_verify=True, prefetch=True)
    adapter = LedgerTierAdapter(store)
    save(store, 'sess-a.bin', size=32 * 1024)
    store.prefetch_trio('sess-a.bin')
    store.prefetch.wait_idle(10)
    text = adapter.prometheus()
    for needle in ('pool_kv_tier_prefetch_enabled 1',
                   'pool_kv_tier_prefetch_ok 1',
                   'pool_kv_tier_audit_retried 0',
                   'pool_kv_tier_audit_swept 0'):
        assert needle in text, needle
    stats = adapter.phase_stats(recent=5)
    assert stats['flags']['prefetch'] is True
    assert stats['flags']['prefetch_mode'] == 'pagecache'
    assert stats['prefetch']['counts']['ok'] == 1
    assert 'recent' in stats['prefetch'] and stats['audit']['pending'] >= 0
