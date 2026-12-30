"""t1782 — verify O(1) no caminho quente do restore e demotion fora do flock global.

Duas mudancas, as duas atras de flag (default OFF):

* ``kv_tiers_stat_verify``: no ``pin`` o caminho quente compara tamanho/inode/mtime de
  cada membro contra o snapshot imutavel gravado no ``publish`` (O(1), zero byte lido)
  e manda o sha256 COMPLETO para auditoria assincrona, fora do flock. Hash divergente
  invalida a entrada (quarentena auditavel) e registra erro.
* ``kv_tiers_demote_outside_lock``: copia+fsync da demotion fora do flock global
  (``copy_lock`` serializa so copiadores), com commit atomico no ledger; um pin de
  trio que NAO esta sendo demovido nao espera a copia.

    PYTHONPATH=. python3 -m pytest tests/test_t1782_stat_verify_demote_lock.py -q
"""
import json
import logging
import os
import shutil
import threading
import time
from pathlib import Path

import pytest

from pool_proxy.config import Settings
# F-274/t2518: `kvtiers` importa `fcntl` (POSIX). Sem ele o arquivo NAO COLETAVA e a suite
# inteira era interrompida por um erro de import — `importorskip` troca isso por um skip com
# motivo, e o marcador `plugin` (tests/conftest.py::PLUGIN_FILES) continua valendo.
pytest.importorskip("fcntl")
from pool_proxy.kvtier_ledger import Refused, LedgerTierAdapter
from pool_proxy.kvtier_phase import PhaseClock
from pool_proxy.kvtiers import FILES, TierStore, stat_snapshot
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


def save(store, key='session', fill=b'x', size=1024):
    gid, stage = store.reserve(16384, enforced=True)
    for name in FILES:
        (stage / name).write_bytes(fill * size)
    store.publish(gid, key, terminal_verified=True)
    return gid


@pytest.fixture()
def root(tmp_path):
    return str(tmp_path)


def _slow_copy_store(root, *, hold_s=30.0, **kw):
    """Store com a copia da demotion travada num Event (ponto: 'copy_fsynced')."""
    entered, release = threading.Event(), threading.Event()

    def fault(name):
        if name == 'copy_fsynced':
            entered.set()
            release.wait(hold_s)

    store = make_store(root, fault=fault, **kw)
    return store, entered, release


def _run_demote(store, sink):
    try:
        sink.append(store.demote_one(pressure=True))
    except BaseException as exc:  # pragma: no cover - falha aparece no assert
        sink.append(exc)


# --------------------------------------------------------------- flags/default
def test_flags_default_off_and_store_has_no_auditor(root):
    s = Settings()
    assert s.kv_tiers_stat_verify is False
    assert s.kv_tiers_demote_outside_lock is False
    store = make_store(root)
    assert store.stat_verify is False and store.demote_outside_lock is False
    assert store.audit is None and store.wait_audit(0.1) is True


def test_flag_off_keeps_full_digest_in_the_hot_path(root):
    """Sem flag o caminho e o antigo: sha256 sob o flock e nenhum snapshot novo."""
    store = make_store(root)
    gid = save(store, 'sess-old.bin')
    with store.lock() as db:
        assert db.execute('SELECT count(*) FROM generation_stats').fetchone()[0] == 0
    with PhaseClock() as clock:
        token, _path = store.pin('sess-old.bin')
    store.unpin(token, terminal_verified=True)
    assert store.last_verify == {'generation': gid, 'tier': 'hot', 'mode': 'digest'}
    assert 'verify' in clock.snapshot()


# ------------------------------------------------- (i) verify O(1) + auditoria
def test_publish_records_immutable_stat_snapshot(root):
    store = make_store(root, stat_verify=True)
    gid = save(store, 'sess-a.bin')
    with store.lock() as db:
        row = db.execute('SELECT tier, manifest_sha, stat FROM generation_stats WHERE generation=?',
                         (gid,)).fetchone()
        manifest = db.execute('SELECT manifest FROM generations WHERE id=?', (gid,)).fetchone()[0]
    assert row['tier'] == 'hot'
    import hashlib
    assert row['manifest_sha'] == hashlib.sha256(manifest.encode()).hexdigest()
    snap = json.loads(row['stat'])
    assert sorted(snap) == sorted(FILES)
    for name, ident in snap.items():
        st = (store.path(store.hot, gid) / name).stat()
        # t1784: a identidade ganhou ctime_ns (4 campos). Snapshots antigos de 3
        # campos continuam validos (stat_matches compara so o prefixo gravado).
        assert len(ident) == 4, 't1784: tamanho+inode+mtime+ctime'
        size, ino, mtime_ns, ctime_ns = ident
        assert (size, ino, mtime_ns, ctime_ns) == (st.st_size, st.st_ino, st.st_mtime_ns,
                                                   st.st_ctime_ns)


def test_pin_hot_path_is_o1_and_defers_full_digest(root):
    store = make_store(root, stat_verify=True)
    adapter = LedgerTierAdapter(store)  # anexa o anel de fases
    gid = save(store, 'sess-a.bin')
    with PhaseClock() as clock:
        token, path = store.pin('sess-a.bin')
    phases = clock.snapshot()
    store.unpin(token, terminal_verified=True)
    assert store.last_verify == {'generation': gid, 'tier': 'hot', 'mode': 'stat'}
    assert 'verify' not in phases and 'stat_verify' in phases, 'sem sha256 no caminho quente'
    assert path.parent == store.path(store.hot, gid)
    assert store.wait_audit(10) is True
    counts = store.audit.counts
    assert counts['ok'] == 1 and counts['mismatch'] == 0
    # a auditoria reporta no MESMO anel de fases, mas fora do caminho do restore
    sample = [s for s in adapter.phases.samples if s['action'] == 'audit'][-1]
    assert sample['outcome'] == 'ok' and sample['phases']['digest'] > 0
    assert sample['generation'] == gid and 'sess-a' not in json.dumps(sample)


def test_stat_mismatch_detected_immediately_and_quarantines(root, caplog):
    """Tamanho mudou: o pin recusa na hora, invalida a entrada e registra erro."""
    store = make_store(root, stat_verify=True)
    gid = save(store, 'sess-a.bin', fill=b'a')
    member = store.path(store.hot, gid) / 'state.bin'
    member.write_bytes(member.read_bytes() + b'!')
    with caplog.at_level(logging.ERROR, logger='pool_proxy.kvtiers'):
        with pytest.raises(Refused):
            store.pin('sess-a.bin')
    assert any('tier_verify_mismatch' in rec.getMessage() for rec in caplog.records)
    stats = store.stats()
    assert stats['corrupt_generations'] == 1
    with store.lock() as db:
        audit = db.execute("SELECT details FROM tier_audit WHERE action='verify_mismatch'").fetchall()
        quarantined = db.execute('SELECT reason FROM corrupt_generations WHERE generation=?',
                                 (gid,)).fetchone()
    assert quarantined['reason'] == 'stat_mismatch'
    assert len(audit) == 1 and 'stat_mismatch' in audit[0]['details']
    # a quarentena e pegajosa: nem o stat casa, nem o indice volta a valer
    with pytest.raises(Refused):
        store.pin('sess-a.bin')


def test_async_digest_detects_same_size_corruption(root, caplog):
    """Mesmo tamanho/inode/mtime, conteudo trocado: quem pega e a prova de conteudo.

    t1784: com ``ctime`` na identidade o stat deixa de ser cego a uma reescrita (o
    ``os.utime`` restaura o mtime, mas o ctime nao e escrevivel por user space). Para
    exercitar a via ASSINCRONA - a que continua valendo quando o snapshot foi forjado
    junto com a troca - o snapshot e reescrito com a identidade nova: o stat casa e o
    hash completo, fora do flock, e quem detecta.
    """
    store = make_store(root, stat_verify=True)
    gid = save(store, 'sess-a.bin', fill=b'a')
    member = store.path(store.hot, gid) / 'state.bin'
    st = member.stat()
    member.write_bytes(b'b' * st.st_size)          # mesma identidade...
    os.utime(member, ns=(st.st_atime_ns, st.st_mtime_ns))  # ...e mesmo mtime
    # (a) ctime mudou: o caminho quente ja recusa, sem ler um byte.
    with pytest.raises(Refused):
        store.pin('sess-a.bin')
    assert store.stats()['corrupt_generations'] == 1
    assert store.last_verify is None, 'recusou antes do pin'
    with store.lock() as db:
        reason = db.execute('SELECT reason FROM corrupt_generations WHERE generation=?',
                            (gid,)).fetchone()[0]
    assert reason == 'stat_mismatch'


def test_async_digest_detects_same_size_corruption_with_forged_identity(root):
    """Snapshot de identidade forjado junto com a troca: so o sha256 assincrono pega."""
    store = make_store(root, stat_verify=True)
    gid = save(store, 'sess-a.bin', fill=b'a')
    member = store.path(store.hot, gid) / 'state.bin'
    member.write_bytes(b'b' * member.stat().st_size)
    import hashlib
    forged = json.dumps(stat_snapshot(member.parent), sort_keys=True)
    with store.lock() as db:
        db.execute('UPDATE generation_stats SET stat=? WHERE generation=?', (forged, gid))
    token, _path = store.pin('sess-a.bin')
    store.unpin(token, terminal_verified=True)
    assert store.last_verify['mode'] == 'stat', 'o stat forjado nao ve a troca de conteudo'
    assert store.wait_audit(10) is True
    assert store.audit.counts['mismatch'] == 1
    assert store.stats()['corrupt_generations'] == 1
    with pytest.raises(Refused):
        store.pin('sess-a.bin')
    sample = store.audit.recent[-1]
    assert sample['outcome'] == 'mismatch' and sample['tier'] == 'hot'
    with store.lock() as db:
        details = json.loads(db.execute(
            "SELECT details FROM corrupt_generations WHERE generation=?", (gid,)).fetchone()[0])
    assert details['outcome'] == 'mismatch'


def test_generation_without_snapshot_falls_back_to_digest_then_upgrades(root):
    store = make_store(root, stat_verify=True)
    gid = save(store, 'sess-a.bin')
    with store.lock() as db:
        db.execute('DELETE FROM generation_stats WHERE generation=?', (gid,))
    with PhaseClock() as clock:
        token, _path = store.pin('sess-a.bin')
    store.unpin(token, terminal_verified=True)
    assert store.last_verify['mode'] == 'digest' and 'verify' in clock.snapshot()
    with store.lock() as db:
        assert db.execute('SELECT count(*) FROM generation_stats WHERE generation=?',
                          (gid,)).fetchone()[0] == 1
    store.pin('sess-a.bin')
    assert store.last_verify['mode'] == 'stat', 'o baseline habilita o pin O(1)'


def test_stale_snapshot_of_other_manifest_is_ignored(root):
    store = make_store(root, stat_verify=True)
    gid = save(store, 'sess-a.bin')
    with store.lock() as db:
        db.execute("UPDATE generation_stats SET manifest_sha='0'*64 WHERE generation=?", (gid,))
    token, _path = store.pin('sess-a.bin')
    store.unpin(token, terminal_verified=True)
    assert store.last_verify['mode'] == 'digest', 'snapshot atrelado a outro manifesto nao vale'


def test_audit_never_quarantines_a_generation_that_moved(root):
    """Corrida com demotion/TTL: diretorio auditado nao e mais a geracao -> skip."""
    store = make_store(root, stat_verify=True, demote_outside_lock=True)
    gid = save(store, 'sess-a.bin')
    hot_dir = store.path(store.hot, gid)
    with store.lock() as db:
        manifest = db.execute('SELECT manifest FROM generations WHERE id=?', (gid,)).fetchone()[0]
    assert store.demote_one(pressure=True) == gid
    # job atrasado apontando para o diretorio QUENTE que ja nao representa a geracao
    store.audit.submit(gid, hot_dir, manifest, 'hot', 'sess-a.bin')
    assert store.wait_audit(10) is True
    assert store.audit.counts['skipped'] == 1
    assert store.audit.counts['mismatch'] == 0
    assert store.stats()['corrupt_generations'] == 0


def test_quarantined_generation_is_not_advertised_by_lookup(root):
    store = make_store(root, stat_verify=True)
    adapter = LedgerTierAdapter(store)
    gid = save(store, 'sess-a.bin', fill=b'a')
    member = store.path(store.hot, gid) / 'state.bin'
    member.write_bytes(member.read_bytes() + b'!')
    with pytest.raises(Refused):
        store.pin('sess-a.bin')
    with pytest.raises(Refused):
        adapter.lookup('sess-a.bin')


# ------------------------------------------- (ii) demotion fora do flock global
def test_demote_outside_lock_commits_atomically(root):
    store = make_store(root, stat_verify=True, demote_outside_lock=True)
    gid = save(store, 'sess-a.bin', fill=b'a')
    assert store.demote_one(pressure=True) == gid
    with store.lock() as db:
        state = db.execute('SELECT state FROM generations WHERE id=?', (gid,)).fetchone()[0]
        tiers = [r[0] for r in db.execute('SELECT tier FROM generation_stats WHERE generation=?',
                                         (gid,)).fetchall()]
    assert state == 'cold'
    final = store.path(store.cold, gid)
    assert sorted(p.name for p in final.iterdir()) == sorted(FILES)
    assert not store.path(store.hot, gid).exists(), 'origem quente so depois do commit frio'
    assert 'cold' in tiers
    line = store.budget(reason='pos-demote')
    assert line['identity_ok'] is True and line['ledger_match'] is True
    assert line['skeleton_pinned'] + line['evidence_inflight'] + line['recent_hot'] + line['free'] == CAP
    # pin do trio frio tambem paga O(1), contra o snapshot do tier frio
    token, path = store.pin('sess-a.bin')
    store.unpin(token, terminal_verified=True)
    assert store.last_verify == {'generation': gid, 'tier': 'cold', 'mode': 'stat'}
    assert path.parent == final
    assert store.wait_audit(10) is True


def test_pin_of_non_demoted_trio_does_not_wait_for_demotion(root):
    """O ganho medido: pin de OUTRO trio nao espera a copia/fsync da demotion."""
    store, entered, release = _slow_copy_store(root, demote_outside_lock=True, hold_s=30.0)
    slow = save(store, 'sess-slow.bin', fill=b's')
    save(store, 'sess-fast.bin', fill=b'f')
    with store.lock() as db:
        db.execute('UPDATE generations SET atime=1 WHERE id=?', (slow,))
    result = []
    copy_done = threading.Event()

    def _demote_e_sinaliza():
        _run_demote(store, result)
        copy_done.set()

    thread = threading.Thread(target=_demote_e_sinaliza)
    thread.start()
    try:
        assert entered.wait(30), 'a demotion tem de estar no meio da copia'
        t0 = time.monotonic()
        token, path = store.pin('sess-fast.bin')
        elapsed = time.monotonic() - t0
        store.unpin(token, terminal_verified=True)
        assert path.parent.name != slow
        # ordem logica: o pin terminou ANTES da copia (que continua travada em release)
        assert not copy_done.is_set(), 'pin de trio nao demovido esperou a copia'
        assert elapsed < 10.0, 'pin de trio nao demovido esperou a copia (%.3fs)' % elapsed
    finally:
        release.set()
        thread.join(30)
    assert result == [slow]
    assert store.budget()['ledger_match'] is True


def test_flag_off_pin_still_waits_for_the_demotion_copy(root):
    """Contraprova: com a flag off o lock global continua igual ao medido na t1780."""
    store, entered, release = _slow_copy_store(root)
    slow = save(store, 'sess-slow.bin', fill=b's')
    save(store, 'sess-fast.bin', fill=b'f')
    with store.lock() as db:
        db.execute('UPDATE generations SET atime=1 WHERE id=?', (slow,))
    result = []
    thread = threading.Thread(target=_run_demote, args=(store, result))
    thread.start()
    try:
        assert entered.wait(5)
        timer = threading.Timer(0.6, release.set)
        timer.start()
        t0 = time.monotonic()
        token, _path = store.pin('sess-fast.bin')
        elapsed = time.monotonic() - t0
        store.unpin(token, terminal_verified=True)
        timer.cancel()
        assert elapsed >= 0.4, 'sem a flag o pin tem de esperar o flock da copia'
    finally:
        release.set()
        thread.join(10)
    assert result == [slow]


def test_budget_identity_holds_while_copy_is_outside_the_lock(root):
    store, entered, release = _slow_copy_store(root, demote_outside_lock=True, stat_verify=True)
    slow = save(store, 'sess-slow.bin', fill=b's')
    with store.lock() as db:
        db.execute('UPDATE generations SET atime=1 WHERE id=?', (slow,))
    result = []
    thread = threading.Thread(target=_run_demote, args=(store, result))
    thread.start()
    try:
        assert entered.wait(5)
        stats = store.stats()
        line = stats['budget']
        assert stats['states'] == {'copying': 1}
        assert line['inflight_transient'] == 1
        assert line['identity_ok'] is True, 'S+E+R+F tem de fechar durante a copia'
        assert line['ledger_match'] is True, 'origem quente continua contada enquanto copia'
        assert line['skeleton_pinned'] + line['evidence_inflight'] + line['recent_hot'] + line['free'] == CAP
    finally:
        release.set()
        thread.join(10)
    assert result == [slow]
    line = store.budget()
    assert line['identity_ok'] is True and line['ledger_match'] is True
    assert line['inflight_transient'] == 0


def test_pin_during_copy_rolls_back_the_demotion(root):
    store, entered, release = _slow_copy_store(root, demote_outside_lock=True, stat_verify=True)
    slow = save(store, 'sess-slow.bin', fill=b's')
    with store.lock() as db:
        db.execute('UPDATE generations SET atime=1 WHERE id=?', (slow,))
    result = []
    thread = threading.Thread(target=_run_demote, args=(store, result))
    thread.start()
    try:
        assert entered.wait(5)
        token, path = store.pin('sess-slow.bin')
        assert path.parent == store.path(store.hot, slow), 'bytes vem da origem quente intacta'
        assert store.last_verify['tier'] == 'hot'
        release.set()
        thread.join(10)
        # demotion desfeita: nada de puxar o tapete de quem esta lendo
        assert result == [None]
        assert path.parent.exists() and (path.parent / 'state.bin').stat().st_size == 1024
        assert not store.path(store.cold, slow).exists()
        with store.lock() as db:
            state = db.execute('SELECT state FROM generations WHERE id=?', (slow,)).fetchone()[0]
        assert state == 'hot'
        store.unpin(token, terminal_verified=True)
        line = store.budget()
        assert line['identity_ok'] is True and line['ledger_match'] is True
        assert store.pin('sess-slow.bin')  # restaureavel depois do rollback
    finally:
        release.set()
        thread.join(10)


def test_recover_after_crash_between_rename_and_commit(root):
    store = make_store(root, stat_verify=True, demote_outside_lock=True)
    gid = save(store, 'sess-crash.bin', fill=b'c')
    source, final = store.path(store.hot, gid), store.path(store.cold, gid)
    with store.lock() as db:
        db.execute("UPDATE generations SET state='copying' WHERE id=?", (gid,))
    final.mkdir()
    for name in FILES:
        shutil.copyfile(source / name, final / name)
    assert store.recover() == []
    with store.lock() as db:
        state = db.execute('SELECT state FROM generations WHERE id=?', (gid,)).fetchone()[0]
        cold_snap = db.execute("SELECT count(*) FROM generation_stats WHERE generation=? AND tier='cold'",
                               (gid,)).fetchone()[0]
    assert state == 'cold' and cold_snap == 1
    assert not source.exists()
    token, path = store.pin('sess-crash.bin')
    store.unpin(token, terminal_verified=True)
    assert path.parent == final and store.last_verify['mode'] == 'stat'
    line = store.budget()
    assert line['identity_ok'] is True and line['ledger_match'] is True


# ------------------------------------------------------------ observabilidade
def test_metrics_and_stats_expose_new_flags_and_counters(root):
    store = make_store(root, stat_verify=True, demote_outside_lock=True)
    adapter = LedgerTierAdapter(store)
    gid = save(store, 'sess-a.bin', fill=b'a')
    member = store.path(store.hot, gid) / 'state.bin'
    member.write_bytes(member.read_bytes() + b'!')
    with pytest.raises(Refused):
        store.pin('sess-a.bin')
    text = adapter.prometheus()
    assert 'pool_kv_tier_stat_verify 1' in text
    assert 'pool_kv_tier_demote_outside_lock 1' in text
    assert 'pool_kv_tier_corrupt_generations 1' in text
    assert 'pool_kv_tier_audit_mismatch ' in text
    stats = adapter.phase_stats(recent=5)
    assert stats['flags']['stat_verify'] is True
    assert stats['flags']['demote_outside_lock'] is True
    assert stats['corrupt_generations'] == 1
    assert stats['audit']['counts'] is not None
