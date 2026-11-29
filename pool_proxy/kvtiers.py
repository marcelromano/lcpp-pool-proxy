"""Opt-in storage prototype. NOT wired into production slot operations.

Immutable generation directories make a bin/ckpt/dft a single publication unit.
All participants must share the same cold root and cooperate with its flock.
Engine writers must enforce the reservation BEFORE allocating/writing; this
module's post-write check is not an engine byte quota (see t1609).
"""
from __future__ import annotations

import asyncio
from collections import deque
from contextlib import contextmanager
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import queue
import re
import shutil
import sqlite3
import threading
import time
import uuid

from .kvtier_phase import phase

FILES = ('state.bin', 'state.bin.ckpt', 'state.bin.dft')

#: Estados em que uma geracao tem bytes em transito entre tiers ("copia em voo").
TRANSIENT = ('copying', 'publishing', 'importing')

log = logging.getLogger('pool_proxy.kvtiers')


class Refused(RuntimeError):
    pass


class HotBudgetRefused(Refused):
    """Recoverable admission failure; no reservation or writer exists yet."""


def syncdir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def stat_snapshot(directory, names=FILES):
    """Identidade BARATA de cada membro do trio: (tamanho, inode, mtime_ns, ctime_ns).

    t1782: e o que o caminho quente do restore passa a checar contra o snapshot
    gravado no ``publish`` (imutavel, por tier). Le zero byte; o sha256 completo
    continua sendo calculado - sempre - mas na auditoria assincrona, fora do flock.

    t1784: o ``ctime_ns`` entrou na identidade (divida da t1782). ``mtime`` pode ser
    restaurado por quem adultera (``os.utime``); ``ctime`` so muda pelo kernel e nao
    pode ser reescrito por ``utime``/``utimensat``, entao uma troca de conteudo com
    mtime preservado passa a ser pega tambem no stat, e nao so na auditoria.
    Snapshots antigos (3 campos) continuam validos: ``stat_matches`` compara so o
    prefixo gravado, e o primeiro pin de uma geracao antiga regrava com ctime.
    """
    snap = {}
    for name in names:
        path = Path(directory) / name
        if path.is_symlink():
            raise Refused('symlink member')
        st = path.stat()
        if not path.is_file():
            raise Refused('not a regular member')
        snap[name] = [int(st.st_size), int(st.st_ino), int(st.st_mtime_ns), int(st.st_ctime_ns)]
    return snap


def stat_matches(directory, stored):
    """Compara o snapshot de identidade (O(1) por membro). Devolve (ok, motivo).

    Compara apenas os campos GRAVADOS: um snapshot de 3 campos (t1782, sem ctime)
    continua valendo e e atualizado para 4 no proximo publish/pin de baseline; um de
    4 campos exige tamanho+inode+mtime+ctime iguais.
    """
    try:
        current = stat_snapshot(directory, sorted(stored))
    except (OSError, Refused) as exc:
        return False, type(exc).__name__
    for name, expected in sorted(stored.items()):
        want = [int(v) for v in expected]
        got = list(current.get(name) or [])
        if not want or got[:len(want)] != want:
            return False, 'member_changed'
    return True, 'match'


def usage(root):
    """Account unknown files too; refuse symlinks rather than undercount."""
    size, seen = 0, set()
    for p in Path(root).rglob('*'):
        if p.is_symlink():
            raise Refused('symlink in managed namespace')
        if p.is_file():
            st = p.stat()
            ident = (st.st_dev, st.st_ino)
            if ident not in seen:
                size += max(st.st_size, st.st_blocks * 512)
                seen.add(ident)
    return size


class AsyncVerifier:
    """sha256 completo do trio FORA do flock, para auditoria (t1782).

    O pin quente paga so ``stat_snapshot`` (tamanho/inode/mtime) contra o snapshot
    imutavel gravado no publish; o hash completo continua sendo calculado - sempre -
    mas numa fila propria, DEPOIS de o pin ter sido comitado e o flock solto. Um hash
    divergente invalida a entrada (quarentena auditavel) e registra erro; nunca derruba
    a operacao que ja esta lendo bytes cuja identidade o stat acabou de provar.

    A fila e limitada: auditoria e melhor-esforco e jamais bloqueia um restore. Quando
    ela perde um job, o motivo fica no contador (``dropped``) e a proxima leitura do
    mesmo head reenfileira - a verdade continua sendo o arquivo, nao o indice.
    """

    def __init__(self, store, *, max_queue=64, capacity=64, retry_s=30.0,
                 sweep_s=3600.0, max_attempts=6):
        self.store = store
        self.capacity = max(1, int(capacity))
        self.queue = queue.Queue(maxsize=max(1, int(max_queue)))
        self.counts = {'queued': 0, 'ok': 0, 'mismatch': 0, 'skipped': 0, 'absent': 0,
                       'error': 0, 'dropped': 0, 'retried': 0, 'swept': 0}
        self.recent = deque(maxlen=self.capacity)
        # t1784: a fila deixou de ser 'dispare e esqueca'. Todo job fica em ``pending``
        # ate um veredito definitivo (ok/mismatch/skipped); erro/ausencia/fila cheia
        # voltam com backoff e a varredura periodica reaudita o que ja foi aprovado.
        self.retry_s = max(0.0, float(retry_s))
        self.sweep_s = max(0.0, float(sweep_s))
        self.max_attempts = max(1, int(max_attempts))
        self.pending = {}
        self.tick_s = 0.5
        self._mu = threading.Lock()
        self._thread = None
        self._closed = False

    # -- produtor (thread do restore; nunca bloqueia) --------------------
    def _ident(self, generation, directory, tier):
        return (str(generation), str(directory), str(tier))

    def submit(self, generation, directory, manifest, tier, key=None):
        self._ensure_thread()
        ident = self._ident(generation, directory, tier)
        now = time.monotonic()
        with self._mu:
            entry = self.pending.get(ident)
            if entry is not None and entry['queued']:
                self.counts['queued'] += 1
                return True  # ja na fila/em voo: um hash por geracao por vez
            self.pending[ident] = {'job': (generation, str(directory), manifest, tier, key),
                                   'attempts': (entry or {}).get('attempts', 0),
                                   'next_try': now, 'queued': True,
                                   'audited_ns': (entry or {}).get('audited_ns'),
                                   'last_outcome': (entry or {}).get('last_outcome')}
            self._trim_locked()
        return self._enqueue(ident, count=True)

    def _enqueue(self, ident, *, count):
        entry = self.pending.get(ident)
        if entry is None:
            return False
        try:
            self.queue.put_nowait(entry['job'])
        except queue.Full:
            with self._mu:
                if ident in self.pending:
                    self.pending[ident]['queued'] = False
                    self.pending[ident]['next_try'] = time.monotonic() + self.retry_s
            self.counts['dropped'] += 1
            log.warning('tier_audit_dropped %s', _jd({'generation': ident[0], 'reason': 'queue_full'}))
            return False
        if count:
            self.counts['queued'] += 1
        return True

    def _trim_locked(self, limit=512):
        """Tabela limitada: joga fora o APROVADO mais antigo, nunca um pendente."""
        if len(self.pending) <= limit:
            return
        done = sorted(((v.get('audited_ns') or 0, k) for k, v in self.pending.items()
                       if not v.get('queued') and v.get('last_outcome') == 'ok'))
        for _ts, ident in done[:max(0, len(self.pending) - limit)]:
            self.pending.pop(ident, None)

    def _ensure_thread(self):
        with self._mu:
            if self._thread is None and not self._closed:
                self._thread = threading.Thread(target=self._run, name='kvtier-audit', daemon=True)
                self._thread.start()

    # -- consumidor -------------------------------------------------------
    def _run(self):
        while True:
            try:
                job = self.queue.get(timeout=self.tick_s)
            except queue.Empty:
                self._sweep()
                continue
            try:
                if job is None:
                    return
                self._process(job)
            finally:
                self.queue.task_done()
            self._sweep()

    def _process(self, job):
        try:
            self._audit(*job)
        except Exception as exc:  # auditoria nunca derruba nada
            self._retryable(job, 'error', {'error': type(exc).__name__})
            log.warning('tier_audit_error %s', _jd({'error': type(exc).__name__}))

    def _sweep(self):
        """Reenfileira o que falhou/caiu e reaudita o que ficou velho (t1784).

        Rodada no maximo uma vez por ``tick`` (o ``get`` com timeout e o relogio);
        sem polling agressivo e sem tocar o flock de quem esta lendo.
        """
        if self._closed:
            return
        now = time.monotonic()
        due = []
        with self._mu:
            for ident, entry in self.pending.items():
                if entry['queued']:
                    continue
                if entry['next_try'] > now:
                    continue
                due.append(ident)
        for ident in due:
            with self._mu:
                entry = self.pending.get(ident)
                if entry is None or entry['queued']:
                    continue
                attempts = entry['attempts']
                if attempts >= self.max_attempts and entry.get('last_outcome') in ('error', 'absent'):
                    self.pending.pop(ident, None)
                    continue
                entry['queued'] = True
            if self._enqueue(ident, count=False):
                with self._mu:
                    entry = self.pending.get(ident) or {}
                    sweep = entry.get('last_outcome') == 'ok'
                self.counts['swept' if sweep else 'retried'] += 1

    def _retryable(self, job, outcome, details):
        ident = self._ident(job[0], job[1], job[3])
        with self._mu:
            entry = self.pending.get(ident)
            if entry is None:
                return
            entry['attempts'] += 1
            entry['queued'] = False
            entry['last_outcome'] = outcome
            delay = min(max(self.retry_s, 0.05) * (2 ** max(0, entry['attempts'] - 1)), 600.0)
            entry['next_try'] = time.monotonic() + delay
        self.counts[outcome if outcome in self.counts else 'error'] += 1

    def _audit(self, generation, directory, manifest, tier, key):
        t0 = time.monotonic_ns()
        expected = json.loads(manifest)
        path = Path(directory)
        actual, digest_ms = {}, 0.0
        try:
            for name in sorted(expected):
                member = path / name
                d0 = time.monotonic_ns()
                sha = digest(member)
                digest_ms += (time.monotonic_ns() - d0) / 1e6
                actual[name] = [int(member.stat().st_size), sha]
        except (FileNotFoundError, NotADirectoryError):
            # Ausencia transitoria (demotion/TTL no meio): reenfileira com backoff.
            self._retryable((generation, directory, manifest, tier, key), 'absent', {})
            self._settle(generation, directory, manifest, tier, key, t0, digest_ms,
                         'absent', {}, retry=True)
            return
        except OSError as exc:
            # Erro de leitura/sha256: transitorio (EIO, ENOMEM, EBUSY), nunca quarentena.
            raise OSError(str(exc)) from exc
        except ValueError:
            # Manifesto ilegivel no ledger: nao e transitorio, decide como antes.
            self._settle(generation, directory, manifest, tier, key, t0, digest_ms,
                         'absent', {})
            return
        if actual == expected:
            self._settle(generation, directory, manifest, tier, key, t0, digest_ms, 'ok', {})
            return
        diverged = {name: {'expected': expected.get(name), 'actual': actual.get(name)}
                    for name in sorted(expected) if actual.get(name) != expected.get(name)}
        self._settle(generation, directory, manifest, tier, key, t0, digest_ms, 'mismatch',
                     {'members': diverged})

    def _settle(self, generation, directory, manifest, tier, key, t0, digest_ms, outcome, details,
                retry=False):
        total_ms = (time.monotonic_ns() - t0) / 1e6
        sample = {'action': 'audit', 'outcome': outcome, 'generation': generation,
                  'tier': tier, 'digest_ms': round(digest_ms, 3),
                  'total_ms': round(total_ms, 3), 'ts': time.time()}
        self.recent.append(sample)
        if outcome == 'ok':
            self._approved(generation, directory, tier)
            self.counts['ok'] += 1
            self.store.record_audit('ok', {'digest': round(digest_ms, 3),
                                           'total': round(total_ms, 3)},
                                    generation=generation, key=key)
            return
        # Divergencia/ausencia so INVALIDA se a geracao ainda aponta para este
        # diretorio e manifesto: uma demotion/TTL no meio nao e corrupcao.
        current = self.store.audit_still_current(generation, directory, manifest)
        if retry and current is not None:
            return  # erro/ausencia transitoria: o sweep reenfileira (nunca quarentena)
        if current is None:
            self.counts['skipped'] += 1
            self._forget(generation, directory, tier)
            log.info('tier_audit_skipped %s', _jd({'generation': generation, 'tier': tier,
                                                   'outcome': outcome}))
            return
        self.counts['mismatch'] += 1
        payload = dict(details)
        payload.update({'tier': tier, 'outcome': outcome})
        self.store.invalidate_generation(generation, reason='audit_' + outcome, details=payload)
        self.store.record_audit(outcome, {'digest': round(digest_ms, 3),
                                          'total': round(total_ms, 3)},
                                generation=generation, key=key)
        self._forget(generation, directory, tier)

    # -- estado do pending (t1784: retry + varredura periodica) -----------
    def _approved(self, generation, directory, tier):
        ident = self._ident(generation, directory, tier)
        with self._mu:
            entry = self.pending.get(ident)
            if entry is None:
                return
            entry['queued'] = False
            entry['attempts'] = 0
            entry['last_outcome'] = 'ok'
            entry['audited_ns'] = time.monotonic_ns()
            entry['next_try'] = (time.monotonic() + self.sweep_s if self.sweep_s > 0
                                 else float('inf'))

    def _forget(self, generation, directory, tier):
        with self._mu:
            self.pending.pop(self._ident(generation, directory, tier), None)

    # -- espera (testes, canario, shutdown) -------------------------------
    def wait_idle(self, timeout=10.0, *, poll_s=0.01):
        deadline = time.monotonic() + max(0.0, float(timeout))
        while time.monotonic() < deadline:
            if self.queue.unfinished_tasks == 0:
                return True
            time.sleep(poll_s)
        return self.queue.unfinished_tasks == 0

    def stop(self, timeout=5.0):
        with self._mu:
            self._closed = True
            thread, self._thread = self._thread, None
        if thread is None:
            return True
        try:
            self.queue.put_nowait(None)
        except queue.Full:
            return False
        thread.join(timeout)
        return not thread.is_alive()


def _jd(value):
    """JSON estavel para log (nunca levanta por causa de um campo estranho)."""
    try:
        return json.dumps(value, sort_keys=True, separators=(',', ':'), default=str)
    except Exception:
        return '{"error":"unserializable"}'


class TierStore:
    def __init__(self, hot, cold, cap=8 * 1024**3, margin=256 * 1024**2,
                 cold_cap=256 * 1024**3, fault=None, optional_members=False,
                 migrate_policy=False, low_water=None,
                 hot_ttl_s=7200, cold_ttl_s=172800, privacy=None,
                 inflight_accounting=False, prefix_protect=False,
                 prefix_spare_age_s=3600, budget_log=True,
                 stat_verify=False, demote_outside_lock=False, audit_queue=64,
                 audit_retry_s=30.0, audit_sweep_s=3600.0,
                 prefetch=False, prefetch_mode='pagecache', prefetch_chunk_bytes=4 * 1024**2,
                 prefetch_max_bytes=4 * 1024**3, prefetch_tmpfs=None, prefetch_queue=8):
        self.hot, self.cold = Path(hot).resolve(), Path(cold).resolve()
        if self.hot == self.cold or self.hot in self.cold.parents or self.cold in self.hot.parents:
            raise ValueError('tiers must be disjoint')
        self.cap, self.margin, self.cold_cap = cap, margin, cold_cap
        self.optional_members = optional_members
        self.fault = fault or (lambda phase: None)
        self.hot_ttl_s = hot_ttl_s
        self.cold_ttl_s = cold_ttl_s
        self.privacy = privacy
        # t1780/P1: 'copia em voo' entra na DEMANDA, nunca no veredito duro.
        self.inflight_accounting = bool(inflight_accounting)
        # t1780/P3: primeiro passo da demotion poupa o prefixo quente (segundo
        # passo mantem a garantia de espaco, como o spare_prefix_pages do fork).
        self.prefix_protect = bool(prefix_protect)
        self.prefix_spare_age_s = prefix_spare_age_s
        self.budget_log = budget_log
        # t1782: caminho quente do restore verifica tamanho/inode/mtime contra o
        # snapshot imutavel e manda o sha256 completo para auditoria assincrona.
        self.stat_verify = bool(stat_verify)
        # t1782: copia+fsync da demotion fora do flock global, com commit atomico.
        self.demote_outside_lock = bool(demote_outside_lock)
        self.audit = (AsyncVerifier(self, max_queue=audit_queue, retry_s=audit_retry_s,
                                    sweep_s=audit_sweep_s)
                      if self.stat_verify else None)
        # t1784/P2: pre-busca do trio (page cache/tmpfs) enquanto o pedido espera.
        # Desligada por default; advisory, nunca decide espaco nem veredito.
        self.prefetch = None
        if prefetch:
            from .kvtier_prefetch import TrioPrefetcher
            self.prefetch = TrioPrefetcher(
                self, mode=prefetch_mode, chunk_bytes=prefetch_chunk_bytes,
                max_bytes=prefetch_max_bytes, max_queue=prefetch_queue,
                tmpfs_root=prefetch_tmpfs or self.hot)
        self.recorder = None
        self.last_verify = None
        self.last_budget = None
        for root in (self.hot, self.cold):
            root.mkdir(parents=True, exist_ok=True)
        with self.lock() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS policy (id INTEGER PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS policy_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts INTEGER NOT NULL,
                    old_policy TEXT NOT NULL,
                    new_policy TEXT NOT NULL,
                    details TEXT
                );
                CREATE TABLE IF NOT EXISTS tier_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts INTEGER NOT NULL,
                    action TEXT NOT NULL,
                    details TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS generations (
                    id TEXT PRIMARY KEY, state TEXT NOT NULL, reserved INTEGER NOT NULL,
                    manifest TEXT, used INTEGER, atime INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS heads (key TEXT PRIMARY KEY, generation TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS pins (token TEXT PRIMARY KEY, generation TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS publish_intents (generation TEXT PRIMARY KEY, item_key TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS private_generations (generation TEXT PRIMARY KEY);
                -- t1782: identidade barata por tier (tamanho/inode/mtime) atrelada ao
                -- manifesto exato; o pin quente compara contra isto em O(1) por membro.
                CREATE TABLE IF NOT EXISTS generation_stats (
                    generation TEXT NOT NULL, tier TEXT NOT NULL, manifest_sha TEXT NOT NULL,
                    stat TEXT NOT NULL, ts INTEGER NOT NULL, PRIMARY KEY (generation, tier));
                -- t1782: entrada invalidada por auditoria de conteudo (quarentena).
                CREATE TABLE IF NOT EXISTS corrupt_generations (
                    generation TEXT PRIMARY KEY, ts INTEGER NOT NULL, reason TEXT NOT NULL,
                    details TEXT NOT NULL);
            ''')
            value = json.dumps([str(self.hot), str(self.cold), cap, margin, cold_cap, optional_members])
            row = db.execute('SELECT value FROM policy WHERE id=1').fetchone()
            if row and row[0] != value:
                if not migrate_policy:
                    raise Refused('participant policy mismatch')
                old_val = json.loads(row[0])
                new_val = [str(self.hot), str(self.cold), cap, margin, cold_cap, optional_members]
                self._migrate_policy_locked(db, old_val, new_val, low_water=low_water, reason='store_init')
            else:
                db.execute('INSERT OR IGNORE INTO policy VALUES(1,?)', (value,))

    @classmethod
    def migrate_policy(cls, hot, cold, cap, low_water=None, margin=256 * 1024**2,
                       cold_cap=256 * 1024**3, optional_members=False, reason='explicit_migrate',
                       hot_ttl_s=7200, cold_ttl_s=172800, privacy=None):
        return cls(hot, cold, cap=cap, margin=margin, cold_cap=cold_cap,
                   optional_members=optional_members, migrate_policy=True, low_water=low_water,
                   hot_ttl_s=hot_ttl_s, cold_ttl_s=cold_ttl_s, privacy=privacy)

    def _migrate_policy_locked(self, db, old_val, new_val, low_water=None, reason='explicit'):
        old_hot, old_cold, old_cap, old_margin, old_cold_cap = old_val[0], old_val[1], old_val[2], old_val[3], old_val[4]
        new_hot, new_cold, new_cap, new_margin, new_cold_cap = new_val[0], new_val[1], new_val[2], new_val[3], new_val[4]
        if old_hot != new_hot or old_cold != new_cold or old_cold_cap != new_cold_cap:
            raise Refused('participant policy mismatch: cannot change roots or cold_limit')
        if type(new_cap) is not int or new_cap <= 0:
            raise Refused('positive hot capacity required')
        if usage(self.hot) > new_cap:
            raise Refused('current hot usage exceeds new hot cap')
        if low_water is not None and not (0 <= low_water < new_cap):
            raise ValueError('low water must be below hot cap')

        # Quiescence checks
        if db.execute('SELECT count(*) FROM pins').fetchone()[0] > 0:
            raise Refused('cannot migrate policy: active pins')
        if db.execute('SELECT count(*) FROM publish_intents').fetchone()[0] > 0:
            raise Refused('cannot migrate policy: in-flight publish intents')
        if db.execute("SELECT count(*) FROM generations WHERE state IN ('copying', 'publishing', 'importing')").fetchone()[0] > 0:
            raise Refused('cannot migrate policy: generations in transient state')
        has_op_refs = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='operation_refs'").fetchone()
        if has_op_refs:
            if db.execute("SELECT count(*) FROM operation_refs WHERE phase IN ('reserved', 'bound')").fetchone()[0] > 0:
                raise Refused('cannot migrate policy: in-flight operations')

        # Check for saving reservations of the CURRENT epoch
        saving_rows = db.execute("SELECT id, reserved FROM generations WHERE state='saving'").fetchall()
        for s_row in saving_rows:
            gid = s_row[0]
            if has_op_refs:
                ref_row = db.execute("SELECT ref, phase, identity FROM operation_refs WHERE generation=?", (gid,)).fetchone()
                if ref_row and ref_row['phase'] not in ('acked', 'aborted_epoch'):
                    raise Refused('cannot migrate policy: active saving reservation in current epoch')

        # Stale saving reservations from old epochs are reconciled with audit
        self._reconcile_saving_locked(db)

        # Audit and update
        audit_entry = {
            'old_policy': old_val,
            'new_policy': new_val,
            'old_cap': old_cap,
            'new_cap': new_cap,
            'low_water': low_water,
            'reason': reason
        }
        db.execute('INSERT INTO policy_audit (ts, old_policy, new_policy, details) VALUES (?, ?, ?, ?)',
                   (time.time_ns(), json.dumps(old_val), json.dumps(new_val), json.dumps(audit_entry, sort_keys=True)))
        db.execute('UPDATE policy SET value=? WHERE id=1', (json.dumps(new_val),))
        self.cap = new_cap

    def reconcile(self):
        """Release stale saving reservations from old epochs in an auditable way."""
        with self.lock() as db:
            return self._reconcile_saving_locked(db)

    def _reconcile_saving_locked(self, db):
        released = []
        saving_rows = db.execute("SELECT id, reserved FROM generations WHERE state='saving'").fetchall()
        has_op_refs = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='operation_refs'").fetchone()
        for row in saving_rows:
            gid, reserved = row[0], row[1]
            is_active = False
            ref_row = None
            if has_op_refs:
                ref_row = db.execute("SELECT ref, phase, identity FROM operation_refs WHERE generation=?", (gid,)).fetchone()
                if ref_row and ref_row['phase'] not in ('acked', 'aborted_epoch'):
                    is_active = True
            if not is_active:
                if db.execute('SELECT 1 FROM heads WHERE generation=?', (gid,)).fetchone():
                    raise Refused('saving generation has published head')
                stage = self.path(self.hot, gid, True)
                if stage.exists():
                    shutil.rmtree(stage)
                    syncdir(self.hot)
                db.execute('DELETE FROM publish_intents WHERE generation=?', (gid,))
                db.execute('DELETE FROM generations WHERE id=?', (gid,))
                audit_evidence = {
                    'action': 'release_stale_saving',
                    'generation': gid,
                    'reserved_bytes': reserved,
                    'reason': 'old_epoch_reconcile'
                }
                db.execute('INSERT INTO tier_audit (ts, action, details) VALUES (?, ?, ?)',
                           (time.time_ns(), 'release_stale_saving', json.dumps(audit_evidence, sort_keys=True)))
                if ref_row and ref_row['phase'] != 'aborted_epoch':
                    db.execute("UPDATE operation_refs SET phase='aborted_epoch', terminal=? WHERE ref=?",
                               (json.dumps(audit_evidence, sort_keys=True), ref_row['ref']))
                released.append((gid, reserved))
        return released

    @contextmanager
    def lock(self, nonblocking=False):
        # Lock inode is never renamed/deleted. DELETE journal, not WAL: same
        # host kernel and local ZFS bind mounts only, never NFS/SMB.
        with phase('ledger_lock'):
            lock = open(self.cold / '.lock', 'a+b')
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0))
                db = sqlite3.connect(self.cold / 'index.sqlite3', timeout=0 if nonblocking else 30)
                db.row_factory = sqlite3.Row
                db.execute('PRAGMA synchronous=FULL')
            except BaseException:
                lock.close()
                raise
        try:
            try:
                yield db
                with phase('ledger_commit'):
                    db.commit()
            except BaseException:
                db.rollback()
                raise
        finally:
            db.close()
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()

    def path(self, root, generation, stage=False):
        if len(generation) != 32 or any(c not in '0123456789abcdef' for c in generation):
            raise ValueError('invalid generation')
        # Contract generation component forbids a leading dot.
        return root / (('stage-' if stage else '') + generation)

    def reserve(self, bound, *, enforced=False, is_private=False):
        if not enforced or type(bound) is not int or bound <= 0:
            raise Refused('requires enforced aggregate engine byte bound; no estimate')
        with self.lock() as db:
            reserved = db.execute("SELECT coalesce(sum(reserved),0) FROM generations WHERE state='saving'").fetchone()[0]
            # Staging bytes plus full reservation deliberately overcount an
            # active writer: no transient undercount across processes.
            with phase('usage'):
                hot_used = usage(self.hot)
            if hot_used + reserved + bound > self.cap:
                # Veredito DURO: so free real, nunca a copia em voo (t1780/P1).
                # 'settlar' antes de falhar e do chamador (ver demand_bytes).
                self.note_budget(db, reason='reserve_refused', hot_used=hot_used, reserved=reserved)
                raise HotBudgetRefused('hot budget; schedule demotion and retry, preserve dirty KV')
            if shutil.disk_usage(self.hot).free < reserved + bound + self.margin:
                self.note_budget(db, reason='reserve_refused', hot_used=hot_used, reserved=reserved)
                raise Refused('hot free-space margin')
            gid = uuid.uuid4().hex
            db.execute('INSERT INTO generations VALUES(?,?,?,?,?,?)',
                       (gid, 'saving', bound, None, None, time.time_ns()))
            if is_private:
                db.execute('INSERT OR IGNORE INTO private_generations VALUES (?)', (gid,))
            db.commit()  # durable reservation BEFORE creating a writer directory
            self.note_budget(db, reason='reserve_ok', hot_used=hot_used, reserved=reserved)
        with phase('reserve'):
            self.path(self.hot, gid, True).mkdir()
            syncdir(self.hot)
        return gid, self.path(self.hot, gid, True)

    # ------------------------------------------------------------------ t1780
    def inflight_locked(self, db):
        """Bytes de geracoes com copia/publicacao em voo (fonte do credito na demanda).

        Nao e espaco livre: os bytes quentes da origem continuam contados em
        ``usage(hot)``. Por isso o credito vale para *nao pedir mais demotion*
        enquanto a copia corrente ja vai liberar espaco, nunca para admitir save.
        """
        marks = ','.join('?' for _ in TRANSIENT)
        rows = db.execute(f'SELECT id, state, used, reserved FROM generations WHERE state IN ({marks})',
                          TRANSIENT).fetchall()
        return sum(int(r['used'] or r['reserved'] or 0) for r in rows)

    def settle_inflight(self, timeout_s=2.0, *, poll_s=0.05):
        """Espera a copia em voo pousar antes de decidir espaco (t1780/P1).

        Receita do fork (``context.cpp:2830-2850``): 'settlar' os lotes em voo antes
        do veredito duro, em vez de demover mais por ver menos espaco livre.
        O timeout e curto e nao bloqueia nada: quem chama ja esta em ``to_thread``.
        """
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while time.monotonic() < deadline:
            with self.lock(nonblocking=True) as db:
                if not self.inflight_locked(db):
                    return True
            time.sleep(poll_s)
        return False

    def demand_shortfall(self, required_bytes, *, hot_used=None):
        """Quanto ainda falta liberar, ja descontando o que a copia em voo vai liberar.

        Usado SO na demanda (worker/demotion); o veredito de admissao continua vendo
        apenas o espaco real (``reserve``). Com a flag off devolve o mesmo numero de
        sempre (sem credito nenhum).
        """
        with self.lock() as db:
            used = usage(self.hot) if hot_used is None else hot_used
            inflight = self.inflight_locked(db)
        shortfall = int(required_bytes) - (int(self.cap) - int(used))
        if self.inflight_accounting:
            shortfall -= inflight
        return max(0, shortfall), inflight

    def budget(self, reason='query'):
        """Linha de orcamento auditavel: S+E+R+F == pool, por geracao (t1780/P1).

        Termos calculados de forma independente no ledger, para que uma contagem
        dupla (o bug que o fork mediu como auto-amplificacao de demotion) quebre a
        identidade em vez de passar batido. Devolve o dict e loga a linha; a linha
        entra SEMPRE (nao depende de flag).
        """
        with self.lock() as db:
            hot_used = usage(self.hot)
            line = self.budget_locked(db, hot_used=hot_used, reason=reason)
        if self.budget_log:
            log.info('tier_budget %s', json.dumps(line, sort_keys=True, separators=(',', ':')))
        self.last_budget = line
        return line

    def budget_locked(self, db, *, hot_used=None, reserved=None, reason='query'):
        """Orcamento auditavel, com cada termo medido de uma fonte diferente.

        O desenho do fork (``S+E+R+F == pool``) supõe que a copia em voo nao esta
        contada em nenhum dos dois tiers. **No nosso store ela esta**: a origem quente
        so e removida depois do commit frio, entao os bytes em transito continuam em
        ``usage(hot)``. Por isso a identidade fecha sobre o pool quente
        (``S+R+reserved+F == pool``) e a evidencia em transito e reportada **fora**
        dela (``E``, medida no staging frio), sem contagem dupla. As duas checagens
        que valem como auditoria:

        * ``identity_ok`` - a aritmetica do orcamento fecha no pool;
        * ``ledger_match`` - o ledger concorda com o filesystem
          (``S+R == usage(hot)``); e o teste que pega geracao em transicao contada
          como quente, e portanto o modo de falha de auto-amplificacao do fork.
        """
        if hot_used is None:
            hot_used = usage(self.hot)
        if reserved is None:
            reserved = db.execute("SELECT coalesce(sum(reserved),0) FROM generations WHERE state='saving'").fetchone()[0]
        pinned_ids = {r[0] for r in db.execute('SELECT DISTINCT generation FROM pins').fetchall()}
        pinned = recent = 0
        for row in db.execute("SELECT id, used FROM generations WHERE state='hot'"):
            if row['id'] in pinned_ids:
                pinned += int(row['used'] or 0)
            else:
                recent += int(row['used'] or 0)
        # E: bytes de staging frio de geracao em transito (medido, nao inferido).
        transient_ids = [r[0] for r in db.execute(
            f"SELECT id FROM generations WHERE state IN ({','.join('?' for _ in TRANSIENT)})",
            TRANSIENT).fetchall()]
        evidence = 0
        for gid in transient_ids:
            stage = self.path(self.cold, gid, True)
            if stage.is_dir() and not stage.is_symlink():
                evidence += sum(p.stat().st_size for p in stage.iterdir()
                                if p.is_file() and not p.is_symlink())
        free = int(self.cap) - int(hot_used) - int(reserved)
        transient_used = self.inflight_locked(db)
        line = {
            'pool': int(self.cap),
            'skeleton_pinned': int(pinned),          # S: fixo em quente, nao sai
            'evidence_inflight': int(transient_used),  # E: em transito (ainda contado em hot)
            'recent_hot': int(recent),               # R: quente demotavel
            'free': int(free),                       # F
            'copy_staging_bytes': int(evidence),     # staging frio da copia (fora do pool)
            'reserved': int(reserved),
            'hot_used': int(hot_used),
            'reason': reason,
            'identity_ok': (pinned + transient_used + recent + int(reserved) + int(free)) == int(self.cap),
            'ledger_match': (pinned + transient_used + recent) == int(hot_used),
            # Bytes no tmpfs que o ledger nao explica (orfao, staging de escritor
            # morto, geracao contada como fria mas ainda presente): o alarme.
            'unaccounted_bytes': int(hot_used) - (pinned + transient_used + recent),
            'inflight_transient': len(transient_ids),
        }
        line['inflight_accounting'] = self.inflight_accounting
        line['prefix_protect'] = self.prefix_protect
        return line

    def note_budget(self, db, *, reason, hot_used=None, reserved=None):
        line = self.budget_locked(db, hot_used=hot_used, reserved=reserved, reason=reason)
        if self.budget_log:
            log.info('tier_budget %s', json.dumps(line, sort_keys=True, separators=(',', ':')))
        self.last_budget = line
        return line

    # -------------------------------------------------------------- t1782
    def attach_recorder(self, recorder):
        """Anel de fases do adapter; a auditoria assincrona reporta no mesmo lugar."""
        self.recorder = recorder

    def record_audit(self, outcome, phases, *, generation=None, key=None):
        """Registra uma amostra de auditoria ('audit') sem nunca derrubar nada."""
        if self.recorder is None:
            return None
        try:
            return self.recorder.record('audit', outcome, phases, key=key,
                                        generation=generation)
        except Exception:
            return None

    def wait_audit(self, timeout=10.0):
        return True if self.audit is None else self.audit.wait_idle(timeout)

    def stop_audit(self, timeout=5.0):
        return True if self.audit is None else self.audit.stop(timeout)

    # -------------------------------------------------------------- t1784
    def prefetch_trio(self, key, *, directory=None, members=None, tier='hot', generation=None):
        """Agenda a leitura antecipada do trio de ``key`` (P2). Devolve um job ou None.

        Advisory: sem prefetcher ligado, sem geracao ou com bytes ausentes devolve
        ``None``/job ja concluido. Nunca levanta: a prova continua sendo o pin.
        """
        if self.prefetch is None:
            return None
        if directory is None:
            with self.lock() as db:
                row = db.execute('SELECT g.* FROM heads h JOIN generations g ON g.id=h.generation '
                                 'WHERE h.key=?', (key,)).fetchone()
                if not row or row['state'] not in ('hot', 'cold', 'copying'):
                    return None
                if self.is_corrupt_locked(db, row['id']):
                    return None
                tier = 'cold' if row['state'] == 'cold' else 'hot'
                root = self.cold if tier == 'cold' else self.hot
                directory = self.path(root, row['id'])
                generation = row['id']
                members = sorted(json.loads(row['manifest'])) if members is None else members
        return self.prefetch.submit(key, directory, list(members or ()), tier=tier,
                                     generation=generation)

    def wait_prefetch(self, job, timeout=None):
        return True if self.prefetch is None else self.prefetch.wait(job, timeout)

    def stop_prefetch(self, timeout=5.0):
        return True if self.prefetch is None else self.prefetch.stop(timeout)

    def prefetch_stats(self):
        return None if self.prefetch is None else self.prefetch.stats()

    def record_stats_locked(self, db, gid, tier, directory, manifest):
        """Grava o snapshot de identidade do trio para o pin O(1) (t1782)."""
        try:
            snap = stat_snapshot(directory, sorted(json.loads(manifest)))
        except (OSError, Refused) as exc:
            log.warning('tier_stat_snapshot_failed %s', _jd(
                {'generation': gid, 'tier': tier, 'error': type(exc).__name__}))
            return None
        db.execute('INSERT OR REPLACE INTO generation_stats VALUES(?,?,?,?,?)',
                   (gid, tier, hashlib.sha256(manifest.encode()).hexdigest(),
                    json.dumps(snap, sort_keys=True), time.time_ns()))
        return snap

    def _ensure_stats_locked(self, db, gid, tier, directory, manifest):
        """Snapshot por tier: cria se falta ou se o manifesto mudou (nunca inventa)."""
        if not self.stat_verify:
            return None
        sha = hashlib.sha256(manifest.encode()).hexdigest()
        row = db.execute('SELECT manifest_sha FROM generation_stats WHERE generation=? AND tier=?',
                         (gid, tier)).fetchone()
        if row and row[0] == sha:
            return None
        return self.record_stats_locked(db, gid, tier, directory, manifest)

    #: alias publico para donos do ledger fora deste modulo (import/recover).
    ensure_stats_locked = _ensure_stats_locked

    def is_corrupt_locked(self, db, gid):
        return db.execute('SELECT 1 FROM corrupt_generations WHERE generation=?',
                          (gid,)).fetchone() is not None

    def _invalidate_locked(self, db, gid, *, reason, details=None):
        """Invalida a entrada (quarentena) e registra o erro; preserva os bytes."""
        payload = _jd(details or {})
        db.execute('INSERT OR REPLACE INTO corrupt_generations VALUES(?,?,?,?)',
                   (gid, time.time_ns(), reason, payload))
        db.execute('INSERT INTO tier_audit (ts, action, details) VALUES (?,?,?)',
                   (time.time_ns(), 'verify_mismatch',
                    _jd({'generation': gid, 'reason': reason, 'details': details or {}})))
        log.error('tier_verify_mismatch %s', _jd({'generation': gid, 'reason': reason,
                                                  'details': details or {}}))

    def invalidate_generation(self, gid, *, reason, details=None):
        with self.lock() as db:
            self._invalidate_locked(db, gid, reason=reason, details=details)

    def audit_still_current(self, gid, directory, manifest):
        """(tier) da geracao se ela ainda aponta para ESTE diretorio/manifesto.

        None = o diretorio auditado ja nao representa a geracao (demotion/TTL/GC no
        meio), portanto uma divergencia ali NAO e evidencia de corrupcao.
        """
        directory = str(directory)
        with self.lock() as db:
            row = db.execute('SELECT state, manifest FROM generations WHERE id=?',
                             (gid,)).fetchone()
            if not row or row['manifest'] != manifest or row['state'] not in ('hot', 'cold'):
                return None
            root = self.hot if row['state'] == 'hot' else self.cold
            if str(self.path(root, gid)) != directory:
                return None
            return row['state']

    @contextmanager
    def copy_lock(self):
        """Serializa apenas entre COPIADORES; pins/restores nunca tomam este lock.

        E o que substitui, atras da flag, o flock global na parte cara da demotion:
        a copia e o fsync rodam aqui, um demoter por vez, enquanto o ledger fica
        livre para pins de trios que nao estao sendo demovidos.
        """
        lock_path = self.cold / '.copy.lock'
        lock = open(lock_path, 'a+b')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield
        finally:
            try:
                fcntl.flock(lock, fcntl.LOCK_UN)
            finally:
                lock.close()

    def manifest(self, directory):
        with phase('manifest_inventory'):
            names = sorted(p.name for p in directory.iterdir())
        if (not names or FILES[0] not in names or any(n not in FILES for n in names)
                or (not self.optional_members and names != sorted(FILES))):
            raise Refused('snapshot member manifest incompatible with negotiated contract')
        result = {}
        for name in names:
            path = directory / name
            if path.is_symlink() or not path.is_file():
                raise Refused('not a regular trio')
            with phase('fsync'):
                with open(path, 'rb') as f:
                    os.fsync(f.fileno())
            with phase('digest'):
                result[name] = [path.stat().st_size, digest(path)]
        with phase('fsync'):
            syncdir(directory)
        return json.dumps(result, sort_keys=True)

    def publish(self, gid, key, *, terminal_verified=False, max_logical_bytes=None, total_save_bytes=None, main_save_bytes=None, is_private=False):
        """Caller has proved exact engine terminal identity; not merely HTTP 200.

        Must run before engine ACK. If it throws, retain operation + reservation.
        """
        if not terminal_verified:
            raise Refused('exact terminal operation proof required')
        with self.lock() as db:
            if db.execute("SELECT 1 FROM generations WHERE state='publishing'").fetchone():
                raise Refused('recover publication intent before accepting another publication')
            row = db.execute('SELECT * FROM generations WHERE id=?', (gid,)).fetchone()
            if not row or row['state'] != 'saving':
                raise Refused('not an unpublished reservation')
            stage = self.path(self.hot, gid, True)
            with phase('manifest'):
                manifest = self.manifest(stage)
            if max_logical_bytes is not None:
                logical = sum(item[0] for item in json.loads(manifest).values())
                if (type(total_save_bytes) is not int or logical > total_save_bytes
                        or total_save_bytes > max_logical_bytes
                        or main_save_bytes != json.loads(manifest)[FILES[0]][0]):
                    raise Refused('engine aggregate logical save budget violated; retain reservation')
            with phase('usage'):
                stage_usage = usage(stage)
            if stage_usage > row['reserved']:
                raise Refused('engine exceeded bound; quarantine, do not release reservation')
            # Durable publication intent permits recovery after rename/before DB.
            db.execute("UPDATE generations SET state='publishing',manifest=?,used=? WHERE id=?",
                       (manifest, stage_usage, gid))
            db.execute('INSERT INTO publish_intents VALUES(?,?)', (gid, key))
            db.commit()
            self.fault('publish_intent')
            with phase('rename'):
                os.rename(stage, self.path(self.hot, gid))
                with phase('fsync'):
                    syncdir(self.hot)
            self.fault('publish_renamed')
            # No head until the entire trio directory exists. Existing head is
            # preserved until the new generation's durable publication.
            db.execute("UPDATE generations SET state='hot',reserved=0 WHERE id=?", (gid,))
            db.execute('INSERT OR REPLACE INTO heads VALUES(?,?)', (key, gid))
            db.execute('DELETE FROM publish_intents WHERE generation=?', (gid,))
            if is_private or self.is_private(db, gid):
                db.execute('INSERT OR IGNORE INTO private_generations VALUES (?)', (gid,))
            # t1782: snapshot de identidade do trio quente, atrelado a ESTE manifesto.
            # Rename no mesmo fs preserva inode/mtime, entao o snapshot vale para o
            # diretorio final e o pin passa a pagar O(1) por membro.
            self._ensure_stats_locked(db, gid, 'hot', self.path(self.hot, gid), manifest)
            db.commit()
            self.fault('published')

    def pin(self, key):
        """Resolve + verifica + pin duravel.

        t1780 media o sha256 do trio inteiro (1543 ms para 384 MiB) DENTRO do flock
        global no caminho quente do restore. t1782 muda isso atras de ``stat_verify``:

        * caminho quente = ``stat_snapshot`` (tamanho/inode/mtime) por membro contra o
          snapshot imutavel gravado no publish -> O(1), sem ler um byte;
        * o sha256 COMPLETO continua sendo calculado - sempre -, mas numa fila propria,
          depois do commit do pin e FORA do flock (``AsyncVerifier``); divergencia
          invalida a entrada (quarentena + erro auditavel);
        * geracao sem snapshot (anterior a flag) cai no sha256 completo de sempre sob o
          lock e passa a ter snapshot para o proximo pin;
        * flag off = comportamento antigo, byte-identico.

        A geracao em 'copying' (demotion com copia fora do lock) e legivel da origem
        quente, que so e removida DEPOIS do commit frio e nunca enquanto houver pin.
        """
        audit_job = None
        with self.lock() as db:
            with phase('resolve'):
                row = db.execute('SELECT g.* FROM heads h JOIN generations g ON g.id=h.generation WHERE h.key=?', (key,)).fetchone()
                if not row or row['state'] not in ('hot', 'cold', 'copying'):
                    raise Refused('unavailable generation; reconcile before restore')
                if self.is_corrupt_locked(db, row['id']):
                    raise Refused('generation quarantined by content audit; restore refused')
                tier = 'cold' if row['state'] == 'cold' else 'hot'
                root = self.cold if tier == 'cold' else self.hot
                directory = self.path(root, row['id'])
            mode = 'digest'
            if self.stat_verify:
                with phase('stat_verify'):
                    snap = db.execute('SELECT manifest_sha, stat FROM generation_stats '
                                      'WHERE generation=? AND tier=?',
                                      (row['id'], tier)).fetchone()
                    stored = None
                    if snap and snap['manifest_sha'] == hashlib.sha256(
                            row['manifest'].encode()).hexdigest():
                        stored = json.loads(snap['stat'])
                    ok, why = (stat_matches(directory, stored) if stored else (False, 'no_snapshot'))
                if stored and ok:
                    mode = 'stat'
                    audit_job = (row['id'], directory, row['manifest'], tier, key)
                    if any(len(ident) < 4 for ident in stored.values()):
                        # t1784: snapshot legado (sem ctime) vale para este pin, mas e
                        # regravado com a identidade nova (O(1), sem hash).
                        with phase('stat_snapshot'):
                            self.record_stats_locked(db, row['id'], tier, directory, row['manifest'])
                elif stored:
                    self._invalidate_locked(db, row['id'], reason='stat_mismatch',
                                            details={'tier': tier, 'detail': why})
                    db.commit()  # quarentena duravel ANTES de recusar (rollback nao a apaga)
                    raise Refused('bytes changed since publish (size/inode/mtime); never treat index as proof')
            if mode == 'digest':
                with phase('verify'):
                    if not directory.is_dir() or directory.is_symlink() or not self.verify(directory, row['manifest']):
                        raise Refused('bytes absent/corrupt; never treat index as proof')
                if self.stat_verify:
                    # Baseline para os proximos pins (nao muda o veredito deste).
                    with phase('stat_snapshot'):
                        self._ensure_stats_locked(db, row['id'], tier, directory, row['manifest'])
            with phase('pin'):
                token = uuid.uuid4().hex
                db.execute('INSERT INTO pins VALUES(?,?)', (token, row['id']))
                db.execute('UPDATE generations SET atime=? WHERE id=?', (time.time_ns(), row['id']))
            self.last_verify = {'generation': row['id'], 'tier': tier, 'mode': mode}
        if audit_job is not None:
            self.audit.submit(*audit_job)  # hash completo: fora do flock
        return token, directory / FILES[0]

    def unpin(self, token, *, terminal_verified=False):
        if not terminal_verified:
            raise Refused('ambiguous restore retains durable pin')
        with self.lock() as db:
            db.execute('DELETE FROM pins WHERE token=?', (token,))

    def verify(self, directory, manifest):
        try:
            return self.manifest(directory) == manifest
        except FileNotFoundError:
            return False

    def is_private(self, db, gid):
        if db.execute('SELECT 1 FROM private_generations WHERE generation=?', (gid,)).fetchone():
            return True
        if not self.privacy:
            return False

        keys = [r[0] for r in db.execute('SELECT key FROM heads WHERE generation=?', (gid,)).fetchall()]
        if not keys:
            intent = db.execute('SELECT item_key FROM publish_intents WHERE generation=?', (gid,)).fetchone()
            if intent:
                keys.append(intent[0])

        for key in keys:
            if hasattr(self.privacy, 'contains') and (self.privacy.contains('session', key) or self.privacy.contains('key', key)):
                db.execute('INSERT OR IGNORE INTO private_generations VALUES (?)', (gid,))
                return True
            if hasattr(self.privacy, 'session') and key.startswith('sess-') and key.endswith('.bin'):
                sid = key[5:-4]
                if self.privacy.session(sid) or (hasattr(self.privacy, 'contains') and self.privacy.contains('session', sid)):
                    db.execute('INSERT OR IGNORE INTO private_generations VALUES (?)', (gid,))
                    return True
            m = re.search(r'-slot(\d+)\.bin$', key)
            if m:
                slot = int(m.group(1))
                if hasattr(self.privacy, 'marks'):
                    for kind, mark_key in self.privacy.marks:
                        if kind == 'slot':
                            _, _, s = mark_key.partition(':')
                            if s == '*' or str(slot) == s:
                                db.execute('INSERT OR IGNORE INTO private_generations VALUES (?)', (gid,))
                                return True

        has_op_refs = bool(db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='operation_refs'").fetchone())
        if has_op_refs:
            refs = db.execute("SELECT item_key, identity FROM operation_refs WHERE generation=?", (gid,)).fetchall()
            for r in refs:
                ident_str = r['identity'] if isinstance(r, sqlite3.Row) else r[1]
                if ident_str:
                    try:
                        ident = json.loads(ident_str)
                    except Exception:
                        ident = {}
                    slot = ident.get('slot')
                    if slot is not None and hasattr(self.privacy, 'marks'):
                        for kind, mark_key in self.privacy.marks:
                            if kind == 'slot':
                                _, _, s = mark_key.partition(':')
                                if s == '*' or str(slot) == s:
                                    db.execute('INSERT OR IGNORE INTO private_generations VALUES (?)', (gid,))
                                    return True

        return False

    def _demote_row_locked(self, db, row):
        gid = row['id']
        if self.is_private(db, gid):
            raise Refused('cannot demote private generation to cold')
        source, stage, final = self.path(self.hot, gid), self.path(self.cold, gid, True), self.path(self.cold, gid)
        db.execute("UPDATE generations SET state='copying' WHERE id=?", (gid,))
        db.commit()
        self.note_budget(db, reason='demote_intent', hot_used=None)
        self.fault('copy_intent')
        stage.mkdir()
        with phase('copy'):
            for name in json.loads(row['manifest']):
                shutil.copyfile(source / name, stage / name)
                self.fault('copy_' + name)
        with phase('verify'):
            if not self.verify(stage, row['manifest']):
                raise Refused('copy verification failed')
        self.fault('copy_fsynced')
        with phase('rename'):
            os.rename(stage, final)
            syncdir(self.cold)
        self.fault('cold_renamed')
        db.execute("UPDATE generations SET state='cold' WHERE id=?", (gid,))
        db.commit()
        self.fault('cold_committed')
        shutil.rmtree(source)
        syncdir(self.hot)
        self.fault('hot_removed')
        return gid

    def _prefix_spared(self, db, row, now_ns):
        """Prefixo quente: head de chave com uso recente (o que a retomada vai querer).

        Analogo do ``spare_prefix_pages`` do fork (t1779/B8): a demotion corre do mais
        antigo para o mais novo e, sem isto, come exatamente o prefixo que a captura
        ia publicar. Aqui a unidade e a geracao-head de uma chave, nao a pagina.
        """
        if not self.prefix_protect:
            return False
        if not db.execute('SELECT 1 FROM heads WHERE generation=?', (row['id'],)).fetchone():
            return False
        age_s = (now_ns - int(row['atime'] or 0)) / 1e9
        return age_s <= float(self.prefix_spare_age_s)

    def demote_one(self, *, pressure=False):
        """LRU background job. Holds cross-process lock during copy, never main loop.

        No pin can race the copy. Cold originals remain for direct restores;
        no promotion/cold GC required by this policy.

        Com ``prefix_protect`` (t1780/P3) a selecao e em dois passos: o primeiro
        poupa o prefixo quente, o segundo (``pressure`` ou sem candidato) ignora a
        protecao para NAO quebrar a garantia de espaco - o mesmo desenho do fork.

        Com ``demote_outside_lock`` (t1782) a selecao+claim acontecem no flock (curto),
        a COPIA e o FSYNC rodam fora dele (``copy_lock``, so entre copiadores) e o
        commit no ledger e atomico. Consequencia medida: um pin de trio que NAO esta
        sendo demovido deixa de esperar a copia (2 246 ms -> ~50 ms na t1780).
        """
        claim = None
        with self.lock() as db:
            rows = db.execute("SELECT * FROM generations g WHERE state='hot' AND NOT EXISTS "
                             '(SELECT 1 FROM pins p WHERE p.generation=g.id) ORDER BY atime,id').fetchall()
            candidates = [r for r in rows if not self.is_private(db, r['id'])]
            if not candidates:
                return None
            now_ns = time.time_ns()
            row = None
            spared = []
            if self.prefix_protect and not pressure:
                spared = [r['id'] for r in candidates if self._prefix_spared(db, r, now_ns)]
                for r in candidates:
                    if r['id'] not in spared:
                        row = r
                        break
            if row is None:
                if spared and not pressure:
                    # 2o passo: espaco e contrato, o spare e otimizacao.
                    log.info('tier_prefix_spare_passthrough %s',
                             json.dumps({'spared': spared[:8], 'n_spared': len(spared),
                                         'reason': 'no unprotected candidate'}, sort_keys=True))
                    row = candidates[0]
                else:
                    row = candidates[0]
            if self.is_private(db, row['id']):
                raise Refused('cannot demote private generation to cold')
            if usage(self.cold) + row['used'] > self.cold_cap or shutil.disk_usage(self.cold).free < row['used'] + self.margin:
                raise Refused('cold capacity; never discard hot original')
            if not self.demote_outside_lock:
                return self._demote_row_locked(db, row)
            claim = self._claim_demotion_locked(db, row)
        if not claim:
            return None
        return self._copy_and_commit_demotion(claim)

    def _claim_demotion_locked(self, db, row):
        """Flock curto: revalida e marca 'copying' com intencao duravel. Devolve o claim."""
        gid = row['id']
        current = db.execute('SELECT * FROM generations WHERE id=?', (gid,)).fetchone()
        if not current or current['state'] != 'hot':
            return None
        if db.execute('SELECT 1 FROM pins WHERE generation=?', (gid,)).fetchone():
            return None
        db.execute("UPDATE generations SET state='copying' WHERE id=? AND state='hot'", (gid,))
        db.commit()  # intencao duravel ANTES de criar/copiar nada
        self.note_budget(db, reason='demote_intent')
        self.fault('copy_intent')
        return dict(current)

    def _copy_and_commit_demotion(self, claim):
        """Copia+fsync FORA do flock; commit atomico no ledger; origem quente por ultimo.

        Invariantes preservados (e provados em teste):
        * a origem quente so e removida DEPOIS do commit frio, e nunca com pin vivo;
        * um pin do mesmo trio durante a copia volta a geracao para 'hot' (rollback)
          em vez de puxar o tapete de quem esta lendo;
        * crash entre rename e commit e recuperado por ``recover`` (estado 'copying');
        * um pin de OUTRO trio nunca espera esta copia (o ledger esta livre).
        """
        gid, manifest = claim['id'], claim['manifest']
        source, stage, final = (self.path(self.hot, gid), self.path(self.cold, gid, True),
                               self.path(self.cold, gid))
        with self.copy_lock():
            if stage.exists():
                shutil.rmtree(stage)
                syncdir(self.cold)
            stage.mkdir()
            with phase('copy'):
                for name in json.loads(manifest):
                    shutil.copyfile(source / name, stage / name)
                    self.fault('copy_' + name)
            with phase('fsync_copy'):
                for name in json.loads(manifest):
                    with open(stage / name, 'rb') as f:
                        os.fsync(f.fileno())
            with phase('verify'):
                if not self.verify(stage, manifest):
                    with self.lock() as db:
                        db.execute("UPDATE generations SET state='hot' WHERE id=? AND state='copying'", (gid,))
                    shutil.rmtree(stage, ignore_errors=True)
                    syncdir(self.cold)
                    raise Refused('copy verification failed')
            self.fault('copy_fsynced')
            outcome = 'cold'
            with self.lock() as db:
                current = db.execute('SELECT state FROM generations WHERE id=?', (gid,)).fetchone()
                if not current or current['state'] != 'copying':
                    outcome = 'lost'
                elif db.execute('SELECT 1 FROM pins WHERE generation=?', (gid,)).fetchone():
                    # Restore vivo na origem quente: demotion desfaz, ninguem perde bytes.
                    db.execute("UPDATE generations SET state='hot' WHERE id=? AND state='copying'", (gid,))
                    outcome = 'rollback_pinned'
                else:
                    with phase('rename'):
                        os.rename(stage, final)
                        syncdir(self.cold)
                    self.fault('cold_renamed')
                    db.execute("UPDATE generations SET state='cold' WHERE id=? AND state='copying'", (gid,))
                    self._ensure_stats_locked(db, gid, 'cold', final, manifest)
            if outcome != 'cold':
                if stage.exists():
                    shutil.rmtree(stage, ignore_errors=True)
                    syncdir(self.cold)
                log.info('tier_demote_rollback %s',
                         json.dumps({'generation': gid, 'reason': outcome}, sort_keys=True))
                return None
            self.fault('cold_committed')
            shutil.rmtree(source)
            syncdir(self.hot)
            self.fault('hot_removed')
            return gid

    def expire_retention(self, now=None):
        """Demote hot objects older than hot_ttl_s to cold (or expire if private),
        and delete cold objects older than cold_ttl_s along with head/index.

        t1784 (divida da t1782): com ``demote_outside_lock`` a demotion de TTL usa o
        MESMO fluxo da demotion sob demanda - claim no flock (curto), copia+fsync fora
        dele (``copy_lock``) e commit atomico. O ``fault('copy_fsynced')`` de um trio
        de 1,4 GiB a 80% de fsync deixava de custar 26-33 s com o ledger travado para
        qualquer pin. Sem a flag o caminho e byte-identico ao da t1780/t1782.
        """
        now_ns = time.time_ns() if now is None else int(now * 1e9 if now < 1e12 else now)
        actions = {'demoted_hot': [], 'expired_hot_private': [], 'expired_cold': []}
        if not self.demote_outside_lock:
            with self.lock() as db:
                self._expire_hot_locked(db, now_ns, actions)
                self._expire_cold_locked(db, now_ns, actions)
            return actions
        claims = []
        with self.lock() as db:
            self._expire_hot_locked(db, now_ns, actions, claims=claims)
        for claim in claims:
            gid = self._copy_and_commit_demotion(claim)
            if gid:
                actions['demoted_hot'].append(gid)
        with self.lock() as db:
            self._expire_cold_locked(db, now_ns, actions)
        return actions

    def _expire_hot_locked(self, db, now_ns, actions, claims=None):
        """Passo 1: expira o privado quente e reclama (ou demove) o expirado."""
        has_op_refs = bool(db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='operation_refs'").fetchone())
        has_retired_keys = bool(db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='retired_keys'").fetchone())
        if not (self.hot_ttl_s and self.hot_ttl_s > 0):
            return
        hot_ttl_ns = int(self.hot_ttl_s * 1e9)
        query = """
            SELECT g.* FROM generations g
            WHERE g.state = 'hot'
              AND (? - g.atime) > ?
              AND NOT EXISTS (SELECT 1 FROM pins p WHERE p.generation = g.id)
        """
        candidates = db.execute(query, (now_ns, hot_ttl_ns)).fetchall()
        for r in candidates:
            gid = r['id']
            if has_op_refs:
                in_flight = db.execute(
                    "SELECT 1 FROM operation_refs WHERE generation=? AND phase NOT IN ('acked', 'aborted_epoch')",
                    (gid,)
                ).fetchone()
                if in_flight:
                    continue
                head_in_flight = db.execute(
                    "SELECT 1 FROM heads h JOIN operation_refs r ON r.item_key = h.key "
                    "WHERE h.generation=? AND r.phase NOT IN ('acked', 'aborted_epoch')",
                    (gid,)
                ).fetchone()
                if head_in_flight:
                    continue

            age_s = (now_ns - r['atime']) / 1e9
            if self.is_private(db, gid):
                keys = [k[0] for k in db.execute('SELECT key FROM heads WHERE generation=?', (gid,)).fetchall()]
                db.execute('DELETE FROM heads WHERE generation=?', (gid,))
                db.execute('DELETE FROM private_generations WHERE generation=?', (gid,))
                if has_retired_keys:
                    for k in keys:
                        db.execute('INSERT OR IGNORE INTO retired_keys VALUES (?)', (k,))
                source = self.path(self.hot, gid)
                if source.exists():
                    shutil.rmtree(source)
                    syncdir(self.hot)
                db.execute('DELETE FROM generations WHERE id=?', (gid,))
                audit = {
                    'action': 'expire_hot_private',
                    'generation': gid,
                    'keys': keys,
                    'age_s': age_s,
                    'reason': 'hot_ttl_expired_private'
                }
                db.execute('INSERT INTO tier_audit (ts, action, details) VALUES (?, ?, ?)',
                           (time.time_ns(), 'expire_hot_private', json.dumps(audit, sort_keys=True)))
                actions['expired_hot_private'].append(gid)
            else:
                if self.is_private(db, gid):
                    continue
                if usage(self.cold) + r['used'] > self.cold_cap or shutil.disk_usage(self.cold).free < r['used'] + self.margin:
                    continue
                if claims is None:
                    self._demote_row_locked(db, r)
                    actions['demoted_hot'].append(gid)
                else:
                    claim = self._claim_demotion_locked(db, r)
                    if claim:
                        claims.append(claim)

    def _expire_cold_locked(self, db, now_ns, actions):
        """Passo 2: apaga o frio expirado (bytes frios, sem copia)."""
        has_op_refs = bool(db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='operation_refs'").fetchone())
        has_retired_keys = bool(db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='retired_keys'").fetchone())
        if not (self.cold_ttl_s and self.cold_ttl_s > 0):
            return
        cold_ttl_ns = int(self.cold_ttl_s * 1e9)
        query = """
            SELECT g.* FROM generations g
            WHERE g.state = 'cold'
              AND (? - g.atime) > ?
              AND NOT EXISTS (SELECT 1 FROM pins p WHERE p.generation = g.id)
        """
        candidates = db.execute(query, (now_ns, cold_ttl_ns)).fetchall()
        for r in candidates:
            gid = r['id']
            if has_op_refs:
                in_flight = db.execute(
                    "SELECT 1 FROM operation_refs WHERE generation=? AND phase NOT IN ('acked', 'aborted_epoch')",
                    (gid,)
                ).fetchone()
                if in_flight:
                    continue
                head_in_flight = db.execute(
                    "SELECT 1 FROM heads h JOIN operation_refs r ON r.item_key = h.key "
                    "WHERE h.generation=? AND r.phase NOT IN ('acked', 'aborted_epoch')",
                    (gid,)
                ).fetchone()
                if head_in_flight:
                    continue

            age_s = (now_ns - r['atime']) / 1e9
            keys = [k[0] for k in db.execute('SELECT key FROM heads WHERE generation=?', (gid,)).fetchall()]
            db.execute('DELETE FROM heads WHERE generation=?', (gid,))
            db.execute("UPDATE generations SET state='deleting' WHERE id=?", (gid,))
            db.commit()
            if has_retired_keys:
                for k in keys:
                    db.execute('INSERT OR IGNORE INTO retired_keys VALUES (?)', (k,))
            cold_dir = self.path(self.cold, gid)
            if cold_dir.exists():
                shutil.rmtree(cold_dir)
                syncdir(self.cold)
            db.execute('DELETE FROM generations WHERE id=?', (gid,))
            audit = {
                'action': 'expire_cold',
                'generation': gid,
                'keys': keys,
                'age_s': age_s,
                'reason': 'cold_ttl_expired'
            }
            db.execute('INSERT INTO tier_audit (ts, action, details) VALUES (?, ?, ?)',
                       (time.time_ns(), 'expire_cold', json.dumps(audit, sort_keys=True)))
            actions['expired_cold'].append(gid)

    def expire_ttl(self, now=None):
        return self.expire_retention(now=now)

    async def demote_async(self):
        return await asyncio.to_thread(self.demote_one)

    def recover(self):
        """Restart before readiness. No PID/TTL release of writer reservations/pins.

        Copying is wholly owned by this store; saving may be a remote engine and
        needs exact slot-operation reconciliation. Publishing already has a
        verified-terminal publication intent, so replay its exact logical head.
        """
        issues = []
        with self.lock() as db:
            rows = db.execute('SELECT * FROM generations').fetchall()
            for row in rows:
                gid, state = row['id'], row['state']
                source, stage, final = self.path(self.hot, gid), self.path(self.cold, gid, True), self.path(self.cold, gid)
                if state == 'copying':
                    if final.exists() and self.verify(final, row['manifest']):
                        db.execute("UPDATE generations SET state='cold' WHERE id=?", (gid,))
                        self._ensure_stats_locked(db, gid, 'cold', final, row['manifest'])
                        db.commit()  # commit destination BEFORE removing original
                        if source.exists():
                            shutil.rmtree(source)
                            syncdir(self.hot)
                    elif source.exists() and self.verify(source, row['manifest']):
                        if final.exists():
                            issues.append((gid, 'invalid final; manual quarantine'))
                            continue
                        if stage.exists():
                            shutil.rmtree(stage)
                            syncdir(self.cold)
                        db.execute("UPDATE generations SET state='hot' WHERE id=?", (gid,))
                        self._ensure_stats_locked(db, gid, 'hot', source, row['manifest'])
                    else:
                        issues.append((gid, 'neither verified copy; HOLD'))
                elif state == 'cold':
                    if not final.exists() or not self.verify(final, row['manifest']):
                        issues.append((gid, 'cold missing/corrupt; HOLD'))
                    else:
                        self._ensure_stats_locked(db, gid, 'cold', final, row['manifest'])
                        if source.exists():
                            shutil.rmtree(source)
                            syncdir(self.hot)
                elif state == 'publishing':
                    intent = db.execute('SELECT item_key FROM publish_intents WHERE generation=?', (gid,)).fetchone()
                    hot_stage = self.path(self.hot, gid, True)
                    if not intent:
                        issues.append((gid, 'missing publish intent; HOLD'))
                    elif source.exists() and self.verify(source, row['manifest']):
                        db.execute('INSERT OR REPLACE INTO heads VALUES(?,?)', (intent[0], gid))
                        db.execute("UPDATE generations SET state='hot',reserved=0 WHERE id=?", (gid,))
                        db.execute('DELETE FROM publish_intents WHERE generation=?', (gid,))
                        self._ensure_stats_locked(db, gid, 'hot', source, row['manifest'])
                    elif hot_stage.exists() and self.verify(hot_stage, row['manifest']):
                        os.rename(hot_stage, source)
                        syncdir(self.hot)
                        db.execute('INSERT OR REPLACE INTO heads VALUES(?,?)', (intent[0], gid))
                        db.execute("UPDATE generations SET state='hot',reserved=0 WHERE id=?", (gid,))
                        db.execute('DELETE FROM publish_intents WHERE generation=?', (gid,))
                        self._ensure_stats_locked(db, gid, 'hot', source, row['manifest'])
                    else:
                        issues.append((gid, 'publication bytes missing/corrupt; HOLD'))
                elif state == 'importing':
                    import_stage = self.path(self.cold, gid, True)
                    if not final.exists() and import_stage.exists() and self.verify(import_stage, row['manifest']):
                        os.rename(import_stage, final)
                        syncdir(self.cold)
                    if final.exists() and self.verify(final, row['manifest']):
                        imported = db.execute('SELECT source FROM legacy_imports WHERE generation=?', (gid,)).fetchone()
                        if not imported:
                            issues.append((gid, 'import evidence missing; HOLD'))
                            continue
                        key = Path(imported[0]).name
                        old = db.execute('SELECT g.manifest FROM heads h JOIN generations g ON g.id=h.generation WHERE h.key=?', (key,)).fetchone()
                        if old and old[0] != row['manifest']:
                            issues.append((gid, 'ambiguous imported logical name; HOLD'))
                            continue
                        db.execute('INSERT OR REPLACE INTO heads VALUES(?,?)', (key, gid))
                        db.execute("UPDATE generations SET state='cold' WHERE id=?", (gid,))
                        self._ensure_stats_locked(db, gid, 'cold', final, row['manifest'])
                    else:
                        issues.append((gid, 'interrupted import; original retained; HOLD'))
                elif state == 'saving':
                    issues.append((gid, state + '; exact engine/caller reconciliation required'))
                elif state == 'hot' and not source.exists():
                    issues.append((gid, 'tmpfs lost; prefill required, preserve index evidence'))
        return issues

    def stats(self):
        with self.lock() as db:
            hot_used = usage(self.hot)
            inflight = self.inflight_locked(db)
            budget = self.budget_locked(db, hot_used=hot_used, reason='stats')
            return {'hot_bytes': hot_used, 'cold_bytes': usage(self.cold),
                    'reserved_bytes': db.execute('SELECT coalesce(sum(reserved),0) FROM generations').fetchone()[0],
                    'pins': db.execute('SELECT count(*) FROM pins').fetchone()[0],
                    'inflight_bytes': inflight,
                    'corrupt_generations': db.execute('SELECT count(*) FROM corrupt_generations').fetchone()[0],
                    'audit': dict(self.audit.counts) if self.audit is not None else None,
                    'prefetch': self.prefetch_stats(),
                    'budget': budget,
                    'states': dict(db.execute('SELECT state,count(*) FROM generations GROUP BY state'))}
