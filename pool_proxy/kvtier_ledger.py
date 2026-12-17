"""Draft D2 bridge: exact slot-operation identity -> durable tier reference.

No time-based release, no flat-path compatibility illusion. Callers must use
execute_tier, and migrate their metadata/cleanup/transport before activation.
"""
import json
import os
import sqlite3
import time
from contextlib import closing

from .kvtier_adapter import TierAdapter
from .kvtier_phase import PhaseRecorder, phase
from .kvtiers import Refused, HotBudgetRefused
from .slotops import persisted_operation_identity, validate_terminal_envelope


class LedgerTierAdapter(TierAdapter):
    def __init__(self, store, worker=None, max_save_bytes=4 * 1024**3, phase_log=True,
                 phase_samples=400):
        super().__init__(store, worker)
        self.max_save_bytes = max_save_bytes
        # t1780/P5: anel de amostras de fase (alimenta /stats e a linha estruturada).
        self.phases = PhaseRecorder(capacity=phase_samples, emit_log=phase_log)
        # t1782: a auditoria assincrona do sha256 reporta no MESMO anel de fases.
        if hasattr(store, 'attach_recorder'):
            store.attach_recorder(self.phases)
        with store.lock() as db:
            db.execute('CREATE TABLE IF NOT EXISTS retired_keys (item_key TEXT PRIMARY KEY)')
            db.execute('''CREATE TABLE IF NOT EXISTS operation_refs (
                ref TEXT PRIMARY KEY, kind TEXT NOT NULL, item_key TEXT NOT NULL,
                generation TEXT, pin TEXT, identity TEXT, terminal TEXT,
                phase TEXT NOT NULL)''')

    def require_contract(self, capability):
        return self.contract_bound(capability, self.store.hot, self.store.cold)

    @staticmethod
    def contract_bound(capability, hot, cold):
        """Validate per engine; never weaken the writer gate for legacy peers."""
        contract = capability.get('save_budget_v1') or {}
        bound = contract.get('upper_bound_bytes')
        if contract.get('enforced') is not True or type(bound) is not int or bound <= 0:
            raise Refused('save_budget_v1 engine-enforced bound required')
        # Proposed namespace handshake, NOT a claim about existing C++ support.
        namespace = capability.get('snapshot_namespace_v1') or {}
        roots = [str(hot), str(cold)]
        if (namespace.get('enforced') is not True or namespace.get('symlinks') is not False
                or namespace.get('save_roots') != roots or namespace.get('restore_roots') != roots
                or namespace.get('layout') != '<root>/<generation>/state.bin'):
            raise Refused('engine allowlisted tier roots required')
        return bound

    def reserve_operation(self, key, capability, action, is_private=False):
        bound = min(self.require_contract(capability), self.max_save_bytes)
        if type(bound) is not int or bound <= 0:
            raise Refused('positive requested save budget required')
        if action == 'save':
            # Engine counts logical bytes; store accounts filesystem allocation.
            # Reserve up to one extra allocation block for each trio member.
            block = max(4096, os.statvfs(self.store.hot).f_frsize)
            requested = bound + 3 * block
            deadline = time.monotonic() + 30
            # Runs in the slot-operation worker, never the event loop. Do not
            # cancel an in-flight durable copy: deadline bounds new attempts,
            # not filesystem syscall latency. No engine save exists yet.
            for attempt in range(9):
                try:
                    with phase('admission'):
                        gid, path = self.store.reserve(requested, enforced=True, is_private=is_private)
                    break
                except HotBudgetRefused:
                    if (attempt == 8 or time.monotonic() >= deadline
                            or requested > self.store.cap):
                        raise
                    # t1780/P1: com a flag, 'settla' a copia em voo ANTES de
                    # demover mais - o modo de falha medido no fork foi pedir
                    # demotion extra por ver menos espaco livre do que veria.
                    if getattr(self.store, 'inflight_accounting', False):
                        shortfall, inflight = self.store.demand_shortfall(requested)
                        if inflight and not shortfall:
                            self.store.settle_inflight(min(2.0, max(0.0, deadline - time.monotonic())))
                            continue
                    if self.store.demote_one() is None:
                        raise
                    if time.monotonic() >= deadline:
                        raise Refused('hot admission deadline; preserve dirty KV')
            ref, pin, filename = gid, None, path / 'state.bin'
        elif action == 'restore':
            with phase('admission'):
                pin, filename = self.store.pin(key)
            ref, gid = pin, filename.parent.name
        else:
            raise Refused('tier bridge only supports save/restore')
        with self.store.lock() as db:
            db.execute('INSERT INTO operation_refs VALUES(?,?,?,?,?,?,?,?)',
                       (ref, action, key, gid, pin, None, None, 'reserved'))
        # A crash before this INSERT leaks a reservation/pin, intentionally HOLD.
        return {'version': 1, 'ref': ref, 'key': key, 'action': action,
                'filename': str(filename), 'max_save_bytes': bound, 'is_private': is_private}

    def bind(self, client, op_id, descriptor):
        with client._db() as db:
            row = db.execute('SELECT * FROM operations WHERE op_id=?', (op_id,)).fetchone()
        identity = persisted_operation_identity(
            row, owner=client.owner, engine_id=client.engine_id,
            engine_owner=client.engine_owner, endpoint=client.endpoint, model=client.model)
        if (not identity or identity['action'] != descriptor['action']
                or identity['filename'] != descriptor['filename']):
            raise Refused('tier operation identity mismatch')
        with self.store.lock() as db:
            row = db.execute('SELECT * FROM operation_refs WHERE ref=?', (descriptor['ref'],)).fetchone()
            if not row or row['kind'] != identity['action'] or row['item_key'] != descriptor['key']:
                raise Refused('tier reference missing/mismatched')
            encoded = json.dumps(identity, sort_keys=True)
            if row['identity'] not in (None, encoded):
                raise Refused('tier reference belongs to another operation')
            db.execute("UPDATE operation_refs SET identity=?,phase='bound' WHERE ref=? AND phase='reserved'",
                       (encoded, descriptor['ref']))

    def abort_epoch(self, descriptor, identity, evidence):
        """Local retirement after authenticated process replacement; never ACK."""
        if identity['engine_epoch'] == evidence['current_epoch']:
            raise Refused('cannot abort current epoch')
        with self.store.lock() as db:
            row = db.execute('SELECT * FROM operation_refs WHERE ref=?', (descriptor['ref'],)).fetchone()
            if (not row or row['identity'] != json.dumps(identity, sort_keys=True)
                    or row['kind'] != descriptor['action'] or row['item_key'] != descriptor['key']
                    or identity['filename'] != descriptor['filename']):
                raise Refused('epoch retirement identity mismatch')
            if row['phase'] == 'aborted_epoch':
                return
            if row['kind'] == 'save':
                gid = row['generation']
                generation = db.execute('SELECT state FROM generations WHERE id=?', (gid,)).fetchone()
                if generation and generation[0] == 'saving':
                    if db.execute('SELECT 1 FROM heads WHERE generation=?', (gid,)).fetchone():
                        raise Refused('saving generation has published head')
                    stage = self.store.path(self.store.hot, gid, True)
                    if stage.exists():
                        import shutil
                        shutil.rmtree(stage)
                        from .kvtiers import syncdir
                        syncdir(self.store.hot)
                    db.execute('DELETE FROM publish_intents WHERE generation=?', (gid,))
                    db.execute('DELETE FROM generations WHERE id=?', (gid,))
            if row['pin']:
                db.execute('DELETE FROM pins WHERE token=?', (row['pin'],))
            db.execute("UPDATE operation_refs SET phase='aborted_epoch',terminal=? WHERE ref=?",
                       (json.dumps(evidence, sort_keys=True), descriptor['ref']))

    def publish_terminal(self, descriptor, terminal, metadata=None):
        with self.store.lock() as db:
            row = db.execute('SELECT * FROM operation_refs WHERE ref=?', (descriptor['ref'],)).fetchone()
            if not row or not row['identity']:
                raise Refused('unbound tier terminal')
            identity = json.loads(row['identity'])
            if (row['item_key'] != descriptor['key'] or row['kind'] != descriptor['action']
                    or identity['filename'] != descriptor['filename']
                    or not validate_terminal_envelope(terminal, **{k: identity[k] for k in
                        ('op_id', 'engine_id', 'engine_epoch', 'owner', 'owner_seq', 'action', 'slot', 'filename')})):
                raise Refused('tier terminal identity mismatch')
            encoded = json.dumps(terminal, sort_keys=True)
            if row['terminal'] not in (None, encoded):
                raise Refused('conflicting tier terminal evidence')
            db.execute('UPDATE operation_refs SET terminal=? WHERE ref=?', (encoded, descriptor['ref']))
            gid, pin, phase = row['generation'], row['pin'], row['phase']
        if phase in ('published', 'acked'):
            return  # idempotent replay after publication or ACK crash
        if terminal['status'] != 'completed':
            # Exact terminal failure proves there is no remaining remote writer.
            # Retire only this private reservation, never a prior published head.
            with self.store.lock() as db:
                if gid and descriptor['action'] == 'save':
                    stage = self.store.path(self.store.hot, gid, True)
                    if stage.exists():
                        import shutil
                        shutil.rmtree(stage)
                        from .kvtiers import syncdir
                        syncdir(self.store.hot)
                    db.execute("DELETE FROM generations WHERE id=? AND state='saving'", (gid,))
                if pin:
                    db.execute('DELETE FROM pins WHERE token=?', (pin,))
                db.execute("UPDATE operation_refs SET phase='published' WHERE ref=?", (descriptor['ref'],))
            return
        if descriptor['action'] == 'save':
            result = terminal.get('result') or {}
            if type(result.get('n_written')) is not int or result['n_written'] <= 0:
                raise Refused('invalid save byte count')
            is_priv = bool(descriptor.get('is_private') or (metadata and metadata.get('is_private')))
            with self.store.lock() as db:
                generation = db.execute('SELECT * FROM generations WHERE id=?', (gid,)).fetchone()
                head = db.execute('SELECT generation FROM heads WHERE key=?', (descriptor['key'],)).fetchone()
            if generation['state'] == 'saving':
                self.store.publish(gid, descriptor['key'], terminal_verified=True,
                    max_logical_bytes=descriptor['max_save_bytes'], total_save_bytes=result.get('total_save_bytes'),
                    main_save_bytes=result['n_written'], is_private=is_priv)
            elif (generation['state'] not in ('hot', 'cold') or not head or head[0] != gid
                  or not self.store.verify(self.store.path(
                      self.store.hot if generation['state'] == 'hot' else self.store.cold, gid), generation['manifest'])):
                raise Refused('recover exact publication intent before ACK')
        else:
            if type((terminal.get('result') or {}).get('n_restored')) is not int:
                raise Refused('invalid restore terminal')
            self.store.unpin(pin, terminal_verified=True)
        with self.store.lock() as db:
            db.execute("UPDATE operation_refs SET phase='published' WHERE ref=?", (descriptor['ref'],))
            db.execute('DELETE FROM retired_keys WHERE item_key=?', (descriptor['key'],))
        if self.worker:
            self.worker.request()

    def acknowledge(self, descriptor):
        with self.store.lock() as db:
            row = db.execute('SELECT phase FROM operation_refs WHERE ref=?', (descriptor['ref'],)).fetchone()
            if not row or row[0] not in ('published', 'acked'):
                raise Refused('ACK before tier publication')
            db.execute("UPDATE operation_refs SET phase='acked' WHERE ref=?", (descriptor['ref'],))
        if self.worker:
            self.worker.request()

    def owns(self, key):
        """True for tier heads or tombstones, never for unimported legacy files."""
        with closing(sqlite3.connect((self.store.cold / 'index.sqlite3').as_uri() + '?mode=ro', uri=True, timeout=.05)) as db:
            return bool(db.execute('SELECT 1 FROM heads WHERE key=? UNION ALL SELECT 1 FROM retired_keys WHERE item_key=?', (key, key)).fetchone())

    def lookup(self, key):
        """Resolve a logical name under the same lock as the authoritative head.

        For actual engine reads use reserve_operation(restore), which pins before
        returning a path. This method is for existence/size/transport validation.
        """
        # Metadata readers must not wait on the demoter's multi-GiB copy flock.
        # Read-only snapshots wait at most 50ms for a short SQLite commit,
        # never on the demoter's copy flock; persistent ambiguity raises.
        with closing(sqlite3.connect((self.store.cold / 'index.sqlite3').as_uri() + '?mode=ro', uri=True, timeout=.05)) as db:
            db.row_factory = sqlite3.Row
            row = db.execute('SELECT g.* FROM heads h JOIN generations g ON g.id=h.generation WHERE h.key=?', (key,)).fetchone()
            if not row:
                if db.execute('SELECT 1 FROM retired_keys WHERE item_key=?', (key,)).fetchone():
                    return None
                raise Refused('snapshot not imported/indexed: ' + key)
            if row['state'] not in ('hot', 'cold', 'copying'):
                raise Refused('snapshot transition requires recovery')
            if db.execute('SELECT 1 FROM corrupt_generations WHERE generation=?', (row['id'],)).fetchone():
                # t1782: auditoria de conteudo invalidou a entrada; nao anuncia bytes.
                raise Refused('snapshot quarantined by content audit: ' + key)
            root = self.store.cold if row['state'] == 'cold' else self.store.hot
            path = self.store.path(root, row['id']) / 'state.bin'
            if not path.is_file() and row['state'] in ('hot', 'copying'):
                path = self.store.path(self.store.cold, row['id']) / 'state.bin'
            if not path.is_file() or path.is_symlink():
                raise Refused('snapshot bytes absent; retain index evidence')
            return {'path': path, 'size': row['used'], 'generation': row['id'],
                    'manifest': row['manifest'],
                    'main_size': json.loads(row['manifest'])['state.bin'][0]}

    def missing(self, key):
        return self.lookup(key) is None

    # -------------------------------------------------------------- t1784/P2
    @property
    def prefetch_enabled(self):
        return getattr(self.store, 'prefetch', None) is not None

    def prefetch(self, key, *, wait=0.0):
        """Agenda a leitura antecipada do trio do head ``key`` (page cache/tmpfs).

        Devolve o job (ou None). Nao muda o caminho que a engine le; e o restore quem
        continua aplicando o mesmo arquivo. ``wait`` limita a espera em segundos (0 =
        nao espera). Nunca levanta: se o head nao resolve, nao ha o que pre-buscar.
        """
        if not self.prefetch_enabled:
            return None
        try:
            job = self.store.prefetch_trio(key)
        except Exception:
            return None
        if job is not None and wait:
            self.store.wait_prefetch(job, wait)
        return job

    def busy(self, key):
        with closing(sqlite3.connect((self.store.cold / 'index.sqlite3').as_uri() + '?mode=ro', uri=True, timeout=.05)) as db:
            return bool(db.execute("SELECT 1 FROM operation_refs WHERE item_key=? AND phase NOT IN ('acked','aborted_epoch')", (key,)).fetchone())

    def hold(self, op_id, token):
        with self.store.lock() as db:
            rows = db.execute('SELECT generation,identity FROM operation_refs WHERE identity IS NOT NULL').fetchall()
            row = next((row for row in rows if json.loads(row['identity'])['op_id'] == op_id), None)
            if not row:
                raise Refused('caller hold has no tier operation reference')
            db.execute('INSERT OR IGNORE INTO pins VALUES(?,?)', ('caller:' + token, row['generation']))

    def release_hold(self, token):
        with self.store.lock() as db:
            db.execute('DELETE FROM pins WHERE token=?', ('caller:' + token,))
        if self.worker:
            self.worker.request()

    def retire(self, key, *, wait=False):
        try:
            return self._retire(key, wait=wait)
        except (BlockingIOError, sqlite3.OperationalError):
            return False  # preserve reference, retry outside an active copy

    def _retire(self, key, *, wait=False):
        """Remove a logical head only after its caller index was retired.

        Never scan/delete unknown files. Pins and non-ACKed operations prevent
        retirement. Physical collection is journalled separately and replayable.
        """
        with self.store.lock(nonblocking=not wait) as db:
            if db.execute("SELECT 1 FROM operation_refs WHERE item_key=? AND phase NOT IN ('acked','aborted_epoch')", (key,)).fetchone():
                return False
            row = db.execute('SELECT generation FROM heads WHERE key=?', (key,)).fetchone()
            if row and db.execute('SELECT 1 FROM pins WHERE generation=?', (row[0],)).fetchone():
                return False
            if not row and not db.execute('SELECT 1 FROM retired_keys WHERE item_key=?', (key,)).fetchone():
                return False  # unknown legacy bytes are not disposable
            db.execute('DELETE FROM heads WHERE key=?', (key,))
            db.execute('INSERT OR IGNORE INTO retired_keys VALUES(?)', (key,))
        return True

    def reconcile(self):
        """Release stale saving reservations and reconcile ledger references."""
        return self.store.reconcile()

    def expire_retention(self, now=None):
        """Demote expired hot generations and delete expired cold generations."""
        return self.store.expire_retention(now=now)

    def expire_ttl(self, now=None):
        return self.store.expire_ttl(now=now)

    def collect(self):
        """Collect only durable unheaded, unpinned generations, never originals."""
        import shutil
        from .kvtiers import syncdir
        with self.store.lock() as db:
            rows = db.execute("SELECT * FROM generations g WHERE state IN ('hot','cold','deleting') "
                              "AND NOT EXISTS(SELECT 1 FROM heads h WHERE h.generation=g.id) "
                              "AND NOT EXISTS(SELECT 1 FROM pins p WHERE p.generation=g.id) "
                              "AND NOT EXISTS(SELECT 1 FROM operation_refs r WHERE r.generation=g.id AND r.phase NOT IN ('acked','aborted_epoch'))").fetchall()
            for row in rows:
                db.execute("UPDATE generations SET state='deleting' WHERE id=?", (row['id'],))
                db.commit()
                for root in (self.store.hot, self.store.cold):
                    directory = self.store.path(root, row['id'])
                    if directory.exists():
                        if directory.is_symlink():
                            raise Refused('symlink during owned generation GC')
                        shutil.rmtree(directory)
                        syncdir(root)
                db.execute('DELETE FROM generations WHERE id=?', (row['id'],))
                db.commit()

    def _isolated_refs_locked(self, db, isolated_identities):
        isolated_set = {
            (eid, owner, endpoint.rstrip('/'))
            for eid, owner, endpoint in (isolated_identities or ())
            if eid and owner and endpoint
        }
        isolated_refs = set()
        isolated_generations = set()
        isolated_pins = set()
        unisolated_unresolved = 0
        rows = db.execute(
            "SELECT ref, generation, pin, identity FROM operation_refs WHERE phase NOT IN ('acked','aborted_epoch')"
        ).fetchall()
        for row in rows:
            matched = False
            if isolated_set and row['identity']:
                try:
                    ident = json.loads(row['identity'])
                except (TypeError, ValueError):
                    ident = None
                if isinstance(ident, dict):
                    key = (
                        ident.get('engine_id') or '',
                        ident.get('owner') or '',
                        (ident.get('endpoint') or '').rstrip('/'),
                    )
                    if key in isolated_set:
                        matched = True
            if matched:
                isolated_refs.add(row['ref'])
                if row['generation']:
                    isolated_generations.add(row['generation'])
                if row['pin']:
                    isolated_pins.add(row['pin'])
            else:
                unisolated_unresolved += 1
        return isolated_refs, isolated_generations, isolated_pins, unisolated_unresolved

    def filter_unisolated_issues(self, issues, isolated_identities=None):
        """Drop only `saving` recover issues owned by quarantined isolated backends."""
        if not issues or not isolated_identities:
            return list(issues or ())
        with self.store.lock() as db:
            _refs, isolated_gens, _pins, _unisolated = self._isolated_refs_locked(
                db, isolated_identities
            )
        return [
            (gid, msg)
            for gid, msg in issues
            if not (msg == 'saving; exact engine/caller reconciliation required' and gid in isolated_gens)
        ]

    def readiness(self, isolated_identities=None):
        with self.store.lock() as db:
            _refs, isolated_gens, isolated_pins, unisolated_unresolved = self._isolated_refs_locked(
                db, isolated_identities
            )
            reserved_rows = db.execute('SELECT id, reserved FROM generations WHERE reserved != 0').fetchall()
            unisolated_reserved = sum(
                row['reserved'] for row in reserved_rows if row['id'] not in isolated_gens
            )
            pin_rows = db.execute('SELECT token FROM pins').fetchall()
            unisolated_pins = sum(
                1 for row in pin_rows if row['token'] not in isolated_pins
            )
            unstable_rows = db.execute("SELECT id, state FROM generations WHERE state NOT IN ('hot','cold')").fetchall()
            unisolated_unstable = any(
                row['state'] != 'saving' or row['id'] not in isolated_gens
                for row in unstable_rows
            )
        stats = self.store.stats()
        ready = not (unisolated_unresolved or unisolated_reserved or unisolated_pins or unisolated_unstable)
        return ready, {
            **stats,
            'unresolved_operations': unisolated_unresolved,
            'quarantined_generations': len(isolated_gens),
            'quarantined_pins': len(isolated_pins),
        }

    def prometheus(self):
        ready, stats = self.readiness()
        values = {k: stats[k] for k in ('hot_bytes', 'cold_bytes', 'reserved_bytes', 'pins', 'unresolved_operations')}
        values['ready'] = int(ready)
        text = ''.join(f'pool_kv_tier_{key} {value}\n' for key, value in values.items())
        budget = getattr(self.store, 'last_budget', None)
        if budget:
            for key in ('skeleton_pinned', 'evidence_inflight', 'recent_hot', 'free'):
                text += f'pool_kv_tier_budget_{key} {budget.get(key, 0)}\n'
            text += f"pool_kv_tier_budget_identity_ok {int(bool(budget.get('identity_ok')))}\n"
        text += f"pool_kv_tier_inflight_bytes {stats.get('inflight_bytes', 0)}\n"
        text += f"pool_kv_tier_inflight_accounting {int(bool(getattr(self.store, 'inflight_accounting', False)))}\n"
        text += f"pool_kv_tier_prefix_protect {int(bool(getattr(self.store, 'prefix_protect', False)))}\n"
        text += f"pool_kv_tier_stat_verify {int(bool(getattr(self.store, 'stat_verify', False)))}\n"
        text += f"pool_kv_tier_demote_outside_lock {int(bool(getattr(self.store, 'demote_outside_lock', False)))}\n"
        text += f"pool_kv_tier_corrupt_generations {int(stats.get('corrupt_generations', 0))}\n"
        audit = stats.get('audit') or {}
        for name in ('queued', 'ok', 'mismatch', 'skipped', 'error', 'dropped',
                     'retried', 'swept'):
            text += f'pool_kv_tier_audit_{name} {int(audit.get(name, 0))}\n'
        prefetch = stats.get('prefetch') or {}
        text += f'pool_kv_tier_prefetch_enabled {int(self.prefetch_enabled)}\n'
        if prefetch:
            counts = prefetch.get('counts') or {}
            for name in ('queued', 'ok', 'absent', 'error', 'cancelled', 'dropped',
                         'too_big', 'reused'):
                text += f'pool_kv_tier_prefetch_{name} {int(counts.get(name, 0))}\n'
            recent = prefetch.get('recent') or []
            if recent:
                text += f"pool_kv_tier_prefetch_bytes {int(recent[-1].get('bytes', 0))}\n"
                text += f"pool_kv_tier_prefetch_ms {float(recent[-1].get('ms', 0.0))}\n"
        summary = self.phases.summary()
        for action, phases in summary.items():
            for name, agg in phases.items():
                text += f'pool_kv_tier_phase_ms{{action="{action}",phase="{name}"}} {agg["p95"]}\n'
        return text

    def phase_stats(self, recent=20):
        """Agregado para o ``/stats``: so numeros, nunca chave de sessao."""
        budget = getattr(self.store, 'last_budget', None)
        if budget is None:
            budget = self.store.budget(reason='stats')
        return {'summary': self.phases.summary(), 'recent': self.phases.recent(recent),
                'budget': budget,
                'audit': {'counts': dict(self.store.audit.counts) if getattr(self.store, 'audit', None) else None,
                          'recent': list(self.store.audit.recent)[-recent:] if getattr(self.store, 'audit', None) else [],
                          'pending': len(getattr(self.store.audit, 'pending', {})) if getattr(self.store, 'audit', None) else 0},
                'prefetch': self.store.prefetch_stats(),
                'corrupt_generations': int(self.store.stats().get('corrupt_generations', 0)),
                'flags': {'inflight_accounting': bool(getattr(self.store, 'inflight_accounting', False)),
                          'prefix_protect': bool(getattr(self.store, 'prefix_protect', False)),
                          'prefix_spare_age_s': getattr(self.store, 'prefix_spare_age_s', None),
                          'stat_verify': bool(getattr(self.store, 'stat_verify', False)),
                          'demote_outside_lock': bool(getattr(self.store, 'demote_outside_lock', False)),
                          'prefetch': bool(getattr(self.store, 'prefetch', None) is not None),
                          'prefetch_mode': getattr(getattr(self.store, 'prefetch', None), 'mode', None)}}
