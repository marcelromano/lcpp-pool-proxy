"""Snapshot files are ephemeral; SQLite indices are not proof that bytes survived.

Only proven ENOENT retires an index. Unreadable files/ledgers are not absence,
and unacknowledged operations/caller holds keep their resources protected.
"""
from contextlib import closing
import json
import logging
from pathlib import Path
import sqlite3

log = logging.getLogger('pool_proxy.snapshots')
ACTIVE = ('pending', 'completed', 'failed', 'cancelled_before_start', 'published', 'ack_pending')


def missing_snapshot(filename, directories, tiers=None):
    if tiers and tiers.owns(filename):
        return tiers.missing(filename)
    roots = [Path(d) for d in directories if d]
    if not roots:
        return False  # no local namespace evidence; preserve existing remote behavior
    if not filename or Path(filename).name != filename:
        raise ValueError('invalid snapshot basename')
    for root in roots:
        try:
            (root / filename).stat()
            return False
        except FileNotFoundError:
            pass
    return True


def prune_missing_indexes(ledger_roots, snapshot_roots, tiers=None):
    if not any(snapshot_roots):
        return []
    paths = {p.resolve() for root in ledger_roots if Path(root).is_dir()
             for p in Path(root).glob('*.sqlite3')}
    protected = set()
    tables_by_path = {}
    for path in paths:
        with closing(sqlite3.connect(path, timeout=5)) as db:
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            tables_by_path[path] = tables
            if 'operations' in tables:
                placeholders = ','.join('?' for _ in ACTIVE)
                protected.update(r[0] for r in db.execute(
                    f'SELECT filename FROM operations WHERE state IN ({placeholders})', ACTIVE) if r[0])
            if 'caller_ack_hold_refs' in tables:
                for (identity,) in db.execute('SELECT identity FROM caller_ack_hold_refs'):
                    protected.add(json.loads(identity)['filename'])
    retired = []
    for path in sorted(paths):
        if 'snapshot_index' not in tables_by_path[path]:
            continue
        with closing(sqlite3.connect(path, timeout=5, isolation_level='IMMEDIATE')) as db:
            with db:
                rows = db.execute('SELECT owner,kind,item_key,metadata FROM snapshot_index').fetchall()
                for owner, kind, key, payload in rows:
                    if kind not in ('session', 'mode'):
                        continue
                    metadata = json.loads(payload)
                    filename = metadata.get('file') or metadata.get('filename')
                    if filename in protected or not missing_snapshot(filename, snapshot_roots, tiers):
                        continue
                    # Compare exact metadata: never delete a newer replacement.
                    deleted = db.execute('DELETE FROM snapshot_index WHERE owner=? AND kind=? AND item_key=? AND metadata=?',
                                         (owner, kind, key, payload)).rowcount
                    if deleted:
                        retired.append({'ledger': str(path), 'owner': owner, 'kind': kind,
                                        'key': key, 'filename': filename})
                        log.info('snapshot: indice sem arquivo descartado kind=%s key=%s file=%s; prefill normal',
                                 kind, key, filename)
    return retired
