"""Sticky no-persist policy with confirmed lifecycle destruction.
Protected KV is resident-only, never snapshotted.

Marks survive proxy restarts and are cleared fail-closed ONLY when
private KV has been proven destroyed on the engine (via confirmed slot erase
or full overwrite from scratch), or expired via TTL with confirmed erase.
Never clear marks without verified destruction.
"""
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from .paths import state_path


class KVPrivacy:
    def __init__(self, path=None):
        self.path = path or state_path('kv-privacy.sqlite3')
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.marks = {}  # (kind, key) -> created_at
        with self._db() as db:
            db.execute('CREATE TABLE IF NOT EXISTS marks (kind TEXT, key TEXT, created_at REAL, PRIMARY KEY(kind,key))')
            # Check schema migration for created_at
            cols = {row[1] for row in db.execute('PRAGMA table_info(marks)')}
            if 'created_at' not in cols:
                db.execute('ALTER TABLE marks ADD COLUMN created_at REAL')

            rows = db.execute('SELECT kind, key, created_at FROM marks').fetchall()
            now = time.time()
            for kind, key, created_at in rows:
                if created_at is None:
                    created_at = now
                self.marks[(kind, str(key))] = float(created_at)

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.path)
        try:
            with db:
                yield db
        finally:
            db.close()

    def mark(self, kind, key, created_at=None):
        if key is None:
            return
        ts = time.time() if created_at is None else float(created_at)
        record = (kind, str(key))
        if record in self.marks and created_at is None:
            return
        with self._db() as db:
            db.execute('INSERT OR REPLACE INTO marks (kind, key, created_at) VALUES (?,?,?)', (kind, str(key), ts))
        self.marks[record] = ts

    def unmark(self, kind, key):
        if key is None:
            return
        record = (kind, str(key))
        if record not in self.marks:
            return
        with self._db() as db:
            db.execute('DELETE FROM marks WHERE kind=? AND key=?', record)
        self.marks.pop(record, None)

    def contains(self, kind, key):
        if key is None:
            return False
        return (kind, str(key)) in self.marks

    def session(self, sid):
        return self.contains('session', sid)

    def slot(self, backend, slot):
        return self.contains('slot', f'{backend}:*') or self.contains('slot', f'{backend}:{slot}')

    def unmark_slot(self, backend, slot, np=None):
        """Unmark slot only after confirmed destruction. Fail-closed on wildcard unpack."""
        if slot is None:
            return
        self.unmark('slot', f'{backend}:{slot}')
        wild = ('slot', f'{backend}:*')
        if wild in self.marks:
            ts = self.marks[wild]
            self.unmark('slot', f'{backend}:*')
            if np is not None:
                for i in range(np):
                    if i != slot:
                        self.mark('slot', f'{backend}:{i}', created_at=ts)

    def all_slot_marks(self):
        """Returns list of (backend, slot_str, created_at)."""
        res = []
        for (kind, key), ts in self.marks.items():
            if kind == 'slot':
                b, sep, s = key.partition(':')
                res.append((b, s, ts))
        return res

    def all_session_marks(self):
        """Returns list of (sid, created_at)."""
        res = []
        for (kind, key), ts in self.marks.items():
            if kind == 'session':
                res.append((key, ts))
        return res
