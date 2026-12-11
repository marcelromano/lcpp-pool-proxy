"""Unit and integration tests for t1690:
- Verification that generations derived from private sessions (x-no-kv-persist)
  are marked private at creation in TierStore across all paths.
- Mode switch skips saving private resident KV (discard and reprocess).
- Handoff, drain, flush_dirty, postsave, contention, and TTL paths properly
  quarantine and isolate private KV.
- demote_one and expire_retention fail-closed against any private generation,
  refusing cold demotion even without prior explicit mark.
"""
import asyncio
import json
import re
import shutil
import sqlite3
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from pool_proxy.config import BackendCfg, ModePolicy, Settings, Config
from pool_proxy.kvprivacy import KVPrivacy
# F-274/t2518: `kvtiers` importa `fcntl` (POSIX). Sem ele o arquivo NAO COLETAVA e a suite
# inteira era interrompida por um erro de import — `importorskip` troca isso por um skip com
# motivo, e o marcador `plugin` (tests/conftest.py::PLUGIN_FILES) continua valendo.
pytest.importorskip("fcntl")
from pool_proxy.kvtiers import FILES, Refused, TierStore
from pool_proxy.kvtier_ledger import LedgerTierAdapter
from pool_proxy.modes import ModeManager
from pool_proxy.routerctl import RouterCtl, slot_filename, ModelState
from pool_proxy.slotops import SlotOperations


def create_trio(directory, fill=b'x'):
    directory.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        (directory / name).write_bytes(fill * 1024)


def test_tierstore_reserve_and_publish_marks_private_generations(tmp_path):
    hot, cold = tmp_path / 'hot', tmp_path / 'cold'
    store = TierStore(hot, cold, cap=10 * 1024**2, cold_cap=20 * 1024**2)

    # 1. Reserve with is_private=True
    gid, stage = store.reserve(16384, enforced=True, is_private=True)
    with store.lock() as db:
        assert db.execute('SELECT 1 FROM private_generations WHERE generation=?', (gid,)).fetchone() is not None
        assert store.is_private(db, gid) is True

    create_trio(stage, fill=b'p')
    store.publish(gid, 'sess-priv1.bin', terminal_verified=True, is_private=True)
    with store.lock() as db:
        assert db.execute('SELECT 1 FROM private_generations WHERE generation=?', (gid,)).fetchone() is not None
        assert store.is_private(db, gid) is True


def test_demote_one_and_locked_refuse_fail_closed_on_slot_key(tmp_path, monkeypatch):
    monkeypatch.setenv('POOL_PROXY_STATE_DIR', str(tmp_path / 'state'))
    privacy = KVPrivacy()
    # Mark slot wildcard for mi50-router (mimicking t1689 scenario)
    privacy.mark('slot', 'mi50-router:*')

    hot, cold = tmp_path / 'hot', tmp_path / 'cold'
    store = TierStore(hot, cold, cap=10 * 1024**2, cold_cap=20 * 1024**2, privacy=privacy)

    t0 = 1_000_000.0
    key = 'pp-mi50-35b-slot1.bin'

    # Generation saved without explicit is_private flag (e.g. legacy or unflagged)
    gid, stage = store.reserve(16384, enforced=True, is_private=False)
    create_trio(stage, fill=b's')
    store.publish(gid, key, terminal_verified=True, is_private=False)

    with store.lock() as db:
        db.execute('UPDATE generations SET atime=? WHERE id=?', (int(t0 * 1e9), gid))
        # Ensure is_private detects it fail-closed via heads/marks
        assert store.is_private(db, gid) is True
        # And that it healed private_generations
        assert db.execute('SELECT 1 FROM private_generations WHERE generation=?', (gid,)).fetchone() is not None

    # demote_one MUST NOT select this generation
    assert store.demote_one() is None

    # Direct locked demotion must fail-closed with Refused
    with store.lock() as db:
        row = db.execute('SELECT * FROM generations WHERE id=?', (gid,)).fetchone()
        with pytest.raises(Refused, match='cannot demote private generation to cold'):
            store._demote_row_locked(db, row)

    # Ensure cold tier has no trace of this generation
    assert not (cold / gid).exists()
    assert (hot / gid).exists()


def test_ttl_hot_expires_slot_private_generation_never_to_cold(tmp_path, monkeypatch):
    monkeypatch.setenv('POOL_PROXY_STATE_DIR', str(tmp_path / 'state'))
    privacy = KVPrivacy()
    privacy.mark('slot', 'mi50-router:2')

    hot, cold = tmp_path / 'hot', tmp_path / 'cold'
    store = TierStore(hot, cold, cap=10 * 1024**2, cold_cap=20 * 1024**2, hot_ttl_s=100, cold_ttl_s=500, privacy=privacy)

    t0 = 1_000_000.0
    key = 'pp-mi50-27b-slot2.bin'

    gid, stage = store.reserve(16384, enforced=True, is_private=True)
    create_trio(stage, fill=b'm')
    store.publish(gid, key, terminal_verified=True, is_private=True)

    with store.lock() as db:
        db.execute('UPDATE generations SET atime=? WHERE id=?', (int(t0 * 1e9), gid))

    # Advance clock past hot_ttl_s=100
    res = store.expire_retention(now=t0 + 120)
    assert gid in res['expired_hot_private']
    assert res['demoted_hot'] == []
    assert not (hot / gid).exists()
    assert not (cold / gid).exists()


@pytest.mark.asyncio
async def test_mode_switch_skips_private_slots(tmp_path, monkeypatch):
    monkeypatch.setenv('POOL_PROXY_STATE_DIR', str(tmp_path / 'state'))
    privacy = KVPrivacy()
    privacy.mark('slot', 'mi50-router:1')

    cfg = BackendCfg(name='mi50-router', url='http://127.0.0.1:8001',
                     modes={'m35': ['mi50-35b'], 'm27': ['mi50-27b']})
    ctl = MagicMock()
    ctl.kv_privacy = privacy
    ctl.tiers = None
    ctl.pending_operation_models = MagicMock(return_value=set())
    ctl.list_models = AsyncMock(return_value={'mi50-35b': ModelState('mi50-35b', 'loaded')})
    ctl.slots = AsyncMock(return_value=[
        {'id': 0, 'n_prompt_tokens': 5000, 'n_cached_tokens': 5000},
        {'id': 1, 'n_prompt_tokens': 5000, 'n_cached_tokens': 5000},
    ])
    ctl.slot_save = AsyncMock()
    # Public slot now proves its child contract/epoch before saving; private
    # slot must still bypass discovery and all writers.
    ctl.slotop_request.return_value = AsyncMock(return_value={})
    ctl.slot_operations_for.return_value._get_capability = AsyncMock(
        return_value={'engine_epoch': 'legacy-child', 'engine_id': 'mi50-35b'})

    mgr = ModeManager(cfg, ctl, kv_privacy=privacy)
    mgr.mode = 'm35'

    # Run _save on loaded models
    await mgr._save({'mi50-35b'})

    # Slot 0 should be saved, slot 1 MUST be skipped because it is marked private!
    assert ctl.slot_save.call_count == 1
    args, kwargs = ctl.slot_save.call_args
    assert args[0] == 'mi50-35b'
    assert args[1] == 0  # Only slot 0 saved!
    assert ('mi50-35b', 1) not in mgr.saved


@pytest.mark.asyncio
async def test_flush_dirty_discards_private_slot_without_raising(tmp_path, monkeypatch):
    from pool_proxy.app import App
    from pool_proxy.config import Config, Settings

    monkeypatch.setenv('POOL_PROXY_STATE_DIR', str(tmp_path / 'state'))
    cfg = Config(settings=Settings(), backends=[])
    app = App(cfg)
    app.kv_privacy.mark('slot', 'test-backend:3')

    st = MagicMock()
    st.cfg.name = 'test-backend'
    st.operation_blocked = False

    fake_info = MagicMock()
    fake_info.no_kv_persist = False
    fake_info.chain = ['msg1']
    fake_info.model = 'test-model'
    st.slot_dirty = {3: fake_info}

    # Calling _flush_dirty on slot 3 must cleanly discard it from slot_dirty
    # and NOT raise DirtySnapshotUnavailable
    await app._flush_dirty(st, [3])
    assert 3 not in st.slot_dirty


@pytest.mark.asyncio
async def test_postsave_and_contention_discards_private_slots(tmp_path, monkeypatch):
    from pool_proxy.contention import ContentionHandoff
    from pool_proxy.postsave import PostResponseSaves

    monkeypatch.setenv('POOL_PROXY_STATE_DIR', str(tmp_path / 'state'))
    privacy = KVPrivacy()
    privacy.mark('slot', 'backend-a:0')

    app = MagicMock()
    app.kv_privacy = privacy
    app.sessions.sid.return_value = 'session-123'

    st = MagicMock()
    st.cfg.name = 'backend-a'
    st.slot_dirty = {}

    info = MagicMock()
    info.no_kv_persist = False
    info.est_prompt_tokens = 10000

    contention = ContentionHandoff(app)
    contention.enabled = lambda: True

    # contention.save on slot 0 must do nothing and not mark dirty
    await contention.save(st, info, 0)
    assert 0 not in st.slot_dirty

    workers = PostResponseSaves(contention)
    res = await workers.defer(None, MagicMock(), st, info, 0, MagicMock())
    assert res is False
    assert 0 not in st.slot_dirty
