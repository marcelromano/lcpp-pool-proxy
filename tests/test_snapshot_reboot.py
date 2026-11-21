from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from conftest import Proxy
from test_handoff import setup_pair
from pool_proxy.app import App
from pool_proxy.config import BackendCfg
from pool_proxy.modes import ModeManager
from pool_proxy.snapshots import missing_snapshot, prune_missing_indexes
from pool_proxy.slotops import SlotOperations


def client(tmp_path):
    return SlotOperations(tmp_path/'ledger.sqlite3', 'test', engine_id='engine', engine_owner='proxy', endpoint='test')


def session_meta(sid, file):
    return {'kind': 'session', 'sid': sid, 'file': file}


async def test_post_reboot_startup_discards_12_sessions_and_one_mode_before_restore(setup_pair):
    p, a, b = await setup_pair()
    cfg = p.app.cfg
    ops = p.app.cold_handoff.operations_for(p.app.pool.states['3090'])
    for i in range(12):
        ops._commit_index(session_meta(str(i), f'sess-dead-{i}.bin'), {})
    ops._commit_index({'kind': 'mode', 'model': 'old', 'slot': 1, 'filename': 'pp-old-slot1.bin'}, {})
    await p.stop()
    async def stopped():
        pass
    p.stop = stopped
    restarted = await Proxy(App(cfg)).start()
    try:
        assert not ops.published_entries()
        assert not restarted.app.sessions.entries
        assert not any(event[0] == 'restore' for engine in (a,b) for event in engine.events)
    finally:
        await restarted.stop()


@pytest.mark.parametrize('hook', ['startup_recovery', 'before_restore'])
async def test_mode_missing_file_is_cache_miss_not_terminal_failure(tmp_path, hook):
    ops = client(tmp_path)
    metadata = {'kind':'mode', 'model':'m27', 'slot':1, 'filename':'pp-m27-slot1.bin'}
    ops._commit_index(metadata, {})
    ctl = SimpleNamespace(snapshot_dir=str(tmp_path), slot_operations_for=lambda model: ops,
                          slot_restore=AsyncMock())
    mgr = ModeManager(BackendCfg(name='router',url='http://fake',modes={'m27':['m27']}), ctl)
    mgr._ensure_lifecycle_clear = AsyncMock()
    if hook == 'startup_recovery':
        mgr.recover_operation(metadata, {'status':'completed'})
    else:
        mgr.saved[('m27',1)] = metadata['filename']
        await mgr._restore({'m27'})
    assert not mgr.saved and not ops.published_entries()
    ctl.slot_restore.assert_not_awaited()
    assert not mgr.broken


def test_missing_index_prune_preserves_present_files_and_active_writers(tmp_path):
    ops = client(tmp_path)
    (tmp_path/'present.bin').write_bytes(b'valid')
    ops._commit_index(session_meta('present','present.bin'), {})
    ops._commit_index(session_meta('pending','pending.bin'), {})
    ops._commit_index(session_meta('gone','gone.bin'), {})
    ops._record('epoch',1,'save',0,'pending.bin',{'filename':'pending.bin'},engine_owner='proxy')
    removed = prune_missing_indexes([tmp_path],[tmp_path])
    assert [row['filename'] for row in removed] == ['gone.bin']
    assert {metadata['sid'] for metadata,result in ops.published_entries()} == {'present','pending'}
    assert (tmp_path/'present.bin').read_bytes() == b'valid'


def test_unreadable_is_not_missing_and_does_not_delete_index(tmp_path, monkeypatch):
    ops = client(tmp_path)
    ops._commit_index(session_meta('blocked','blocked.bin'), {})
    original = Path.stat
    def stat(path, *args, **kwargs):
        if path.name == 'blocked.bin':
            raise PermissionError('namespace unavailable')
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'stat',stat)
    with pytest.raises(PermissionError):
        prune_missing_indexes([tmp_path],[tmp_path])
    assert len(ops.published_entries()) == 1


def test_deploy_alias_contract_covers_every_public_handoff_model():
    from pool_proxy.config import load
    from pool_proxy.sessions import LowSessions
    cfg = load(str(Path(__file__).parents[1]/'deploy/config-handoff-router.yaml'))
    source, target = cfg.backends
    source.handoff_gguf_path = target.handoff_gguf_path = ''  # metadata-only test, never hash production GGUF
    manager = SimpleNamespace(known={m for models in target.modes.values() for m in models},
                              aliases=target.model_aliases, epoch=0,
                              resolve=lambda model: target.model_aliases.get(model,target.default_model))
    direct = SimpleNamespace(cfg=source)
    router = SimpleNamespace(cfg=target,modes=manager)
    app = SimpleNamespace(cfg=cfg)
    sessions = LowSessions(app)
    for alias in cfg.settings.handoff_models:
        a, b = sessions._identity(direct,alias), sessions._identity(router,alias)
        assert a['canonical'] == b['canonical'] == 'mi50-27b'
        assert a['engine_id'] and b['engine_id']


def test_mode_expected_filename_guard_does_not_remove_new_replacement(tmp_path):
    ops = client(tmp_path)
    ops._commit_index({'kind':'mode','model':'m27','slot':1,'filename':'new.bin'}, {})
    ops.remove_index('mode','m27:1',expected_file='old.bin')
    assert len(ops.published_entries()) == 1
    ops.remove_index('mode','m27:1',expected_file='new.bin')
    assert not ops.published_entries()
