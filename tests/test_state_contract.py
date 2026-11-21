"""CPU HTTP simulations: wire negotiation never replaces GGUF/KV/privacy checks."""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp import web

from test_handoff import setup_pair, SlotEngine, U
from test_handoff_router import rig, RouterTarget
from test_modes import FakeRouter
from pool_proxy.state_contract import LEGACY, normalize, select, discover, namespace, StateContractError
from pool_proxy.slotops import SlotOperations
from pool_proxy.modes import ModeManager
from pool_proxy.config import BackendCfg

V4 = {'contract': 'mainline-v1.0.0+fork-build-a', 'family': 'mainline-v1.0.0+fork',
      'state_version': 4, 'read_versions': [4], 'write_versions': [4],
      'kv_layout': 'upstream-v1.0.0-rotation'}


@pytest.fixture(autouse=True)
def advertisements(monkeypatch):
    # Extend real bench handlers; keep auth, slot protocol and actual HTTP transport.
    def wrap(original):
        async def response(self, request):
            result = await original(self, request)
            if getattr(self, 'wire_contract', None) is not None and result.status == 200:
                payload = json.loads(result.text)
                payload['state_contract'] = self.wire_contract
                return web.json_response(payload)
            return result
        return response
    monkeypatch.setattr(SlotEngine, 'props', wrap(SlotEngine.props))
    monkeypatch.setattr(SlotEngine, 'capability', wrap(SlotEngine.capability))
    monkeypatch.setattr(RouterTarget, '_props', wrap(RouterTarget._props))
    monkeypatch.setattr(FakeRouter, '_slot_capability', wrap(FakeRouter._slot_capability))


@pytest.mark.parametrize('source,target,expected', [(None,None,2),(LEGACY,LEGACY,2),
    (V4,V4,4),(LEGACY,V4,None),(V4,LEGACY,None)])
def test_pair(source, target, expected):
    assert select(source,target) == expected


def test_layout_and_revision():
    revision = {**V4, 'contract': 'different-platform-build'}
    assert select(V4,revision) == 4
    assert namespace(V4) == namespace(revision)
    assert select(V4,{**V4,'kv_layout':'other-rotation'}) is None
    with pytest.raises(StateContractError):
        normalize({})


@pytest.mark.parametrize('a_contract,b_contract,success', [
    (None,None,True),(LEGACY,LEGACY,True),(V4,V4,True),
    (LEGACY,V4,False),(V4,LEGACY,False)])
async def test_http_pair_and_original_body(setup_pair, a_contract,b_contract,success):
    p,a,b = await setup_pair()
    a.wire_contract,b.wire_contract = a_contract,b_contract
    knobs = {'temperature':0.3, 'chat_template_kwargs':{'enable_thinking':False}}
    status,backend,reason,_ = await p.chat(U,body=knobs)
    assert status == 200
    assert (reason == 'handoff') == success
    if not success:
        assert not any(e[0] in ('prefill','save') for e in a.events)
        assert not any(e[0] == 'restore' for e in b.events)
        assert a.requests[-1]['body'] == {'model':'pool','messages':U,**knobs}
        assert all(st.healthy for st in p.app.pool.states.values())


async def test_epoch_refresh_during_prefill_rejects_transfer(setup_pair):
    p,a,b = await setup_pair()
    a.wire_contract=b.wire_contract=V4
    original = p.app.cold_handoff._source_leg
    async def restart(*args,**kwargs):
        result = await original(*args,**kwargs)
        b.engine_epoch = 'new-child-epoch'
        b.wire_contract = LEGACY
        return result
    p.app.cold_handoff._source_leg=restart
    assert (await p.chat(U))[2] != 'handoff'
    assert not any(e[0]=='restore' for e in b.events)


@pytest.mark.parametrize('initial', ['m27','m35'])
@pytest.mark.parametrize('target_contract,success', [(LEGACY,False),(V4,True)])
async def test_router_child_query_and_mixed_fallback(rig,initial,target_contract,success):
    p,a,r,mgr=await rig(initial)
    a.wire_contract=V4
    r.wire_contract=target_contract
    status,_,reason,_=await p.chat(U)
    assert status==200 and (reason=='handoff')==success
    assert ('props','q27') in r.events
    assert ('op-capability','q27','false') in r.calls
    assert any(e[0]=='restore' for e in r.events)==success
    assert any(e[0]=='save' for e in a.events)==success


async def test_discovery_renews_without_stale_epoch_cache():
    epoch='one'
    contract=V4
    async def request(method,path,body):
        return {'state_contract':contract, 'engine_epoch':epoch, 'engine_id':'child'}
    old=await discover(request)
    epoch,contract='two',LEGACY
    new=await discover(request)
    assert old['engine_epoch']!=new['engine_epoch']
    assert select(old['state_contract'],new['state_contract']) is None


async def test_conflicting_advertisements_fail_closed():
    async def request(method,path,body):
        return {'state_contract':V4 if path=='/props' else LEGACY,'engine_epoch':'one'}
    with pytest.raises(StateContractError):
        await discover(request)


def test_separate_persistent_contract_indices(tmp_path):
    ops=SlotOperations(tmp_path/'ops.sqlite3','test',engine_id='e',engine_owner='o')
    old={'kind':'session','sid':'s','file':'v2.bin'}
    new={**old,'file':'v4.bin','state_contract':V4}
    ops._commit_index(old,{})
    ops._commit_index(new,{})
    assert len(ops.published_entries())==2
    ops.remove_index('session','s',expected_file='v2.bin')
    assert [m['file'] for m,_ in ops.published_entries()]==['v4.bin']


@pytest.mark.parametrize('source,target,restores', [(None,V4,False),(V4,None,False),(V4,V4,True),(None,None,True)])
async def test_cold_mode_restore_pair(tmp_path,source,target,restores):
    path=tmp_path/'state.bin'
    path.write_bytes(b'fixture')
    async def request(method,path,body):
        return {'state_contract':target,'engine_epoch':'new','engine_id':'e'}
    ctl=SimpleNamespace(snapshot_dir=str(tmp_path),slot_restore=AsyncMock(),
                        slotop_request=lambda m:request,slot_operations_for=lambda m:SimpleNamespace(
                            _get_capability=AsyncMock(return_value={'state_contract':target,'engine_epoch':'new','engine_id':'e'}),
                            remove_index=lambda *a,**kw:None))
    mgr=ModeManager(BackendCfg(name='router',url='http://fake',modes={'m':['m']}),ctl)
    mgr._ensure_lifecycle_clear=AsyncMock()
    mgr.saved[('m',0)]='state.bin'
    mgr.saved_contracts[('m',0)]=source
    await mgr._restore({'m'})
    assert bool(ctl.slot_restore.await_count)==restores
    assert path.read_bytes()==b'fixture'
