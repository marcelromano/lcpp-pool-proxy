from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from test_state_contract import advertisements, V4
from test_handoff import setup_pair
from test_contention import prepared, release, NEXT
from pool_proxy.swap35 import Swap35, Handoff35Error
from pool_proxy.state_contract import LEGACY
from pool_proxy.slotops import SlotOperations, SlotOperationError


@pytest.mark.parametrize('source_contract,target_contract,restored', [
    (None,None,True),(V4,V4,True),(None,V4,False),(V4,None,False)])
async def test_session_snapshot_pair(setup_pair,tmp_path,source_contract,target_contract,restored):
    async def contracted(**kw):
        p,a,b=await setup_pair(**kw)
        a.wire_contract=source_contract
        b.wire_contract=target_contract
        return p,a,b
    p,a,b,source=await prepared(contracted,tmp_path)
    try:
        entry=next(iter(p.app.sessions.entries.values()))
        before=(dict(source.slot_dirty),dict(source.slot_sid))
        result=await p.app.sessions.restore_into(p.app.pool.states['mi50'],entry,0)
        assert result==restored
        assert bool([e for e in b.events if e[0]=='restore'])==restored
        assert (dict(source.slot_dirty),dict(source.slot_sid))==before
        assert entry['state_contract']['state_version']==(4 if source_contract else 2)
        assert (a.directory/entry['file']).exists()
    finally:
        release(p,source)


async def test_private_session_is_never_saved_by_new_discovery(setup_pair):
    p,a,b=await setup_pair()
    p.app.cfg.settings.low_session=True
    p.app.cfg.settings.low_session_save_from=['3090']
    info=SimpleNamespace(chain=['one','two'],model='pool',no_kv_persist=True)
    p.app.cold_handoff.state_contract=AsyncMock(side_effect=AssertionError('must not discover/save private KV'))
    assert await p.app.sessions._save(p.app.pool.states['3090'],info,0) is None
    assert not a.events


@pytest.mark.parametrize('source,target,ok', [(None,None,True),(V4,V4,True),(LEGACY,V4,False),(V4,LEGACY,False)])
async def test_35b_pair_gate(source,target,ok):
    obj=object.__new__(Swap35)
    obj.s=SimpleNamespace(router_model='35b')
    async def src(method,path,body):
        return {'state_contract':source,'engine_epoch':'source'}
    async def dst(method,path,body):
        return {'state_contract':target,'engine_epoch':'target'}
    obj._engine_request=src
    obj._source_operations=lambda:SimpleNamespace(_get_capability=lambda req:src('GET','/slot-operations',None))
    mgr=SimpleNamespace(ctl=SimpleNamespace(slotop_request=lambda model:dst,
        slot_operations_for=lambda model:SimpleNamespace(_get_capability=lambda req:dst('GET','/slot-operations',None))))
    if ok:
        assert await obj._state_pair(mgr)
    else:
        with pytest.raises(Handoff35Error,match='state_contract'):
            await obj._state_pair(mgr)


async def test_writer_epoch_race_is_preaccept_rejected(tmp_path):
    ops=SlotOperations(tmp_path/'ops.sqlite3','pool',engine_id='e',engine_owner='o')
    ops._get_capability=AsyncMock(return_value={'engine_epoch':'new'})
    request=AsyncMock()
    with pytest.raises(SlotOperationError,match='epoch changed') as failure:
        await ops._execute(request,'save',0,'state.bin',{},None,{'state_epoch':'old'})
    assert failure.value.outcome=='preaccept_rejected'
    request.assert_not_awaited()


async def test_35b_slot_selection_preserves_dirty_and_private():
    obj=object.__new__(Swap35)
    obj.s=SimpleNamespace(target='mi50',router_model='35b')
    st=SimpleNamespace(cfg=SimpleNamespace(name='mi50',np=3),slot_busy=set(),slot_dirty={0:object()})
    obj.app=SimpleNamespace(pool=SimpleNamespace(states={'mi50':st}),
                            kv_privacy=SimpleNamespace(slot=lambda backend,i:i==1))
    mgr=SimpleNamespace(ctl=SimpleNamespace(slots=AsyncMock(return_value=[
        {'id':i,'is_processing':False} for i in range(3)])))
    assert await obj._dst_slot(mgr)==2
    st.dirty_fenced=True
    with pytest.raises(Handoff35Error):
        await obj._dst_slot(mgr)
