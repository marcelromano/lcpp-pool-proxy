"""B6: state_contract.require_published por backend, desligado por padrao."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from pool_proxy import state_contract
from pool_proxy import units as unitsmod
from pool_proxy.handoff import ColdHandoff
from pool_proxy.state_contract import (
    LEGACY, StateContractError, discover, normalize,
)

V4 = {"contract": "mainline-v1.0.0+fork-build-a", "family": "mainline-v1.0.0+fork",
      "kv_layout": "upstream-v1.0.0-rotation", "state_version": 4,
      "read_versions": [4], "write_versions": [4]}
CAP = {"capability": "op_id-terminal-v1", "engine_id": "e", "engine_epoch": "ep",
       "owner": "pool-proxy", "next_seq": 1}


class _Ops:
    async def _get_capability(self, call):
        return await call("GET", "/slot-operations", None)


def _discover_request(props_contract, cap_contract):
    async def request(method, path, body=None):
        if path == "/props":
            return {"state_contract": props_contract}
        if path == "/slot-operations":
            return {**CAP, **({"state_contract": cap_contract} if cap_contract is not None else {})}
        raise AssertionError(path)

    return request


@pytest.mark.parametrize("props,cap,required,ok", [
    (V4, V4, True, True),
    (V4, None, True, False),
    (None, V4, True, False),
    (None, None, True, False),
    (None, None, False, True),
    (LEGACY, LEGACY, True, True),
])
async def test_b6_discover_require_published_e_estrito(props, cap, required, ok):
    request = _discover_request(props, cap)
    if ok:
        state = await discover(request, _Ops(), require_published=required)
        assert state["engine_epoch"] == "ep"
        assert state["state_contract"]["state_version"] == (4 if props is V4 else 2)
    else:
        with pytest.raises(StateContractError, match="not published"):
            await discover(request, _Ops(), require_published=required)


async def test_b6_default_off_legacy_llama_continua_igual():
    request = _discover_request(None, None)
    state = await discover(request, _Ops())
    assert state["state_contract"] == normalize(None)
    assert state["state_contract"]["state_version"] == 2


def _handoff(flag, props=None, cap=None):
    ch = object.__new__(ColdHandoff)
    ch.app = SimpleNamespace()
    ch.s = SimpleNamespace(handoff_timeout_s=1.0)
    ch.model_of = lambda st: None

    async def raw(st, method, path, body=None, **kw):
        if path == "/props":
            return {"state_contract": props} if props is not None else {}
        if path == "/slot-operations":
            return {**CAP, **({"state_contract": cap} if cap is not None else {})}
        raise AssertionError(path)

    ch._raw_req = raw
    ch.operations_for = lambda st: _Ops()
    return ch


@pytest.mark.parametrize("flag,raises", [(True, True), (False, False)])
async def test_b6_handoff_state_contract_recusa_ou_legado(flag, raises):
    ch = _handoff(flag)
    st = SimpleNamespace(cfg=SimpleNamespace(name="a", key_env="",
                                              state_contract_require_published=flag),
                         engine_epoch="ep")
    if raises:
        with pytest.raises(StateContractError, match="not published"):
            await ch.state_contract(st)
    else:
        state = await ch.state_contract(st)
        assert state["state_contract"] == normalize(None)


async def test_b6_handoff_aceita_contrato_publicado_nas_duas_rotas():
    ch = _handoff(True, V4, V4)
    st = SimpleNamespace(cfg=SimpleNamespace(name="a", key_env="",
                                              state_contract_require_published=True),
                         engine_epoch="ep")
    state = await ch.state_contract(st)
    assert state["state_contract"]["state_version"] == 4


async def test_b6_endpoint_facts_passa_require_published_do_backend(monkeypatch):
    captured = {}

    async def fake_discover(request, client=None, observe=None, require_published=False):
        captured["require_published"] = require_published
        raise StateContractError("not published")

    cfg = SimpleNamespace(
        name="b1", handoff_model_path="/models/swift.gguf",
        handoff_gguf_path="/models/swift.gguf", handoff_engine_identity="off",
        handoff_preset={}, ctx_max=131072, np=1, kv_unified_ctx=0, router=False,
        key_env="", state_contract_require_published=True)
    st = SimpleNamespace(cfg=cfg, engine_epoch="e1")

    class _Cold:
        def operations_for(self, _st):
            return object()

        async def req(self, _st, method, path, body=None):
            raise AssertionError("discover e' o duplo")

    app = SimpleNamespace(pool=SimpleNamespace(states={"b1": st}),
                          cold_handoff=_Cold(), modes={})
    monkeypatch.setattr(state_contract, "discover", fake_discover)
    assert await unitsmod.endpoint_facts(app, "b1") is None
    assert captured["require_published"] is True


def test_b6_config_valida_booleano():
    from pool_proxy import config as cfgmod

    ok = cfgmod.from_dict({"backends": [
        {"name": "a", "url": "http://x", "state_contract_require_published": True},
        {"name": "b", "url": "http://y"}]})
    assert ok.backends[0].state_contract_require_published is True
    assert ok.backends[1].state_contract_require_published is False
    with pytest.raises(ValueError):
        cfgmod.from_dict({"backends": [{"name": "a", "url": "http://x",
                                        "state_contract_require_published": "true"}]})
