"""B3: slotops.strata_compat opt-in: condemned=failed e 400 unsupported=no_slot_save."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from aiohttp import web

from conftest import Proxy, make_cfg
from pool_proxy.app import App
from pool_proxy.handoff import ColdHandoff, HandoffError
from pool_proxy.slotops import (
    CAPABILITY, SlotOperationError, SlotOperations, validate_terminal_envelope,
)
from pool_proxy.routing.probe import slot_cells
from pool_proxy.strata import error_kind, normalize_terminal
from pool_proxy.swap35 import Swap35
from test_modes import FakeRouter, router_backend, until

CAP = {"capability": CAPABILITY, "engine_id": "eng", "engine_epoch": "ep",
       "owner": "0", "next_seq": 1}


class _HttpError(Exception):
    def __init__(self, status, body=None):
        super().__init__(f"HTTP {status}")
        self.status = status
        self.body = body


def _envelope(op_id, seq, *, status="condemned", filename="f.bin", action="save", slot=0):
    return {"op_id": op_id, "engine_id": "eng", "engine_epoch": "ep", "owner": "0",
            "owner_seq": seq, "action": action, "slot": slot, "filename": filename,
            "status": status, "result": None, "error": "slot KV generation changed"}


def _ops(tmp_path, **kw):
    return SlotOperations(tmp_path / "ops.sqlite3", "own", poll_s=0.001, timeout_s=0.5,
                          engine_id="eng", engine_owner="0", endpoint="http://e",
                          model="", **kw)


def _proto(*, status="condemned", fail_post=None):
    state = {"calls": [], "acks": [], "ops": {}}

    async def request(method, path, body):
        state["calls"].append((method, path, body))
        if method == "GET" and path == "/slot-operations":
            return dict(CAP)
        if method == "POST" and path.startswith("/slots/"):
            if fail_post is not None:
                raise fail_post
            env = _envelope(body["op_id"], body["owner_seq"], status=status)
            state["ops"][body["op_id"]] = env
            return env
        if method == "GET" and path.startswith("/slot-operations/"):
            op_id = path.rsplit("/", 1)[1]
            if op_id in state["ops"]:
                return state["ops"][op_id]
            raise _HttpError(404)
        if method == "POST" and path.endswith("/ack"):
            state["acks"].append((path, body))
            return {}
        raise AssertionError(path)

    return state, request


@pytest.mark.parametrize("engine_status", ["condemned", "failed"])
async def test_condemned_vira_terminal_fracassado_e_nao_sucesso(tmp_path, engine_status):
    state, request = _proto(status=engine_status)
    ops = _ops(tmp_path, strata_compat=True)
    published = []
    with pytest.raises(SlotOperationError) as exc:
        await ops._execute(request, "save", 0, "f.bin", {}, published.append,
                           {"kind": "handoff", "is_private": True})
    assert exc.value.outcome == "terminal_failed"
    assert published and published[0]["status"] == "failed"
    assert all(r["status"] != "completed" for r in published)
    assert state["acks"]                       # terminal answer ACKed
    with ops._db() as db:
        assert db.execute("SELECT COUNT(*) FROM operations").fetchone()[0] == 0


async def test_condemned_default_off_nao_e_terminal_nem_sucesso(tmp_path):
    raw = _envelope("op-1", 1, status="condemned")
    assert normalize_terminal(raw, False) == raw
    assert not validate_terminal_envelope(
        raw, op_id="op-1", engine_id="eng", engine_epoch="ep", owner="0",
        owner_seq=1, action="save", slot=0, filename="f.bin")
    failed = normalize_terminal(raw, True)
    assert failed["status"] == "failed" and raw["status"] == "condemned"
    assert validate_terminal_envelope(
        failed, op_id="op-1", engine_id="eng", engine_epoch="ep", owner="0",
        owner_seq=1, action="save", slot=0, filename="f.bin")
    # envelope continua estrito: campo trocado/ausente segue recusado
    assert not validate_terminal_envelope(
        {**failed, "filename": "outro.bin"}, op_id="op-1", engine_id="eng",
        engine_epoch="ep", owner="0", owner_seq=1, action="save", slot=0, filename="f.bin")


@pytest.mark.parametrize("status", [400, 501])
@pytest.mark.parametrize("compat,outcome", [(True, "no_slot_save"), (False, "preaccept_rejected")])
async def test_400_501_kind_unsupported_vira_no_slot_save_com_compat(tmp_path, status, compat, outcome):
    err = _HttpError(status, {"error": {"code": status, "message": "no per-slot files",
                                        "kind": "unsupported"}})
    state, request = _proto(fail_post=err)
    ops = _ops(tmp_path, strata_compat=compat)
    with pytest.raises(SlotOperationError) as exc:
        await ops._execute(request, "save", 1, "f.bin", {}, None, None)
    assert exc.value.outcome == outcome and exc.value.status == status
    assert state["acks"] == []
    with ops._db() as db:
        assert db.execute("SELECT COUNT(*) FROM operations").fetchone()[0] == 0
    assert error_kind(err) == "unsupported"
    assert error_kind(HandoffError(f"HTTP {status}", status, err.body)) == "unsupported"


async def test_capability_501_unsupported_vira_no_slot_save(tmp_path):
    ops = _ops(tmp_path, strata_compat=True)
    err = _HttpError(501, {"error": {"code": 501, "message": "slot op disabled",
                                     "kind": "unsupported"}})

    async def request(method, path, body):
        if method == "GET" and path == "/slot-operations":
            raise err
        raise AssertionError(path)

    with pytest.raises(SlotOperationError) as exc:
        await ops._execute(request, "save", 0, "f.bin", {}, None, None)
    assert exc.value.status == 501 and exc.value.outcome == "no_slot_save"
    with ops._db() as db:
        assert db.execute("SELECT COUNT(*) FROM operations").fetchone()[0] == 0


async def test_reconcile_condemned_limpa_snapshot_e_ack(tmp_path):
    ops = _ops(tmp_path, strata_compat=True)
    op_id, _seq, _digest, _payload = ops._record(
        "ep", 1, "save", 0, "f.bin", {"x": 1}, metadata={"kind": "handoff"},
        engine_owner="0")
    state, request = _proto(status="condemned")
    state["ops"][op_id] = _envelope(op_id, 1, status="condemned")
    published, cleaned = [], []

    async def publish(metadata, result):
        published.append((metadata, result))

    await ops.reconcile_startup(request, cleanup=cleaned.append, publish=publish, timeout_s=1.0)
    assert cleaned == ["f.bin"]
    assert published == []          # terminal fracassado nunca e' publicado como sucesso
    assert state["acks"]
    with ops._db() as db:
        assert db.execute("SELECT COUNT(*) FROM operations").fetchone()[0] == 0


class _StrataRouter(FakeRouter):
    unsupported_status = 400
    capability_status = None

    async def _slot_capability(self, r):
        if self.capability_status is not None:
            self.calls.append(("op-capability", r.query.get("model"), r.query.get("autoload")))
            code = self.capability_status
            return web.json_response({"error": {"code": code, "message": "slot op unsupported",
                                                "kind": "unsupported"}}, status=code)
        return await super()._slot_capability(r)

    async def _slot_action(self, r):
        body = await r.json()
        if r.query.get("action") in ("save", "restore"):
            self.calls.append((r.query["action"], body.get("model"),
                               int(r.match_info["id"]), body.get("filename", ""),
                               r.query.get("autoload")))
            code = self.unsupported_status
            return web.json_response({"error": {"code": code, "message": "no per-slot files",
                                                "kind": "unsupported"}}, status=code)
        return await super()._slot_action(r)


@pytest.mark.parametrize("status", [400, 501])
async def test_modes_aprendem_no_slot_save_em_400_501_unsupported(status):
    r = _StrataRouter()
    r.unsupported_status = status
    await r.start()
    p = await Proxy(App(make_cfg([router_backend(r, slotops_strata_compat=True)],
                                 queue_timeout_s=5))).start()
    try:
        mgr = p.app.modes["router"]
        await until(lambda: mgr.mode == "m27" and mgr.switching is None)
        r.slots["q27"] = [{"id": i, "n_prompt_tokens": 5000} for i in range(8)]
        status, *_ = await p.chat([{"role": "user", "content": "x"}],
                                  body={"model": "q35"})
        assert status == 200 and mgr.mode == "m35"
        assert len([c for c in r.calls if c[0] == "save"]) == 1
        assert "q27" in mgr._no_slots
        assert mgr.cfg.np == 2 and mgr.mode == "m35"     # capacidade intacta e segue servindo
        assert not p.app.pool.states["router"].slotops_fenced
    finally:
        await p.stop()
        await r.stop()


def test_wiring_por_backend(tmp_path):
    cfg = SimpleNamespace(name="a", slotops_ledger_dir=str(tmp_path), engine_id="e",
                          engine_owner="o", url="http://x", handoff_model="",
                          slotops_strata_compat=True)
    ch = ColdHandoff.__new__(ColdHandoff)
    ch.app = SimpleNamespace(tiers=None)
    ch.s = SimpleNamespace(handoff_timeout_s=1.0)
    ch.slot_operations = {}
    st = SimpleNamespace(cfg=cfg)
    assert ch.operations_for(st).strata_compat is True

    obj = object.__new__(Swap35)
    obj.s = SimpleNamespace(source="a", ledger_dir=str(tmp_path), stage_timeout_s=1.0,
                            engine_id="e", engine_owner="o", ctl_url="http://x")
    obj.app = SimpleNamespace(pool=SimpleNamespace(states={"a": st}), tiers=None)
    obj._source_ops = None
    assert obj._source_operations().strata_compat is True


def test_slot_cells_known_false_so_ignora_com_compat():
    slot = {"kv_capacity": {"known": False, "seq_cells": 100, "seq_exclusive_cells": 20}}
    assert slot_cells(slot) == (20, 80)                     # OFF identico a base llama
    assert slot_cells(slot, strata_compat=True) == (0, 0)  # Strata conhecido=false
    assert slot_cells({"kv_capacity": {"seq_cells": 100, "seq_exclusive_cells": 20}},
                      strata_compat=True) == (20, 80)


@pytest.mark.parametrize("status", [400, 501])
async def test_modes_capability_400_501_unsupported_vira_no_slot_save(status):
    r = _StrataRouter()
    r.capability_status = status
    await r.start()
    p = await Proxy(App(make_cfg([router_backend(r, slotops_strata_compat=True)],
                                 queue_timeout_s=5))).start()
    try:
        mgr = p.app.modes["router"]
        await until(lambda: mgr.mode == "m27" and mgr.switching is None)
        r.slots["q27"] = [{"id": i, "n_prompt_tokens": 5000} for i in range(8)]
        http_status, *_ = await p.chat([{"role": "user", "content": "x"}], body={"model": "q35"})
        await until(lambda: mgr.switching is None)
        assert http_status == 200 and mgr.mode == "m35"
        assert not mgr.broken and "q27" in mgr._no_slots and mgr.cfg.np == 2
        assert len([c for c in r.calls if c[0] == "op-capability"]) == 1
        await asyncio.sleep(0.1)
        assert len([c for c in r.calls if c[0] == "op-capability"]) == 1
        assert not mgr.broken and mgr.mode == "m35"
    finally:
        await p.stop()
        await r.stop()


@pytest.mark.parametrize("status", [400, 501])
async def test_capability_400_501_sem_kind_unsupported_fica_unknown(tmp_path, status):
    ops = _ops(tmp_path, strata_compat=True)
    err = _HttpError(status, {"error": {"code": status, "message": "identity claims required"}})

    async def request(method, path, body):
        if method == "GET" and path == "/slot-operations":
            raise err
        raise AssertionError(path)

    with pytest.raises(SlotOperationError) as exc:
        await ops._execute(request, "save", 0, "f.bin", {}, None, None)
    assert exc.value.status == status and exc.value.outcome == "unknown"
    assert error_kind(err) == ""
