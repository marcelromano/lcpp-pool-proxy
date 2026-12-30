"""F-944 — Backend isolation on startup same-epoch 404 slotop preserving ledger & fencing."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from conftest import make_cfg  # noqa: E402
from pool_proxy.app import App  # noqa: E402
from pool_proxy.config.schema import (  # noqa: E402
    BackendCfg,
    Config,
    ModePolicy,
    Settings,
)
from pool_proxy.handoff import ColdHandoff  # noqa: E402
from pool_proxy.http.endpoints import EndpointsMixin  # noqa: E402
from pool_proxy.kv.dirty import DirtyMixin  # noqa: E402
from pool_proxy.routing.health import HealthSampleMixin  # noqa: E402
from pool_proxy.routing.pool import Pool  # noqa: E402
from pool_proxy.routing.request_info import RequestInfo  # noqa: E402
from pool_proxy.slotops import CAPABILITY, SlotOperations  # noqa: E402
from pool_proxy.swap35 import Swap35  # noqa: E402


def _backend_db_path(ledger_dir: Path, name: str) -> Path:
    return ledger_dir / (".pool-slot-operations-" + hashlib.sha256(name.encode()).hexdigest()[:16] + ".sqlite3")


def _seed_pending_slotop(
    db_path: Path,
    *,
    owner: str,
    engine_id: str,
    engine_epoch: str,
    endpoint: str,
    model: str = "",
    filename: str = "slot-0.bin",
    action: str = "save",
    slot: int = 0,
    metadata: dict | None = None,
) -> tuple[SlotOperations, str]:
    ops = SlotOperations(
        db_path,
        owner,
        timeout_s=0.5,
        poll_s=0.01,
        engine_id=engine_id,
        engine_owner=owner,
        endpoint=endpoint,
        model=model,
    )
    op_id, _, _, _ = ops._record(
        engine_epoch,
        1,
        action,
        slot,
        filename,
        {"id_slot": slot, "filename": filename},
        metadata=metadata or {"kind": "handoff", "filename": filename},
        engine_owner=owner,
    )
    return ops, op_id


def _row_state(db_path: Path, op_id: str) -> str | None:
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT state FROM operations WHERE op_id = ?", (op_id,)
        ).fetchone()
    return row[0] if row else None


class _FakeHttpError(Exception):
    def __init__(self, status: int, message: str = "not found") -> None:
        super().__init__(message)
        self.status = status


class _FakeScheduler:
    def __init__(self, boards: set[str]) -> None:
        self.boards = set(boards)
        self.calls: list[tuple[str, bool]] = []
        self.drain_calls: list[tuple[str, bool]] = []

    async def collect_board_health(self, name: str, *, http_ok: bool) -> None:
        self.calls.append((name, http_ok))

    def sync_drain_fence(self, name: str, drained: bool) -> None:
        self.drain_calls.append((name, drained))


@pytest.mark.asyncio
async def test_startup_isolates_same_epoch_404_and_other_backend_serves(tmp_path):
    """Startup does not crash when one backend has pending same-epoch 404; other backend reconciles."""
    b1 = BackendCfg(
        name="b1",
        url="http://127.0.0.1:18001",
        np=1,
        prefill_tps=500,
        decode_tps=30,
        models=("m1",),
        engine_id="eng-1",
        engine_owner="backend:b1",
        slotops_ledger_dir=str(tmp_path),
    )
    b2 = BackendCfg(
        name="b2",
        url="http://127.0.0.1:18002",
        np=1,
        prefill_tps=500,
        decode_tps=30,
        models=("m1",),
        engine_id="eng-2",
        engine_owner="backend:b2",
        slotops_ledger_dir=str(tmp_path),
    )
    cfg = Config(
        backends=[b1, b2],
        settings=Settings(
            handoff_target_dir=str(tmp_path / "snapshots"),
            health_failures=2,
            health_absent_hold_s=45.0,
        ),
    )
    app = App.__new__(App)
    app.cfg = cfg
    app.pool = Pool(cfg)
    app.modes = {}
    app.metrics = None
    app.scheduler = None
    app.tiers = None
    app.kv_privacy = None
    app._started = True
    app.tier_worker = None
    app.kv_tiers_blocker = None

    db1 = _backend_db_path(tmp_path, "b1")
    db2 = _backend_db_path(tmp_path, "b2")
    _, op1 = _seed_pending_slotop(
        db1,
        owner="${PUBLIC_VALUE_004}:b1",
        engine_id="eng-1",
        engine_epoch="ep-1",
        endpoint=b1.url,
    )
    _, op2 = _seed_pending_slotop(
        db2,
        owner="${PUBLIC_VALUE_004}:b2",
        engine_id="eng-2",
        engine_epoch="ep-2",
        endpoint=b2.url,
    )

    handoff = ColdHandoff.__new__(ColdHandoff)
    handoff.app = app
    handoff.s = cfg.settings
    handoff.slot_operations = {}
    handoff._quarantined_holds = {}
    handoff.cleanup = lambda filename: None
    handoff.recover_published_operation = lambda st, metadata, result: None

    async def fake_raw_req(st, method, path, body):
        if st.cfg.name == "b1":
            if path == "/slot-operations":
                return {
                    "capability": CAPABILITY,
                    "supported": True,
                    "engine_id": "eng-1",
                    "engine_epoch": "ep-1",
                    "owner": "backend:b1",
                    "next_seq": 2,
                    "actions": ["save", "restore", "erase"],
                }
            if path == f"/slot-operations/{op1}":
                raise _FakeHttpError(404, "unknown operation")
        if st.cfg.name == "b2":
            if path == "/slot-operations":
                return {
                    "capability": CAPABILITY,
                    "supported": True,
                    "engine_id": "eng-2",
                    "engine_epoch": "ep-2-new",
                    "owner": "backend:b2",
                    "next_seq": 2,
                    "actions": ["save", "restore", "erase"],
                }
        raise AssertionError(f"unexpected call {st.cfg.name} {method} {path}")

    handoff._raw_req = fake_raw_req

    await handoff.reconcile_startup()

    st1 = app.pool.states["b1"]
    st2 = app.pool.states["b2"]

    assert st1.slotops_fenced is True
    assert st1.slotops_fence_reason and "same-epoch" in st1.slotops_fence_reason
    assert st1.operation_blocked is True
    assert st1.healthy is False
    # Ledger preserved intact (not aborted_epoch, not acked, not deleted)
    assert _row_state(db1, op1) == "pending"

    # b2 reconciled cleanly and remains healthy and eligible
    assert st2.slotops_fenced is False
    assert st2.operation_blocked is False
    assert st2.healthy is True
    assert _row_state(db2, op2) == "aborted_epoch"

    info = RequestInfo(model="m1", messages=[], has_image=False, est_prompt_tokens=10, max_tokens=10)
    assert [s.cfg.name for s in app.pool._eligible(info, set())] == ["b2"]
    assert [s.cfg.name for s in app.pool._eligible(info, set(), blocked_ok=True)] == ["b2"]
    assert app.pool.dirty_blocked(info) == []

    # /health reports 200 with b2 up and b1 down
    resp = await EndpointsMixin.health(app, None)
    assert resp.status == 200
    body = json.loads(resp.text)
    assert body["backends_up"] == ["b2"]
    assert body["backends_down"] == ["b1"]
    assert app.pool.health_snapshot()["b1"]["slotops_fenced"] is True


@pytest.mark.asyncio
async def test_operation_blocked_not_clobbered_while_slotops_fenced(tmp_path):
    """_refresh_backend_busy and _release_lost_dirty must not clear operation_blocked when slotops_fenced."""
    cfg = make_cfg([{"name": "b1", "url": "http://127.0.0.1:18001", "np": 1, "prefill_tps": 500, "decode_tps": 30}])
    pool = Pool(cfg)
    st = pool.states["b1"]
    st.slotops_fenced = True
    st.slotops_fence_reason = "same-epoch 404"
    st.slot_dirty = {0: RequestInfo(model="m1", messages=[], has_image=False, est_prompt_tokens=10, max_tokens=10)}
    st.dirty_epoch = {0: "ep-old"}
    st.dirty_fenced = True
    st.sync_operation_blocked()
    assert st.operation_blocked is True

    handoff = ColdHandoff.__new__(ColdHandoff)
    handoff._quarantined_holds = {}
    handoff._refresh_backend_busy(st)
    assert st.operation_blocked is True

    class _DirtyApp(DirtyMixin):
        def __init__(self, cfg_obj, pool_obj):
            self.cfg = cfg_obj
            self.pool = pool_obj
            self.metrics = SimpleNamespace(dirty_fence_release=lambda *a, **kw: None)
            self.sessions = SimpleNamespace(sid=lambda info: None, entries={})

        async def _engine_epoch(self, st_obj, model):
            return "ep-new"

    dapp = _DirtyApp(cfg, pool)
    released = await dapp._release_lost_dirty(st)
    assert released is True
    assert st.dirty_fenced is False
    assert st.slotops_fenced is True
    assert st.operation_blocked is True


@pytest.mark.asyncio
async def test_health_loop_holds_fence_on_same_epoch_and_recovers_on_new_epoch(tmp_path):
    """Health 200 on same-epoch must not mark_ok; new epoch re-reconciles and restores healthy."""
    b1 = BackendCfg(
        name="b1",
        url="http://127.0.0.1:18001",
        np=1,
        prefill_tps=500,
        decode_tps=30,
        models=("m1",),
        engine_id="eng-1",
        engine_owner="backend:b1",
        slotops_ledger_dir=str(tmp_path),
    )
    cfg = Config(
        backends=[b1],
        settings=Settings(
            handoff_target_dir=str(tmp_path / "snapshots"),
            health_timeout_s=0.5,
        ),
    )
    db1 = _backend_db_path(tmp_path, "b1")
    _, op1 = _seed_pending_slotop(
        db1,
        owner="${PUBLIC_VALUE_004}:b1",
        engine_id="eng-1",
        engine_epoch="ep-1",
        endpoint=b1.url,
    )

    class _HealthApp(HealthSampleMixin):
        def __init__(self):
            self.cfg = cfg
            self.pool = Pool(cfg)
            self.modes = {}
            self.scheduler = _FakeScheduler({"b1"})
            self.tier_backends = set()
            self.swap35 = None
            self.engine_epoch_now = "ep-1"
            self.engine = SimpleNamespace(
                target=lambda st: st.cfg.url,
                health=self._fake_health,
            )
            self.cold_handoff = ColdHandoff.__new__(ColdHandoff)
            self.cold_handoff.app = self
            self.cold_handoff.s = cfg.settings
            self.cold_handoff.slot_operations = {}
            self.cold_handoff._quarantined_holds = {}
            self.cold_handoff.cleanup = lambda filename: None
            self.cold_handoff.recover_published_operation = lambda st, metadata, result: None
            self.cold_handoff._raw_req = self._fake_raw_req

        async def _fake_health(self, target, timeout=None):
            return SimpleNamespace(ok=True, reason="ok", loading=False, progress=None)

        async def _fake_raw_req(self, st, method, path, body):
            if path == "/slot-operations":
                return {
                    "capability": CAPABILITY,
                    "supported": True,
                    "engine_id": "eng-1",
                    "engine_epoch": self.engine_epoch_now,
                    "owner": "backend:b1",
                    "next_seq": 2,
                    "actions": ["save", "restore", "erase"],
                }
            if path == f"/slot-operations/{op1}":
                raise _FakeHttpError(404, "unknown operation")
            raise AssertionError(f"unexpected {method} {path}")

        def _leave_loading(self, st, motivo="ok"):
            pass

        def _schedule_tier_retry(self):
            pass

    happ = _HealthApp()
    await happ.cold_handoff.reconcile_startup()
    st = happ.pool.states["b1"]
    assert st.slotops_fenced is True
    assert st.healthy is False

    # Sample 1: /health is 200, but engine_epoch is still ep-1 -> stays fenced & unhealthy
    await happ._check(st)
    assert st.slotops_fenced is True
    assert st.operation_blocked is True
    assert st.healthy is False
    assert _row_state(db1, op1) == "pending"
    assert happ.scheduler.calls[-1] == ("b1", False)

    # Sample 2: engine restarted with new epoch ep-2 -> re-reconciles, retires row, restores healthy
    happ.engine_epoch_now = "ep-2"
    await happ._check(st)
    assert st.slotops_fenced is False
    assert st.operation_blocked is False
    assert st.healthy is True
    assert _row_state(db1, op1) == "aborted_epoch"
    assert happ.scheduler.calls[-1] == ("b1", True)


@pytest.mark.asyncio
async def test_router_backend_same_epoch_404_isolated_and_marked_broken(tmp_path):
    """Router backend with same-epoch 404 in child model does not crash reconcile_startup."""
    r1 = BackendCfg(
        name="r1",
        url="http://127.0.0.1:18003",
        np=1,
        prefill_tps=500,
        decode_tps=30,
        router=True,
        modes={"m1": ("m1-id",)},
        default_mode="m1",
        mode_policy=ModePolicy(op_timeout_s=0.5, poll_s=0.01),
        slotops_ledger_dir=str(tmp_path),
        model_engine_ids={"m1-id": "eng-r1"},
        model_engine_owners={"m1-id": "router:r1"},
    )
    cfg = Config(
        backends=[r1],
        settings=Settings(
            handoff_target_dir=str(tmp_path / "snapshots"),
        ),
    )
    app = App.__new__(App)
    app.cfg = cfg
    app.pool = Pool(cfg)
    app.metrics = None
    app.swap35 = SimpleNamespace(blocking_switch=lambda: False)
    app.tier_worker = None
    app.kv_privacy = None
    app._flush_dirty = lambda *a, **kw: None
    app.session = None

    st = app.pool.states["r1"]
    manager = app._make_modes(st)
    st.modes = manager
    app.modes = {"r1": manager}

    ops = manager.ctl.slot_operations_for("m1-id")
    op_id, _, _, _ = ops._record(
        "ep-r1",
        1,
        "save",
        0,
        "r1-slot-0.bin",
        {"id_slot": 0, "filename": "r1-slot-0.bin"},
        metadata={"kind": "mode", "model": "m1-id", "slot": 0, "filename": "r1-slot-0.bin"},
        engine_owner="router:r1",
    )

    async def fake_slotop_req(method, path, body):
        if path == "/slot-operations":
            return {
                "capability": CAPABILITY,
                "supported": True,
                "engine_id": "eng-r1",
                "engine_epoch": "ep-r1",
                "owner": "router:r1",
                "next_seq": 2,
                "actions": ["save", "restore", "erase"],
            }
        if path == f"/slot-operations/{op_id}":
            raise _FakeHttpError(404, "unknown operation")
        raise AssertionError(f"unexpected {method} {path}")

    manager.ctl.slotop_request = lambda model: fake_slotop_req

    handoff = ColdHandoff.__new__(ColdHandoff)
    handoff.app = app
    handoff.s = cfg.settings
    handoff.slot_operations = {}
    handoff._quarantined_holds = {}
    handoff.cleanup = lambda filename: None
    handoff.recover_published_operation = lambda st, metadata, result: None

    await handoff.reconcile_startup()

    assert st.slotops_fenced is True
    assert st.operation_blocked is True
    assert st.healthy is False
    assert manager.broken is True
    assert manager.block_switch() is True


@pytest.mark.asyncio
async def test_swap35_reconcile_isolates_same_epoch_404(tmp_path):
    """Swap35.reconcile() catches SlotOperationError(404), fences source, and does not crash."""
    b_src = BackendCfg(
        name="src35",
        url="http://127.0.0.1:18004",
        np=1,
        prefill_tps=500,
        decode_tps=30,
        models=("m35",),
    )
    cfg = Config(backends=[b_src])
    app = App.__new__(App)
    app.cfg = cfg
    app.pool = Pool(cfg)
    app.metrics = SimpleNamespace(handoffs={"reconcile_failed": 0}, handoff_stages=lambda s: None)
    app.tiers = SimpleNamespace()
    app.tiers_for = lambda name: app.tiers if name == "src35" else None

    swap_cfg = SimpleNamespace(
        enabled=True,
        source="src35",
        target="dst",
        models=("m35",),
        router_model="m35",
        ctl_url="http://127.0.0.1:18099",
        ledger_dir=str(tmp_path),
        engine_id="eng-src35",
        engine_owner="handoff35:prefill",
        reconcile_timeout_s=0.5,
        stage_timeout_s=0.5,
        close_timeout_s=0.5,
    )
    swap = Swap35.__new__(Swap35)
    swap.app = app
    swap.s = swap_cfg
    swap.ready = True
    swap.active = False
    swap.last_error = ""
    swap._source_ops = None

    db_swap = tmp_path / "handoff35-prefill-slotops.sqlite3"
    _, op_swap = _seed_pending_slotop(
        db_swap,
        owner="${PUBLIC_VALUE_005}35:prefill",
        engine_id="eng-src35",
        engine_epoch="ep-swap",
        endpoint=swap_cfg.ctl_url,
    )

    class _FakeCtl:
        async def call(self, method, path, body=None, timeout=None):
            if method == "GET" and path == "/state":
                return {
                    "open": True,
                    "kv_tiers_v1": {
                        "enforced": True,
                        "shared_namespace": True,
                        "ack_before_close": True,
                    },
                }
            raise AssertionError(f"unexpected ctl call {method} {path}")

        async def engine(self, method, path, body=None, timeout=None):
            if path == "/slot-operations":
                return {
                    "capability": CAPABILITY,
                    "supported": True,
                    "engine_id": "eng-src35",
                    "engine_epoch": "ep-swap",
                    "owner": "handoff35:prefill",
                    "next_seq": 2,
                    "actions": ["save", "restore", "erase"],
                }
            if path == f"/slot-operations/{op_swap}":
                raise _FakeHttpError(404, "unknown operation")
            raise AssertionError(f"unexpected engine call {method} {path}")

    swap.ctl = _FakeCtl()

    await swap.reconcile()

    src = app.pool.states["src35"]
    assert swap.ready is False
    assert "reconcile:" in swap.last_error
    assert src.slotops_fenced is True
    assert src.operation_blocked is True
    assert src.healthy is False
    assert _row_state(db_swap, op_swap) == "pending"


def _make_fake_tier_store(db_path: Path):
    """In-process SQLite store double for LedgerTierAdapter (no fcntl needed on Windows)."""
    from contextlib import contextmanager

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE IF NOT EXISTS generations (id TEXT PRIMARY KEY, state TEXT NOT NULL, reserved INTEGER NOT NULL DEFAULT 0)")
    conn.execute("CREATE TABLE IF NOT EXISTS heads (key TEXT PRIMARY KEY, generation TEXT NOT NULL)")
    conn.execute("CREATE TABLE IF NOT EXISTS pins (token TEXT PRIMARY KEY, generation TEXT NOT NULL)")
    conn.commit()
    conn.close()

    class _FakeStore:
        def __init__(self):
            self.hot = db_path.parent / "hot"
            self.cold = db_path.parent / "cold"
            self.hot.mkdir(exist_ok=True)
            self.cold.mkdir(exist_ok=True)
            self._issues: list[tuple[str, str]] = []

        @contextmanager
        def lock(self, nonblocking=False):
            c = sqlite3.connect(db_path)
            c.row_factory = sqlite3.Row
            try:
                yield c
                c.commit()
            finally:
                c.close()

        def recover(self):
            return list(self._issues)

        def stats(self):
            with self.lock() as db:
                reserved = db.execute("SELECT coalesce(sum(reserved), 0) FROM generations").fetchone()[0]
                pins = db.execute("SELECT count(*) FROM pins").fetchone()[0]
                states = dict(db.execute("SELECT state, count(*) FROM generations GROUP BY state").fetchall())
            return {
                "hot_bytes": 0,
                "cold_bytes": 0,
                "reserved_bytes": reserved,
                "pins": pins,
                "inflight_bytes": 0,
                "corrupt_generations": 0,
                "audit": None,
                "prefetch": None,
                "budget": {},
                "states": states,
            }

        def path(self, root, gid, stage=False):
            return root / gid

    return _FakeStore()


@pytest.mark.asyncio
async def test_boot_with_tiers_and_two_backends_quarantined_ref_preserved(tmp_path):
    """Quarantined tier ref/saving/pin of isolated backend does not block global boot; shared failures still block."""
    if "fcntl" not in sys.modules:
        sys.modules["fcntl"] = SimpleNamespace(LOCK_EX=2, LOCK_NB=4, flock=lambda *a, **kw: None)  # type: ignore[assignment]
    from pool_proxy.kvtier_ledger import LedgerTierAdapter

    b1 = BackendCfg(
        name="b1",
        url="http://127.0.0.1:18011",
        np=1,
        prefill_tps=500,
        decode_tps=30,
        models=("m1",),
        engine_id="eng-1",
        engine_owner="backend:b1",
        slotops_ledger_dir=str(tmp_path),
    )
    b2 = BackendCfg(
        name="b2",
        url="http://127.0.0.1:18012",
        np=1,
        prefill_tps=500,
        decode_tps=30,
        models=("m1",),
        engine_id="eng-2",
        engine_owner="backend:b2",
        slotops_ledger_dir=str(tmp_path),
    )
    cfg = Config(backends=[b1, b2], settings=Settings(kv_tiers_enabled=True))
    app = App.__new__(App)
    app.cfg = cfg
    app.pool = Pool(cfg)
    app.swap35 = None
    app.kv_tiers_blocker = "save_budget_v1_unverified"
    app.tier_worker = SimpleNamespace(task=None, start=lambda: None, request=lambda: None)

    store = _make_fake_tier_store(tmp_path / "tier-index.sqlite3")
    adapter = LedgerTierAdapter(store, worker=app.tier_worker, phase_log=False)
    app.tiers = adapter

    # Seed quarantined save + restore pin belonging to isolated backend b1
    b1_ident = json.dumps({
        "op_id": "op-b1-save",
        "owner": "backend:b1",
        "engine_id": "eng-1",
        "engine_epoch": "ep-1",
        "owner_seq": 1,
        "action": "save",
        "slot": 0,
        "filename": "state.bin",
        "endpoint": "http://127.0.0.1:18011",
        "model": "m1",
    }, sort_keys=True)
    b1_restore_ident = json.dumps({
        "op_id": "op-b1-rest",
        "owner": "backend:b1",
        "engine_id": "eng-1",
        "engine_epoch": "ep-1",
        "owner_seq": 2,
        "action": "restore",
        "slot": 0,
        "filename": "state.bin",
        "endpoint": "http://127.0.0.1:18011",
        "model": "m1",
    }, sort_keys=True)
    with store.lock() as db:
        db.execute("INSERT INTO generations VALUES ('gid-b1', 'saving', 4096)")
        db.execute(
            "INSERT INTO operation_refs VALUES ('ref-b1-save', 'save', 'k1', 'gid-b1', NULL, ?, NULL, 'bound')",
            (b1_ident,),
        )
        db.execute("INSERT INTO pins VALUES ('pin-b1', 'gid-hot')")
        db.execute(
            "INSERT INTO operation_refs VALUES ('ref-b1-rest', 'restore', 'k2', 'gid-hot', 'pin-b1', ?, NULL, 'bound')",
            (b1_restore_ident,),
        )
    store._issues = [("gid-b1", "saving; exact engine/caller reconciliation required")]

    # Isolate b1 (as reconcile_startup does on same-epoch 404); b2 stays healthy
    st1 = app.pool.states["b1"]
    st1.slotops_fenced = True
    st1.slotops_fence_reason = "same-epoch 404"
    st1.sync_operation_blocked()
    app.pool.mark_failure(st1, hard=True, reason="slotops_same_epoch_404")

    app.kv_tiers_blocker = None
    ok = await app._finish_tier_activation()
    assert ok is True
    assert app.kv_tiers_blocker is None

    # Ledger & reservations preserved intact
    with store.lock() as db:
        assert db.execute("SELECT phase FROM operation_refs WHERE ref='ref-b1-save'").fetchone()[0] == "bound"
        assert db.execute("SELECT state, reserved FROM generations WHERE id='gid-b1'").fetchone()[:] == ("saving", 4096)
        assert db.execute("SELECT token FROM pins WHERE token='${TEST_SECRET_001}'").fetchone()[0] == "pin-b1"

    # Unisolated / shared failure MUST still block global boot
    store._issues.append(("gid-corrupt", "cold missing/corrupt; HOLD"))
    ok_corrupt = await app._finish_tier_activation()
    assert ok_corrupt is False
    assert app.kv_tiers_blocker == "tier_reconcile_required"

    # Unbound (identity=NULL) operation_ref MUST also block global boot
    store._issues.pop()
    with store.lock() as db:
        db.execute("INSERT INTO operation_refs VALUES ('ref-unbound', 'save', 'k3', 'gid-b1', NULL, NULL, NULL, 'reserved')")
    ok_unbound = await app._finish_tier_activation()
    assert ok_unbound is False
    assert app.kv_tiers_blocker == "tier_reconcile_required"


@pytest.mark.asyncio
async def test_capability_404_is_not_same_epoch_proof(tmp_path):
    """HTTP 404 on GET /slot-operations (capability) must not be classified as same-epoch 404."""
    b1 = BackendCfg(
        name="b1",
        url="http://127.0.0.1:18021",
        np=1,
        prefill_tps=500,
        decode_tps=30,
        models=("m1",),
        engine_id="eng-1",
        engine_owner="backend:b1",
        slotops_ledger_dir=str(tmp_path),
    )
    cfg = Config(backends=[b1], settings=Settings(handoff_target_dir=str(tmp_path / "snaps")))
    app = App.__new__(App)
    app.cfg = cfg
    app.pool = Pool(cfg)
    app.modes = {}
    app.tiers = None

    db1 = _backend_db_path(tmp_path, "b1")
    _seed_pending_slotop(
        db1,
        owner="${PUBLIC_VALUE_004}:b1",
        engine_id="eng-1",
        engine_epoch="ep-1",
        endpoint=b1.url,
    )

    handoff = ColdHandoff.__new__(ColdHandoff)
    handoff.app = app
    handoff.s = cfg.settings
    handoff.slot_operations = {}
    handoff._quarantined_holds = {}
    handoff.cleanup = lambda filename: None
    handoff.recover_published_operation = lambda st, metadata, result: None

    async def cap_404(st, method, path, body):
        if path == "/slot-operations":
            raise _FakeHttpError(404, "capability endpoint missing")
        raise AssertionError(f"unexpected {method} {path}")

    handoff._raw_req = cap_404

    with pytest.raises(Exception) as exc_info:
        await handoff.reconcile_startup()
    assert getattr(exc_info.value, "status", None) == 404
    assert getattr(exc_info.value, "same_epoch_unknown", False) is False
    assert app.pool.states["b1"].slotops_fenced is False


@pytest.mark.asyncio
async def test_swap35_reconcile_propagates_non_404_error(tmp_path):
    """Swap35.reconcile() must propagate non-404 SlotOperationError instead of swallowing it."""
    b_src = BackendCfg(
        name="src35",
        url="http://127.0.0.1:18024",
        np=1,
        prefill_tps=500,
        decode_tps=30,
        models=("m35",),
    )
    cfg = Config(backends=[b_src])
    app = App.__new__(App)
    app.cfg = cfg
    app.pool = Pool(cfg)
    app.metrics = SimpleNamespace(handoffs={"reconcile_failed": 0}, handoff_stages=lambda s: None)
    app.tiers = SimpleNamespace()
    app.tiers_for = lambda name: app.tiers if name == "src35" else None

    swap_cfg = SimpleNamespace(
        enabled=True,
        source="src35",
        target="dst",
        models=("m35",),
        router_model="m35",
        ctl_url="http://127.0.0.1:18099",
        ledger_dir=str(tmp_path),
        engine_id="eng-src35",
        engine_owner="handoff35:prefill",
        reconcile_timeout_s=0.1,
        stage_timeout_s=0.1,
        close_timeout_s=0.1,
    )
    swap = Swap35.__new__(Swap35)
    swap.app = app
    swap.s = swap_cfg
    swap.ready = True
    swap.active = False
    swap.last_error = ""
    swap._source_ops = None

    db_swap = tmp_path / "handoff35-prefill-slotops.sqlite3"
    _seed_pending_slotop(
        db_swap,
        owner="${PUBLIC_VALUE_005}35:prefill",
        engine_id="eng-src35",
        engine_epoch="ep-swap",
        endpoint=swap_cfg.ctl_url,
    )

    class _FakeCtl:
        async def call(self, method, path, body=None, timeout=None):
            if method == "GET" and path == "/state":
                return {
                    "open": True,
                    "kv_tiers_v1": {"enforced": True, "shared_namespace": True, "ack_before_close": True},
                }
            raise AssertionError(f"unexpected ctl call {method} {path}")

        async def engine(self, method, path, body=None, timeout=None):
            if path == "/slot-operations":
                raise _FakeHttpError(500, "internal error")
            raise AssertionError(f"unexpected engine call {method} {path}")

    swap.ctl = _FakeCtl()

    with pytest.raises(Exception) as exc_info:
        await swap.reconcile()
    assert getattr(exc_info.value, "status", None) == 500
    assert swap.ready is False
    assert "reconcile:" in swap.last_error


@pytest.mark.asyncio
async def test_health_and_mode_manager_do_not_clear_external_slotops_fence(tmp_path):
    """ModeManager health(True)/_recover and Pool.mark_ok must never clear slotops_fenced."""
    r1 = BackendCfg(
        name="r1",
        url="http://127.0.0.1:18033",
        np=1,
        prefill_tps=500,
        decode_tps=30,
        router=True,
        modes={"m1": ("m1-id",)},
        default_mode="m1",
        mode_policy=ModePolicy(op_timeout_s=0.5, poll_s=0.01),
        slotops_ledger_dir=str(tmp_path),
        model_engine_ids={"m1-id": "eng-r1"},
        model_engine_owners={"m1-id": "router:r1"},
    )
    cfg = Config(backends=[r1], settings=Settings(handoff_target_dir=str(tmp_path / "snaps")))
    app = App.__new__(App)
    app.cfg = cfg
    app.pool = Pool(cfg)
    app.metrics = None
    app.swap35 = SimpleNamespace(blocking_switch=lambda: False)
    app.tier_worker = None
    app.kv_privacy = None
    app._flush_dirty = lambda *a, **kw: None
    app.session = None

    st = app.pool.states["r1"]
    manager = app._make_modes(st)
    manager.mode = "m1"
    st.modes = manager
    st.slotops_fenced = True
    st.slotops_fence_reason = "same-epoch 404"
    st.sync_operation_blocked()
    app.pool.mark_failure(st, hard=True, reason="slotops_same_epoch_404")
    manager.broken = True

    # Pool.mark_ok must be a no-op while slotops_fenced
    app.pool.mark_ok(st)
    assert st.healthy is False
    assert st.slotops_fenced is True

    # ModeManager.on_health(True) must not clear slotops_fenced or mark_ok
    manager.on_health(True)
    assert st.slotops_fenced is True
    assert st.healthy is False

    # ModeManager._healthy() and _recover() must respect external_fence
    manager._healthy()
    assert manager.broken is True
    assert st.slotops_fenced is True

    async def _noop(*a, **kw):
        return None

    manager._set_mode = _noop
    manager._apply = _noop
    manager._restore = _noop
    manager._ensure_lifecycle_clear = _noop
    await manager.recover()
    assert manager.broken is True
    assert st.slotops_fenced is True
    assert st.healthy is False

    # HealthSampleMixin._reconcile_slotops_fence without any reconciler must not clear fence
    happ = HealthSampleMixin.__new__(HealthSampleMixin)
    happ.cfg = cfg
    happ.cold_handoff = None
    happ.swap35 = None
    assert await happ._reconcile_slotops_fence(st) is False
    assert st.slotops_fenced is True
