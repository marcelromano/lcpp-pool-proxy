"""CPU replay: real queue, pressure policy, v4 adapter and cold cascade; no GPU/HTTP."""
from __future__ import annotations

import asyncio
import json
import struct
from pathlib import Path

import pytest

from pool_proxy import config
from pool_proxy.config.schema import VaultColdTierCfg
from pool_proxy.kv.state_header import MAGIC_REPLAY
from pool_proxy.scheduler import GlobalScheduler
from pool_proxy.scheduler.migration import MigrationOutcome, MigrationTrigger
from pool_proxy.scheduler.queue import BackpressureReject, Priority
from pool_proxy.units import EndpointFacts
from pool_proxy.virtual_slots import VirtualSlotPolicy
from test_r0_scheduler import FakeParkAndTransport, FakeProbe

AMD, RTX = "backend-d", "backend-cd"
BOARDS = {AMD, RTX}
TOKENS = 131_087
SIZE = 1024  # scaled disk footprint; token counts and admission/restore logic are not scaled
LAYOUT = "ss-9a370dfc9404cc13"
CONFIG = Path(__file__).resolve().parents[2] / "deploy/config-t2318-combined.yaml"


class SlotOps(FakeParkAndTransport):
    def __init__(self, hot, contract, backends):
        super().__init__(None)
        self.hot = hot
        self.ready = dict.fromkeys(BOARDS, True)
        self.slots = {}
        self.decoding = set()
        self.save_gate = None
        self.saving = asyncio.Event()
        self.facts = {b: EndpointFacts(
            model_path=backends[b].handoff_model_path, gguf_sha256="1" * 64,
            cache_type_k=contract.cache_type_k, cache_type_v=contract.cache_type_v,
            ctx_slot=backends[b].ctx_max, state_contract={
                "contract": "slot-state", "family": contract.family,
                "kv_layout": contract.kv_layout, "state_version": 4,
                "state_layout": LAYOUT, "read_versions": [4], "write_versions": [4],
            }) for b in BOARDS}

    async def save_state(self, backend, model, *, slot, session_id):
        assert slot == 0 and backend not in self.decoding
        sid, tokens = self.slots[backend]
        assert sid == session_id
        if self.save_gate is not None:
            self.saving.set()
            await self.save_gate.wait()
            assert backend not in self.decoding and self.slots[backend] == (sid, tokens)
        filename = f"unit-{backend}-{slot}-{len(self.events)}.bin"
        payload = struct.pack("<4I", MAGIC_REPLAY, 4, 0x9A370DFC, 0x9404CC13)
        payload += json.dumps([backend, sid, tokens, "mtp-v4"]).encode()
        (self.hot / filename).write_bytes(payload.ljust(SIZE, b" "))
        self.events.append(("save_v4", backend, sid, tokens))
        return {"filename": filename, "bytes": SIZE, "tokens": tokens}

    async def restore_state(self, backend, handle, model, *, target_slot, session_id):
        assert target_slot == 0 and backend not in self.decoding
        blob = (self.hot / handle["filename"]).read_bytes()
        assert struct.unpack_from("<II", blob) == (MAGIC_REPLAY, 4)
        source, sid, tokens, draft = json.loads(blob[16:])
        assert sid == session_id and draft == "mtp-v4"
        self.slots[backend] = sid, tokens
        self.events.append(("restore_v4", source, backend, sid, tokens))
        return True


def test_deploy_scopes_virtual_slots_and_keeps_product_budgets():
    cfg = config.load(str(CONFIG))
    virt = VirtualSlotPolicy(cfg.settings.units.scheduler.virtual_slots)
    assert virt.cfg.host_cap_bytes == 0 and cfg.settings.units.scheduler.vault.cold.enabled
    assert all(virt.applies(b, "qwen4") for b in BOARDS)
    assert not virt.applies("backend-b", "35b")
    assert not virt.applies("backend-ca", "inkling")
    assert virt.park_ceiling("35b") == 3_758_096_384
    assert virt.park_ceiling("inkling") == 5_368_709_120
    assert virt.kv_bytes(TOKENS, "qwen4") >= 2_015_600_356  # F-963 measured blob
    assert virt.kv_bytes(262_144, "qwen4") < virt.park_ceiling("qwen4") == 4_294_967_296
    assert virt.park_s(1_200_000_000, virt.cfg.profile) == 1.0
    assert virt.restore_s(1_350_000_000, virt.cfg.profile) == 1.0


@pytest.fixture
def replay(tmp_path, monkeypatch):
    monkeypatch.setattr("pool_proxy.virtual_slots.KV_RECLAIM_SIDECAR_BYTES", 0)
    created = []

    def make(*, host_cap=0, cold_enabled=True):
        cfg = config.load(str(CONFIG))
        amd = next(b for b in cfg.backends if b.name == AMD)
        amd.np, amd.kv_unified_ctx = 1, 0  # F-964/F-965 modelam o cenario np=1
        units = cfg.settings.units
        units.default_mode = "S-Q4"
        units.scheduler.health_fail_closed = False
        units.scheduler.rx_thermal_gate = False
        units.scheduler.gpu_queue_sources = {}  # no external GPU window tickets in CPU replay
        virt = units.scheduler.virtual_slots
        virt.host_cap_bytes = host_cap
        virt.kv_bytes_products["qwen4"] = {"base_bytes": SIZE}
        vault = units.scheduler.vault
        vault.max_bytes = SIZE + SIZE // 2
        vault.tmpfs_bytes = vault.pool.tmpfs_bytes = 64 * SIZE
        vault.min_free_bytes = vault.pool.min_free_bytes = SIZE
        vault.handoff_slack_bytes = vault.pool.handoff_slack_bytes = SIZE
        vault.pool.classes = {"parks": {"of": "vault"}}
        vault.cold.enabled = cold_enabled
        vault.cold.codec_checkpoints = "all"
        vault.cold.offload_min_priority = 0
        vault.cold.tiers = [VaultColdTierCfg(dir=str(tmp_path / name), cap_bytes=cap)
                            for name, cap in (("ssd", SIZE), ("tank", 32 * SIZE))]
        vault.cold.dir = vault.cold.tiers[0].dir
        vault.cold.cap_bytes = SIZE
        hot = tmp_path / "hot"
        hot.mkdir()
        backends = {b.name: b for b in cfg.backends}
        ops = SlotOps(hot, units.handoff.per_product["qwen4"], backends)
        sched = GlobalScheduler(units, backends, ops=ops, host_probe=FakeProbe(),
                                snapshot_dir=str(hot), vault_index_dir=str(tmp_path / "index"))
        created.append(sched)
        assert set(sched.boards) == BOARDS
        assert all(b.slots_total == 1 and b.slot_pick == "proxy" for b in sched.boards.values())
        return sched, ops

    yield make
    for sched in created:
        sched.vault_cold.close()


async def admit(sched, sid, turn=1, *, only=None):
    return await sched.submit(
        request_id=f"{sid}-{turn}", session_id=sid, product="qwen4",
        prompt_tokens=TOKENS + 64 * (turn - 1), max_tokens=64,
        priority=Priority.AGENTIC_BATCH, timeout_s=5,
        exclude=(BOARDS - {only}) if only else (),
    )


def begin(ops, lease):
    assert lease.board not in ops.decoding
    if lease.cache_reuse_tokens:
        assert ops.slots[lease.board] == (lease.session_id, lease.cache_reuse_tokens)
    ops.decoding.add(lease.board)


async def finish(sched, ops, lease, tokens=TOKENS):
    ops.slots[lease.board] = lease.session_id, tokens
    ops.decoding.remove(lease.board)
    await sched.complete_turn(lease, tokens, save_checkpoint=False)
    lease.release()


@pytest.mark.asyncio
async def test_four_concurrent_agents_restore_v4_and_save_prefill(replay):
    sched, ops = replay()
    # A/B are decoding while C/D queue: all four agents compete over np=1 + np=1.
    a, b = await asyncio.gather(admit(sched, "a"), admit(sched, "b"))
    assert {a.board, b.board} == BOARDS
    for lease in (a, b):
        begin(ops, lease)
    c_task, d_task = (asyncio.create_task(admit(sched, sid)) for sid in ("c", "d"))
    await asyncio.sleep(0)
    assert len(sched.queue) == 2 and not ops.events
    assert not c_task.done() and not d_task.done()
    await finish(sched, ops, a)
    c = await c_task
    begin(ops, c)
    assert not d_task.done() and all(event[2] != "b" for event in ops.events)
    await finish(sched, ops, b)
    d = await d_task
    begin(ops, d)
    assert {event[2] for event in ops.events if event[0] == "save_v4"} == {"a", "b"}
    assert await asyncio.to_thread(sched.vault_cold.wait_idle)
    sched.sweep_vault()
    assert sched.vault.get("a").v4_cold and sched.vault.get("a").v4_snapshot is None
    assert not sched.virt.stats.refused.get("host_cap")

    # Return on opposite boards. At least A has to promote from disk.
    for lease in (c, d):
        await finish(sched, ops, lease)
    first_round = {lease.session_id: lease.board for lease in (a, b, c, d)}
    avoided = 0
    for sid in first_round:
        dest = next(iter(BOARDS - {first_round[sid]}))
        lease = await admit(sched, sid, 2, only=dest)
        assert lease.board == dest and lease.migrated
        assert lease.migration_result.outcome == MigrationOutcome.WARM_V4
        assert lease.cache_reuse_tokens == TOKENS
        avoided += lease.cache_reuse_tokens
        begin(ops, lease)
        await finish(sched, ops, lease, tokens=TOKENS + 64)
    assert {(e[1], e[2]) for e in ops.events if e[0] == "restore_v4"} == {
        (AMD, RTX), (RTX, AMD)}
    # Relative to 4 completely cold second turns; excludes I/O and decode, not a TTFT claim.
    assert avoided == 524_348
    assert 4 * (TOKENS + 64) - avoided == 256


@pytest.mark.asyncio
@pytest.mark.parametrize("disposable", [False, True])
async def test_f965_one_shot_does_not_park_long_idle_agent(replay, disposable):
    sched, ops = replay()
    sched.cfg.virtual_slots.min_park_tokens = 4096  # exercise configured short-KV discard
    agent = await admit(sched, "agent", only=AMD)
    begin(ops, agent)
    await finish(sched, ops, agent)
    if disposable:
        short = await sched.submit("short", "qwen4", 100, 32, exclude={AMD})
        begin(ops, short)
        await finish(sched, ops, short, tokens=132)
    # AMD has lower modeled pressure but would need a long save + later restore.
    sched.boards[RTX].queued = 1
    one_shot = await sched.submit("one-shot", "qwen4", 100, 32)
    assert one_shot.board == RTX and one_shot.cache_reuse_tokens == 0
    assert not ops.events and not sched.vault.snapshotted()
    assert sched.virt.stats.discarded_small == int(disposable)
    assert ops.slots[AMD] == ("agent", TOKENS)
    begin(ops, one_shot)
    await finish(sched, ops, one_shot, tokens=132)
    returned = await admit(sched, "agent", 2, only=AMD)
    assert returned.cache_reuse_tokens == TOKENS and not ops.events
    returned.release()


@pytest.mark.asyncio
@pytest.mark.parametrize("parked,aged", [(False, False), (True, False), (False, True)])
async def test_f965_saturated_queue_dispatches_cache_hit_until_cold_wait_limit(replay, parked, aged):
    sched, ops = replay()
    now = 100.0
    sched.clock = lambda: now
    agent = await admit(sched, "agent", only=AMD)
    begin(ops, agent)
    if parked:
        await finish(sched, ops, agent)
        blocker = await admit(sched, "blocker", only=AMD)
        assert sched.vault.get("agent").v4_snapshot is not None
        begin(ops, blocker)
    else:
        blocker = agent
    other = await admit(sched, "other", only=RTX)
    begin(ops, other)

    # Both are interactive: no batch priority boost can account for this ordering.
    cold = asyncio.create_task(sched.submit("cold", "qwen4", TOKENS, 64, exclude={RTX}))
    await asyncio.sleep(0)
    now += 1
    continuation = asyncio.create_task(sched.submit("agent", "qwen4", TOKENS + 64, 64, exclude={RTX}))
    await asyncio.sleep(0)
    assert len(sched.queue) == 2 and not cold.done() and not continuation.done()
    if aged:
        now = 100.0 + sched.cfg.batch_max_wait_boost_s
    await finish(sched, ops, blocker)

    first, second = (cold, continuation) if aged else (continuation, cold)
    lease = await asyncio.wait_for(first, 2)
    assert not second.done()
    assert lease.cache_reuse_tokens == (0 if aged else TOKENS)
    if not aged:
        assert TOKENS + 64 - lease.cache_reuse_tokens == 64
        assert any(e[0] == "restore_v4" for e in ops.events) == parked
    begin(ops, lease)
    await finish(sched, ops, lease)
    remaining = await asyncio.wait_for(second, 2)
    if aged:
        assert remaining.cache_reuse_tokens == TOKENS
    remaining.release()
    await finish(sched, ops, other)


@pytest.mark.asyncio
async def test_park_fences_idle_victim_until_save_ack(replay):
    sched, ops = replay()
    a = await admit(sched, "a", only=AMD)
    begin(ops, a)
    await finish(sched, ops, a)
    ops.save_gate = asyncio.Event()
    b_task = asyncio.create_task(admit(sched, "b", only=AMD))
    await asyncio.wait_for(ops.saving.wait(), 2)
    a_task = asyncio.create_task(admit(sched, "a", 2))  # other board is free
    await asyncio.sleep(0)
    assert not a_task.done() and not ops.events
    ops.save_gate.set()
    b, returned = await asyncio.gather(b_task, a_task)
    assert returned.board == RTX and returned.cache_reuse_tokens == TOKENS
    b.release()
    returned.release()


@pytest.mark.asyncio
async def test_pressure_migrates_latest_live_turn_not_stale_park(replay):
    sched, ops = replay()
    for sid in ("a", "b"):
        lease = await admit(sched, sid, only=AMD)
        begin(ops, lease)
        await finish(sched, ops, lease)
    lease = await admit(sched, "a", 2, only=AMD)
    assert lease.cache_reuse_tokens == TOKENS
    begin(ops, lease)
    await finish(sched, ops, lease, tokens=TOKENS + 64)
    # With no source occupancy, the observed-decode policy would retain this long prefix.
    # Set the same hardware-free pressure signal as a queue backlog, without excluding AMD.
    sched.boards[AMD].queued = 10
    moved = await admit(sched, "a", 3)
    assert moved.board == RTX and moved.migration_result.plan.trigger == MigrationTrigger.PRESSURE
    assert moved.cache_reuse_tokens == TOKENS + 64
    begin(ops, moved)  # fake engine verifies actual restored payload, not just the estimate
    await finish(sched, ops, moved, tokens=TOKENS + 128)


@pytest.mark.asyncio
@pytest.mark.parametrize("cold_enabled,host_cap", [(False, 0), (True, SIZE + SIZE // 2)])
async def test_legacy_hard_host_cap_is_not_bypassed(replay, cold_enabled, host_cap):
    sched, ops = replay(cold_enabled=cold_enabled, host_cap=host_cap)
    # Protect A's hot snapshot during B's eviction. An explicit cap (or no cold tier)
    # must still refuse; the first test exercises the inherited allowance instead.
    for sid in ("a", "b"):
        lease = await admit(sched, sid, only=AMD)
        begin(ops, lease)
        await finish(sched, ops, lease)
    hot = await admit(sched, "a", 2, only=RTX)
    with pytest.raises(BackpressureReject, match="host_cap"):
        await admit(sched, "c", only=AMD)
    hot.release()


@pytest.mark.asyncio
async def test_physical_save_guard_waits_for_demote_without_bypassing_floor(replay, monkeypatch):
    sched, ops = replay()
    # At most one actual blob fits while leaving staging margin and the configured floor.
    monkeypatch.setattr(sched, "_vault_free_bytes", lambda: 2_700 - sched.vault_bytes())
    for sid in ("a", "b", "c"):
        lease = await admit(sched, sid, only=AMD)
        begin(ops, lease)
        await finish(sched, ops, lease)
    assert sched.vault.get("a").v4_snapshot is None and sched.vault.get("a").v4_cold
    assert sched.vault_bytes() == SIZE

    monkeypatch.setattr(sched, "_vault_free_bytes", lambda: 0)
    with pytest.raises(BackpressureReject, match="no_space"):
        await admit(sched, "d", only=AMD)
    assert ops.slots[AMD] == ("c", TOKENS)
    assert sched.boards[AMD].slot_sessions[0] == "c"
