"""Testes CPU da t2168: invalidacao de afinidade/slot_sessions na troca de epoch.

Cobre:
1. ``HttpHealthCollector`` extrai ``engine_epoch`` de ``pid`` + ``started_at``.
2. Troca de ``engine_epoch`` em ``update_board_health`` limpa ``slot_sessions`` e
   estaciona sessoes com snapshot v4 no cofre -> proximo turno restaura via ``warm_v4``.
3. Sem snapshot v4 (ou ``no_kv_persist``), troca de epoch torna o proximo turno cold explicito.
4. Troca de ``engine_epoch`` via ``slot-operations`` (``EndpointFacts.engine_epoch``)
   detectada em ``_facts_for`` dentro de ``_finalize_dispatch`` tambem invalida e
   restaura do cofre (``warm_v4``).
5. ``POST /pool/resume`` coleta saude da placa antes de liberar o fence de drain.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from pool_proxy import config as cfgmod
from pool_proxy.http.drain import DrainMixin
from pool_proxy.scheduler import (
    BoardHealthSample,
    BoardState,
    GlobalScheduler,
    HttpHealthCollector,
    MigrationOutcome,
    Priority,
    ThermalState,
)
from pool_proxy.units import EndpointFacts
from tests.test_r0_scheduler import (
    FakeClock,
    FakeParkAndTransport,
    FakeProbe,
    GGUF_27B,
    V4,
    make_scheduler_cfg,
)


def _make_cfg(*, checkpoint_on_turn: bool = True) -> cfgmod.Config:
    return make_scheduler_cfg(
        scheduler_over={
            "checkpoint_on_turn": checkpoint_on_turn,
            "rx_thermal_gate": False,
            "require_engine_on_gpu": True,
        }
    )


@pytest.mark.asyncio
async def test_health_collector_extracts_pid_and_started_at() -> None:
    now = time.time()
    payload = {
        "schema": 1,
        "ts": now,
        "gpu": {"uuid": "GPU-2d4056c3af2f7817", "vram_total_gib": 20.0},
        "engines": {
            "u-rx-27b": {
                "pid": 1234,
                "started_at": 1700000100.5,
                "health_ok": True,
                "on_gpu": True,
                "vram_gib": 18.0,
            }
        },
    }
    col = HttpHealthCollector(
        "http://127.0.0.1:8010/health",
        engines={"rx-27b": "u-rx-27b"},
        fetcher=lambda _url, _t: payload,
    )
    board = BoardState(
        backend="rx-27b", units=("u-rx",), arch="hip", setup="S-AG",
        product="27b", model="qwen3.8-27b-rx7900xt",
    )
    sample = await col.collect(board)
    assert sample is not None
    assert sample.engine_epoch == "1234:1700000100.5"


@pytest.mark.asyncio
async def test_epoch_change_via_health_parks_and_restores_warm_v4() -> None:
    clock = FakeClock()
    ops = FakeParkAndTransport(clock)
    ops.facts["amd-block-27b"] = EndpointFacts(
        model_path=GGUF_27B, gguf_sha256="sha-27b", state_contract=V4,
        ctx_slot=131072, np=2, cache_type_k="q8_0", cache_type_v="q4_0",
        engine_epoch="ep-1",
    )
    cfg = _make_cfg(checkpoint_on_turn=True)
    sched = GlobalScheduler(
        cfg.settings.units, {b.name: b for b in cfg.backends}, ops=ops, transport=ops,
        host_probe=FakeProbe(), clock=clock.now, sleep=clock.sleep,
    )
    # Isola o teste na amd-block-27b mantendo a 3090 indisponivel
    sched.update_board_health("rtx3090-27b", BoardHealthSample(http_ok=False, engine_on_gpu=False))
    sched.update_board_health(
        "amd-block-27b",
        BoardHealthSample(http_ok=True, engine_on_gpu=True, vram_used_gib=18.0,
                          vram_total_gib=20.0, thermal=ThermalState(required=False),
                          engine_epoch="1001:500.0"),
    )

    # Turno 1: frio na amd-block-27b, gera checkpoint v4 no cofre
    lease1 = await sched.submit("sess-rx", "27b", 12000, 32, priority=Priority.INTERACTIVE)
    assert lease1.board == "amd-block-27b"
    assert not lease1.migrated
    assert lease1.cache_reuse_tokens == 0
    await sched.complete_turn(lease1, 12032)
    lease1.release()

    assert sched.boards["amd-block-27b"].slot_sessions[lease1.slot] == "sess-rx"
    assert sched.vault.get("sess-rx").v4_snapshot is not None

    # Drain + restart (nova epoch) + resume
    sched.sync_drain_fence("amd-block-27b", True)
    sched.update_board_health(
        "amd-block-27b",
        BoardHealthSample(http_ok=False, engine_on_gpu=False, engine_epoch=None),
    )
    # Enquanto engine esta fora, snapshot continua preservado e epoch anterior nao e apagada
    assert sched.boards["amd-block-27b"].engine_epoch == "1001:500.0"

    sched.update_board_health(
        "amd-block-27b",
        BoardHealthSample(http_ok=True, engine_on_gpu=True, vram_used_gib=18.0,
                          vram_total_gib=20.0, thermal=ThermalState(required=False),
                          engine_epoch="2002:600.0"),
    )
    sched.sync_drain_fence("amd-block-27b", False)

    # slot_sessions foi limpo, sessao ficou parked (board=None) com snapshot v4
    assert sched.boards["amd-block-27b"].slot_sessions[lease1.slot] is None
    rec = sched.vault.get("sess-rx")
    assert rec is not None and rec.board is None and rec.v4_snapshot is not None

    # Turno 2: restaura do cofre (warm_v4) em vez de bater frio como scheduler_affinity
    restores_before = sum(1 for e in ops.events if e[0] == "restore_v4")
    lease2 = await sched.submit("sess-rx", "27b", 12032, 32, priority=Priority.INTERACTIVE)
    assert lease2.board == "amd-block-27b"
    assert lease2.migrated is True
    assert lease2.migration_result is not None
    assert lease2.migration_result.outcome == MigrationOutcome.WARM_V4
    assert lease2.cache_reuse_tokens > 0
    assert sum(1 for e in ops.events if e[0] == "restore_v4") == restores_before + 1
    sched.confirm_migration(lease2, 12032, ok=True)
    lease2.release()


@pytest.mark.asyncio
async def test_epoch_change_without_snapshot_falls_back_to_explicit_cold() -> None:
    clock = FakeClock()
    ops = FakeParkAndTransport(clock)
    cfg = _make_cfg(checkpoint_on_turn=False)
    sched = GlobalScheduler(
        cfg.settings.units, {b.name: b for b in cfg.backends}, ops=ops, transport=ops,
        host_probe=FakeProbe(), clock=clock.now, sleep=clock.sleep,
    )
    sched.update_board_health("rtx3090-27b", BoardHealthSample(http_ok=False, engine_on_gpu=False))
    sched.update_board_health(
        "amd-block-27b",
        BoardHealthSample(http_ok=True, engine_on_gpu=True, engine_epoch="1001:500.0"),
    )

    lease1 = await sched.submit("sess-cold", "27b", 10000, 32)
    await sched.complete_turn(lease1, 10032, save_checkpoint=False)
    lease1.release()
    assert sched.vault.get("sess-cold").v4_snapshot is None

    # Restart -> nova epoch
    sched.update_board_health(
        "amd-block-27b",
        BoardHealthSample(http_ok=True, engine_on_gpu=True, engine_epoch="2002:600.0"),
    )
    assert sched.boards["amd-block-27b"].slot_sessions[lease1.slot] is None

    lease2 = await sched.submit("sess-cold", "27b", 10032, 32)
    assert lease2.board == "amd-block-27b"
    assert lease2.migrated is False
    assert lease2.cache_reuse_tokens == 0
    lease2.release()


@pytest.mark.asyncio
async def test_slotops_epoch_change_detected_at_dispatch_restores_warm_v4() -> None:
    clock = FakeClock()
    ops = FakeParkAndTransport(clock)
    ops.facts["amd-block-27b"] = EndpointFacts(
        model_path=GGUF_27B, gguf_sha256="sha-27b", state_contract=V4,
        ctx_slot=131072, np=2, cache_type_k="q8_0", cache_type_v="q4_0",
        engine_epoch="slotops-ep-1",
    )
    cfg = _make_cfg(checkpoint_on_turn=True)
    sched = GlobalScheduler(
        cfg.settings.units, {b.name: b for b in cfg.backends}, ops=ops, transport=ops,
        host_probe=FakeProbe(), clock=clock.now, sleep=clock.sleep,
    )
    sched.update_board_health("rtx3090-27b", BoardHealthSample(http_ok=False, engine_on_gpu=False))
    sched.update_board_health("amd-block-27b", BoardHealthSample(http_ok=True, engine_on_gpu=True))

    lease1 = await sched.submit("sess-slotops", "27b", 12000, 32)
    await sched.complete_turn(lease1, 12032)
    lease1.release()

    # Simula restart sem passar pelo health_collector: apenas a epoch de slot-operations muda
    ops.facts["amd-block-27b"] = EndpointFacts(
        model_path=GGUF_27B, gguf_sha256="sha-27b", state_contract=V4,
        ctx_slot=131072, np=2, cache_type_k="q8_0", cache_type_v="q4_0",
        engine_epoch="slotops-ep-2",
    )
    restores_before = sum(1 for e in ops.events if e[0] == "restore_v4")
    lease2 = await sched.submit("sess-slotops", "27b", 12032, 32, require_cache_n=True)
    assert lease2.board == "amd-block-27b"
    assert lease2.migrated is True
    assert lease2.migration_result is not None
    assert lease2.migration_result.outcome == MigrationOutcome.WARM_V4
    assert lease2.cache_reuse_tokens > 0
    assert sum(1 for e in ops.events if e[0] == "restore_v4") == restores_before + 1
    sched.confirm_migration(lease2, 12032, ok=True)
    lease2.release()


@pytest.mark.asyncio
async def test_resume_collects_board_health_before_unblocking(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POOL_DRAIN_KEY", "secret-drain")
    calls: list[tuple[str, object]] = []

    class FakeScheduler:
        async def collect_board_health(self, backend: str, *, http_ok: bool | None = None) -> None:
            calls.append(("collect", (backend, http_ok)))

        def sync_drain_fence(self, backend: str, drained: bool) -> None:
            calls.append(("fence", (backend, drained)))

    class FakeApp(DrainMixin):
        def __init__(self) -> None:
            st = SimpleNamespace(
                cfg=SimpleNamespace(name="rx-27b", engine_id="rx-27b", model_engine_ids={}),
                paused=False, drain_until=time.monotonic() + 60.0,
                inflight=0, queued=0, operation_blocked=False, dirty_fenced=False,
                healthy=True,
            )
            self.pool = SimpleNamespace(states={"rx-27b": st})
            self.scheduler = FakeScheduler()

    class FakeReq:
        path = "/pool/resume"
        headers = {"Authorization": "Bearer secret-drain"}

        async def json(self):
            return {"backend": "rx-27b"}

    app = FakeApp()
    resp = await app.drain_ep(FakeReq())
    assert resp.status == 200
    assert calls == [("collect", ("rx-27b", True)), ("fence", ("rx-27b", False))]
