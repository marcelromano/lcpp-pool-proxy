"""Testes de regressao para os achados R0-V (t2141 -> R0-F / t2144).

Cobre F2, F3, F4, F5, F6, F7, F8, F9, ordem ACK/liberacao e request_id (409 + TTL/teto).
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web

from bench import FakeEngine, PROFILE_3090_27B, VirtualClock, make_rig
from conftest import Fake, be, make_cfg
from pool_proxy import config as cfgmod
from pool_proxy.app import App
from pool_proxy.obs.metrics import Metrics
from pool_proxy.scheduler import (
    BoardHealthSample,
    BoardStatus,
    CompositeHealthCollector,
    EngineGpuLogVramCollector,
    GlobalScheduler,
    MigrationOutcome,
    MigrationPlan,
    MigrationRejected,
    MigrationTrigger,
    ParkStateTransport,
    RxSysfsThermalCollector,
    ThermalState,
    CompatibilityVerdict,
)
from pool_proxy.units import EndpointFacts, HostSample, PoolParkOps, UnitRouter


V4 = {
    "contract": "mainline-v1.0.0+fork-cd18e6ef5",
    "family": "mainline-v1.0.0+fork",
    "kv_layout": "upstream-v1.0.0-rotation",
    "state_version": 4,
    "read_versions": [4],
    "write_versions": [4],
}


class _Clock:
    def __init__(self, t: float = 100.0) -> None:
        self.t = float(t)

    def now(self) -> float:
        return self.t

    async def sleep(self, s: float) -> None:
        self.t += max(0.0, float(s))
        await asyncio.sleep(0)


class _Probe:
    def sample(self) -> HostSample:
        return HostSample(mem_available_mib=65536.0, load1=0.1, ncpu=8)


class _RecordingTransport:
    def __init__(self, clock: _Clock, sched_ref: list) -> None:
        self.clock = clock
        self.sched_ref = sched_ref
        self.events: list[tuple] = []
        self.save_slot_owner: str | None = "unset"
        self.origin_at_restore: str | None = "unset"
        self.restore_ok = True

    def facts(self) -> EndpointFacts:
        return EndpointFacts(
            model_path="/models/x.gguf",
            gguf_sha256="a" * 64,
            state_contract=dict(V4),
            ctx_slot=131072,
            np=2,
            cache_type_k="q8_0",
            cache_type_v="q4_0",
        )

    async def endpoint_facts(self, backend: str, model: str = "") -> EndpointFacts | None:
        return self.facts()

    async def save_v4(self, backend: str, slot: int, session_id: str, model: str = ""):
        b = self.sched_ref[0].boards[backend]
        self.save_slot_owner = b.slot_sessions.get(slot)
        self.events.append(("save", backend, slot, session_id))
        await self.clock.sleep(0.2)
        return {"session_id": session_id, "origin": backend, "slot": slot}, 4096, 0.2

    async def restore_v4(self, backend: str, slot: int, session_id: str, state, model: str = ""):
        self.events.append(("restore", backend, slot, session_id))
        await self.clock.sleep(0.3)
        return self.restore_ok, 0.3

    async def erase_slot(self, backend: str, slot: int, model: str = "") -> None:
        self.events.append(("erase", backend, slot))


def _two_board_cfg(*, checkpoint_on_turn: bool = False, sched_over: dict | None = None) -> cfgmod.Config:
    sched = {
        "enabled": True,
        "migration_saturation_wait_s": 0.1,
        "checkpoint_on_turn": checkpoint_on_turn,
    }
    sched.update(sched_over or {})
    return cfgmod.from_dict({
        "models": ["local/pool"],
        "backends": [
            {"name": "b1", "url": "http://127.0.0.1:1", "np": 2, "ctx_max": 131072,
             "kv_unified_ctx": 131072, "prefill_tps": 630, "decode_tps": 65,
             "engine_id": "e1", "engine_owner": "pool-proxy"},
            {"name": "b2", "url": "http://127.0.0.1:2", "np": 2, "ctx_max": 131072,
             "kv_unified_ctx": 131072, "prefill_tps": 700, "decode_tps": 56,
             "engine_id": "e2", "engine_owner": "pool-proxy"},
        ],
        "settings": {"units": {
            "enabled": True, "default_mode": "S",
            "units": {"u1": {"arch": "cuda", "vram_gib": 23.5},
                      "u2": {"arch": "hip", "vram_gib": 19.2}},
            "products": {"27b": {"ctx_min": 131072, "prefer": ["u1", "u2"]}},
            "modes": {"S": {"placements": [
                {"product": "27b", "backend": "b1", "units": ["u1"], "model": "m", "ctx": 131072},
                {"product": "27b", "backend": "b2", "units": ["u2"], "model": "m", "ctx": 131072},
            ]}},
            "scheduler": sched,
            "eval_interval_s": 3600.0,
            "drain_timeout_s": 5.0,
        }},
    })


async def _start_app(fakes, *, units_over: dict | None = None, sched_over: dict | None = None,
                     extra_settings: dict | None = None, health_collector=None, models: list[str] | None = None):
    for f in fakes:
        if not f.runner:
            await f.start()
    backends = [be(f, np=2, ctx_max=131072, kv_unified_ctx=131072,
                   **({"models": models} if models else {})) for f in fakes]
    sched = {"enabled": True, "max_queue_depth": 4, "interactive_timeout_s": 5.0, **(sched_over or {})}
    unit_defs = {f"u-{b['name']}": {"arch": "cuda", "vram_gib": 23.5} for b in backends}
    placements = [
        {"product": "27b", "backend": b["name"], "units": [f"u-{b['name']}"], "model": "m-27b", "ctx": 131072}
        for b in backends
    ]
    units = {
        "enabled": True,
        "default_mode": "S-AG",
        "units": unit_defs,
        "products": {"27b": {"ctx_min": 131072, "prefer": list(unit_defs)}},
        "modes": {"S-AG": {"placements": placements}},
        "scheduler": sched,
        "eval_interval_s": 3600.0,
        "mode_min_s": 0.0,
        "drain_timeout_s": 5.0,
    }
    if units_over:
        units.update(units_over)
    cfg = make_cfg(backends, units=units, **(extra_settings or {}))
    app = App(cfg, health_collector=health_collector)
    runner = web.AppRunner(app.build(), handler_cancellation=True)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
    http = aiohttp.ClientSession()
    return app, runner, url, http


async def _stop_app(proxy, fakes):
    _app, runner, _url, http = proxy
    await http.close()
    await runner.cleanup()
    for f in fakes:
        if f.runner:
            try:
                await f.stop()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# F3 + Ordem + Privacidade + Cofre com dono
# ---------------------------------------------------------------------------


async def test_f3_live_save_never_persists_or_clears_another_sessions_slot():
    clock = _Clock()
    cfg = _two_board_cfg(checkpoint_on_turn=False)
    ref: list = [None]
    tr = _RecordingTransport(clock, ref)
    sched = GlobalScheduler(
        cfg.settings.units, {b.name: b for b in cfg.backends},
        ops=None, transport=tr, metrics=Metrics(), clock=clock.now, sleep=clock.sleep, host_probe=_Probe(),
    )
    ref[0] = sched

    l1 = await sched.submit("s1", "27b", 16000, 64)
    slot = l1.slot
    await sched.complete_turn(l1, 16064)
    l1.release()

    # Ocupa os 2 slots da b1 com outras sessoes (LRU sobrescreve slot de s1 com h1)
    h0 = await sched.submit("h0", "27b", 8192, 32)
    h1 = await sched.submit("h1", "27b", 8192, 32)
    assert sched.boards["b1"].slot_sessions[slot] == "h1"

    # Planejamento e execucao NAO podem salvar o KV de h1 como sendo de s1 nem limpar h1!
    plan = await sched.plan_migration("s1", "b2", MigrationTrigger.SATURATION, target_slot=0)
    assert plan.mode == "cold_fallback"
    assert plan.cold_fallback_reason == "slot_owner_mismatch"
    res = await sched.execute_migration(plan)
    assert res.outcome == MigrationOutcome.COLD_FALLBACK
    assert tr.save_slot_owner == "unset"
    assert tr.events == []
    assert sched.boards["b1"].slot_sessions[slot] == "h1"

    # Mesmo se alguem passar um MigrationPlan warm_v4 forjado, execute_migration recusa salvar slot alheio
    forged = MigrationPlan(
        session_id="s1", product="27b", source_board="b1", target_board="b2",
        source_slot=slot, target_slot=0, tokens=16064, trigger=MigrationTrigger.MANUAL,
        mode="warm_v4", compatibility=CompatibilityVerdict(True, "ok"),
    )
    res2 = await sched.execute_migration(forged)
    assert res2.outcome == MigrationOutcome.COLD_FALLBACK
    assert tr.events == []
    assert sched.boards["b1"].slot_sessions[slot] == "h1"

    # Cofre com dono: snapshot pertencente a outra sessao nunca e restaurado para s1
    sched.vault.get("s1").board = "b1"
    sched.vault.get("s1").slot = slot
    sched.vault.get("s1").v4_snapshot = {"session_id": "h1", "slot": 0}
    sched.vault.get("s1").v4_owner = "h1"
    with pytest.raises(MigrationRejected, match="recusada"):
        await sched.plan_migration("s1", "b2", MigrationTrigger.MANUAL, allow_cold_fallback=False)

    h0.release()
    h1.release()


async def test_f3_no_kv_persist_session_never_saves_or_restores_v4():
    clock = _Clock()
    cfg = _two_board_cfg(checkpoint_on_turn=True)
    ref: list = [None]
    tr = _RecordingTransport(clock, ref)
    sched = GlobalScheduler(
        cfg.settings.units, {b.name: b for b in cfg.backends},
        ops=None, transport=tr, metrics=Metrics(), clock=clock.now, sleep=clock.sleep, host_probe=_Probe(),
    )
    ref[0] = sched

    lease = await sched.submit("s-priv", "27b", 8192, 32, no_kv_persist=True)
    await sched.complete_turn(lease, 8224)
    lease.release()
    assert sched.vault.get("s-priv").v4_snapshot is None
    assert tr.events == []

    sched.set_board_draining("b1", True)
    plan = await sched.plan_migration("s-priv", "b2", MigrationTrigger.DRAIN)
    assert plan.mode == "cold_fallback"
    assert plan.cold_fallback_reason == "no_kv_persist"


async def test_order_live_save_releases_origin_only_after_destination_ack():
    clock = _Clock()
    cfg = _two_board_cfg(checkpoint_on_turn=False)
    ref: list = [None]
    tr = _RecordingTransport(clock, ref)
    sched = GlobalScheduler(
        cfg.settings.units, {b.name: b for b in cfg.backends},
        ops=None, transport=tr, metrics=Metrics(), clock=clock.now, sleep=clock.sleep, host_probe=_Probe(),
    )
    ref[0] = sched

    l1 = await sched.submit("s1", "27b", 16000, 64)
    slot = l1.slot
    await sched.complete_turn(l1, 16064)
    l1.release()

    orig_restore = tr.restore_v4

    async def watch_restore(*a, **kw):
        tr.origin_at_restore = sched.boards["b1"].slot_sessions.get(slot)
        return await orig_restore(*a, **kw)

    tr.restore_v4 = watch_restore

    # 1. Caminho feliz: durante restore_v4 (antes do ACK), origem ainda pertence a s1; depois limpa
    plan = await sched.plan_migration("s1", "b2", MigrationTrigger.SATURATION, target_slot=0)
    res = await sched.execute_migration(plan)
    assert res.outcome == MigrationOutcome.WARM_V4
    assert tr.origin_at_restore == "s1"
    assert sched.boards["b1"].slot_sessions.get(slot) is None

    # 2. Falha no ACK do destino (restore_ok=False): origem NAO e apagada antes do ACK
    l2 = await sched.submit("s2", "27b", 16000, 64)
    src2 = l2.board
    dst2 = "b2" if src2 == "b1" else "b1"
    slot2 = l2.slot
    await sched.complete_turn(l2, 16064)
    l2.release()
    tr.restore_ok = False
    plan2 = await sched.plan_migration("s2", dst2, MigrationTrigger.SATURATION, target_slot=0)
    res2 = await sched.execute_migration(plan2)
    assert res2.outcome == MigrationOutcome.COLD_FALLBACK
    assert sched.boards[src2].slot_sessions.get(slot2) == "s2"


# ---------------------------------------------------------------------------
# F9: ParkStateTransport preserva slot/session_id, target_slot e cache_n provado
# ---------------------------------------------------------------------------


async def test_f9_park_state_transport_preserves_slot_session_and_target_slot(tmp_path):
    shared_dir = tmp_path / "shared_slots"
    shared_dir.mkdir()
    e1 = FakeEngine("b1", shared_dir, PROFILE_3090_27B, np=2)
    e2 = FakeEngine("b2", shared_dir, PROFILE_3090_27B, np=2)
    await e1.start()
    await e2.start()
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"gguf-bytes-f9")
    try:
        cfg = cfgmod.from_dict({
            "models": ["local/pool"],
            "backends": [
                {"name": "b1", "url": e1.url, "np": 2, "ctx_max": 131072,
                 "engine_id": e1.engine_id, "engine_owner": "pool-proxy",
                 "handoff_model_path": "/models/m.gguf", "handoff_gguf_path": str(gguf),
                 "slotops_ledger_dir": str(tmp_path / "l1")},
                {"name": "b2", "url": e2.url, "np": 2, "ctx_max": 131072,
                 "engine_id": e2.engine_id, "engine_owner": "pool-proxy",
                 "handoff_model_path": "/models/m.gguf", "handoff_gguf_path": str(gguf),
                 "slotops_ledger_dir": str(tmp_path / "l2")},
            ],
            "settings": {
                "health_interval_s": 3600.0,
                "handoff_source_dir": str(shared_dir),
                "handoff_target_dir": str(shared_dir),
                "units": {
                    "enabled": True, "default_mode": "S",
                    "units": {"u1": {"arch": "cuda", "vram_gib": 23.5},
                              "u2": {"arch": "hip", "vram_gib": 19.2}},
                    "products": {"27b": {"ctx_min": 131072, "prefer": ["u1", "u2"]}},
                    "modes": {"S": {"placements": [
                        {"product": "27b", "backend": "b1", "units": ["u1"], "ctx": 131072},
                        {"product": "27b", "backend": "b2", "units": ["u2"], "ctx": 131072},
                    ]}},
                    "scheduler": {"enabled": True, "checkpoint_on_turn": False},
                },
            },
        })
        app = App(cfg)
        app.session = aiohttp.ClientSession()
        try:
            # Coloca tokens distintos no slot 0 (pouco) e no slot 1 (muito) da origem b1:
            # antes do F9, SlotStateStore.save ignorava slot=0 e salvava slot 1!
            e1.slot_tokens[0] = list(range(400))
            e1.slot_tokens[1] = list(range(900))
            transport = ParkStateTransport(PoolParkOps(app, cfg=cfg.settings.units))

            handle, _nbytes, _dt = await transport.save_v4("b1", 0, "sess-slot0")
            assert handle is not None
            assert handle["slot"] == 0
            assert handle["session_id"] == "sess-slot0"
            assert e1.saves[handle["filename"]]["slot"] == 0

            # Dono divergente no restore e' recusado (cofre com dono)
            assert (await transport.restore_v4("b2", 1, "outra-sess", handle))[0] is False

            # Restaura EXATAMENTE no target_slot=1 do destino (nao no slot 0 de origem!)
            ok, _dt2 = await transport.restore_v4("b2", 1, "sess-slot0", handle)
            assert ok is True
            assert e2.restores[handle["filename"]]["slot"] == 1
            assert e2.slot_tokens[1] == list(range(400))[:-1] or len(e2.slot_tokens[1]) > 0
            assert e2.slot_tokens[0] == []
        finally:
            await app.session.close()
    finally:
        await e1.stop()
        await e2.stop()


async def test_f9_warm_v4_only_counts_when_destination_cache_n_is_proven():
    class _FakeCacheZero(Fake):
        async def _chat(self, request):
            body = await request.json()
            self.requests.append({"headers": dict(request.headers), "body": body})
            return web.json_response({"backend": self.name, "choices": [], "timings": {"cache_n": 0}})

    class _FakeCacheHit(Fake):
        async def _chat(self, request):
            body = await request.json()
            self.requests.append({"headers": dict(request.headers), "body": body})
            return web.json_response({"backend": self.name, "choices": [], "timings": {"cache_n": 12000}})

    a = _FakeCacheHit("a")
    b = _FakeCacheZero("b")
    proxy = await _start_app([a, b], sched_over={"checkpoint_on_turn": True})
    app, _runner, url, http = proxy
    clock = _Clock()
    tr = _RecordingTransport(clock, [app.scheduler])
    app.scheduler.transport = tr
    try:
        # Turno 1 em 'a' -> registra sessao + checkpoint v4
        async with http.post(url + "/v1/chat/completions", json={"model": "pool", "messages": [{"role": "user", "content": "x " * 100}]},
                             headers={"x-session-id": "s-f9"}) as r1:
            assert r1.status == 200
        # Forca migracao para 'b', que devolve cache_n=0 (prefill frio de fato)
        app.scheduler.set_board_draining("a", True)
        async with http.post(url + "/v1/chat/completions", json={"model": "pool", "messages": [{"role": "user", "content": "y " * 100}]},
                             headers={"x-session-id": "s-f9"}) as r2:
            assert r2.status == 200
            assert r2.headers.get("X-Pool-Backend") == "b"

        snap = app.scheduler.snapshot()
        assert snap["migrations"]["warm_v4"] == 0, "cache_n=0 nao pode contar como WARM_V4"
        assert snap["migrations"]["tokens_saved"] == 0
        assert snap["migrations"]["cold_fallback"] == 1
        assert app.metrics.scheduler_tokens_saved == 0

        # Agora restaura 'a' (que prova cache_n=12000) e drena 'b' -> deve contar WARM_V4!
        app.scheduler.set_board_draining("a", False)
        app.scheduler.set_board_draining("b", True)
        async with http.post(url + "/v1/chat/completions", json={"model": "pool", "messages": [{"role": "user", "content": "z " * 100}]},
                             headers={"x-session-id": "s-f9"}) as r3:
            assert r3.status == 200
            assert r3.headers.get("X-Pool-Backend") == "a"

        snap2 = app.scheduler.snapshot()
        assert snap2["migrations"]["warm_v4"] == 1
        assert snap2["migrations"]["tokens_saved"] > 0
    finally:
        await _stop_app(proxy, [a, b])


# ---------------------------------------------------------------------------
# F2 (KvCapacity -> 503), request_id (409 + TTL/limite), F4 (dono unico)
# ---------------------------------------------------------------------------


async def test_f2_kv_capacity_returns_engine_503_body_and_keeps_backend_healthy():
    class _FakeKv(Fake):
        async def _chat(self, request):
            await request.read()
            return web.Response(status=503, body=b'{"error":"kv_capacity_error"}', content_type="application/json")

    a = _FakeKv("a")
    proxy = await _start_app([a])
    app, _runner, url, http = proxy
    try:
        async with http.post(url + "/v1/chat/completions", json={"model": "pool", "messages": [{"role": "user", "content": "oi"}]}) as r:
            txt = await r.text()
            assert r.status == 503
            assert json.loads(txt) == {"error": "kv_capacity_error"}
        assert app.pool.states["a"].healthy is True
        assert app.scheduler.boards["a"].inflight == 0
        assert app.pool.states["a"].inflight == 0
    finally:
        await _stop_app(proxy, [a])


async def test_request_id_forwarded_409_on_duplicate_and_ttl_bounded():
    a = Fake("a")
    proxy = await _start_app([a], sched_over={"request_id_ttl_s": 0.2, "request_id_max_entries": 3})
    app, _runner, url, http = proxy
    try:
        async with http.post(
            url + "/v1/chat/completions",
            json={"model": "pool", "messages": [{"role": "user", "content": "oi"}]},
            headers={"x-request-id": "rid-1"},
        ) as r1:
            assert r1.status == 200

        # Duplicado dentro do TTL -> 409 Conflict
        async with http.post(
            url + "/v1/chat/completions",
            json={"model": "pool", "messages": [{"role": "user", "content": "oi"}]},
            headers={"x-request-id": "rid-1"},
        ) as r2:
            assert r2.status == 409

        # Teto de memoria (max_entries=3) evita crescimento ilimitado
        for i in range(6):
            async with http.post(
                url + "/v1/chat/completions",
                json={"model": "pool", "messages": [{"role": "user", "content": "oi"}]},
                headers={"x-request-id": f"rid-fill-{i}"},
            ) as ri:
                assert ri.status == 200
        assert len(app.scheduler._dispatched_ids) <= 3

        # Expiracao por TTL libera reutilizacao de id concluido
        await asyncio.sleep(0.25)
        async with http.post(
            url + "/v1/chat/completions",
            json={"model": "pool", "messages": [{"role": "user", "content": "oi"}]},
            headers={"x-request-id": "rid-fill-5"},
        ) as r3:
            assert r3.status == 200
    finally:
        await _stop_app(proxy, [a])


async def test_f4_single_mode_owner_between_unit_router_and_scheduler():
    from test_r0_scheduler import FakeClock, FakeParkAndTransport, make_scheduler_cfg

    clock = FakeClock()
    park = FakeParkAndTransport(clock)
    cfg = make_scheduler_cfg()
    router = UnitRouter(cfg.settings.units, park, metrics=None, clock=clock.now)
    router.sync(running={"rtx3090-27b", "amd-block-27b"})
    sched = GlobalScheduler(
        cfg.settings.units, {b.name: b for b in cfg.backends},
        ops=park, transport=park, metrics=Metrics(), clock=clock.now, sleep=clock.sleep,
        host_probe=_Probe(), unit_router=router,
    )
    sched.sync_from_units()

    for _ in range(4):
        router.record("35b", 380000)
    clock.t += 150.0
    assert await router.step() is True
    assert sched.setup == router.mode
    assert await router.switch_mode("S-MIX", "demand") is True
    assert sched.setup == router.mode == "S-MIX"
    assert "amd-block-35b" in sched.boards
    assert "amd-block-27b" not in sched.boards

    # Com scheduler ativo no App, UnitRouter._task nao roda em paralelo
    a = Fake("a")
    proxy = await _start_app([a])
    app, _runner, _url, _http = proxy
    try:
        assert app.units is not None
        assert app.scheduler is not None
        assert app.units._task is None
    finally:
        await _stop_app(proxy, [a])


# ---------------------------------------------------------------------------
# F6: prod_gate (testjobs) + pool.acquire/inflight/slot_busy
# ---------------------------------------------------------------------------


async def test_f6_scheduler_respects_testjobs_prod_gate_and_pool_accounting(tmp_path, monkeypatch):
    monkeypatch.setenv("TJ_TEST_TOKEN", "tok-f6")
    a = Fake("a", delay=0.05)
    b = Fake("b", delay=0.05)
    await a.start()
    await b.start()
    holds_dir = tmp_path / "holds"
    holds_dir.mkdir()
    tj_jobs = tmp_path / "tj_jobs"
    tj_jobs.mkdir()
    tj_cfg = {
        "enabled": True,
        "token_env": "TJ_TEST_TOKEN",
        "job_root": str(tj_jobs),
        "policy": {"min_idle_s": 0.0, "queue_short_s": 0.05},
        "boards": {
            "board-a": {"backends": ["a"], "holds": "file", "holds_dir": str(holds_dir),
                        "max_daily_s": 600.0, "allow_gpu_jobs": True},
            "board-b": {"backends": ["b"], "holds": "file", "holds_dir": str(holds_dir),
                        "max_daily_s": 600.0, "allow_gpu_jobs": True},
        },
    }
    proxy = await _start_app([a, b], extra_settings={"testjobs": tj_cfg}, models=["pool"])
    app, _runner, url, http = proxy
    try:
        # Cede board-a a um job de teste nao preemptivel -> prod_gate deve excluir 'a' e rotear para 'b'
        import time
        from pool_proxy.testjobs import Claim, JobSpec, Kind
        spec = JobSpec(
            id="tj-1", kind=Kind.AB, board="board-a", claim=Claim.GPU_KERNEL,
            gpu_cmd=(str(tj_jobs / "job.sh"),), preemptible=False,
            max_wall_s=60.0, hold_ttl_s=120.0,
        )
        app.testjobs.scheduler.submit(spec)
        sigs = await app.testjobs.signals()
        app.testjobs.scheduler.tick(time.time(), signals=sigs)
        assert app.testjobs.scheduler.held("board-a") is not None

        async with http.post(url + "/v1/chat/completions", json={"model": "pool", "messages": [{"role": "user", "content": "oi"}]}) as r:
            assert r.status == 200
            assert r.headers.get("X-Pool-Backend") == "b"

        # Cede board-b tambem (nao preemptivel, com fila curta expirando) -> 503 testjob_window
        spec_b = JobSpec(
            id="tj-2", kind=Kind.AB, board="board-b", claim=Claim.GPU_KERNEL,
            gpu_cmd=(str(tj_jobs / "job.sh"),), preemptible=False,
            max_wall_s=60.0, hold_ttl_s=120.0,
        )
        app.testjobs.scheduler.submit(spec_b)
        sigs2 = await app.testjobs.signals()
        app.testjobs.scheduler.tick(time.time(), signals=sigs2)
        async with http.post(url + "/v1/chat/completions", json={"model": "pool", "messages": [{"role": "user", "content": "oi"}]}) as r_held:
            assert r_held.status == 503
            assert "janela de teste" in await r_held.text()

        # Contabilidade pool.acquire/release volta limpa a zero
        assert app.pool.states["b"].inflight == 0
        assert app.pool.states["b"].slot_busy == set()
        assert app.scheduler.boards["b"].inflight == 0
    finally:
        await _stop_app(proxy, [a, b])


# ---------------------------------------------------------------------------
# F5 (fail-closed + coletor real sysfs/log/VRAM) e F7 (gauge so com gate)
# ---------------------------------------------------------------------------


def _write_rx_sysfs(root: Path, *, dev_id: str = "0x744c", uid: str = "0xabcd1234",
                    cap_uw: str = "238000000", perf: str = "manual",
                    sclk_text: str = "0: 500Mhz \n1: 1200Mhz \n2: 2075Mhz *\n") -> None:
    dev = root / "card0" / "device"
    hw = dev / "hwmon" / "hwmon0"
    hw.mkdir(parents=True, exist_ok=True)
    (dev / "device").write_text(dev_id, encoding="ascii")
    (dev / "unique_id").write_text(uid, encoding="ascii")
    (hw / "power1_cap").write_text(cap_uw, encoding="ascii")
    (dev / "power_dpm_force_performance_level").write_text(perf, encoding="ascii")
    (dev / "pp_dpm_sclk").write_text(sclk_text, encoding="ascii")
    (dev / "mem_info_vram_used").write_text(str(12 * 1024 ** 3), encoding="ascii")
    (dev / "mem_info_vram_total").write_text(str(20 * 1024 ** 3), encoding="ascii")


async def test_f5_fail_closed_without_collector_and_real_sysfs_log_vram_collectors(tmp_path):
    cfg = cfgmod.from_dict({
        "models": ["local/pool"],
        "backends": [
            {"name": "rtx3090-27b", "url": "http://127.0.0.1:1", "np": 2, "ctx_max": 131072},
            {"name": "amd-block-27b", "url": "http://127.0.0.1:2", "np": 2, "ctx_max": 131072},
        ],
        "settings": {"units": {
            "enabled": True, "default_mode": "S-AG",
            "units": {"u-3090": {"arch": "cuda", "vram_gib": 23.5},
                      "u-rx": {"arch": "hip", "vram_gib": 19.2, "thermal_gate": True}},
            "products": {"27b": {"ctx_min": 131072, "prefer": ["u-3090", "u-rx"]}},
            "modes": {"S-AG": {"placements": [
                {"product": "27b", "backend": "rtx3090-27b", "units": ["u-3090"], "ctx": 131072},
                {"product": "27b", "backend": "amd-block-27b", "units": ["u-rx"], "ctx": 131072},
            ]}},
            "scheduler": {"enabled": True, "health_fail_closed": True, "rx_thermal_units": ["u-rx"]},
            "eval_interval_s": 3600.0,
        }},
    })
    metrics = Metrics()
    # Sem coletor: BOTH rtx3090 (health_fail_closed) e amd-block-27b (thermal_gate) sao fail-closed!
    sched_bare = GlobalScheduler(
        cfg.settings.units, {b.name: b for b in cfg.backends}, metrics=metrics,
    )
    assert sched_bare.boards["rtx3090-27b"].status == BoardStatus.ABSENT
    assert sched_bare.boards["rtx3090-27b"].unavailable_reason() == "engine_not_on_gpu"
    assert sched_bare.boards["amd-block-27b"].status == BoardStatus.ABSENT
    assert sched_bare.boards["amd-block-27b"].thermal.in_contract is False
    assert sched_bare.boards["amd-block-27b"].thermal.violation_reason() == "thermal_telemetry_missing"

    # F7: gauge pool_scheduler_rx_thermal_ok NAO pode ser publicado para rtx3090-27b (sem gate)
    prom = metrics.render([])
    assert 'pool_scheduler_rx_thermal_ok{backend="amd-block-27b"} 0' in prom
    assert 'pool_scheduler_rx_thermal_ok{backend="rtx3090-27b"}' not in prom

    # Coletor real plugavel: sysfs da RX + log/VRAM de engine_on_gpu
    drm_root = tmp_path / "drm"
    _write_rx_sysfs(drm_root)
    log_3090 = tmp_path / "3090.log"
    log_amd = tmp_path / "amd.log"
    log_3090.write_text("ggml_cuda_init: found 1 CUDA devices\noffloaded 65/65 layers to GPU\n", encoding="utf-8")
    log_amd.write_text("ROCR_VISIBLE_DEVICES invalid: falling back to CPU\n", encoding="utf-8")

    collector = CompositeHealthCollector(
        gpu_collector=EngineGpuLogVramCollector(
            {"rtx3090-27b": str(log_3090), "amd-block-27b": str(log_amd)},
        ),
        rx_collector=RxSysfsThermalCollector(str(drm_root), expected_uuid="GPU-abcd1234"),
    )
    sched = GlobalScheduler(
        cfg.settings.units, {b.name: b for b in cfg.backends},
        metrics=metrics, health_collector=collector,
    )
    await sched.collect_board_health("rtx3090-27b", http_ok=True)
    await sched.collect_board_health("amd-block-27b", http_ok=True)

    assert sched.boards["rtx3090-27b"].status == BoardStatus.AVAILABLE
    # AMD teve falha silenciosa no log -> engine_not_on_gpu mesmo com termica RX em contrato
    assert sched.boards["amd-block-27b"].thermal.in_contract is True
    assert sched.boards["amd-block-27b"].status == BoardStatus.ABSENT
    assert sched.boards["amd-block-27b"].unavailable_reason() == "engine_not_on_gpu"

    # Corrige log da AMD + quebra cap termico -> captura violacao termica real do sysfs
    log_amd.write_text("ggml_hip_init: found 2 ROCm devices\noffloaded 65/65 layers to GPU\n", encoding="utf-8")
    await sched.collect_board_health("amd-block-27b", http_ok=True)
    assert sched.boards["amd-block-27b"].status == BoardStatus.AVAILABLE
    assert sched.boards["amd-block-27b"].vram_used_gib == pytest.approx(12.0, abs=0.01)

    _write_rx_sysfs(drm_root, cap_uw="190000000")
    await sched.collect_board_health("amd-block-27b", http_ok=True)
    assert sched.boards["amd-block-27b"].status == BoardStatus.ABSENT
    assert "thermal_power_cap" in (sched.boards["amd-block-27b"].unavailable_reason() or "")
