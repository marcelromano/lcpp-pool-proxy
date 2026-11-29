"""Testes de unidade e fluxo do GlobalScheduler R0 — sem GPU, sem deploy.

Cobre as entregas 1-4 de ``ai_docs/briefs/t-r0-scheduler.md``:
* estado das placas (setup, produto, slots, VRAM, /health + engine_on_gpu, termica RX);
* fila global por sessao (afinidade, admissao, prioridade, fairness, timeouts, backpressure);
* migracao any-to-any v4 (saturacao, drain, queda de placa, troca de setup, contratos por
  produto, pendencias t2136, fallback frio explicito e metricas de custo);
* troca de setup sem perder sessoes (drain -> migra -> recarrega -> readmite).
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from pool_proxy import config as cfgmod
from pool_proxy.metrics import Metrics
from pool_proxy.scheduler import (
    AdmissionLease,
    BackpressureReject,
    BoardHealthSample,
    BoardStatus,
    GlobalScheduler,
    MigrationOutcome,
    MigrationRejected,
    MigrationTrigger,
    Priority,
    QueueTimeoutError,
    ThermalState,
    check_v4_compatibility,
)
from pool_proxy.units import EndpointFacts, HostSample, UnitRouter

V4 = {
    "contract": "mainline-v1.0.0+fork-cd18e6ef5",
    "family": "mainline-v1.0.0+fork",
    "kv_layout": "upstream-v1.0.0-rotation",
    "state_version": 4,
    "read_versions": [4],
    "write_versions": [4],
}
V2 = {
    "contract": "legacy-v2",
    "family": "fork-v2",
    "kv_layout": "fork-v2",
    "state_version": 2,
    "read_versions": [2],
    "write_versions": [2],
}
GGUF_27B = "/models/qwen3.8-27b-gsqrco-iq3s-mtp/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"
GGUF_27B_3090 = "/models/swift15-27b-gsqrco-iq3s-mtp/Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"
GGUF_35B = "/models/qwen3.6-35b-a3b-iq4xs/Qwen3.6-35B-A3B-IQ4_XS-4.19bpw.gguf"


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.t = float(start)

    def now(self) -> float:
        return self.t

    async def sleep(self, s: float) -> None:
        self.t += max(0.0, float(s))
        await asyncio.sleep(0)


class FakeProbe:
    def __init__(self, mem: float = 16384.0, load1: float = 0.5, ncpu: int = 8) -> None:
        self.mem, self.load1, self.ncpu = mem, load1, ncpu

    def sample(self) -> HostSample:
        return HostSample(mem_available_mib=self.mem, load1=self.load1, ncpu=self.ncpu)


class FakeParkAndTransport:
    """Duplo de ParkOps + StateTransport com latencia configuravel no FakeClock."""

    def __init__(self, clock: FakeClock, *, save_s: float = 0.4, restore_s: float = 0.6) -> None:
        self.clock = clock
        self.save_s = save_s
        self.restore_s = restore_s
        self.present = {"u-3090": True, "u-rx": True, "u-mi50": True}
        self.ready = {
            "rtx3090-27b": True,
            "rx-27b": True,
            "amd-block-27b": True,
            "amd-block-35b": False,
            "rtx3090-35b": False,
            "mi50-router": False,
        }
        self.facts: dict[str, EndpointFacts] = {}
        self.events: list[tuple] = []
        self.vault_blobs: dict[tuple[str, str], dict] = {}
        self.fail_activate: set[str] = set()
        self.drain_ok: bool = True

    def unit_available(self, unit: str) -> bool:
        return self.present.get(unit, True)

    def backend_ready(self, backend: str) -> bool:
        return self.ready.get(backend, False)

    def running_backends(self) -> set[str]:
        return {b for b, ok in self.ready.items() if ok}

    async def drain(self, backend: str, timeout: float) -> bool:
        self.events.append(("drain", backend))
        return self.drain_ok

    async def activate(self, backend: str, model: str = "") -> None:
        self.events.append(("activate", backend, model))
        if backend in self.fail_activate:
            raise RuntimeError(f"activate_failed:{backend}")
        self.ready[backend] = True

    async def deactivate(self, backend: str) -> None:
        self.events.append(("deactivate", backend))
        self.ready[backend] = False

    async def save_state(self, backend: str, model: str = "") -> dict | None:
        return None

    async def restore_state(self, backend: str, state, model: str = "") -> bool:
        return False

    async def endpoint_facts(self, backend: str, model: str = "") -> EndpointFacts | None:
        return self.facts.get(backend)

    def free_slots(self, backend: str, model: str = "") -> int | None:
        return 2

    async def transfer_state(self, source: str, target: str, tokens: int, model: str = "", timeout: float = 180.0) -> bool:
        return True

    async def save_v4(self, backend: str, slot: int, session_id: str, model: str = "") -> tuple[dict, int, float]:
        self.events.append(("save_v4", backend, slot, session_id))
        await self.clock.sleep(self.save_s)
        blob = {"session_id": session_id, "origin": backend, "slot": slot, "tokens": 16384}
        self.vault_blobs[(backend, session_id)] = blob
        return blob, 16384 * 1024, self.save_s

    async def restore_v4(self, backend: str, slot: int, session_id: str, state: dict, model: str = "") -> tuple[bool, float]:
        self.events.append(("restore_v4", backend, slot, session_id))
        await self.clock.sleep(self.restore_s)
        return isinstance(state, dict), self.restore_s

    async def erase_slot(self, backend: str, slot: int, model: str = "") -> None:
        self.events.append(("erase", backend, slot))


def make_scheduler_cfg(
    *,
    default_mode: str = "S-AG",
    scheduler_over: dict | None = None,
    per_product: dict | None = None,
) -> cfgmod.Config:
    sched = {
        "enabled": True,
        "max_queue_depth": 32,
        "interactive_timeout_s": 30.0,
        "batch_timeout_s": 120.0,
        "batch_max_wait_boost_s": 5.0,
        "max_consecutive_interactive": 2,
        "migration_saturation_wait_s": 0.5,
        "allow_cold_fallback": True,
        "checkpoint_on_turn": True,
        "rx_thermal_units": ["u-rx"],
    }
    if scheduler_over:
        sched.update(scheduler_over)
    handoff = {
        "enabled": True,
        "min_tokens": 8192,
        "family": "mainline-v1.0.0+fork",
        "kv_layout": "upstream-v1.0.0-rotation",
        "state_version": 4,
        "cache_type_k": "q8_0",
        "cache_type_v": "q4_0",
        "per_product": per_product or {
            "27b": {"cache_type_k": "q8_0", "cache_type_v": "q4_0"},
            "35b": {"cache_type_k": "q8_0", "cache_type_v": "q8_0"},
        },
    }
    raw = {
        "models": ["local/pool", "qwen3.8-27b", "qwen3.6-35b"],
        "backends": [
            {"name": "rtx3090-27b", "url": "http://127.0.0.1:8001", "np": 2, "ctx_max": 131072,
             "kv_unified_ctx": 131072, "prefill_tps": 630, "decode_tps": 65,
             "engine_id": "e-3090-27", "engine_owner": "pool-proxy"},
            {"name": "rtx3090-35b", "url": "http://127.0.0.1:8001", "np": 2, "ctx_max": 262144,
             "prefill_tps": 900, "decode_tps": 45,
             "engine_id": "e-3090-35", "engine_owner": "pool-proxy"},
            {"name": "rx-27b", "url": "http://127.0.0.1:8002", "np": 2, "ctx_max": 131072,
             "kv_unified_ctx": 131072, "prefill_tps": 700, "decode_tps": 56,
             "engine_id": "e-rx-27", "engine_owner": "pool-proxy"},
            {"name": "amd-block-27b", "url": "http://127.0.0.1:8005", "np": 2, "ctx_max": 131072,
             "kv_unified_ctx": 131072, "prefill_tps": 700, "decode_tps": 56,
             "engine_id": "e-amd-27", "engine_owner": "pool-proxy"},
            {"name": "amd-block-35b", "url": "http://127.0.0.1:8005", "np": 2, "ctx_max": 262144,
             "prefill_tps": 1256, "decode_tps": 108,
             "engine_id": "e-amd-35", "engine_owner": "pool-proxy"},
            {"name": "mi50-router", "url": "http://127.0.0.1:8004", "router": True, "np": 2,
             "ctx_max": 131072, "prefill_tps": 220, "decode_tps": 30,
             "modes": {"m27": ["mi50-27b"], "m35": ["mi50-35b"]},
             "model_engine_ids": {"mi50-27b": "c27", "mi50-35b": "c35"},
             "model_engine_owners": {"mi50-27b": "pool-proxy", "mi50-35b": "pool-proxy"}},
        ],
        "settings": {
            "units": {
                "enabled": True,
                "default_mode": default_mode,
                "units": {
                    "u-3090": {"arch": "cuda", "vram_gib": 23.5, "host": "rtx3090"},
                    "u-rx": {"arch": "hip", "vram_gib": 19.2, "host": "rx", "thermal_gate": True},
                    "u-mi50": {"arch": "hip", "vram_gib": 15.4, "host": "mi50", "shared": True},
                },
                "products": {
                    "27b": {"ctx_min": 131072, "prefer": ["u-3090", "u-rx", "u-mi50"]},
                    "35b": {"ctx_min": 262144, "prefer": ["u-rx", "u-3090", "u-mi50"]},
                },
                "modes": {
                    "M-sep": {"placements": [
                        {"product": "27b", "backend": "rtx3090-27b", "units": ["u-3090"], "model": "mi50-27b", "ctx": 131072},
                        {"product": "27b", "backend": "rx-27b", "units": ["u-rx"], "model": "qwen3.8-27b-rx", "ctx": 131072},
                        {"product": "27b", "backend": "mi50-router", "units": ["u-mi50"], "model": "mi50-27b", "ctx": 131072},
                        {"product": "35b", "backend": "mi50-router", "units": ["u-mi50"], "model": "mi50-35b", "ctx": 380000},
                    ]},
                    "S-AG": {"block": True, "placements": [
                        {"product": "27b", "backend": "rtx3090-27b", "units": ["u-3090"], "model": "mi50-27b", "ctx": 131072},
                        {"product": "27b", "backend": "amd-block-27b", "units": ["u-rx", "u-mi50"], "model": "qwen3.8-27b-mhip", "ctx": 131072},
                    ]},
                    "S-MIX": {"block": True, "placements": [
                        {"product": "27b", "backend": "rtx3090-27b", "units": ["u-3090"], "model": "mi50-27b", "ctx": 131072},
                        {"product": "35b", "backend": "amd-block-35b", "units": ["u-rx", "u-mi50"], "model": "qwen3.6-35b-mhip", "ctx": 262144},
                    ]},
                    "S-35N": {"block": True, "placements": [
                        {"product": "35b", "backend": "rtx3090-35b", "units": ["u-3090"], "model": "qwen3.6-35b-3090", "ctx": 262144, "offload": True, "working_set_mib": 6144},
                        {"product": "27b", "backend": "amd-block-27b", "units": ["u-rx", "u-mi50"], "model": "qwen3.8-27b-mhip", "ctx": 131072},
                    ]},
                },
                "admission": {"enabled": True, "mem_floor_mib": 6144, "cpu_load_max": 0.85,
                              "sample_ttl_s": 0.0, "offload_backends": ["rtx3090-35b"]},
                "handoff": handoff,
                "scheduler": sched,
                "drain_timeout_s": 5.0,
                "eval_interval_s": 3600.0,
            }
        },
    }
    return cfgmod.from_dict(raw)


def set_v4_facts(park: FakeParkAndTransport, *, gguf_27b_3090: str = GGUF_27B,
                 sha_27b: str = "a" * 64, sha_27b_amd: str | None = None,
                 amd_contract: dict | None = None) -> None:
    c_amd = dict(amd_contract or V4)
    sha_amd = sha_27b if sha_27b_amd is None else sha_27b_amd
    park.facts["rtx3090-27b"] = EndpointFacts(
        model_path=gguf_27b_3090, gguf_sha256=sha_27b, state_contract=dict(V4),
        ctx_slot=131072, np=2, cache_type_k="q8_0", cache_type_v="q4_0",
    )
    park.facts["rx-27b"] = EndpointFacts(
        model_path=GGUF_27B, gguf_sha256=sha_amd, state_contract=c_amd,
        ctx_slot=131072, np=2, cache_type_k="q8_0", cache_type_v="q4_0",
    )
    park.facts["amd-block-27b"] = EndpointFacts(
        model_path=GGUF_27B, gguf_sha256=sha_amd, state_contract=c_amd,
        ctx_slot=131072, np=2, cache_type_k="q8_0", cache_type_v="q4_0",
    )
    park.facts["amd-block-35b"] = EndpointFacts(
        model_path=GGUF_35B, gguf_sha256="b" * 64, state_contract=c_amd,
        ctx_slot=190000, np=2, cache_type_k="q8_0", cache_type_v="q8_0",
    )
    park.facts["rtx3090-35b"] = EndpointFacts(
        model_path=GGUF_35B, gguf_sha256="b" * 64, state_contract=dict(V4),
        ctx_slot=190000, np=2, cache_type_k="q8_0", cache_type_v="q8_0",
    )


class _FakeHealthCollector:
    async def collect(self, board):
        return BoardHealthSample(
            http_ok=True,
            engine_on_gpu=True,
            thermal=(
                ThermalState(
                    required=True,
                    power_cap_w=238.0,
                    sclk_mhz=2075,
                    sclk_level="2",
                    perf_level="manual",
                )
                if board.thermal.required else None
            ),
        )


def make_sched(default_mode: str = "S-AG", **kw):
    clock = FakeClock()
    park = FakeParkAndTransport(clock)
    set_v4_facts(park)
    cfg = make_scheduler_cfg(default_mode=default_mode, **kw)
    metrics = Metrics()
    probe = FakeProbe()
    sched = GlobalScheduler(
        cfg.settings.units,
        {b.name: b for b in cfg.backends},
        ops=park,
        transport=park,
        metrics=metrics,
        clock=clock.now,
        sleep=clock.sleep,
        host_probe=probe,
        health_collector=_FakeHealthCollector(),
    )
    # F5: com health_collector, placas iniciam fail-closed; popula amostra inicial para os testes R0.
    for b in sched.boards.values():
        sched.update_board_health(b.backend, BoardHealthSample(
            http_ok=True,
            engine_on_gpu=True,
            thermal=(
                ThermalState(
                    required=True,
                    power_cap_w=238.0,
                    sclk_mhz=2075,
                    sclk_level="2",
                    perf_level="manual",
                )
                if b.thermal.required else None
            ),
        ))
    return sched, park, clock, metrics, probe


# ---------------------------------------------------------------------------
# 1. Estado das placas + termica RX + engine em GPU
# ---------------------------------------------------------------------------


def test_board_state_tracks_gpu_execution_and_rx_thermal_gate():
    sched, park, _clk, _m, _p = make_sched("S-AG")
    b3090 = sched.boards["rtx3090-27b"]
    bamd = sched.boards["amd-block-27b"]

    assert b3090.status == BoardStatus.AVAILABLE
    assert bamd.status == BoardStatus.AVAILABLE
    assert bamd.thermal.required is True
    assert bamd.thermal.in_contract is True

    # Falha silenciosa de CPU (ROCR_VISIBLE_DEVICES bug: /health 200 mas engine_on_gpu=False)
    sched.update_board_health("rtx3090-27b", BoardHealthSample(http_ok=True, engine_on_gpu=False))
    assert b3090.status == BoardStatus.ABSENT
    assert b3090.unavailable_reason() == "engine_not_on_gpu"

    sched.update_board_health("rtx3090-27b", BoardHealthSample(http_ok=True, engine_on_gpu=True, vram_used_gib=18.2))
    assert b3090.status == BoardStatus.AVAILABLE
    assert b3090.vram_free_gib == pytest.approx(23.5 - 18.2, abs=0.01)

    # Termica RX fora do regime (cap 190 W em vez de 238 W)
    sched.update_board_health("amd-block-27b", BoardHealthSample(
        http_ok=True, engine_on_gpu=True,
        thermal=ThermalState(required=True, power_cap_w=190.0, sclk_level="2", perf_level="manual"),
    ))
    assert bamd.status == BoardStatus.ABSENT
    assert "thermal_power_cap" in (bamd.unavailable_reason() or "")

    # RDNA3 em repouso marca sclk_level="S" com perf_level="manual" -> valido (t2119)
    sched.update_board_health("amd-block-27b", BoardHealthSample(
        http_ok=True, engine_on_gpu=True,
        thermal=ThermalState(required=True, power_cap_w=238.0, sclk_level="S", perf_level="manual"),
    ))
    assert bamd.status == BoardStatus.AVAILABLE

    sched.set_board_draining("amd-block-27b", True)
    assert bamd.status == BoardStatus.DRAINING


def test_config_validation_for_scheduler_and_per_product_contracts():
    cfg = make_scheduler_cfg()
    assert cfg.settings.units.scheduler.enabled is True
    assert cfg.settings.units.handoff.per_product["35b"].cache_type_v == "q8_0"

    # Produto desconhecido em per_product reprova
    with pytest.raises(ValueError, match="produto desconhecido"):
        make_scheduler_cfg(per_product={"99b": {"cache_type_k": "q8_0", "cache_type_v": "q4_0"}})

    # max_queue_depth < 1 reprova
    with pytest.raises(ValueError, match="max_queue_depth"):
        make_scheduler_cfg(scheduler_over={"max_queue_depth": 0})


# ---------------------------------------------------------------------------
# 2. Fila global por sessao: afinidade, prioridade, fairness, timeouts, backpressure
# ---------------------------------------------------------------------------


async def test_global_queue_affinity_priority_fairness_and_backpressure():
    sched, _park, clock, metrics, _probe = make_sched(
        "S-AG",
        scheduler_over={"max_queue_depth": 4, "max_consecutive_interactive": 1,
                        "batch_max_wait_boost_s": 2.0, "migration_saturation_wait_s": 5.0},
    )

    # Sessao s1 fixa na rtx3090-27b no turno 1
    l1 = await sched.submit("s1", "27b", 16384, 64, priority=Priority.INTERACTIVE)
    assert l1.board == "rtx3090-27b"
    await sched.complete_turn(l1, 16448)
    l1.release()

    # Turno 2 de s1 mantem afinidade com reuso na rtx3090-27b
    l1b = await sched.submit("s1", "27b", 16500, 64, priority=Priority.INTERACTIVE)
    assert l1b.board == "rtx3090-27b"
    assert l1b.slot == l1.slot
    assert l1b.cache_reuse_tokens == 16448
    l1b.release()

    # Ocupa todos os 4 slots do parque para testar prioridade, fairness e backpressure
    held = []
    for i in range(4):
        held.append(await sched.submit(f"hold-{i}", "27b", 8192, 32))
    assert all(b.slots_free == 0 for b in sched.boards.values())

    # Enfileira batch e interativo enquanto parque esta cheio (sem erro = backpressure)
    order: list[str] = []

    async def run_req(sid: str, prio: Priority, rid: str):
        lease = await sched.submit(sid, "27b", 8192, 32, priority=prio, request_id=rid)
        order.append(rid)
        lease.release()

    t_batch1 = asyncio.create_task(run_req("sb1", Priority.AGENTIC_BATCH, "batch-1"))
    await asyncio.sleep(0)
    t_inter1 = asyncio.create_task(run_req("si1", Priority.INTERACTIVE, "inter-1"))
    await asyncio.sleep(0)
    t_inter2 = asyncio.create_task(run_req("si2", Priority.INTERACTIVE, "inter-2"))
    await asyncio.sleep(0)

    # 4a vaga na fila entra; 5a excede max_queue_depth=4 -> BackpressureReject explicito
    t_batch2 = asyncio.create_task(run_req("sb2", Priority.AGENTIC_BATCH, "batch-2"))
    await asyncio.sleep(0)
    with pytest.raises(BackpressureReject):
        await sched.submit("overflow", "27b", 8192, 32)

    # Libera slots sequencialmente: inter-1 entra primeiro (prioridade), depois anti-starvation
    # (max_consecutive_interactive=1) deixa batch-1 passar antes de inter-2!
    held[0].release()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    held[1].release()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    for h in held[2:]:
        h.release()
    await asyncio.gather(t_batch1, t_inter1, t_inter2, t_batch2)

    assert order[0] == "inter-1"
    assert "batch-1" in order[:2]
    assert sched.backpressure_rejects == 1
    assert "pool_scheduler_backpressure_total" in metrics.render([])


async def test_queue_timeout_and_duplicate_request_guard():
    sched, _park, clock, _m, _p = make_sched("S-AG", scheduler_over={"interactive_timeout_s": 0.1})
    held = [await sched.submit(f"h-{i}", "27b", 8192, 32) for i in range(4)]

    # request_id duplicado bloqueado
    t1 = asyncio.create_task(sched.submit("dup", "27b", 8192, 32, request_id="req-xyz", timeout_s=0.1))
    await asyncio.sleep(0)
    with pytest.raises(ValueError, match="duplicado"):
        await sched.submit("dup", "27b", 8192, 32, request_id="req-xyz")

    clock.t += 0.2
    with pytest.raises(QueueTimeoutError):
        await t1
    assert sched.duplicate_requests_blocked == 1
    for h in held:
        h.release()


# ---------------------------------------------------------------------------
# 3. Migracao any-to-any v4 + pendencias t2136 + fallback frio explicito
# ---------------------------------------------------------------------------


async def test_any_to_any_migration_on_saturation_drain_and_board_drop():
    sched, park, clock, metrics, _p = make_sched(
        "S-AG", scheduler_over={"migration_saturation_wait_s": 0.1, "checkpoint_on_turn": True}
    )

    # Turno 1 de s1 na rtx3090-27b (salva checkpoint v4 no vault)
    l1 = await sched.submit("s1", "27b", 20000, 64)
    assert l1.board == "rtx3090-27b"
    await sched.complete_turn(l1, 20064)
    l1.release()

    # (a) Saturacao da 3090: outra sessao ocupa os 2 slots da 3090 -> s1 migra quente para amd-block-27b
    b0 = await sched.submit("other-0", "27b", 8192, 32)
    b1 = await sched.submit("other-1", "27b", 8192, 32)
    assert b0.board == "rtx3090-27b" and b1.board == "rtx3090-27b"
    assert sched.boards["rtx3090-27b"].slots_free == 0

    t_sat = asyncio.create_task(sched.submit("s1", "27b", 20100, 64))
    await asyncio.sleep(0)
    assert not t_sat.done(), "aguarda briefemente antes de migrar por saturacao"
    clock.t += 0.2
    l_sat = await t_sat
    assert l_sat.board == "amd-block-27b"
    assert l_sat.migrated is True
    assert l_sat.migration_result is not None
    assert l_sat.migration_result.outcome == MigrationOutcome.WARM_V4
    assert l_sat.migration_result.plan.trigger == MigrationTrigger.SATURATION
    assert l_sat.cache_reuse_tokens == 20064
    await sched.complete_turn(l_sat, 20164)
    l_sat.release()
    b0.release()
    b1.release()

    # (b) Queda da AMD (termica RX fora de contrato) -> s1 volta para 3090 usando checkpoint v4!
    sched.update_board_health("amd-block-27b", BoardHealthSample(
        http_ok=True, engine_on_gpu=True,
        thermal=ThermalState(required=True, power_cap_w=190.0, sclk_level="2", perf_level="manual"),
    ))
    l_down = await sched.submit("s1", "27b", 20200, 64)
    assert l_down.board == "rtx3090-27b"
    assert l_down.migrated is True
    assert l_down.migration_result.outcome == MigrationOutcome.WARM_V4
    assert l_down.migration_result.plan.trigger == MigrationTrigger.BOARD_DOWN
    assert l_down.cache_reuse_tokens == 20164
    l_down.release()

    prom = metrics.render([])
    assert "pool_scheduler_migrations_total" in prom
    assert "pool_scheduler_migration_tokens_saved_total" in prom


async def test_g4b_only_the_gguf_sha_is_a_pending_fork_compat():
    """G4b: das tres pendencias da t2136 sobra UMA — o GGUF com sha256 diferente."""
    sched, park, _clk, _m, _p = make_sched("S-AG")
    # 3090 com o Swift 1.5, AMD com o Qwen3.8: pesos diferentes, KV incompativel
    set_v4_facts(park, gguf_27b_3090=GGUF_27B_3090, sha_27b_amd="b" * 64)

    verdict = check_v4_compatibility(
        sched.contract_for("27b"),
        park.facts["rtx3090-27b"],
        park.facts["amd-block-27b"],
        16000,
    )
    assert verdict.compatible is False
    assert verdict.reason == "gguf_sha256_mismatch"
    assert verdict.pending_fork_compat is True
    assert "sha256" in verdict.pending_detail
    # o draft MTP nao entra na conta: ele viaja no snapshot v4 (G4a)
    assert verdict.mtp_draft_reset_expected is False


async def test_g4b_path_and_v2_reading_are_not_fork_pendencies():
    """G4b: caminho diferente e leitura v2 sao incompatibilidades reais, nao divida de fork."""
    sched, park, _clk, _m, _p = make_sched("S-AG")

    # (a) mesmo sha256, montado em caminhos diferentes entre as pontas
    set_v4_facts(park, gguf_27b_3090=GGUF_27B_3090)
    v_path = check_v4_compatibility(
        sched.contract_for("27b"),
        park.facts["rtx3090-27b"],
        park.facts["amd-block-27b"],
        16000,
    )
    assert v_path.compatible is False
    assert v_path.reason == "model_path_mismatch"
    assert v_path.pending_fork_compat is False

    # (b) ponta anunciando legacy-v2: engine/build antigo (o multi-arch anuncia v4 desde o G4a)
    set_v4_facts(park, amd_contract=V2)
    v_v2 = check_v4_compatibility(
        sched.contract_for("27b"),
        park.facts["rtx3090-27b"],
        park.facts["amd-block-27b"],
        16000,
    )
    assert v_v2.compatible is False
    assert v_v2.reason == "target_fork_state_version_v2"
    assert v_v2.pending_fork_compat is False
    assert "state_version=2" in v_v2.pending_detail
    assert "router" in v_v2.pending_detail
    assert v_v2.mtp_draft_reset_expected is False


async def test_g4b_compatible_v4_verdict_keeps_the_mtp_draft_state():
    """G4a/G4b: com contrato v4 igual dos dois lados o draft viaja; nada e resetado."""
    sched, park, _clk, _m, _p = make_sched("S-AG")
    set_v4_facts(park)

    verdict = check_v4_compatibility(
        sched.contract_for("27b"),
        park.facts["rtx3090-27b"],
        park.facts["amd-block-27b"],
        16000,
    )
    assert verdict.compatible is True
    assert verdict.reason == "ok"
    assert verdict.pending_fork_compat is False
    assert verdict.mtp_draft_reset_expected is False


async def test_t2136_cold_fallback_stays_explicit_on_a_real_incompatibility():
    # GGUF divergente entre as pontas: unica pendencia de compatibilidade que resta
    sched, park, _clk, _m, _p = make_sched("S-AG")
    set_v4_facts(park, gguf_27b_3090=GGUF_27B_3090, sha_27b_amd="b" * 64)

    # Sessao ativa na 3090 -> drena 3090 -> tenta migrar para AMD -> fallback frio EXPLICITO
    l1 = await sched.submit("s-t2136", "27b", 16000, 64)
    assert l1.board == "rtx3090-27b"
    await sched.complete_turn(l1, 16064)
    l1.release()

    sched.set_board_draining("rtx3090-27b", True)
    # Com allow_cold_fallback=False, contrato proibe prefill frio -> MigrationRejected
    with pytest.raises(MigrationRejected, match="recusada"):
        await sched.plan_migration(
            "s-t2136", "amd-block-27b", MigrationTrigger.DRAIN, allow_cold_fallback=False,
        )

    # Com allow_cold_fallback=True (default): migra com fallback frio explicito e sem perder sessao
    l2 = await sched.submit("s-t2136", "27b", 16100, 64)
    assert l2.board == "amd-block-27b"
    assert l2.migrated is True
    assert l2.migration_result.outcome == MigrationOutcome.COLD_FALLBACK
    assert l2.cache_reuse_tokens == 0
    assert l2.cold_fallback_reason == "gguf_sha256_mismatch"
    l2.release()


# ---------------------------------------------------------------------------
# 4. Troca de setup sem perder sessoes (drain -> migra -> recarrega -> readmite)
# ---------------------------------------------------------------------------


async def test_setup_switch_preserves_sessions_and_rolls_back_on_error():
    sched, park, _clk, _m, _p = make_sched("S-AG")

    # Sessao s_3090 residente na 3090; sessao s_amd residente no bloco AMD (27B)
    l_3090 = await sched.submit("s_3090", "27b", 16000, 32)
    assert l_3090.board == "rtx3090-27b"
    await sched.complete_turn(l_3090, 16032)
    l_3090.release()

    # Ocupa 3090 com 2 turnos para forcar s_amd no bloco AMD
    hold0 = await sched.submit("hold0", "27b", 8192, 32)
    hold1 = await sched.submit("hold1", "27b", 8192, 32)
    l_amd = await sched.submit("s_amd", "27b", 16000, 32)
    assert l_amd.board == "amd-block-27b"
    await sched.complete_turn(l_amd, 16032)
    hold0.release()
    hold1.release()

    # Troca S-AG -> S-MIX com l_amd ainda em voo: drena bloco AMD, NAO drena 3090!
    sw_task = asyncio.create_task(sched.switch_setup("S-MIX", "demanda-35b"))
    await asyncio.sleep(0)
    assert not sw_task.done()
    l_amd.release()
    assert await sw_task is True

    assert sched.setup == "S-MIX"
    assert ("drain", "rtx3090-27b") not in park.events
    assert ("drain", "amd-block-27b") in park.events
    # s_amd migrou quente v4 para 3090 (sobrevivente de 27b) porque havia slot livre
    assert sched.vault.get("s_amd").board == "rtx3090-27b"
    assert sched.vault.get("s_3090").board == "rtx3090-27b"

    # Cria sessao 35B no S-MIX, depois troca S-MIX -> S-35N (duas pontas recarregam)
    l_35 = await sched.submit("s_35b", "35b", 24000, 32)
    assert l_35.board == "amd-block-35b"
    await sched.complete_turn(l_35, 24032)
    l_35.release()

    assert await sched.switch_setup("S-35N", "35b-na-3090") is True
    assert sched.setup == "S-35N"
    # s_35b foi estacionada (park_v4) durante recarga e readmitida na rtx3090-35b com KV v4!
    assert sched.vault.get("s_35b").board == "rtx3090-35b"
    l_35_after = await sched.submit("s_35b", "35b", 24064, 32)
    assert l_35_after.board == "rtx3090-35b"
    assert l_35_after.cache_reuse_tokens == 24032
    l_35_after.release()

    # Falha na ativacao faz rollback limpo para S-35N
    park.fail_activate.add("amd-block-35b")
    assert await sched.switch_setup("S-MIX", "falha-ativacao") is False
    assert sched.setup == "S-35N"
