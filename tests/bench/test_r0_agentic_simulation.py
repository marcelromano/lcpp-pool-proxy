"""Fluxo end-to-end com FakeEngine + simulacao de carga agentica (R0, entrega 5).

Executa:
1. Teste de fluxo real via HTTP (``bench.make_rig`` -> ``App`` -> ``GlobalScheduler`` ->
   ``FakeEngine`` com latencia configuravel em ``VirtualClock``), com carga mista
   interativa/batch, queda de placa e troca de setup;
2. Simulacao de carga agentica (N sessoes concorrentes, prefixos 8k-64k, multi-turno com
   reuso de prefixo, queda de placa e troca de setup) comparando politicas:
   * ``r0_affinity_migration``: afinidade de sessao + migracao v4 any-to-any
   * ``affinity_no_migration``: afinidade sem migracao (prefill frio na troca/queda)
   * ``round_robin``: sem afinidade, sem migracao

Gate (``ai_docs/briefs/t-r0-scheduler.md``):
* 0 sessoes perdidas;
* 0 requisicoes duplicadas;
* p95 de TTFT reportado por politica (e R0 vence as alternativas).
"""
from __future__ import annotations

import asyncio
import json
import math
from dataclasses import dataclass

import pytest

from bench import (
    PROFILE_3090_27B,
    PROFILE_MI50_27B,
    CostModel,
    VirtualClock,
    make_rig,
)
from pool_proxy.scheduler import (
    AdmissionLease,
    BoardHealthSample,
    GlobalScheduler,
    MigrationOutcome,
    Priority,
    ThermalState,
)
from pool_proxy.units import EndpointFacts
from test_r0_scheduler import V4, GGUF_27B, make_scheduler_cfg


PROFILE_RX_27B = CostModel(
    prefill_tps=700, decode_tps=56, save_mbps=400, restore_mbps=250,
    kv_bytes_per_token=1024, load_s=7.0,
)
PROFILE_MHIP_35B = CostModel(
    prefill_tps=1256, decode_tps=108, save_mbps=300, restore_mbps=200,
    kv_bytes_per_token=1536, load_s=10.0,
)


def percentile(values: list[float], q: float) -> float:
    vals = sorted(values)
    if not vals:
        return 0.0
    k = (len(vals) - 1) * (q / 100.0)
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return vals[lo]
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


# ---------------------------------------------------------------------------
# 1. Fluxo HTTP real com App + GlobalScheduler + FakeEngine (latencia virtual)
# ---------------------------------------------------------------------------


async def test_app_scheduler_flow_with_fake_engines_and_virtual_clock(tmp_path):
    rig = await make_rig(
        tmp_path,
        [
            {"name": "rtx3090-27b", "np": 2, "profile": PROFILE_3090_27B,
             "models": ["local/pool", "qwen3.8-27b"]},
            {"name": "amd-block-27b", "np": 2, "profile": PROFILE_RX_27B,
             "models": ["local/pool", "qwen3.8-27b"]},
        ],
        settings={
            "units": {
                "enabled": True,
                "default_mode": "S-AG",
                "units": {
                    "u-3090": {"arch": "cuda", "vram_gib": 23.5},
                    "u-rx": {"arch": "hip", "vram_gib": 19.2, "thermal_gate": True},
                    "u-mi50": {"arch": "hip", "vram_gib": 15.4},
                },
                "products": {"27b": {"ctx_min": 131072, "prefer": ["u-3090", "u-rx", "u-mi50"]}},
                "modes": {
                    "S-AG": {"block": True, "placements": [
                        {"product": "27b", "backend": "rtx3090-27b", "units": ["u-3090"], "ctx": 131072},
                        {"product": "27b", "backend": "amd-block-27b", "units": ["u-rx", "u-mi50"], "ctx": 131072},
                    ]},
                },
                "handoff": {"enabled": True, "min_tokens": 8192},
                "scheduler": {"enabled": True, "checkpoint_on_turn": False,
                              "migration_saturation_wait_s": 0.05},
                "eval_interval_s": 3600.0,
            }
        },
        models=["local/pool", "qwen3.8-27b"],
    )
    try:
        assert rig.app.scheduler is not None
        assert rig.app.scheduler.setup == "S-AG"
        # F5: termica RX fail-closed sem coletor; fornece amostra inicial valida da RX.
        rig.app.scheduler.update_board_health("amd-block-27b", BoardHealthSample(
            http_ok=True, engine_on_gpu=True,
            thermal=ThermalState(required=True, power_cap_w=238.0, sclk_mhz=2075,
                                 sclk_level="2", perf_level="manual"),
        ))

        # Turno 1 e turno 2 da mesma sessao (via x-session-id): mantem placa + slot + reuso de KV
        msg1 = [{"role": "user", "content": "prefixo " * 60}]
        s1, h1, _ = await rig.request(
            "/v1/chat/completions",
            {"model": "qwen3.8-27b", "messages": msg1, "max_tokens": 16},
            headers={"x-session-id": "sess-agent-1"},
        )
        assert s1 == 200
        assert h1["X-Pool-Backend"] == "rtx3090-27b"

        msg2 = msg1 + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "passo 2"}]
        s2, h2, body2 = await rig.request(
            "/v1/chat/completions",
            {"model": "qwen3.8-27b", "messages": msg2, "max_tokens": 16},
            headers={"x-session-id": "sess-agent-1"},
        )
        assert s2 == 200
        assert h2["X-Pool-Backend"] == "rtx3090-27b"
        assert h2["X-Pool-Reason"] == "scheduler_affinity"
        assert json.loads(body2)["timings"]["cache_n"] > 0

        # Queda da 3090 (engine fora de GPU) -> redireciona sess-agent-1 para amd-block-27b sem erro!
        rig.app.scheduler.update_board_health(
            "rtx3090-27b", BoardHealthSample(http_ok=True, engine_on_gpu=False),
        )
        msg3 = msg2 + [{"role": "assistant", "content": "ok2"}, {"role": "user", "content": "passo 3"}]
        s3, h3, _ = await rig.request(
            "/v1/chat/completions",
            {"model": "qwen3.8-27b", "messages": msg3, "max_tokens": 16},
            headers={"x-session-id": "sess-agent-1"},
        )
        assert s3 == 200
        assert h3["X-Pool-Backend"] == "amd-block-27b"
        assert h3["X-Pool-Reason"] == "scheduler_migrated"

        async with rig.http.get(rig.url + "/stats") as resp:
            stats = await resp.json()
        assert stats["scheduler"]["setup"] == "S-AG"
        assert stats["scheduler"]["boards"]["rtx3090-27b"]["status"] == "absent"
        assert stats["scheduler"]["boards"]["amd-block-27b"]["status"] == "available"
    finally:
        await rig.stop()


# ---------------------------------------------------------------------------
# 2. Simulacao agentica comparativa (N sessoes, 8k-64k, reuso, queda, troca)
# ---------------------------------------------------------------------------


@dataclass
class SimTransport:
    """Transporte simulado que cobra save/restore no VirtualClock segundo CostModel."""
    clock: VirtualClock
    costs: dict[str, CostModel]
    facts: dict[str, EndpointFacts]

    async def endpoint_facts(self, backend: str, model: str = "") -> EndpointFacts | None:
        return self.facts.get(backend)

    async def save_v4(self, backend: str, slot: int, session_id: str, model: str = "") -> tuple[dict, int, float]:
        cm = self.costs[backend]
        nbytes = cm.kv_bytes(16384)
        dt = cm.save_s(nbytes)
        await self.clock.sleep(dt)
        return {"session_id": session_id, "tokens": 16384}, nbytes, dt

    async def restore_v4(self, backend: str, slot: int, session_id: str, state: dict, model: str = "") -> tuple[bool, float]:
        cm = self.costs[backend]
        nbytes = cm.kv_bytes(int(state.get("tokens", 16384)))
        dt = cm.restore_s(nbytes)
        await self.clock.sleep(dt)
        return True, dt

    async def erase_slot(self, backend: str, slot: int, model: str = "") -> None:
        return None


class SimParkOps:
    def __init__(self) -> None:
        self.present = {"u-3090": True, "u-rx": True, "u-mi50": True}
        self.ready = {"rtx3090-27b": True, "amd-block-27b": True, "amd-block-35b": False, "rtx3090-35b": False}

    def unit_available(self, unit: str) -> bool:
        return self.present.get(unit, True)

    def backend_ready(self, backend: str) -> bool:
        return self.ready.get(backend, False)

    def running_backends(self) -> set[str]:
        return {b for b, ok in self.ready.items() if ok}

    async def drain(self, backend: str, timeout: float) -> bool:
        return True

    async def activate(self, backend: str, model: str = "") -> None:
        self.ready[backend] = True

    async def deactivate(self, backend: str) -> None:
        self.ready[backend] = False

    async def save_state(self, backend: str, model: str = ""):
        return None

    async def restore_state(self, backend: str, state, model: str = "") -> bool:
        return False

    async def endpoint_facts(self, backend: str, model: str = ""):
        return None

    def free_slots(self, backend: str, model: str = ""):
        return 2

    async def transfer_state(self, source: str, target: str, tokens: int, model: str = "", timeout: float = 180.0) -> bool:
        return True


async def run_agentic_policy(policy: str, seed: int = 0) -> dict:
    """Roda a mesma carga agentica (12 sessoes, 8k-64k, 4 turnos, queda + troca) numa politica."""
    import random
    _rng = random.Random(seed)
    clock = VirtualClock()
    costs = {
        "rtx3090-27b": PROFILE_3090_27B,
        "amd-block-27b": PROFILE_RX_27B,
        "amd-block-35b": PROFILE_MHIP_35B,
        "rtx3090-35b": PROFILE_3090_27B,
    }
    facts = {
        name: EndpointFacts(
            model_path=GGUF_27B, gguf_sha256="a" * 64, state_contract=dict(V4),
            ctx_slot=131072, np=2, cache_type_k="q8_0", cache_type_v="q4_0",
        )
        for name in costs
    }
    ops = SimParkOps()
    transport = SimTransport(clock, costs, facts)
    cfg = make_scheduler_cfg(
        default_mode="S-AG",
        scheduler_over={
            "interactive_timeout_s": 1800.0,
            "batch_timeout_s": 1800.0,
            "migration_saturation_wait_s": 0.01,
            "checkpoint_on_turn": (policy == "r0_affinity_migration"),
        },
    )
    class _SimHealthCollector:
        def __init__(self) -> None:
            self.rx_cap = 238.0

        async def collect(self, board):
            return BoardHealthSample(
                http_ok=True,
                engine_on_gpu=True,
                thermal=ThermalState(
                    required=board.thermal.required,
                    power_cap_w=self.rx_cap if board.thermal.required else None,
                    sclk_mhz=2075 if board.thermal.required else None,
                    sclk_level="2" if board.thermal.required else "",
                    perf_level="manual" if board.thermal.required else "",
                ),
            )

    sim_health = _SimHealthCollector()
    sched = GlobalScheduler(
        cfg.settings.units,
        {b.name: b for b in cfg.backends},
        ops=ops,
        transport=transport if policy == "r0_affinity_migration" else None,
        clock=clock.now,
        sleep=clock.sleep,
        health_collector=sim_health,
    )
    for bname in list(sched.boards):
        await sched.collect_board_health(bname)

    # Carga deterministica: 12 sessoes (prefixos 8k, 16k, 32k, 64k), 4 turnos cada = 48 turnos
    prefixes = [8192, 16384, 32768, 65536]
    sessions = [(f"sess-{i}", prefixes[i % len(prefixes)],
                 Priority.INTERACTIVE if i % 3 == 0 else Priority.AGENTIC_BATCH)
                for i in range(12)]
    turns_per_session = 4
    delta_tokens = 128
    n_predict = 48

    completed_ids: list[str] = []
    ttfts_ms: list[float] = []
    cached_tokens = 0
    total_prompt_tokens = 0
    lost_sessions = 0
    rr_idx = 0

    # Estado local de cache para politica round_robin / affinity_no_migration
    slot_kv: dict[tuple[str, int], tuple[str, int]] = {}

    async def run_session(idx: int, sid: str, prefix: int, prio: Priority) -> None:
        nonlocal cached_tokens, total_prompt_tokens, lost_sessions, rr_idx
        prompt_n = prefix
        for t in range(turns_per_session):
            req_id = f"{sid}:t{t}"
            t_submit = clock.now()
            try:
                if policy == "r0_affinity_migration":
                    lease = await sched.submit(
                        sid, "27b", prompt_n, n_predict, priority=prio, request_id=req_id,
                    )
                    reuse = lease.cache_reuse_tokens
                    board = lease.board
                    slot = lease.slot
                elif policy == "affinity_no_migration":
                    # Sem v4 migration: se a placa caiu ou trocou, perde o cache (reuse=0)
                    lease = await sched.submit(
                        sid, "27b", prompt_n, n_predict, priority=prio,
                        allow_cold_fallback=True, request_id=req_id,
                    )
                    board = lease.board
                    slot = lease.slot
                    reuse = 0 if lease.migrated else lease.cache_reuse_tokens
                else:
                    # round_robin: distribui turnos entre placas disponiveis sem afinidade/migracao
                    avail = [b for b in sched.boards.values() if b.status.value == "available" and b.slots_free > 0]
                    while not avail:
                        await clock.sleep(0.05)
                        avail = [b for b in sched.boards.values() if b.status.value == "available" and b.slots_free > 0]
                    chosen = avail[rr_idx % len(avail)]
                    rr_idx += 1
                    free_s = chosen.free_slot_ids()
                    slot = free_s[rr_idx % len(free_s)]
                    chosen.slot_busy.add(slot)
                    chosen.inflight += 1
                    prev = slot_kv.get((chosen.backend, slot))
                    reuse = min(prompt_n, prev[1]) if prev and prev[0] == sid else 0
                    lease = AdmissionLease(sched, req_id, sid, chosen.backend, slot, "27b", chosen.model)
                    board = chosen.backend

                cm = costs[board]
                prefill_s = cm.prefill_s(prompt_n, reuse)
                await clock.sleep(prefill_s)
                ttft_ms = (clock.now() - t_submit) * 1000.0
                ttfts_ms.append(ttft_ms)
                await clock.sleep(cm.decode_s(n_predict))

                total_prompt_tokens += prompt_n
                cached_tokens += reuse
                completed_ids.append(req_id)
                slot_kv[(board, slot)] = (sid, prompt_n + n_predict)

                if policy == "r0_affinity_migration":
                    # Atualiza tokens reais no checkpoint
                    rec = sched.vault.get(sid)
                    if rec is not None and lease.migration_result is not None:
                        pass
                    await sched.complete_turn(lease, prompt_n + n_predict, save_checkpoint=True)
                    if sched.vault.get(sid) is not None:
                        sched.vault.get(sid).tokens = prompt_n + n_predict
                elif policy == "affinity_no_migration":
                    await sched.complete_turn(lease, prompt_n + n_predict, save_checkpoint=False)
                lease.release()
                prompt_n += n_predict + delta_tokens
            except Exception:
                lost_sessions += 1
                raise

    # Injetor de eventos do parque durante a simulacao:
    # 1) Queda termica da AMD aos 2 turnos e recuperacao depois;
    # 2) Troca S-AG -> S-MIX -> S-AG preservando 27B na 3090 e migrando sessoes!
    async def park_events() -> None:
        await clock.sleep(5.0)
        # Evento 1: gate termico da RX dispara -> amd-block-27b sai de producao
        sim_health.rx_cap = 190.0
        await sched.collect_board_health("amd-block-27b")
        await clock.sleep(5.0)
        # RX volta ao regime 238 W / 2075 MHz
        sim_health.rx_cap = 238.0
        await sched.collect_board_health("amd-block-27b")
        await clock.sleep(5.0)
        # Evento 2: troca S-AG -> S-MIX e volta S-MIX -> S-AG
        await sched.switch_setup("S-MIX", "sim-35b")
        await clock.sleep(3.0)
        await sched.switch_setup("S-AG", "sim-27b")

    await asyncio.gather(
        park_events(),
        *(run_session(i, sid, pref, prio) for i, (sid, pref, prio) in enumerate(sessions)),
    )

    duplicates = len(completed_ids) - len(set(completed_ids))
    return {
        "policy": policy,
        "requests_expected": len(sessions) * turns_per_session,
        "requests_completed": len(completed_ids),
        "lost_sessions": lost_sessions,
        "duplicate_requests": duplicates,
        "ttft_p50_ms": round(percentile(ttfts_ms, 50), 2),
        "ttft_p95_ms": round(percentile(ttfts_ms, 95), 2),
        "cache_hit_ratio": round(cached_tokens / max(1, total_prompt_tokens), 4),
        "warm_v4_migrations": sum(
            1 for m in sched.migration_history if m.outcome == MigrationOutcome.WARM_V4
        ),
        "cold_fallbacks": sum(
            1 for m in sched.migration_history if m.outcome == MigrationOutcome.COLD_FALLBACK
        ),
        "tokens_saved": sum(m.tokens_saved for m in sched.migration_history),
    }


async def test_agentic_simulation_gate_and_policy_comparison():
    results = {}
    for pol in ("r0_affinity_migration", "affinity_no_migration", "round_robin"):
        results[pol] = await run_agentic_policy(pol, seed=42)

    for pol, r in results.items():
        assert r["requests_completed"] == r["requests_expected"], pol
        assert r["lost_sessions"] == 0, pol
        assert r["duplicate_requests"] == 0, pol
        assert r["ttft_p95_ms"] > 0, pol

    r0 = results["r0_affinity_migration"]
    no_mig = results["affinity_no_migration"]
    rr = results["round_robin"]

    assert r0["warm_v4_migrations"] > 0
    assert r0["cold_fallbacks"] == 0
    assert r0["tokens_saved"] > 0
    assert r0["cache_hit_ratio"] > max(no_mig["cache_hit_ratio"], rr["cache_hit_ratio"])
    assert r0["ttft_p95_ms"] < no_mig["ttft_p95_ms"]
    assert r0["ttft_p95_ms"] < rr["ttft_p95_ms"]

    # F8: simulacao deterministica com mesma semente
    r0_repeat = await run_agentic_policy("r0_affinity_migration", seed=42)
    assert r0_repeat == r0, f"simulacao nao deterministica: {r0} != {r0_repeat}"

    # Emite relatorio legivel no stdout do pytest (-s) para registro no RESULT.md
    print("\n=== R0 AGENTIC SIMULATION BY POLICY ===")
    print(json.dumps(results, indent=2, sort_keys=True))
