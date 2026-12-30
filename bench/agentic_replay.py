"""Replay agêntico CPU com relógio manual sobre o scheduler real do pool-proxy (F-998).

Este módulo NÃO é um segundo escalonador: RR e F-937/F-943 passam pelo mesmo
`GlobalScheduler.submit/complete_turn/release_lease` da produção. A diferença
contra `bench.harness.make_rig` é o relógio: `VirtualClock(auto_advance=False)`
e um evento por vez, com `clock.advance(dt)` determinístico. Chegadas fixas
diagnosticam; agentes fechados só geram o turno seguinte DEPOIS que o anterior
terminou e a pausa de ferramenta medida expirou — nenhum braço recebe turnos de
outro ritmo.

A calibragem de custo é por backend/faixa, derivada do traço redigido
(`prompt_n`, `prompt_ms`, `predicted_ms` por tamanho), nunca de promessa de
ganho. Cache hit é o reuso REAL do slot (`lcp` dos tokens sintéticos do prefixo
verificável), não o `prefix_reusable_tokens` de outra engine. Nenhum prompt ou
token bruto entra: o traço já vem redigido de `bench.agentic_export`.
"""
from __future__ import annotations

import asyncio
import hashlib
import heapq
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bench import VirtualClock
from pool_proxy import config as cfgmod
from pool_proxy.scheduler import AdmissionLease, BoardHealthSample, GlobalScheduler, ThermalState
from pool_proxy.scheduler.queue import BackpressureReject, CtxUnreachable, Priority, QueueTimeoutError
from pool_proxy.units import EndpointFacts

PAR = "backend-d"
SHORT = "backend-cd"
RESERVE_TOKENS = 262144


@dataclass(frozen=True)
class ReplayEvent:
    at: float
    seq: int
    kind: str
    payload: dict


class ManualTimeline:
    """Fila de eventos com relógio manual; nada avança sozinho."""

    def __init__(self, clock: VirtualClock) -> None:
        self.clock = clock
        self.queue: list[ReplayEvent] = []
        self._seq = 0
        self.now_before = 0.0

    def schedule(self, dt: float, kind: str, **payload) -> ReplayEvent:
        self._seq += 1
        ev = ReplayEvent(self.clock.now() + max(0.0, float(dt)), self._seq, kind, payload)
        heapq.heappush(self.queue, (ev.at, ev.seq, ev))
        return ev

    def next(self) -> ReplayEvent | None:
        if not self.queue:
            return None
        at, _, ev = heapq.heappop(self.queue)
        self.now_before = self.clock.now()
        self.clock.advance(max(0.0, at - self.clock.now()))
        return ev

    @property
    def pending(self) -> int:
        return len(self.queue)


@dataclass
class CostProfile:
    prefill_tps: float
    decode_tps: float
    save_mbps: float = 180.0
    restore_mbps: float = 60.0
    kv_bytes_per_token: int = 1024

    @classmethod
    def from_trace(cls, rows: list[dict], default: "CostProfile") -> "CostProfile":
        """Inclinação observada: prompt_n/prompt_ms e predicted_n/predicted_ms."""
        p = [r["prompt_n"] * 1000.0 / r["ttft_ms"] for r in rows
             if r.get("prompt_n") and r.get("ttft_ms") and r["ttft_ms"] > 0]
        d = [r["generation_tokens"] * 1000.0 / r["decode_ms"] for r in rows
             if r.get("generation_tokens") and r.get("decode_ms") and r["decode_ms"] > 0]
        median = lambda xs: sorted(xs)[len(xs) // 2] if xs else None
        return cls(prefill_tps=median(p) or default.prefill_tps,
                   decode_tps=median(d) or default.decode_tps,
                   save_mbps=default.save_mbps, restore_mbps=default.restore_mbps,
                   kv_bytes_per_token=default.kv_bytes_per_token)

    def prefill_s(self, tokens: int, cached: int = 0) -> float:
        return max(0, int(tokens) - int(cached)) / max(1.0, self.prefill_tps)

    def decode_s(self, tokens: int) -> float:
        return max(0, int(tokens)) / max(1.0, self.decode_tps)

    def kv_bytes(self, tokens: int) -> int:
        return max(0, int(tokens)) * self.kv_bytes_per_token

    def save_s(self, nbytes: int) -> float:
        return (nbytes / 1e6) / max(1.0, self.save_mbps)

    def restore_s(self, nbytes: int) -> float:
        return (nbytes / 1e6) / max(1.0, self.restore_mbps)


DEFAULT_COSTS = {
    PAR: CostProfile(1256.0, 108.0, save_mbps=300, restore_mbps=200, kv_bytes_per_token=1536),
    SHORT: CostProfile(900.0, 65.0, save_mbps=400, restore_mbps=250, kv_bytes_per_token=1024),
}


class ReplayOps:
    """ParkOps + StateTransport em memória; save/restore cobram I/O no relógio manual."""

    def __init__(self, clock: VirtualClock, costs: dict[str, CostProfile]) -> None:
        self.clock = clock
        self.costs = costs
        self.ready = {PAR: True, SHORT: True}
        self.present = {"u-rx": True, "u-backend-e": True, "u-3090": True}
        self.facts = {b: EndpointFacts(model_path="/models/qwen4-redacted.gguf",
                                       gguf_sha256="0" * 64, ctx_slot=262144, np=2,
                                       cache_type_k="q8_0", cache_type_v="q4_0",
                                       state_contract={
                                           "contract": "slot-state", "family": "mainline-v1.0.0+fork",
                                           "kv_layout": "upstream-v1.0.0-rotation",
                                           "state_version": 4, "state_layout": "ss-f998replay0",
                                           "read_versions": [4], "write_versions": [4]},
                                       engine_epoch=f"{b}-epoch-1")
                      for b in (PAR, SHORT)}
        self.epoch = {b: 1 for b in self.facts}
        self.blobs: dict[str, dict] = {}
        self.io_s = 0.0
        self.io_bytes = 0
        self.events: list[tuple] = []

    def unit_available(self, unit: str) -> bool:
        return self.present.get(unit, True)

    def backend_ready(self, backend: str) -> bool:
        return self.ready.get(backend, False)

    def running_backends(self) -> set[str]:
        return {b for b, ok in self.ready.items() if ok}

    async def drain(self, backend: str, timeout: float) -> bool:
        self.events.append(("drain", backend))
        return True

    async def activate(self, backend: str, model: str = "") -> None:
        self.ready[backend] = True
        self.events.append(("activate", backend))

    async def deactivate(self, backend: str) -> None:
        self.ready[backend] = False
        self.events.append(("deactivate", backend))

    async def save_state(self, backend: str, model: str = "") -> None:
        return None

    async def restore_state(self, backend: str, state, model: str = "") -> bool:
        return bool(state)

    async def endpoint_facts(self, backend: str, model: str = "") -> EndpointFacts | None:
        return self.facts.get(backend)

    def free_slots(self, backend: str, model: str = "") -> int:
        return 2

    async def transfer_state(self, source: str, target: str, tokens: int, model: str = "",
                             timeout: float = 180.0) -> bool:
        return True

    async def save_v4(self, backend: str, slot: int, session_id: str, model: str = "") -> tuple[dict, int, float]:
        tokens = int(self.blobs.get(session_id, {}).get("tokens", 8192))
        nbytes = self.costs[backend].kv_bytes(tokens)
        dt = self.costs[backend].save_s(nbytes)
        await self.clock.sleep(dt)
        self.io_s += dt
        self.io_bytes += nbytes
        handle = {"filename": f"f998-{session_id}-{len(self.events)}.bin", "session_id": session_id,
                  "origin": backend, "slot": slot, "tokens": tokens, "epoch": self.epoch[backend],
                  "bytes": nbytes}
        self.blobs[session_id] = handle
        self.events.append(("save_v4", backend, slot, session_id, tokens, dt))
        return handle, nbytes, dt

    async def restore_v4(self, backend: str, slot: int, session_id: str, state: dict,
                         model: str = "") -> tuple[bool, float]:
        if not isinstance(state, dict) or state.get("session_id") != session_id:
            return False, 0.0
        dt = self.costs[backend].restore_s(int(state.get("bytes", 0)))
        await self.clock.sleep(dt)
        self.io_s += dt
        self.io_bytes += int(state.get("bytes", 0))
        self.facts[backend] = EndpointFacts(
            **{**self.facts[backend].__dict__, "engine_epoch": f"{backend}-epoch-{self.epoch[backend]}"})
        self.events.append(("restore_v4", backend, slot, session_id, dt))
        return True, dt

    async def erase_slot(self, backend: str, slot: int, model: str = "") -> None:
        self.events.append(("erase", backend, slot))

    def restart(self, backend: str) -> str:
        """Epoch nova e KV perdido: invalida snapshots daquela placa."""
        self.epoch[backend] += 1
        epoch = f"{backend}-epoch-{self.epoch[backend]}"
        self.facts[backend] = EndpointFacts(
            **{**self.facts[backend].__dict__, "engine_epoch": epoch})
        for sid, blob in list(self.blobs.items()):
            if blob.get("origin") == backend:
                self.blobs.pop(sid, None)
        self.events.append(("restart", backend, epoch))
        return epoch


@dataclass
class SharedKV:
    """Bloco compartilhado por sessão (hipótese do braço `prefix`, F-1004).

    Chave ligada a `(backend, epoch)`: qualquer restart/handoff troca o epoch e
    invalida as células — nada de hit sobrevivendo a um restart. `dono` é o
    `(backend, slot)` que escreveu a célula mais recente; um hit com dono != dono
    do turno é a proporção que o scorecard publica como `doador != dono`.

    É SIMULAÇÃO: sem engine com `--prefix-share` fora da linhagem nomeada
    `exp/f854-p906k-vstride` (produção `/opt/fork-unif-g6-t2781-f854`), nenhum
    hit aqui é medição. `observed_cache` (piso conservador) é aceito apenas quando
    o dono do turno é o mesmo slot que escreveu a célula: com dono != dono não há
    sonda de reuso no dono, e imputar hit a engine diferente é o que F-999 evitou.
    """

    cells: dict[tuple[str, int], tuple[str, int, str, list[int], int]] = field(default_factory=dict)
    cross_owner_hits: int = 0
    invalidations: int = 0

    @staticmethod
    def lcp(a: list[int], b: list[int]) -> int:
        n = 0
        for x, y in zip(a, b):
            if x != y:
                break
            n += 1
        return n

    def get(self, backend: str, epoch: str) -> tuple[str, int, str, list[int], int] | None:
        return self.cells.get((backend, epoch))

    def put(self, backend: str, epoch: str, session: str, slot: int, ids: list[int]) -> None:
        self.cells[(backend, epoch)] = (session, slot, session, ids, len(ids))

    def invalidate(self, backend: str | None = None) -> None:
        for key in list(self.cells):
            if backend is None or key[0] == backend:
                del self.cells[key]
                self.invalidations += 1


@dataclass
class SlotKV:
    """KV local por placa/slot; hit é LCP de tokens sintéticos derivados do prefixo."""

    tokens_by_slot: dict[tuple[str, int], tuple[str, list[int]]] = field(default_factory=dict)
    hits: int = 0
    cold: int = 0

    @staticmethod
    def synthesize(session: str, prompt_n: int, shared_n: int, overlap: int,
                   turn: int = 0, observed_cache: int = 0) -> list[int]:
        """Ids determinísticos: prefixo comum verificável + cauda única por turno.

        Não há token real aqui: só um identificador estável por bloco de 256 para
        o intervalo de overlap. O LCP resultante é no máximo `min(prompt_n, overlap)`
        e, como a cauda inclui o número do turno, um turno novo não herda o fim
        da conversa anterior — o que casaria com o traço sem prova de conteúdo.
        """
        shared = max(0, min(int(prompt_n), int(shared_n or 0), int(overlap or 0)))
        # O overlap sem probe é SÓ limite superior (o log não traz ids): usar esse
        # limite como hit inventaria reuso. Com probe medido, o intervalo é verificável.
        if not shared_n:
            shared = 0
        # Probe pode ser `None` (não medido) mesmo quando `cache_n` > 0 na engine.
        # Nesse caso o reuso REAL observado é um piso conservador para a síntese.
        observed_cache = max(0, int(observed_cache or 0))
        shared = max(shared, min(int(prompt_n), observed_cache))
        salt = hashlib.sha256(session.encode("utf-8")).digest()
        ids = [int.from_bytes(hashlib.sha256(salt + i.to_bytes(4, "little")).digest()[:4], "big")
               for i in range((shared + 255) // 256)]
        tail_seed = hashlib.sha256(salt + f":turn:{turn}".encode()).digest()
        tail = [int.from_bytes(hashlib.sha256(tail_seed + i.to_bytes(4, "little")).digest()[:4], "big")
                for i in range(max(1, (prompt_n + 255) // 256))]
        return (ids[:max(1, (prompt_n + 255) // 256)] + tail)[:max(1, (prompt_n + 255) // 256)]

    def reuse(self, backend: str, slot: int, session: str, prompt_n: int,
              overlap: int, shared_n: int, turn: int = 0,
              observed_cache: int = 0, epoch: str | None = None,
              shared: SharedKV | None = None) -> tuple[int, list[int]]:
        key = (backend, slot)
        ids = self.synthesize(session, prompt_n, shared_n, overlap, turn, observed_cache)
        prev_sid, prev = self.tokens_by_slot.get(key, ("", []))
        n_shared = 0
        n_local = 0
        donor = None
        if shared is not None:
            # Bloco compartilhado: chave (backend, epoch); dono = último slot que escreveu.
            cell = shared.get(backend, epoch)
            if cell is not None and cell[0] == session:
                n_shared = SharedKV.lcp(ids, cell[3]) * 256
                donor = cell[1]
        if prev_sid == session:
            # KV local do slot: sempre atualizado e sempre considerado (caminho F-998).
            n_local = SharedKV.lcp(ids, prev) * 256
        n = min(max(n_shared, n_local), prompt_n)
        if n > 0:
            self.hits += 1
            # Só conta doador != dono quando o bloco compartilhado é a origem do hit:
            # um hit local no slot atual não é reuso cross-slot, mesmo com dono antigo.
            if shared is not None and n_shared > n_local and donor is not None and donor != slot:
                shared.cross_owner_hits += 1
        else:
            self.cold += 1
        self.tokens_by_slot[key] = (session, ids)
        if shared is not None:
            shared.put(backend, epoch, session, slot, ids)
        return n, ids

    def invalidate(self, backend: str | None = None) -> None:
        for key in list(self.tokens_by_slot):
            if backend is None or key[0] == backend:
                del self.tokens_by_slot[key]


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    vals = sorted(values)
    k = (len(vals) - 1) * q / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return vals[lo] if lo == hi else vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


def optional_int(value: Any) -> int | None:
    """Converte campo opcional do traço sem transformar ausência em zero medido."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def cache_floor(row: dict) -> tuple[int | None, str]:
    """Piso de reuso e rótulo da fonte.

    F-999: `cache_reuse_tokens` é o reuso MEDIDO no slot e tem precedência sobre
    `cache_n` (piso derivado do scheduler) mesmo quando divergem — inclusive quando
    o valor medido é 0. `cache_n` só entra se o campo medido estiver ausente. Sem
    nenhum dos dois o piso é `None`: `SlotKV.synthesize` usa 0 como hipótese de
    modelo, mas o resultado não registra zero medido nem piso de hit.
    """
    reuse = optional_int(row.get("cache_reuse_tokens"))
    if reuse is not None:
        return max(0, reuse), "cache_reuse_tokens"
    cached = optional_int(row.get("cache_n"))
    if cached is not None:
        return max(0, cached), "cache_n"
    return None, "unmeasured"


def trace_epoch(row: dict) -> tuple[str | None, str]:
    """Epoch do KV a partir dos campos reais F-999 (nunca do `slot` sozinho).

    `board_epoch` e `slot_epoch` entram na chave: qualquer troca observada muda o
    epoch. `slot` identifica o DONO da célula — uma troca de slot com epoch estável
    deve produzir hit cross-owner, não invalidação. Sem epoch instrumentado o
    replay cai no epoch sintético de `ReplayOps` (caminho F-998/`inject=`).
    """
    parts: list[str] = []
    sources: list[str] = []
    for key, prefix in (("board_epoch", "b"), ("slot_epoch", "s")):
        value = row.get(key)
        if value is not None and str(value).strip():
            parts.append(f"{prefix}:{value}")
            sources.append(key)
    if not parts:
        return None, "synthetic"
    return "trace:" + "|".join(parts), "+".join(sources)


def load_trace(path: str | Path) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    assert all("prompt" not in r and "messages" not in r and "ids" not in r for r in rows)
    return rows


def trace_profiles(rows: list[dict]) -> dict[str, CostProfile]:
    out = dict(DEFAULT_COSTS)
    for backend in out:
        subset = [r for r in rows if r.get("backend_observed") == backend]
        if len(subset) >= 5:
            out[backend] = CostProfile.from_trace(subset, out[backend])
    return out


def config_for(arm: str, seed: int) -> cfgmod.Config:
    """Config idêntica para os braços, com as chaves F-937/F-943 ligadas ou não.

    F-1004: os braços `prefix`/`share_off` são gêmeos do `aa` (F-937/F-943 ligados);
    a diferença entre eles só existe no modelo de KV de `run_arm`, nunca na config
    do scheduler — A/A e o par prefix/share_off compartilham config e ranqueador.
    """
    f937 = arm in ("f937", "f943", "aa", "prefix", "share_off")
    f943 = arm in ("f943", "aa", "prefix", "share_off")
    raw = {
        "models": ["qwen4-35b"],
        "backends": [
            {"name": PAR, "url": "http://127.0.0.1:8006", "np": 2, "ctx_max": 262144,
             "kv_unified_ctx": 262144, "prefill_tps": 1256, "decode_tps": 108,
             "engine_id": "e-f998-par", "engine_owner": "pool-proxy"},
            {"name": SHORT, "url": "http://127.0.0.1:8001", "np": 2, "ctx_max": 262144,
             "kv_unified_ctx": 262144, "prefill_tps": 900, "decode_tps": 65,
             "engine_id": "e-f998-short", "engine_owner": "pool-proxy"},
        ],
        "settings": {"units": {
            "enabled": True, "default_mode": "S-Q4",
            "units": {"u-rx": {"arch": "hip", "vram_gib": 19.2},
                      "u-backend-e": {"arch": "hip", "vram_gib": 15.4},
                      "u-3090": {"arch": "cuda", "vram_gib": 23.5}},
            "products": {"qwen4": {"ctx_min": 1, "prefer": ["u-rx", "u-backend-e", "u-3090"],
                                   "models": ["qwen4-35b"]}},
            "modes": {"S-Q4": {"placements": [
                {"product": "qwen4", "backend": PAR, "units": ["u-rx", "u-backend-e"],
                 "model": "qwen4-35b", "ctx": 262144},
                {"product": "qwen4", "backend": SHORT, "units": ["u-3090"],
                 "model": "qwen4-35b", "ctx": 262144},
            ]}},
            "handoff": {"enabled": False},
            "scheduler": {"enabled": True, "checkpoint_on_turn": False,
                          "interactive_timeout_s": 30.0, "batch_timeout_s": 60.0,
                          "batch_max_wait_boost_s": 5.0,
                          "migration_saturation_wait_s": 0.1,
                          "qwen4_pressure_balance": f937,
                          "qwen4_observed_decode": f943,
                          "qwen4_agentic_queue_s": 300.0 if f943 else 0.0,
                          "qwen4_spillover_wait_s": 5.0,
                          "qwen4_affinity_idle_s": 120.0,
                          "qwen4_affinity_hysteresis_s": 0.5,
                          "gpu_queue_sources": {}, "rx_thermal_gate": False,
                          "health_fail_closed": False},
            "eval_interval_s": 3600.0,
        }},
    }
    cfg = cfgmod.from_dict(raw)
    cfg.settings.units.scheduler.virtual_slots.enabled = False
    return cfg


class ArmResult(dict):
    pass


async def run_arm(arm: str, rows: list[dict] | str | Path, *, seed: int = 998,
                  closed: bool = True, inject: str = "", max_events: int = 4000,
                  model_group: str = "", max_sessions: int = 0, np: int = 2) -> ArmResult:
    """Roda um braço. `closed=False` = chegadas fixas do traço; `closed=True` = pausa medida.

    `np` (F-1003) = slots por placa no replay: declara quantos streams ficam vivos na
    conta de KV (`capacity.max_streams`) e no teto de ctx. O ctx por placa é
    `np * ctx_slot` — aumentar o paralelismo NUNCA corta o ctx do setup.
    """
    if isinstance(rows, (str, Path)):
        rows = load_trace(rows)
    np = int(np)
    if np < 1:
        raise ValueError("np deve ser >= 1")
    if model_group:
        rows = [r for r in rows if r.get("model_group") == model_group]
    clock = VirtualClock(start=0.0, auto_advance=False)
    timeline = ManualTimeline(clock)
    costs = trace_profiles(rows)
    ops = ReplayOps(clock, costs)
    cfg = config_for(arm, seed)
    for b in cfg.backends:
        b.np = np
        b.ctx_max = np * int(b.ctx_max // b.np)   # teto por placa = np * ctx_slot
        b.kv_unified_ctx = b.ctx_max
    for place in cfg.settings.units.modes["S-Q4"].placements:
        place.ctx = np * 262144
    backends = {b.name: b for b in cfg.backends}
    sched = GlobalScheduler(cfg.settings.units, backends, ops=ops, transport=None,
                            clock=clock.now, sleep=clock.sleep,
                            settings=cfg.settings)
    sched.setup = "S-Q4"
    sched._init_boards_for_setup("S-Q4")
    for bname in sched.boards:
        sched.update_board_health(bname, BoardHealthSample(
            http_ok=True, engine_on_gpu=True, thermal=ThermalState(required=False)))
    kv = SlotKV()
    shared_kv = SharedKV() if arm == "prefix" else None

    rng = random.Random(seed)
    trace_sessions: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        trace_sessions[row["session"]].append(row)
    for group in trace_sessions.values():
        group.sort(key=lambda r: r["turn_order"])
    if max_sessions:
        chosen = sorted(trace_sessions, key=lambda sid: (
            -len(trace_sessions[sid]), sum(r.get("prompt_tokens") or 0 for r in trace_sessions[sid])))[:max_sessions]
        trace_sessions = {sid: trace_sessions[sid] for sid in chosen}

    result: dict[str, Any] = {
        "arm": arm, "mode": "closed" if closed else "fixed", "seed": seed,
        "model_group": model_group or "all", "sessions_limit": max_sessions,
        "np": np, "ctx_slot": 262144, "ctx_max_per_board": np * 262144,
        "inject": inject, "events_processed": 0, "turns_expected": 0,
        "turns_completed": 0, "goodput_tokens": 0, "ttft": [], "queue_wait": [],
        "max_wait": 0.0, "cold_prefill_tokens": 0, "kv_reused_tokens": 0,
        "input_tokens": 0, "cold_turns": 0, "io_s": 0.0, "io_bytes": 0,
        "status": Counter(), "reasons": Counter(), "cancellations": 0,
        "ctx_impossible": 0, "decisions": [], "pending_at_end": 0,
        "unfinished_sessions": 0, "restarts": 0, "spills": 0, "leases": 0,
        "kv_arm": "prefix_share_hypothesis" if arm == "prefix" else "slot_local",
        "cross_owner_hits": 0, "kv_invalidations": 0,
        # F-1011: proveniência de cada piso/epoch e campos ausentes (None, nunca 0 medido).
        "cache_sources": Counter(), "epoch_sources": Counter(),
        "restart_sources": Counter(), "field_coverage": Counter(), "turn_fields": {},
        "evidence_type": "simulador",
    }
    leases: dict[str, AdmissionLease] = {}
    turn_fields: dict[str, dict] = {}
    observed_epoch: dict[str, str] = {}

    def apply_epoch_restart(backend: str, source: str) -> None:
        """Mesmo efeito do evento `epoch_restart`, agora disparado pelo traço real.

        O epoch sintético de `ReplayOps` continua intacto: nenhuma regra de
        admissão/scheduler é alterada. O epoch do KV é o rótulo lido do traço,
        registrado em `turn_fields` e usado como chave do bloco compartilhado.
        """
        ops.restart(backend)
        kv.invalidate(backend)
        if shared_kv is not None:
            shared_kv.invalidate(backend)
        result["restarts"] += 1
        result["restart_sources"][source] += 1

    active_sessions: set[str] = set()
    next_turn: dict[str, int] = {}
    pauses: list[float] = []
    for group in trace_sessions.values():
        for a, b in zip(group, group[1:]):
            da, db = a.get("arrival_s"), b.get("arrival_s")
            if da is not None and db is not None and db >= da:
                pauses.append(db - da)
    default_pause = sorted(pauses)[len(pauses) // 2] if pauses else 1.0

    def enqueue(row: dict, delay: float) -> None:
        result["turns_expected"] += 1
        timeline.schedule(delay, "arrival", row=row)

    for sid, group in trace_sessions.items():
        first = group[0]
        enqueue(first, float(first["arrival_s"] or 0.0))
        next_turn[sid] = 1

    async def dispatch(row: dict) -> None:
        sid = row["session"]
        rid = f"{sid}:t{row['turn_order']}:{arm}"
        prompt = max(1, int(row.get("prompt_tokens") or 0))
        generated = max(1, int(row.get("generation_tokens") or 64))
        overlap = int((row.get("overlap_interval") or {}).get("max") or 0)
        shared = int((row.get("prefix_interval") or {}).get("max") or 0)
        if row.get("context_impossible") or prompt + RESERVE_TOKENS > np * 262144:
            result["ctx_impossible"] += 1
            result["status"]["ctx_insufficient"] += 1
            result["decisions"].append((rid, "ctx_impossible", ""))
            return
            result["cancellations"] += 1
        t0 = clock.now()
        try:
            # Admissão FIXA no instante da chegada: a fila global é percorrida uma vez
            # pelo mesmo ranqueador (`choose_pressure`/`_rank_board`) do scheduler real.
            # `GlobalScheduler.submit` não é usado aqui porque ele bloqueia num `sleep`
            # de polling do relógio manual — o evento seguinte nunca poderia avançá-lo.
            candidates = sched._compatible_boards("qwen4", prompt, generated)
            if not candidates and (arm in ("f937", "f943", "aa", "prefix", "share_off")):
                # Contexto impossível em todas as pontas: recusa explícita, sem retry.
                raise CtxUnreachable("ctx_impossible: prompt+reserva > todas as engines")
            if not candidates:
                # Exaustão temporária de slots: volta na fila com atraso curto e limitado.
                result["reasons"]["slot_full_requeue"] += 1
                timeline.schedule(0.05, "arrival", row=row)
                return
            if arm == "rr":
                board = candidates[result["leases"] % len(candidates)]
                reason = "round_robin"
            else:
                # Mesmo ranqueador F-937/F-943 do caminho de produção, com o mesmo cfg.
                fake_q = type("Q", (), {
                    "product": "qwen4", "session_id": sid, "request_id": rid,
                    "prompt_tokens": prompt, "max_tokens": generated,
                    "exclude": frozenset(), "enqueued_at": t0, "enq_seq": result["leases"],
                    "no_kv_persist": False, "priority": Priority.AGENTIC_BATCH,
                })()
                rec = sched.vault.get(sid)
                if cfg.settings.units.scheduler.qwen4_pressure_balance:
                    from pool_proxy.scheduler.pressure import choose_pressure
                    choice = choose_pressure(sched, fake_q, candidates, rec, t0)
                    if choice is None:
                        result["reasons"]["pressure_none"] += 1
                        raise BackpressureReject("pressure_no_admissible_board")
                    chosen, _why, _trigger, decision = choice
                    board = chosen
                    reason = decision[0] if isinstance(decision, tuple) else str(decision)
                else:
                    board = min(candidates, key=lambda b: sched._rank_board(
                        b, "qwen4", prompt, generated))
                    reason = "legacy_rank"
            slot = board.pick_slot_for(sid)
            if slot is None:
                result["reasons"]["no_slot"] += 1
                raise BackpressureReject("no_admissible_slot")
            lease = AdmissionLease(sched, rid, sid, board.backend, slot,
                                   "qwen4", board.model)
            board.slot_busy.add(slot)
            board.inflight += 1
            sched._inflight_sessions[sid] = sched._inflight_sessions.get(sid, 0) + 1
            sched._inflight_ids.add(rid)
            rec = sched.vault.ensure(sid, "qwen4", now=t0)
            board.mark_slot_used(slot, sid, prompt)
            rec.board = board.backend
            rec.slot = slot
            rec.last_active_at = t0
            result["leases"] += 1
            leases[rid] = lease
            active_sessions.add(sid)
            result["reasons"][str(reason)] += 1
            result["decisions"].append((rid, lease.board, str(reason), lease.slot))
            board_name = lease.board
            floor, cache_source = cache_floor(row)
            trace_ep, epoch_source = trace_epoch(row)
            observed_slot = optional_int(row.get("slot"))
            # Slot observado é o DONO do KV; sem instrumentação cai no slot do scheduler.
            # Nada aqui muda admissão/ranqueador: só a chave do modelo de KV.
            kv_slot = observed_slot if observed_slot is not None else lease.slot
            if trace_ep is not None:
                previous = observed_epoch.get(sid)
                if previous is not None and previous != trace_ep:
                    # Epoch observado trocou: restart frio antes de reutilizar qualquer KV.
                    apply_epoch_restart(board_name, "trace")
                observed_epoch[sid] = trace_ep
            epoch = trace_ep or ops.facts[board_name].engine_epoch
            result["cache_sources"][cache_source] += 1
            result["epoch_sources"][epoch_source] += 1
            if observed_slot is not None:
                result["field_coverage"]["slot:present"] += 1
            else:
                result["field_coverage"]["slot:absent"] += 1
            for field in ("cache_reuse_tokens", "cache_n", "prefix_share_tokens",
                          "failed_reason", "reserve_tokens_requested",
                          "slot_epoch", "board_epoch"):
                value = row.get(field)
                present = value is not None and not (isinstance(value, str) and not value.strip())
                result["field_coverage"][f"{field}:{'present' if present else 'absent'}"] += 1
            prefix_share = optional_int(row.get("prefix_share_tokens"))
            failed_reason = row.get("failed_reason")
            if not isinstance(failed_reason, str) or not failed_reason.strip():
                failed_reason = None
            turn_fields[rid] = {
                "cache_floor_tokens": floor,
                "cache_source": cache_source,
                "cache_reuse_tokens": optional_int(row.get("cache_reuse_tokens")),
                "cache_n": optional_int(row.get("cache_n")),
                "kv_slot": kv_slot,
                "slot": observed_slot,
                "slot_epoch": row.get("slot_epoch") if row.get("slot_epoch") is not None else None,
                "board_epoch": row.get("board_epoch") if row.get("board_epoch") is not None else None,
                "kv_epoch": epoch,
                "epoch_source": epoch_source,
                "prefix_share_tokens": prefix_share,
                "failed_reason": failed_reason,
            }
            if arm == "prefix":
                # Hipótese (F-1004): bloco compartilhado por sessão, chave (backend, epoch).
                # Piso conservador só com dono == dono do turno (sem sonda no dono).
                cell = shared_kv.get(board_name, epoch)
                floor_for_hit = floor if cell is not None and cell[0] == sid else None
                reused, ids = kv.reuse(board_name, kv_slot, sid, prompt,
                                       overlap if shared == 0 else max(shared, overlap), shared,
                                       int(row.get("turn_order") or 0),
                                       int(floor_for_hit or 0), epoch, shared_kv)
            else:
                reused, ids = kv.reuse(board_name, kv_slot, sid, prompt,
                                       overlap if shared == 0 else max(shared, overlap), shared,
                                       int(row.get("turn_order") or 0), int(floor or 0))
            prof = costs.get(board_name, DEFAULT_COSTS[PAR])
            prefill_s, decode_s = prof.prefill_s(prompt, reused), prof.decode_s(generated)
            ttft = clock.now() - t0 + prefill_s
            result["ttft"].append(ttft * 1000.0)
            result["queue_wait"].append(max(0.0, t0 - float(row.get("arrival_s") or 0.0)))
            result["max_wait"] = max(result["max_wait"], t0 - float(row.get("arrival_s") or 0.0))
            result["cold_prefill_tokens"] += prompt - reused
            result["kv_reused_tokens"] += reused
            result["input_tokens"] += prompt
            if reused == 0:
                result["cold_turns"] += 1
            timeline.schedule(prefill_s + decode_s, "turn_done", rid=rid, row=row,
                              reused=reused, ttft=ttft)
        except (BackpressureReject, QueueTimeoutError, CtxUnreachable) as exc:
            result["status"][type(exc).__name__] += 1
            result["decisions"].append((rid, "rejected", type(exc).__name__))
            result["reasons"][type(exc).__name__] += 1
            if not closed:
                # Chegadas fixas: um turno rejeitado não gera o próximo.
                next_turn.pop(sid, None)
        except Exception as exc:  # falha explícita: não derruba o braço
            result["status"][type(exc).__name__] += 1
            result["decisions"].append((rid, "error", type(exc).__name__))

    async def finish_turn(rid: str, row: dict, reused: int, ttft: float) -> None:
        lease = leases.pop(rid, None)
        if lease is None:
            return
        prompt = max(1, int(row.get("prompt_tokens") or 0))
        generated = max(1, int(row.get("generation_tokens") or 64))
        b = sched.boards[lease.board]
        b.slot_busy.discard(lease.slot)
        b.inflight = max(0, b.inflight - 1)
        sched._inflight_sessions.pop(lease.session_id, None)
        sched._inflight_ids.discard(rid)
        lease.release()
        result["goodput_tokens"] += generated
        result["status"]["completed"] += 1
        result["turns_completed"] += 1
        sid = row["session"]
        active_sessions.discard(sid)
        group = trace_sessions[sid]
        nxt = next_turn.get(sid, 0)
        if closed and nxt < len(group):
            gap = max(0.0, float(group[nxt]["arrival_s"] or 0.0) -
                      float(row["arrival_s"] or 0.0))
            if gap <= 0 or gap > 3600:
                gap = default_pause
            next_turn[sid] = nxt + 1
            timeline.schedule(gap, "arrival", row=group[nxt])

    injected = False
    if inject:
        timeline.schedule(float(inject[0]), inject[1],
                          sid=inject[2] if len(inject) > 2 else "",
                          backend=inject[2] if len(inject) > 2 else PAR)
        injected = True
    while timeline.pending and result["events_processed"] < max_events:
        ev = timeline.next()
        result["events_processed"] += 1
        if ev.kind == "arrival":
            await dispatch(ev.payload["row"])
        elif ev.kind == "turn_done":
            await finish_turn(ev.payload["rid"], ev.payload["row"],
                              ev.payload["reused"], ev.payload["ttft"])
        elif ev.kind == "spill":
            # Fim de graça: afinidade não pode segurar um turno antigo indefinitely.
            result["spills"] += 1
        elif ev.kind == "cancel":
            sid = ev.payload["sid"]
            for rid, lease in list(leases.items()):
                if lease.session_id == sid:
                    lease.release()
                    leases.pop(rid, None)
                    result["cancellations"] += 1
        elif ev.kind == "epoch_restart":
            # Fallback legado F-998: sem epoch instrumentado no traço, `inject=`
            # continua disparando o mesmo reinício frio e invalidação.
            apply_epoch_restart(ev.payload["backend"], "inject")
    result["pending_at_end"] = timeline.pending
    result["unfinished_sessions"] = sum(1 for sid, nxt in next_turn.items() if nxt < len(trace_sessions[sid]))
    result["turns_expected"] = sum(len(g) for g in trace_sessions.values())
    result["io_s"] = ops.io_s
    result["io_bytes"] = ops.io_bytes
    result["ttft_p50_ms"] = round(percentile(result["ttft"], 50), 2)
    result["ttft_p95_ms"] = round(percentile(result["ttft"], 95), 2)
    result["max_wait_s"] = round(result["max_wait"], 3)
    result["queue_wait_p50_ms"] = round(percentile(result["queue_wait"], 50), 2)
    result["queue_wait_p95_ms"] = round(percentile(result["queue_wait"], 95), 2)
    result["cold_prefill_tokens"] = int(result["cold_prefill_tokens"])
    result["status"] = dict(result["status"])
    result["reasons"] = dict(result["reasons"])
    for key in ("cache_sources", "epoch_sources", "restart_sources", "field_coverage"):
        result[key] = dict(result[key])
    result["turn_fields"] = turn_fields
    result["decisions"] = result["decisions"][:200]
    result["clock_s"] = round(clock.now(), 3)
    result["cost_profiles"] = {b: {"prefill_tps": round(c.prefill_tps, 1),
                                   "decode_tps": round(c.decode_tps, 1)}
                               for b, c in costs.items()}
    result["kv_hits"] = kv.hits
    result["kv_cold"] = kv.cold
    if shared_kv is not None:
        result["cross_owner_hits"] = shared_kv.cross_owner_hits
        result["kv_invalidations"] = shared_kv.invalidations
    return ArmResult(result)


async def run_suite(trace: str | Path, *, seed: int = 998, arms: tuple[str, ...] = ("aa", "rr", "f937", "f943"),
                    closed: bool = True, model_group: str = "", max_sessions: int = 0) -> dict:
    rows = load_trace(trace)
    if model_group:
        rows = [r for r in rows if r.get("model_group") == model_group]
    out: dict[str, Any] = {"trace": str(trace), "seed": seed, "mode": "closed" if closed else "fixed",
                           "model_group": model_group or "all", "arms": {},
                           "trace_events": len(rows)}
    for arm in arms:
        out["arms"][arm] = await run_arm(arm, rows, seed=seed, closed=closed,
                                         model_group=model_group, max_sessions=max_sessions)
    aa = out["arms"].get("aa")
    if aa is not None:
        keys = ("decisions", "status", "reasons", "turns_completed", "goodput_tokens",
                "cold_prefill_tokens", "clock_s", "kv_reused_tokens", "kv_hits",
                "cross_owner_hits", "restarts", "cache_sources", "epoch_sources",
                "restart_sources", "field_coverage", "turn_fields")
        repeat = await run_arm("aa", rows, seed=seed, closed=closed,
                               model_group=model_group, max_sessions=max_sessions)
        out["aa_reproducible"] = all(aa[k] == repeat[k] for k in keys)
        out["aa_repeat"] = {k: repeat[k] for k in keys}
    return out
