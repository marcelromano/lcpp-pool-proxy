"""Escalonador global por sessao, estado das placas e migracao any-to-any (R0).

Onda 2 do RESTRUCTURE (§4 S5-S10): o que era um arquivo de 4 148 linhas virou um
pacote com um dono por responsabilidade, **sem mudanca de comportamento**:

* `boards.py`     — estado das placas, termica, saude (S5);
* `collectors.py` — os quatro coletores de saude (S5);
* `vault.py`      — cofre de snapshots v4 e sessoes (S6);
* `queue.py`      — fila global, prioridade, fairness e lease (S7);
* `migration.py`  — contrato v4 por produto e migracao any-to-any (S8);
* `setup.py`      — drain -> migra -> recarrega -> readmite (S9);
* `__init__.py`   — `GlobalScheduler` como fachada (S10) e a superficie publica.

Regra da onda: nenhum nome publico, linha de log, chave de `/stats`, metrica ou
comportamento muda; a fachada herda os mixins e reexporta tudo que a raiz publicava.
"""

from __future__ import annotations

# Compatibilidade de namespace: o arquivo unico importava tudo isto no topo, entao
# `from pool_proxy.scheduler import EndpointFacts` (usado por tests/ e bench/) continuava
# valendo. O pacote mantem os mesmos atributos; nada disso muda de comportamento.
import asyncio
import inspect
import json
import logging
import math
import re
import time
import urllib.error
import urllib.request
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field, replace
from enum import Enum, IntEnum
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Protocol

from .. import state_contract
from ..clock import SystemClock
from ..config import Config, PlacementCfg, ProductContractCfg, SchedulerCfg, UnitsCfg
from ..config.schema import (DEFAULT_BRIDGE_ABSENT_AFTER,
                            DEFAULT_BRIDGE_ABSENT_HOLD_S)
from ..units import EndpointFacts, HostProbe, HostSample, ParkOps, UnitRouter
from ..virtual_slots import (ABSENT, HOST, VRAM, VirtualSlotPolicy,
                            VirtualSlotRefused, slot_tokens)
from ..obs.paths import state_path

# A superficie publica de `pool_proxy.scheduler` nao muda com o split: todo nome que os
# chamadores (runtime, tests/, bench/) importavam continua importavel daqui.
from .boards import (BoardHealthCollector, BoardHealthSample, BoardState, BoardsMixin,
                     BoardStatus, ThermalState)
from .collectors import (CompositeHealthCollector, EngineGpuLogVramCollector,
                         HttpHealthCollector, RxSysfsThermalCollector)
from .migration import (CompatibilityVerdict, MigrationMixin, MigrationOutcome, MigrationPlan,
                        MigrationRejected, MigrationResult, MigrationTrigger, ParkStateTransport,
                        ProductContract, StateTransport, check_v4_compatibility)
from .queue import (AdmissionLease, BackpressureReject, GPU_WINDOW_SWITCH_REASONS, Priority,
                    QueueMixin, QueuedRequest, QueueTimeoutError, WindowUnavailable)
from .setup import SetupMixin
from .vault import SessionRecord, SessionVault, VaultMixin
from .vaulttier import HISTORY_REASONS, VaultTierMixin, history_bucket

log = logging.getLogger("pool_proxy.scheduler")


class GlobalScheduler(BoardsMixin, MigrationMixin, VaultMixin, VaultTierMixin, QueueMixin,
                      SetupMixin):
    """Scheduler central do pool-proxy (estado de placas, fila global, migracao v4, setups)."""

    def __init__(
        self,
        units_cfg: UnitsCfg,
        backends_cfg: Mapping[str, Any],
        ops: ParkOps | None = None,
        transport: StateTransport | None = None,
        metrics: Any = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        host_probe: Any = None,
        unit_router: UnitRouter | None = None,
        health_collector: BoardHealthCollector | None = None,
        snapshot_dir: str = "",
        low_session_max_bytes: int = 0,
        vault_index_dir: str = "",
        settings: Any = None,
    ) -> None:
        self.units_cfg = units_cfg
        self.cfg: SchedulerCfg = units_cfg.scheduler
        # t2509 #7: `Settings` inteiro so' para resolver a folga UNICA do tmpfs
        # (`kv/snapshot.py::min_free_bytes`); sem ele (teste de unidade) vale
        # `vault.min_free_bytes`, o comportamento anterior.
        self.settings = settings
        self.backends_cfg = dict(backends_cfg)
        self.ops = ops
        self.transport: StateTransport | None = (
            transport if transport is not None
            else (ParkStateTransport(ops, clock=clock) if ops is not None else None)
        )
        self.metrics = metrics
        self.clock = clock
        self.sleep = sleep
        self.host_probe = host_probe if host_probe is not None else HostProbe(clock=clock)
        self.unit_router = unit_router
        self.health_collector = health_collector
        # t2154: diretorio compartilhado dos snapshots v4 (`settings.handoff_target_dir`).
        # Serve para podar o snapshot ANTERIOR da sessao: um arquivo de ~1 GB por turno enchia
        # o tmpfs de 32 GB em poucas horas e o save passava a falhar com ENOSPC.
        self.snapshot_dir = str(snapshot_dir or "")

        self.setup: str = units_cfg.default_mode or next(iter(units_cfg.modes), "")
        self.switching: str | None = None
        self.before_setup_switch = None  # optional sidecar fence (STT)
        self.boards: dict[str, BoardState] = {}
        self.vault = SessionVault()
        # G4b/t2299: politica de sessoes virtuais (flag OFF; ver `virtual_slots.py`).
        self.virt = VirtualSlotPolicy(getattr(self.cfg, "virtual_slots", None), clock=clock)
        self.queue: deque[QueuedRequest] = deque()
        self._dispatched_ids: OrderedDict[str, float] = OrderedDict()
        self._inflight_ids: set[str] = set()
        self._enq_seq = 0
        self._pending_migrations: dict[str, MigrationResult] = {}
        # t2155/R1d: cofre de snapshots v4 — quem esta em uso (lease em voo, migracao em
        # curso/pendente) nunca e despejado por TTL/LRU; o gauge anda junto da varredura.
        self._inflight_sessions: dict[str, int] = {}
        self._migrating_session: str | None = None
        self._vault_bytes = 0
        self._vault_next_sweep = 0.0
        self.vault_evictions: dict[str, int] = {}
        # t2503/F-298: indice duravel do cofre (`snapshot_index`) e plugin do tier frio.
        # Nascem desligados por padrao (`vault.index.enabled`/`vault.cold.enabled`); sem
        # `snapshot_dir` o indice fica inativo e nada muda.
        from ..vaultcold import ColdVault
        from ..vaultindex import VaultIndex
        vault_cfg = self.cfg.vault
        self._low_session_max_bytes = max(0, int(low_session_max_bytes or 0))
        index_dir = str(vault_index_dir or getattr(vault_cfg.index, "dir", "") or "")
        if not index_dir:
            index_dir = state_path("vault-index")
        self.vault_index = VaultIndex(
            index_dir,
            enabled=bool(getattr(vault_cfg.index, "enabled", False)),
            history=bool(getattr(vault_cfg.index, "history", True)),
            max_rows=int(getattr(vault_cfg.index, "max_rows", 20000) or 20000),
        )
        self.vault_cold = ColdVault(vault_cfg.cold, self.snapshot_dir, clock=clock)
        self._vault_deferred: dict[str, int] = {}
        self._vault_index_restored = 0
        #: t2511 #2: leitura de `/slots` do piso de park reaproveitada por
        #: `probe_slots_ttl_s` (1,5 s) e por placa — N despejos no mesmo lote, um RTT.
        #: Derrubado por `invalidate_park_slots` a cada escrita nossa no slot.
        self._park_slots_cache: dict[tuple[str, str], tuple[float, list]] = {}
        self._park_slots_reused = 0
        self._session_serve_seq: dict[str, int] = {}
        self._serve_counter = 0
        self._consecutive_interactive = 0
        # t2395: placas cuja epoch mudou e cuja tabela de sessoes virtuais precisa ser
        # reconciliada com o `/slots` no proximo ciclo do worker (o health check e' sync).
        self._virt_reconcile_pending: set[str] = set()
        # t2409 (t2401 sug. 6): placas cujo `/slots` NAO pode ser lido na ultima reconciliacao
        # (engine subindo no boot). "Nao sei" nao reconcilia nada, mas tambem nao pode ser
        # esquecido: o App retoma no primeiro sample de saude bom.
        self._virt_reconcile_unread: set[str] = set()
        # t2446/F-148: `/slots` mudos por placa (prazo da leitura estourado) — a causa da
        # pendencia de reconciliacao; vai no `snapshot()["virtual_slots"]`.
        self._virt_view_timeouts: dict[str, int] = {}
        # t2413 item 2: pendencia vinda do BOOT (o `App` retoma na saude boa). Fica no
        # scheduler para o `snapshot()["virtual_slots"]` e a gauge a verem sem espelho.
        self._virt_boot_pending: set[str] = set()
        self._lock = asyncio.Lock()
        self._switch_lock = asyncio.Lock()
        self._waiters: set[asyncio.Event] = set()
        self._task: asyncio.Task | None = None
        self._host_sample: tuple[float, HostSample | None] = (-1.0, None)
        self.migration_history: list[MigrationResult] = []
        # t2198: sessoes que uma troca de setup estacionou no cofre (voltam sozinhas quando
        # um setup que serve o produto delas entra — ex.: 35B no retorno S-FN -> S-MIX).
        self._parked_by_switch: set[str] = set()
        self.duplicate_requests_blocked = 0
        self.backpressure_waits = 0
        self.backpressure_rejects = 0
        # t2160: ultima troca de setup pedida por `/pool/setup` (observabilidade) e a task
        # de fundo que a executa (o endpoint responde 202 e a troca corre no scheduler).
        self.last_switch: dict[str, Any] | None = None
        self._switch_tasks: set[asyncio.Task] = set()
        # t2198/P1: troca automatica de setup por demanda (`units.on_demand`, opt-in).
        # Nasce depois das placas: `decide()` le fila + `boards` do scheduler.
        from ..gpu_windows import GpuWindows
        self.gpu_windows = GpuWindows(self)
        self.on_demand = None
        # t2317: `on_demand` passou a ser uma LISTA de perfis (`profiles:`), um por produto
        # sob demanda; `OnDemandSet` guarda a mesma API de quando havia um perfil so'.
        if units_cfg.on_demand.enabled and units_cfg.on_demand.profiles:
            from ..ondemand import OnDemandSet
            self.on_demand = OnDemandSet(units_cfg.on_demand.profiles, self, clock=clock)

        if self.unit_router is not None and hasattr(self.unit_router, "set_scheduler"):
            self.unit_router.set_scheduler(self)
        self._init_boards_for_setup(self.setup)
        # t2155: gauge do cofre existe desde a subida (0 = cofre vazio), antes da 1a varredura.
        self._publish_vault_metrics()


    @classmethod
    def from_app(
        cls,
        app: Any,
        cfg: Config,
        unit_router: UnitRouter | None = None,
        health_collector: BoardHealthCollector | None = None,
    ) -> "GlobalScheduler":
        backends_cfg = {b.name: b for b in cfg.backends}
        ops = unit_router.ops if unit_router is not None else None
        scheduler = cls(
            units_cfg=cfg.settings.units,
            backends_cfg=backends_cfg,
            ops=ops,
            metrics=app.metrics,
            clock=app.clock.now,
            sleep=asyncio.sleep if isinstance(app.clock, SystemClock) else app.clock.sleep,
            unit_router=unit_router,
            health_collector=health_collector,
            snapshot_dir=str(getattr(cfg.settings, "handoff_target_dir", "") or ""),
            low_session_max_bytes=int(getattr(cfg.settings, "low_session_max_bytes", 0) or 0),
            settings=cfg.settings,
        )
        async def fetch_queue(unit):
            runtime = getattr(app, "testjobs", None)
            board = scheduler.cfg.gpu_queue_sources[unit]
            client = runtime.executors.get(board) if runtime is not None else None
            return await client.queue() if client is not None else None
        scheduler.gpu_windows.fetch = fetch_queue
        return scheduler


    def start(self) -> None:
        if self._task is not None:
            return
        self._task = asyncio.get_running_loop().create_task(self._worker())


    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None
        # t2503/F-298: a thread do tier frio fecha no desligamento (copias em voo terminam
        # o ledger; o quente de cada uma so' e' liberado quando a copia publica).
        cold = getattr(self, "vault_cold", None)
        if cold is not None:
            cold.close(5.0)


    async def _worker(self) -> None:
        ev = asyncio.Event()
        self._waiters.add(ev)
        try:
            while True:
                ev.clear()
                try:
                    await self.gpu_windows.tick()
                    window_policy = self.gpu_windows.enabled and (
                        self.gpu_windows.active or self.gpu_windows.return_setup)
                    if self.unit_router is not None and self.unit_router.enabled \
                            and self.on_demand is None and not window_policy:
                        target = self.unit_router.decide_mode()
                        if target:
                            await self.switch_setup(target, "demand")
                    if self.on_demand is not None and not window_policy:
                        # t2198/P1: dono UNICO da troca automatica quando ligado (o
                        # `UnitRouter._idle_return` voltaria por um relogio fixo de
                        # `demand_window_s` sem olhar pedido em voo nem `idle_s`).
                        await self._on_demand_tick()
                    await self._dispatch_pending()
                    if self._virt_reconcile_pending:
                        # t2395: epoch trocou -> tabela de sessoes virtuais x `/slots`.
                        await self._reconcile_pending_virtual()
                    now = self.clock()
                    if now >= self._vault_next_sweep:
                        # t2155: TTL/teto do cofre de snapshots v4 no ciclo do scheduler.
                        self._vault_next_sweep = now + float(self.cfg.vault.sweep_s)
                        self.sweep_vault(now)
                except Exception:
                    log.exception("scheduler: erro no ciclo de despacho")
                await self._wait_event_or_sleep(ev, 0.25)
        finally:
            self._waiters.discard(ev)


    def snapshot(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.cfg.enabled),
            "setup": self.setup,
            "setup_declared": self.units_cfg.default_mode,
            "switching": self.switching,
            "switch_modes": self.setup_modes(),
            "last_switch": dict(self.last_switch) if self.last_switch else None,
            "on_demand": self.on_demand.snapshot() if self.on_demand is not None else None,
            "gpu_windows": self.gpu_windows.snapshot(),
            "queue_depth": len(self.queue),
            "sessions_tracked": len(self.vault.records),
            "duplicate_requests_blocked": self.duplicate_requests_blocked,
            "backpressure_waits": self.backpressure_waits,
            "backpressure_rejects": self.backpressure_rejects,
            # t2155: cofre de snapshots v4 (TTL 6 h / teto 20 GiB / LRU por ultimo acesso).
            "vault": {
                "bytes": self.vault_bytes(),
                "max_bytes": int(self.cfg.vault.max_bytes),
                "ttl_s": float(self.cfg.vault.ttl_s),
                "sweep_s": float(self.cfg.vault.sweep_s),
                "sessions": len(self.vault.records),
                "snapshots": len(self.vault.snapshotted()),
                "evictions": dict(sorted(self.vault_evictions.items())),
                # t2503/F-298: historico duravel por motivo (sobrevive ao restart), o
                # indice duravel e o plugin do tier frio (tudo inerte com as flags OFF).
                # Forma **estavel**: os motivos do pool sempre aparecem, zeros inclusive
                # (o `/stats` e' contrato; chave dinamica reescreveria o snapshot).
                "evictions_history": {reason: history_bucket(self.vault_history(), reason)
                                      for reason in HISTORY_REASONS},
                "deferred": {reason: int(self._vault_deferred.get(reason, 0))
                             for reason in HISTORY_REASONS},
                "index": {**self.vault_index.stats(),
                          # t2509 #4: carencia vigente da poda de orfaos (60/300 s ou o
                          # valor explicito) — o numero que decide a vida do lixo.
                          "orphan_grace_s": self.orphan_grace_s()},
                "cold": self.vault_cold.stats(),
                "budget": self.vault_budget(),
                # t2509 #7: a folga unica do tmpfs e a chave que a decidiu (`source`).
                "floor": self.vault_floor(),
                # t2509 #1: saves do snapshot residente por resultado/motivo (o
                # `save_recusado` da engine agora tem serie e leitura no `/stats`).
                "saves": self.vault_saves(),
                "index_restored": int(self._vault_index_restored),
            },
            # G4b/t2299: tabela de posse (vram|host) + CLOCK. `enabled: false` = producao.
            # t2413 item 2: `reconcile_pending` (lista de backends) e' a mesma pendencia da
            # gauge `pool_virtual_reconcile_pending{backend}` — epoch, boot e `/slots` ilegivel.
            "virtual_slots": {
                **self.virt.snapshot(int(self.cfg.vault.max_bytes)),
                "reconcile_pending": sorted(self.virt_reconcile_pending()),
                # t2446/F-148: `/slots` que estourou o prazo por placa (a causa da pendencia).
                "slots_view_timeouts": self.virt_view_timeouts(),
            },
            "migrations": {
                "total": len(self.migration_history),
                "warm_v4": sum(1 for m in self.migration_history if m.outcome == MigrationOutcome.WARM_V4),
                "parked_v4": sum(1 for m in self.migration_history if m.outcome == MigrationOutcome.PARKED_V4),
                "cold_fallback": sum(1 for m in self.migration_history if m.outcome == MigrationOutcome.COLD_FALLBACK),
                "tokens_saved": sum(m.tokens_saved for m in self.migration_history),
            },
            "boards": {name: b.as_dict() for name, b in sorted(self.boards.items())},
        }


    def slots_view(self) -> dict[str, Any]:
        """`resident: vram|host|absent` por sessao — leitura pura, sem flag.

        Uma linha por sessao **conhecida** pelo pool, agregando as duas fontes de verdade
        que ja existem: a posse do slot fisico (`BoardState.slot_sessions`, residente em
        VRAM) e o indice do cofre v4 (`SessionVault`, residente em host). Com
        `virtual_slots.enabled` a tabela de posse mandante e o `virt`, que sabe tambem
        `absent` (sessao conhecida, sem KV em lugar nenhum).

        Nada aqui executa save/restore: e a visao que faltava para o operador e para o
        guard (t2299 §"o que fica aberto" e a sugestao 4 do RESULT da t2299). `bytes` e o
        tamanho do snapshot v4 quando existe arquivo (medido desde a t2311: `stat`/
        `n_written`); residente em VRAM nao tem arquivo e devolve 0.
        """
        rows: dict[str, dict[str, Any]] = {}
        for name, board in sorted(self.boards.items()):
            for slot, sid in sorted(board.slot_sessions.items()):
                if sid is None:
                    continue
                rec = self.vault.get(sid)
                rows[sid] = {
                    "session_id": sid,
                    "resident": VRAM,
                    "backend": name,
                    "slot": int(slot),
                    "tokens": int(board.slot_tokens.get(slot, 0)
                                  or (rec.tokens if rec is not None else 0)),
                    "bytes": 0,
                    "product": ((rec.product if rec is not None else "") or board.product),
                    "movable": not bool(rec is not None and rec.no_kv_persist),
                    "engine_epoch": board.engine_epoch,
                }
        for sid, rec in sorted(self.vault.records.items()):
            if sid in rows:
                continue
            rows[sid] = {
                "session_id": sid,
                "resident": HOST if rec.v4_snapshot is not None else ABSENT,
                "backend": rec.board,
                "slot": None,
                "tokens": int(rec.tokens),
                "bytes": int(rec.v4_bytes) if rec.v4_snapshot is not None else 0,
                "product": rec.product,
                "movable": not bool(rec.no_kv_persist),
                "engine_epoch": None,
            }
        if self.virt.enabled:
            # A tabela de posse do G4b manda quando ligada: ela distingue despejo
            # (vram->host), readmissao (host->vram) e sessao sem KV (absent).
            for sid, st in self.virt.snapshot(int(self.cfg.vault.max_bytes))["sessions_state"].items():
                row = rows.setdefault(sid, {"session_id": sid, "backend": None, "slot": None,
                                            "tokens": 0, "bytes": 0, "product": "",
                                            "movable": True, "engine_epoch": None})
                row["resident"] = str(st.get("state") or ABSENT)
                row["backend"] = st.get("backend") or row.get("backend")
                row["slot"] = st.get("slot")
                row["tokens"] = int(st.get("tokens") or 0)
                row["bytes"] = int(st.get("bytes") or 0)
                row["movable"] = bool(st.get("movable", True))
        sessions = [rows[k] for k in sorted(rows)]
        counts = {"vram": 0, "host": 0, "absent": 0}
        for row in sessions:
            if row["resident"] in counts:
                counts[row["resident"]] += 1
        return {
            "enabled": bool(self.virt.enabled),
            "counts": counts,
            "host_bytes": sum(int(r["bytes"]) for r in sessions if r["resident"] == HOST),
            "sessions": sessions,
        }


