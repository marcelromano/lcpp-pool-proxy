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
from .. import vault_guard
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
from .policies import PoliciesMixin
from .queue import (AdmissionLease, BackpressureReject, CtxUnreachable,
                    GPU_WINDOW_SWITCH_REASONS, Priority, QueueMixin, QueuedRequest,
                    QueueTimeoutError, WindowUnavailable)
from .ckpt import CheckpointLimitMixin
from .kvshadow import KvValueShadowMixin
from .setup import SetupMixin, SetupSwitchRefused
from .shadow import ShadowMixin
from .shadowobs import ShadowObsMixin
from .vault import SessionRecord, SessionVault, VaultMixin
from .vaultpolicy import VaultPolicyMixin
from .vaultpurge import VaultPurgeMixin
from .vaulttier import HISTORY_REASONS, VaultTierMixin, history_bucket
from .window_epoch_park import WindowEpochParkMixin

log = logging.getLogger("pool_proxy.scheduler")



def _modular_attach(units_cfg, scheduler, clock):
    """F-870: planner por placas modulares; `scheduler.modular: off` (default) = None."""
    if str(getattr(units_cfg.scheduler, "modular", "off") or "off") == "off":
        return None
    from ..modular import ModularShadow, build_cfg
    return ModularShadow(build_cfg(units_cfg), scheduler, clock=clock)

class GlobalScheduler(BoardsMixin, MigrationMixin, VaultMixin, VaultTierMixin, WindowEpochParkMixin,
                      VaultPolicyMixin, VaultPurgeMixin, QueueMixin, PoliciesMixin,
                      SetupMixin, ShadowMixin, ShadowObsMixin, KvValueShadowMixin,
                      CheckpointLimitMixin):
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
        # t2638: marco zero da prova de vida dos shadows (`quiet_s` das gauges
        # `pool_shadow_*`). Sem ele, "nunca avaliou" seria contado do primeiro `/metrics` e
        # o alerta de 24 h chegaria mais tarde do que devia.
        self._shadow_since_ts = float(clock())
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
        self._window_evacuating: set[str] = set()
        self.init_window_epoch_park()
        self._migrating_session: str | None = None
        self._vault_bytes = 0
        self._vault_next_sweep = 0.0
        self.vault_evictions: dict[str, int] = {}
        # t2503/F-298: indice duravel do cofre (`snapshot_index`) e plugin do tier frio.
        # Nascem desligados por padrao (`vault.index.enabled`/`vault.cold.enabled`); sem
        # `snapshot_dir` o indice fica inativo e nada muda.
        from ..kvtier_api import build_cold
        vault_cfg = self.cfg.vault
        self._low_session_max_bytes = max(0, int(low_session_max_bytes or 0))
        index_dir = str(vault_index_dir or getattr(vault_cfg.index, "dir", "") or "")
        if not index_dir:
            index_dir = state_path("vault-index")
        # F-274: com `vault.index` e `vault.cold` desligados o plugin nao e' importado e
        # estes dois sao os nulos de `kvtier_api` (mesma forma no `/stats`, zero trabalho).
        # t2728: a politica de valor nasce ANTES do cofre para ser o `score_fn` da descida
        # entre niveis da cascata (a geracao de menor score desce do SSD ao tank).
        from .vaultvalue import build as build_value
        self.vault_value = build_value(getattr(vault_cfg, "value", None), clock=clock)
        politica_valor = getattr(self, "vault_value", None)
        from .vaultvalue import score_fn as value_score_fn
        score_fn = value_score_fn(politica_valor)
        self.vault_index, self.vault_cold = build_cold(
            vault_cfg, snapshot_dir=self.snapshot_dir, index_dir=index_dir, clock=clock,
            score_fn=score_fn)
        # t2728: o custo de VOLTA do score passa a ser o medido POR NIVEL (promote do SSD
        # ~1,7 GB/s x promote do tank), nao um escalar unico.
        if politica_valor is not None and hasattr(self.vault_cold, "restore_mbps"):
            politica_valor.restore_mbps_fn = self.vault_cold.restore_mbps
        self._vault_deferred: dict[str, int] = {}
        #: t2616/C8: instante (relogio do scheduler) do ultimo checkpoint completo por produto —
        #: `units.scheduler.checkpoint_limits.<produto>.min_interval_s` compara contra ele.
        self._ckpt_at: dict[str, float] = {}
        #: t2616/C12: sessoes que PERDERAM o KV numa migracao fria e ainda vao pagar o prefill.
        #: `take_cold_lost()` consome no request que paga; `cold_s_paid` e' o que transforma
        #: "quantas migracoes frias" em "quantos segundos de prefill o pool pagou".
        self._cold_lost: dict[str, dict] = {}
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
        # t2689: pedidos recusados NA HORA porque o ctx nao cabe em nenhuma placa do setup
        # ativo (antes: 240 s de fila e `timeout na fila global` sem motivo).
        self.ctx_unreachable_rejects = 0
        # t2160: ultima troca de setup pedida por `/pool/setup` (observabilidade) e a task
        # de fundo que a executa (o endpoint responde 202 e a troca corre no scheduler).
        self.last_switch: dict[str, Any] | None = None
        # t2885/F-714: custo medido das trocas de setup (janela de 20) e o resultado do
        # prefetch do GGUF (t2841) — o `/stats.scheduler.switch_cost`. `last_switch.seconds`
        # conta so' a ULTIMA troca e a metrica do Prometheus e' um histograma do processo;
        # aqui o operador ve a distribuicao da janela e se o prefetch realmente aqueceu (o
        # ganho de 15 s por troca da t2839 §3 nao aparecia em lugar nenhum quando falhava).
        self._switch_cost_s: deque[float] = deque(maxlen=20)
        self._switch_ok = 0
        self._switch_fail = 0
        self._prefetch_stats: dict[str, Any] = {
            "fired": 0, "ok": 0, "fail": 0, "skipped": 0,
            "last_s": None, "last_error": None}
        # F-719: motivo NOMEADO da ultima troca recusada (`SetupSwitchRefused`) — vai para
        # `last_switch.refused` e para o 4xx do `POST /pool/setup`.
        self.last_refusal: Any = None
        # F-719: setup DECLARADO que o parque deve voltar a montar (divida de uma troca
        # recusada); o worker reconcilia quando a placa desocupar.
        self.declared_pending: str | None = None
        self._reconcile_next_at = self._phys_reconcile_next_at = 0.0  # F-984: backoff da sonda fisica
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
        # F-416/t2578: troca de setup dirigida por CARGA (S-MIX <-> S-AG sob sobrecarga do
        # 27B com o 35B ocioso). Dono UNICO do par de setups que ele declara; `mode: shadow`
        # (default) decide e registra sem tocar em nada.
        self.load_switch = None
        if units_cfg.load_switch.enabled:
            from ..loadswitch import LoadSwitch
            self.load_switch = LoadSwitch(units_cfg.load_switch, self, clock=clock)
        # t2941: troca de setup dirigida pelo TRAFEGO (perfil solo-maximo x compartilhado).
        # `units.scheduler.policy: traffic` e' a flag e `profiles` e' obrigatorio; `mode:
        # shadow` (default) mede, decide e registra sem trocar nada.
        self.traffic = None
        if str(getattr(units_cfg.scheduler, "policy", "mode") or "mode") == "traffic":
            from ..traffic import TrafficPolicy
            self.traffic = TrafficPolicy(units_cfg.traffic, self, clock=clock)
        self.modular = _modular_attach(units_cfg, self, clock)   # F-870 (off = None)
        # t2942: DONO ATIVO da troca automatica. Em `traffic.mode: shadow` a politica NAO
        # manda em nada — ela roda ao lado de quem ja' era dono (`on_demand`/`load_switch`,
        # que a validacao agora aceita junto) e so' publica o que faria. Por isso a flag
        # sozinha nao pode silenciar os outros ticks nem o `unit_router`: quem silencia e'
        # ser DONO (`mode: active`), nao ser sombra.
        # fila-pool-switch C3: `traffic_owns` virou propriedade (a politica ativa pode cair
        # para sombra por erros seguidos e devolver a troca ao `on_demand` dormente).

        if self.unit_router is not None and hasattr(self.unit_router, "set_scheduler"):
            self.unit_router.set_scheduler(self)
        self._init_boards_for_setup(self.setup)
        # t2155: gauge do cofre existe desde a subida (0 = cofre vazio), antes da 1a varredura.
        self._publish_vault_metrics()


    @property
    def traffic_owns(self) -> bool:
        """A politica por trafego e' DONA da troca agora (`mode: active` e nao caiu)."""
        tr = getattr(self, "traffic", None)
        return tr is not None and not tr.shadow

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
        # t2724 #1: o orcamento unico precisa do uso REAL da faixa low (`LowSessions`), que o
        # scheduler nao conhece (dono e' o `sessions.py`). Em vez de importar a classe aqui,
        # o App injeta o medidor: sem ele o pool conta `low_session = 0` — a direcao segura
        # (da mais folga ao cofre, nunca menos). Teto elastico da faixa low em `_ceiling()`.
        sessoes = getattr(app, "sessions", None)
        medidor = getattr(sessoes, "usage_bytes", None)
        if callable(medidor):
            scheduler.low_session_usage_bytes = medidor
        return scheduler


    def start(self) -> None:
        # F-423/t2523: o gauge do guard tem de existir ja' na primeira leitura de `/metrics`
        # (o `pp_alert` roda a cada 2 min, antes do primeiro despacho).
        self._publish_vault_guard()
        # t2638: mesma razao para as gauges dos shadows (`pool_shadow_*`): a regra "vivo e
        # cego" precisa existir desde a subida, nao so' depois da primeira avaliacao.
        self.publish_shadow_metrics()
        if self._task is not None:
            return
        self._task = asyncio.get_running_loop().create_task(self._worker())

    def _publish_vault_guard(self) -> None:
        """F-423/t2523: empurra o estado do guard para o gauge (`obs/` e' folha).

        O `vault_guard` e' processo-global (adquirido pelo `cli.main` antes do `App`): o
        scheduler so' e' o canal de publicacao. Sem cofre configurado o setter limpa a
        gauge — `pool_scheduler_vault_guard_active` ausente nao dispara a regra `== 0`.
        """
        if self.metrics is None:
            return
        try:
            estado = vault_guard.status()
        except Exception:                    # noqa: BLE001 - observacao nunca derruba
            return
        self.metrics._safe(self.metrics.set_vault_guard, estado)


    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None
        await self._drain_window_epoch_parks()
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
                    # F-719: divida com o setup declarado (troca recusada) e' resolvida antes
                    # de qualquer politica de demanda/sobrecarga decidir outra coisa.
                    if not window_policy and self.declared_pending:
                        await self.reconcile_declared_setup()
                        window_policy = self.gpu_windows.enabled and (
                            self.gpu_windows.active or self.gpu_windows.return_setup)
                    modular = getattr(self, "modular", None)
                    if self.unit_router is not None and self.unit_router.enabled \
                            and self.on_demand is None and not self.traffic_owns \
                            and not (modular is not None and modular.active) \
                            and not window_policy:
                        target = self.unit_router.decide_mode()
                        if target:
                            await self.switch_setup(target, "demand")
                    if self.traffic is not None and not window_policy:
                        # t2941: dono da troca quando `scheduler.policy: traffic` em `mode:
                        # active`. Em `mode: shadow` (t2942) o tick so' mede, registra e
                        # compara com a troca do dono — nao troca nada.
                        await self._traffic_tick()
                    if modular is not None and not window_policy:
                        await modular.tick()   # F-870: sombra ou ativo-compat
                    if self.on_demand is not None and not window_policy \
                            and not self.traffic_owns:
                        # t2198/P1: dono UNICO da troca automatica quando ligado (o
                        # `UnitRouter._idle_return` voltaria por um relogio fixo de
                        # `demand_window_s` sem olhar pedido em voo nem `idle_s`).
                        # t2942: continua dono mesmo com `traffic.mode: shadow` ligado (a
                        # sombra so' espelha); quem o desliga e' `policy: traffic` + `mode:
                        # active`, que a validacao ja' recusou junto com ele.
                        await self._on_demand_tick()
                    if self.load_switch is not None and not window_policy:
                        # F-416/t2578: troca dirigida por CARGA (par proprio: S-MIX/S-AG).
                        # Em `mode: shadow` o tick so' mede, registra e nao troca nada.
                        await self._load_switch_tick()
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
            # F-719: setup declarado que o parque ainda deve remontar (null = em dia).
            "setup_pending": self.declared_pending,
            "last_refusal": (self.last_refusal.as_dict()
                             if self.last_refusal is not None else None),
            "last_switch": dict(self.last_switch) if self.last_switch else None,
            # t2885: custo da troca de setup (janela) + prefetch do GGUF por troca.
            "switch_cost": self.switch_cost_snapshot(),
            "on_demand": self.on_demand.snapshot() if self.on_demand is not None else None,
            "load_switch": self.load_switch.snapshot() if self.load_switch is not None else None,
            # t2941: politica por TRAFEGO (null com `scheduler.policy: mode`).
            "traffic": self.traffic.snapshot() if self.traffic is not None else None,
            "modular": getattr(getattr(self, "modular", None), "snapshot", lambda: None)(),
            "gpu_windows": self.gpu_windows.snapshot(),
            "queue_depth": len(self.queue),
            "sessions_tracked": len(self.vault.records),
            "duplicate_requests_blocked": self.duplicate_requests_blocked,
            "ctx_unreachable_rejects": self.ctx_unreachable_rejects,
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
                # t2724 #2: politica por valor (`enabled: false` = forma estavel, zeros).
                "value": self._vault_value_snapshot(),
                # t2509 #7: a folga unica do tmpfs e a chave que a decidiu (`source`).
                "floor": self.vault_floor(),
                # t2509 #1: saves do snapshot residente por resultado/motivo (o
                # `save_recusado` da engine agora tem serie e leitura no `/stats`).
                "saves": self.vault_saves(),
                "index_restored": int(self._vault_index_restored),
                # F-422/t2522: estado do guard de dono unico (`ativo`/`inativo` + motivo).
                # Fica no `/stats` porque a degradacao do guard e' silenciosa por desenho
                # (o pool continua servindo): o operador precisa ver "F-238 inativo" sem
                # abrir o journal. `line` e' a frase pronta (`guard: inativo (...)`).
                "guard": vault_guard.status(),
                # t2591: politica de retencao por valor esperado em modo SHADOW — a decisao
                # que ela tomaria (vitima, segundos que preserva/paga) contra o LRU atual.
                "value_shadow": self.kv_value_snapshot(),
                # t2653/F-523: verbo de descarte do cofre (ultimo pedido + contadores do
                # processo; o historico duravel do motivo `purge` ja' viaja em
                # `evictions_history`).
                "purge": self.vault_purge_snapshot(),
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
            # t2616/C12: segundos de prefill frio PAGOS (medidos no request) — a metrica que
            # ordena retencao/migracao/preset; `pending` e' quem ainda vai pagar.
            "cold_paid": self.cold_paid_snapshot(),
            # t2616/C14: planner de placement/migracao em modo shadow (flag OFF = `enabled:false`).
            "shadow_plan": self.shadow_plan_snapshot(),
            # t2824: saude + EXPOSICAO dos tres shadows num bloco unico (`configured`, `ticks`,
            # `decisions_since_boot`, `blocked_by` modal). E' o insumo do alerta "sinal sem
            # exposicao" do `pool-proxy-gate` (configured=1, ticks>0, decisions=0 por 72 h).
            "shadows": self.shadow_stats_snapshot(),
            "boards": {name: b.as_dict() for name, b in sorted(self.boards.items())},
        }


    # -- t2616/C12: custo medido do prefill frio ---------------------------------
    #: validade da marca de "sessao perdeu o KV": acima disto ela nao descreve mais o turno
    #: (o cliente pode voltar horas depois e o prefill pago nao e' atribuivel a migracao).
    COLD_LOST_TTL_S = 1800.0

    def note_cold_lost(self, session_id: str, *, backend: str = "", product: str = "",
                       reason: str = "") -> None:
        """Registra que `session_id` perdeu o KV numa migracao fria (t2616/C12)."""
        if not session_id:
            return
        self._cold_lost[str(session_id)] = {
            "backend": str(backend or ""), "product": str(product or ""),
            "reason": str(reason or "cold_fallback"), "at": float(self.clock()),
        }

    def take_cold_lost(self, session_id: str) -> dict | None:
        """Consome (uma vez) a marca de prefill frio pendente desta sessao.

        Uma marca so' paga uma vez: depois do turno que reprefila do zero, o KV esta' de volta
        em VRAM e o proximo turno e' quente (contar de novo inflaria o custo do frio).
        """
        if not session_id:
            return None
        entry = self._cold_lost.pop(str(session_id), None)
        if not isinstance(entry, dict):
            return None
        if float(self.clock()) - float(entry.get("at") or 0.0) > self.COLD_LOST_TTL_S:
            return None
        return entry

    def cold_paid_snapshot(self) -> dict:
        """Bloco `scheduler.cold_paid` do `/stats` (t2616/C12) — forma estavel.

        `seconds`/`turns` por (backend, produto, motivo) medidos no request; `pending` = sessoes
        com a marca de frio ainda nao paga (o turno que vai pagar).
        """
        metrics = getattr(self, "metrics", None)
        rows = getattr(metrics, "scheduler_cold_s_paid", None) or {}
        counts = getattr(metrics, "scheduler_cold_s_paid_count", None) or {}
        return {
            "seconds": [{"backend": b, "product": p, "reason": why,
                         "s": round(float(v), 3), "turns": int(counts.get((b, p, why), 0))}
                        for (b, p, why), v in sorted(rows.items())],
            "pending": len(self._cold_lost),
        }

    def queue_position(self, request_id: str | None) -> dict[str, Any]:
        """L1/t2877: posicao do pedido na FILA GLOBAL, em leitura pura.

        Devolve `{'position': n (1-based), 'queued': total, 'product': ...}` ou `{}` quando o
        pedido nao esta' mais na fila (admitido, cancelado ou `request_id` desconhecido).

        A posicao e' a **ordem de chegada** (`enq_seq`) entre os pedidos vivos: e' o numero que
        o cliente entende como "#N na fila". Ela NAO e' a ordem de DESPACHO (que mistura
        prioridade, sequencia por sessao e afinidade — `_choose_dispatch`), e de proposito:
        publicar a ordem interna faria o numero pular para tras sem o cliente ter feito nada.

        Nada aqui decide, enfileira ou mexe no relogio: quem le (o writer de espera in-band,
        `http/wait_stream.py`, via `/stats`-free) nao pode mudar a admissao. Nunca levanta.
        """
        rid = (request_id or "").strip()
        if not rid:
            return {}
        try:
            fila = list(self.queue)
        except Exception:                 # scheduler sem fila montada (duplo de teste)
            return {}
        for q in fila:
            if q.request_id != rid:
                continue
            if q.dispatched or q.cancelled:
                return {}
            a_frente = sum(1 for outro in fila
                           if outro is not q and not outro.dispatched and not outro.cancelled
                           and outro.enq_seq < q.enq_seq)
            return {"position": a_frente + 1, "queued": len(fila), "product": q.product}
        return {}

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


