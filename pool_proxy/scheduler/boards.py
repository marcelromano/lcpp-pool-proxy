"""Estado das placas, termica e coleta de saude (RESTRUCTURE §4 S5).

`BoardState`/`ThermalState`/`BoardStatus` e o contrato de coleta moram aqui; os
coletores concretos (sysfs, log da engine, HTTP `/health`, composicao) ficam em
`collectors.py`, que depende deste modulo. Nenhuma linha de log mudou: o logger
continua `pool_proxy.scheduler`, o nome que os runbooks procuram.
"""

from __future__ import annotations

import logging

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

from ..config import PlacementCfg
# t2689: `_victim_rank` (movido do `queue.py` para caber no teto de 900 linhas) usa o
# ranking de custo de despejo das sessoes virtuais.
from ..virtual_slots import eviction_rank

log = logging.getLogger("pool_proxy.scheduler")


class BoardStatus(str, Enum):
    AVAILABLE = "available"
    DRAINING = "draining"
    ABSENT = "absent"
    WINDOW = "gpu_window"



@dataclass
class ThermalState:
    """Telemetria termica e de regime (RX 7900 XT: 238 W / 2075 MHz / manual)."""
    required: bool = False
    power_cap_w: float | None = None
    sclk_mhz: int | None = None
    sclk_level: str = ""
    perf_level: str = ""
    junction_c: float | None = None
    expected_power_cap_w: float = 238.0
    expected_sclk_mhz: int = 2075
    expected_perf_level: str = "manual"
    # t2160: lista separada por virgula. O indice de `pp_dpm_sclk` NAO e estavel entre
    # kernels/drivers (t2143: no host de 2026-11 o topo 2075 MHz aparece como nivel **1**,
    # nao 2); a config declara os niveis que contam como regime nominal. "S" (repouso) e
    # sempre aceito e um nivel fora da lista ainda pode ser provado pelo MHz equivalente.
    expected_sclk_level: str = "2"

    @property
    def expected_sclk_levels(self) -> frozenset[str]:
        return frozenset(x.strip() for x in str(self.expected_sclk_level).split(",") if x.strip())

    @property
    def in_contract(self) -> bool:
        return self.violation_reason() is None

    def violation_reason(self) -> str | None:
        if not self.required:
            return None
        if self.power_cap_w is None or not self.perf_level:
            return "thermal_telemetry_missing"
        if abs(self.power_cap_w - self.expected_power_cap_w) > 1.0:
            return f"thermal_power_cap:{self.power_cap_w}W!={self.expected_power_cap_w}W"
        if self.perf_level != self.expected_perf_level:
            return f"thermal_perf_level:{self.perf_level}!={self.expected_perf_level}"
        # RDNA3 em repouso marca nivel "S" mesmo com manual forcado (t2119)
        if self.sclk_level:
            if self.sclk_level not in (self.expected_sclk_levels | {"S"}):
                # O indice do nivel em `pp_dpm_sclk` nao e estavel entre kernels/drivers
                # (no host de 2026-11 o topo 2075 MHz aparece como nivel 1). O contrato e
                # o regime nominal, entao o MHz equivalente tambem vale como prova.
                if not (self.sclk_mhz is not None
                        and abs(self.sclk_mhz - self.expected_sclk_mhz) <= 10):
                    return (f"thermal_sclk_level:{self.sclk_level}!"
                            f"={self.expected_sclk_level}")
        elif self.sclk_mhz is not None:
            if abs(self.sclk_mhz - self.expected_sclk_mhz) > 10:
                return f"thermal_sclk_mhz:{self.sclk_mhz}!={self.expected_sclk_mhz}"
        else:
            return "thermal_sclk_missing"
        return None



@dataclass
class BoardHealthSample:
    """Amostra combinada de saude: /health + prova de GPU + VRAM + termica."""
    http_ok: bool = True
    engine_on_gpu: bool = True
    vram_used_gib: float = 0.0
    vram_total_gib: float = 0.0
    thermal: ThermalState | None = None
    engine_epoch: str | None = None



class BoardHealthCollector(Protocol):
    """Interface plugavel de coleta real de saude (engine_on_gpu + VRAM + termica RX)."""

    async def collect(self, board: "BoardState") -> BoardHealthSample | None:
        ...



@dataclass
class BoardState:
    """Estado operacional completo de uma placa (ou bloco multi-unidade)."""
    backend: str
    units: tuple[str, ...]
    arch: str
    setup: str
    product: str
    model: str
    slots_total: int = 1
    ctx_max: int = 0
    kv_unified_ctx: int = 0
    prefill_tps: float = 500.0
    decode_tps: float = 30.0
    offload: bool = False
    working_set_mib: float = 0.0
    unit_present: bool = True
    http_healthy: bool = True
    engine_on_gpu: bool = True
    require_engine_on_gpu: bool = True
    health_reconciled: bool = True
    draining: bool = False
    switching: bool = False
    gpu_window: bool = False
    vram_total_gib: float = 0.0
    vram_used_gib: float = 0.0
    thermal: ThermalState = field(default_factory=ThermalState)
    exclusive_with: tuple[str, ...] = ()
    slot_sessions: dict[int, str | None] = field(default_factory=dict)
    slot_tokens: dict[int, int] = field(default_factory=dict)
    slot_busy: set[int] = field(default_factory=set)
    slot_used_seq: dict[int, int] = field(default_factory=dict)
    inflight: int = 0
    queued: int = 0
    #: F-416/t2578: despejos de KV que ESTA placa sofreu (monotono). E' o terceiro sinal do
    #: detector de sobrecarga do `loadswitch`: quando o KV dos vizinhos comeca a ser jogado
    #: fora, o produto passou do ponto de "ocupado" para "sem espaco". Fica na placa (e nao
    #: numa metrica agregada) para a janela poder medir o delta por produto.
    #: t2823/F-516: conta os DOIS caminhos — o unificado (`evict_unified_if_needed`) e o
    #: REUSO DE SLOT (`mark_slot_used`), que e' o despejo que de fato ocorre na viva: sem
    #: ele o sinal ficou em 0 por 98,7 h de S-MIX com 44 despejos reais do 27B no periodo.
    evicted_lru: int = 0
    engine_epoch: str | None = None
    slotops_epoch: str | None = None
    slot_pick: str = "proxy"
    #: Politica 1: save de checkpoint em voo nesta placa (nao despacha turno novo).
    checkpointing: bool = False
    # Atomic (product, session) reservations, including before owner binding.
    # Unlike _inflight_sessions (vault protection), these let admission enforce
    # serialization only across proxy-mode destinations of the same product.
    slot_requests: dict[int, tuple[str, str]] = field(default_factory=dict)
    _seq: int = 0

    def __post_init__(self) -> None:
        self.slots_total = max(1, int(self.slots_total))
        for i in range(self.slots_total):
            self.slot_sessions.setdefault(i, None)
            self.slot_tokens.setdefault(i, 0)
            self.slot_used_seq.setdefault(i, 0)

    @property
    def vram_free_gib(self) -> float:
        return max(0.0, self.vram_total_gib - self.vram_used_gib)

    @property
    def slots_occupied(self) -> int:
        return max(self.inflight, len(self.slot_busy))

    @property
    def slots_free(self) -> int:
        return max(0, self.slots_total - self.slots_occupied)

    @property
    def thermal_ok(self) -> bool:
        return self.thermal.in_contract

    @property
    def gpu_ok(self) -> bool:
        return self.engine_on_gpu if self.require_engine_on_gpu else True

    @property
    def healthy(self) -> bool:
        return self.unit_present and self.http_healthy and self.gpu_ok and self.thermal_ok

    @property
    def status(self) -> BoardStatus:
        if self.gpu_window:
            return BoardStatus.WINDOW
        if not self.healthy:
            return BoardStatus.ABSENT
        if self.draining or self.switching:
            return BoardStatus.DRAINING
        return BoardStatus.AVAILABLE

    def unavailable_reason(self) -> str | None:
        if self.gpu_window:
            return "gpu_run_window"
        if not self.unit_present:
            return "unit_absent"
        if not self.http_healthy:
            return "health_down"
        if not self.gpu_ok:
            return "engine_not_on_gpu"
        tv = self.thermal.violation_reason()
        if tv is not None:
            return tv
        if self.draining:
            return "draining"
        if self.switching:
            return "switching"
        return None

    def free_slot_ids(self) -> list[int]:
        return [i for i in range(self.slots_total) if i not in self.slot_busy]

    def resident_slot_for(self, session_id: str) -> int | None:
        for i in range(self.slots_total):
            if self.slot_sessions.get(i) == session_id:
                return i
        return None

    def pick_slot_for(self, session_id: str, *, victim_rank=None,
                      prefer_slot: int | None = None) -> int | None:
        """Slot que esta sessao deve ocupar na placa (None = agora nao da').

        `victim_rank` (t2520 #2a) e' um `callable(slot) -> tuple` do scheduler que ordena as
        vitimas por **custo de despejo** (vazia/descartavel antes de sessao longa, ver
        `virtual_slots.eviction_rank`). Sem ele a escolha degenera no LRU de sempre — e'
        o caminho da flag `virtual_slots` desligada, sem mudanca de comportamento.
        t2589: `victim_rank(slot) -> None` significa "este slot NAO e' vitima agora" (sessao
        em voo, imovel ou sem posse conhecida). Slot sem nota sai da disputa; se **nenhum**
        sobrar, o retorno e' `None` e o pedido espera na fila (`queue_timeout_s`) com
        backpressure, em vez de escolher uma vitima que a admissao vai recusar.

        `prefer_slot` (t2520 #2b) e' o slot de ORIGEM do snapshot da sessao: entre slots
        vazios, restaurar ali evita uma troca de slot sem ganho (o KV volta ao mesmo
        endereco/logical stream, o `slot_sid` e o `/slots` continuam coerentes).
        """
        # Only proxy-selected slots require stable ownership (t2232). Engine
        # selection retains the historical ability to use another free slot.
        own = self.resident_slot_for(session_id)
        if self.slot_pick == "proxy" and own is not None:
            return own if own not in self.slot_busy else None
        free = self.free_slot_ids()
        if not free:
            return None
        for s in free:
            if self.slot_sessions.get(s) == session_id:
                return s
        empty = [s for s in free if self.slot_sessions.get(s) is None]
        if empty:
            if prefer_slot is not None:
                try:
                    if int(prefer_slot) in empty:
                        return int(prefer_slot)
                except (TypeError, ValueError):
                    pass
            return min(empty)
        # Capacity exhausted: explicitly evict an IDLE resident, ordered by the
        # eviction cost when the caller knows it (t2520), then LRU. Never an
        # in-flight slot; empty/own slots win above.
        if victim_rank is not None:
            # t2589: a vitima tem de ser despejavel AGORA. `None` = nao e' candidata; sem
            # candidata nenhuma nao ha despejo possivel -> o pedido espera na fila.
            candidatas: list[tuple[tuple, int, int]] = []
            for s in free:
                nota = victim_rank(s)
                if nota is None:
                    continue
                candidatas.append((tuple(nota), self.slot_used_seq.get(s, 0), s))
            if not candidatas:
                return None
            return min(candidatas)[2]
        return min(free, key=lambda s: (self.slot_used_seq.get(s, 0), s))

    def mark_slot_used(self, slot: int, session_id: str, tokens: int) -> None:
        # t2823/F-516: o slot passa a pertencer a outra sessao = o KV do vizinho saiu da
        # VRAM. E' o despejo que a viva faz (44 vezes em 98,7 h no 27B, journal `idle LRU
        # eviction`) e que `evict_unified_if_needed` nao ve; sem conta-lo aqui o terceiro
        # sinal do detector de carga (F-416/t2578) fica zerado por construcao.
        anterior = self.slot_sessions.get(slot)
        if anterior is not None and anterior != session_id:
            self.evicted_lru += 1
        self._seq += 1
        self.slot_sessions[slot] = session_id
        self.slot_tokens[slot] = max(0, int(tokens))
        self.slot_used_seq[slot] = self._seq

    def clear_slot(self, slot: int) -> None:
        self.slot_sessions[slot] = None
        self.slot_tokens[slot] = 0

    def evict_unified_if_needed(self, target_slot: int, need_tokens: int) -> list[tuple[int, str, int]]:
        """Quando `kv_unified_ctx > 0`, identifica slots livres LRU a despejar para caber."""
        if self.kv_unified_ctx <= 0 or self.slots_total < 2:
            return []
        used = sum(self.slot_tokens.get(k, 0) for k in range(self.slots_total) if k != target_slot)
        if need_tokens + used <= self.kv_unified_ctx:
            return []
        others = sorted(
            (k for k in range(self.slots_total)
             if k != target_slot and k not in self.slot_busy and self.slot_sessions.get(k) is not None),
            key=lambda k: (self.slot_used_seq.get(k, 0), k),
        )
        evicted: list[tuple[int, str, int]] = []
        for k in others:
            if need_tokens + used <= self.kv_unified_ctx:
                break
            sid = self.slot_sessions.get(k)
            toks = self.slot_tokens.get(k, 0)
            used -= toks
            self.clear_slot(k)
            if sid is not None:
                evicted.append((k, sid, toks))
        self.evicted_lru += len(evicted)
        return evicted

    def est_service_s(self, prompt_tokens: int, max_tokens: int, reuse_tokens: int = 0) -> float:
        fresh = max(0, int(prompt_tokens) - max(0, int(reuse_tokens)))
        p = fresh / max(self.prefill_tps, 1.0)
        d = max(0, int(max_tokens)) / max(self.decode_tps, 1.0)
        ahead = max(0, self.inflight + self.queued - self.slots_total + 1)
        wait = ahead * (p + d) / max(1, self.slots_total)
        return wait + p + d

    def as_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "units": list(self.units),
            "arch": self.arch,
            "setup": self.setup,
            "product": self.product,
            "model": self.model,
            "status": self.status.value,
            "reason": self.unavailable_reason(),
            "healthy": self.healthy,
            "http_healthy": self.http_healthy,
            "engine_on_gpu": self.engine_on_gpu,
            "thermal_ok": self.thermal_ok,
            "thermal": {
                "required": self.thermal.required,
                "power_cap_w": self.thermal.power_cap_w,
                "sclk_mhz": self.thermal.sclk_mhz,
                "sclk_level": self.thermal.sclk_level,
                "perf_level": self.thermal.perf_level,
                "junction_c": self.thermal.junction_c,
                "in_contract": self.thermal.in_contract,
            },
            "slots_total": self.slots_total,
            "slots_occupied": self.slots_occupied,
            "slots_free": self.slots_free,
            "inflight": self.inflight,
            "queued": self.queued,
            "vram_total_gib": round(self.vram_total_gib, 3),
            "vram_used_gib": round(self.vram_used_gib, 3),
            "vram_free_gib": round(self.vram_free_gib, 3),
            "engine_epoch": self.engine_epoch,
            "slotops_epoch": self.slotops_epoch,
            "gpu_window": self.gpu_window,
            "resident_sessions": {
                str(s): {"session_id": sid, "tokens": self.slot_tokens.get(s, 0),
                         "resident": "vram"}
                for s, sid in self.slot_sessions.items() if sid is not None
            },
        }



class CtxUnreachable(RuntimeError):
    """O setup ativo serve o produto, mas NENHUMA placa dele aceita este contexto (t2689).

    Sem esta recusa o pedido ficava na fila global o prazo inteiro (`interactive_timeout_s`,
    240 s na viva) e saia como `timeout na fila global` **sem motivo**: nenhuma placa podia
    adotar um pedido de 17 317 tokens num setup cujo slot tem 16 384 (incidente de 04/12,
    Inkling nas AMD). Recusar na hora com `X-Pool-Reason: ctx_insufficient` diz ao cliente e
    ao operador a verdade que o timeout escondia — o pedido NAO vai entrar por esperar.

    Mora aqui (e nao em `queue.py`) porque quem sabe o que cabe numa placa e' o
    `board_accepts` deste mixin; `queue.py` so' levanta.
    """

    def __init__(self, message: str, *, retry_after_s: int = 60) -> None:
        self.retry_after_s = retry_after_s
        self.reason = "ctx_insufficient"
        super().__init__(message)


class BoardsMixin:
    """Parte de `GlobalScheduler` que mantem o **estado das placas** (S5 do RESTRUCTURE).

Construcao das placas de um setup, presenca/dreno, saude real (sync com o health
collector), admissao RAM/CPU e o texto do motivo por placa que o 503 publica."""

    def _is_rx_thermal_unit(self, units: tuple[str, ...] | list[str]) -> bool:
        if not self.cfg.rx_thermal_gate:
            return False
        rx_units = set(self.cfg.rx_thermal_units)
        for u in units:
            ucfg = self.units_cfg.units.get(u)
            if u in rx_units or (ucfg is not None and ucfg.thermal_gate):
                return True
        return False

    def _build_board(self, setup: str, pl: PlacementCfg) -> BoardState:
        bcfg = self.backends_cfg.get(pl.backend)
        np = max(1, int(getattr(bcfg, "np", 1) if bcfg else 1))
        ctx_max = int(pl.ctx or (getattr(bcfg, "ctx_max", 0) if bcfg else 0))
        kv_uni = int(getattr(bcfg, "kv_unified_ctx", 0) if bcfg else 0)
        prefill_tps = float(getattr(bcfg, "prefill_tps", 500.0) if bcfg else 500.0)
        decode_tps = float(getattr(bcfg, "decode_tps", 30.0) if bcfg else 30.0)
        vram_total = sum(
            float(self.units_cfg.units[u].vram_gib)
            for u in pl.units if u in self.units_cfg.units
        )
        arches = {self.units_cfg.units[u].arch for u in pl.units if u in self.units_cfg.units}
        arch = next(iter(arches)) if len(arches) == 1 else "hip"
        thermal_req = self._is_rx_thermal_unit(pl.units)
        # F5: termica RX nunca fabrica telemetria otimista; com coletor/health_fail_closed,
        # engine_on_gpu tambem inicia fail-closed ate prova real.
        thermal = ThermalState(
            required=thermal_req,
            expected_power_cap_w=self.cfg.rx_thermal_power_cap_w,
            expected_sclk_mhz=self.cfg.rx_thermal_sclk_mhz,
            expected_sclk_level=",".join(self.cfg.rx_thermal_sclk_levels) or "2",
        )
        initial_gpu_ok = not (self.health_collector is not None or self.cfg.health_fail_closed)
        pl_units = set(pl.units)
        exclusive = tuple(sorted({
            other.backend
            for mode in self.units_cfg.modes.values()
            for other in mode.placements
            if other.backend and other.backend != pl.backend and (pl_units & set(other.units))
        }))
        return BoardState(
            backend=pl.backend,
            units=tuple(pl.units),
            arch=arch,
            setup=setup,
            product=pl.product,
            model=pl.model or pl.product,
            slots_total=np,
            slot_pick=getattr(bcfg, "slot_pick", "proxy"),
            ctx_max=ctx_max,
            kv_unified_ctx=kv_uni,
            prefill_tps=prefill_tps,
            decode_tps=decode_tps,
            offload=bool(pl.offload),
            working_set_mib=float(pl.working_set_mib),
            engine_on_gpu=initial_gpu_ok,
            require_engine_on_gpu=self.cfg.require_engine_on_gpu,
            health_reconciled=initial_gpu_ok,
            vram_total_gib=vram_total,
            thermal=thermal,
            exclusive_with=exclusive,
        )

    def _init_boards_for_setup(self, setup: str) -> None:
        new_boards: dict[str, BoardState] = {}
        for pl in self.placements_for_setup(setup):
            if pl.backend in new_boards:
                continue  # router multi-produto (ex.: backend-u em M-sep) tem 1 BoardState
            b = self._build_board(setup, pl)
            if self.ops is not None:
                b.unit_present = all(bool(self.ops.unit_available(u)) for u in pl.units)
                b.http_healthy = bool(self.ops.backend_ready(pl.backend))
            new_boards[pl.backend] = b
        self.boards = new_boards
        self._publish_board_metrics()

    def sync_from_units(self) -> None:
        """Sincroniza placas ativas com o modo corrente do UnitRouter."""
        if self.unit_router is not None:
            if hasattr(self.unit_router, "set_scheduler"):
                self.unit_router.set_scheduler(self)
            if self.units_cfg.scheduler.modular_slots and self.unit_router.broken:
                self.actuation_uncertain = True
                self.boards = {}
                self._publish_board_metrics()
                return
            if self.unit_router.mode:
                self.setup = self.unit_router.mode
        self._init_boards_for_setup(self.setup)
        if self.unit_router is not None:
            for bname, b in self.boards.items():
                for u in b.units:
                    up = self.unit_router.unit_product(u)
                    if up and self._board_serves_product(b, up):
                        b.product = up
                        for pl in self.placements_for_setup(self.setup):
                            if pl.backend == bname and pl.product == up:
                                b.model = pl.model or up

    def _board_serves_product(self, board: BoardState, product: str) -> bool:
        if board.product == product:
            return True
        return any(pl.backend == board.backend and pl.product == product
                   for pl in self.placements_for_setup(self.setup))

    def placements_for_setup(self, setup: str) -> list[PlacementCfg]:
        runtime = getattr(self.unit_router, "runtime_modes", {})
        m = self.units_cfg.modes.get(setup) or runtime.get(setup)
        return list(m.placements) if m else []

    def _notify_waiters(self) -> None:
        for ev in list(self._waiters):
            ev.set()

    def invalidate_board_sessions(
        self,
        backend: str,
        *,
        reason: str = "epoch_changed",
        old_epoch: str | None = None,
        new_epoch: str | None = None,
    ) -> int:
        """Invalida sessoes residentes apos troca de epoch (restart da engine).

        Limpa ``slot_sessions``/``slot_tokens`` da placa e marca sessoes vinculadas a ela
        como estacionadas (``board=None, slot=None``): com snapshot v4 no cofre o proximo
        turno restaura via ``warm_v4``; sem snapshot, segue como cold explicito.
        """
        b = self.boards.get(backend)
        if b is None:
            return 0
        self.note_epoch_invalidation(backend, reason, old_epoch, new_epoch)
        cleared = 0
        for s in range(b.slots_total):
            if b.slot_sessions.get(s) is not None or b.slot_tokens.get(s, 0) > 0:
                cleared += 1
            b.clear_slot(s)
        parked = 0
        cold = 0
        for rec in self.vault.sessions_on(backend):
            rec.board = None
            rec.slot = None
            if not rec.no_kv_persist and self._snapshot_belongs_to(rec, rec.session_id):
                parked += 1
            else:
                cold += 1
        if self.virt.enabled:
            self.virt.drop_backend(backend)
            # t2605: marca de origem (epoch) — toda adocao posterior desta placa publica no
            # journal a troca que pode ter criado a divergencia.
            self.virt.note_origin("epoch", backend=backend,
                                  detail=f"{old_epoch or '-'}->{new_epoch or '-'} ({reason})",
                                  now=self.clock())
            # t2395 (F-051 sug. 5): o `/slots` da engine nova e' a verdade final. O drop acima
            # ja limpa o que aponta para esta placa; a reconciliacao no worker confere a
            # tabela contra o que o engine publica (sem sessao `vram` fantasma).
            self._virt_reconcile_pending.add(backend)
        if cleared or parked or cold:
            log.warning(
                "scheduler: placa %s trocou de epoch (%s -> %s, %s); %d slot(s) limpos, "
                "%d sessao(oes) estacionadas (warm_v4), %d cold",
                backend, old_epoch or "-", new_epoch or "-", reason, cleared, parked, cold,
            )
            self._notify_waiters()
        return parked + cold

    def note_epoch_invalidation(self, backend: str, reason: str,
                                old_epoch: str | None, new_epoch: str | None) -> dict | None:
        """Strata (flags opt-in): descarte de `slot_held`/`/slots.held_tokens` da epoch antiga.

        A Strata be4367b6 NAO zera esses campos no restart: depois de observar outra
        `engine_epoch` o pool nao pode confiar neles como prova de residencia/posse. O
        `invalidate_board_sessions` ja' limpou `slot_sessions`/`slot_tokens`/virt; aqui
        limpa o cache de `/slots` e registra o motivo. No fork/default e' no-op.
        """
        from ..strata import epoch_invalidation_record, strata_flags
        if not strata_flags(self.backends_cfg.get(backend)):
            return None
        rec = epoch_invalidation_record(backend, reason, old_epoch, new_epoch)
        reg = getattr(self, "epoch_invalidations", None)
        if reg is None:
            reg = self.epoch_invalidations = []
        reg.append(rec)
        cache = getattr(getattr(self, "probe", None), "_slots_cache", None)
        if isinstance(cache, dict):
            cache.pop(backend, None)
        log.warning("scheduler: backend=%s epoch %s->%s (%s): slot_held e "
                    "/slots.held_tokens antigos descartados",
                    backend, old_epoch or "-", new_epoch or "-", reason)
        return rec

    def update_board_health(self, backend: str, sample: BoardHealthSample) -> None:
        b = self.boards.get(backend)
        if b is None:
            return
        was = b.status
        b.http_healthy = bool(sample.http_ok)
        b.engine_on_gpu = bool(sample.engine_on_gpu)
        b.health_reconciled = True
        if sample.vram_total_gib > 0:
            b.vram_total_gib = float(sample.vram_total_gib)
        b.vram_used_gib = float(sample.vram_used_gib)
        if sample.thermal is not None:
            b.thermal = sample.thermal
        if sample.engine_epoch:
            old_epoch = b.engine_epoch
            if old_epoch is None:
                # Strata: a placa pode ter sessoes residentes antes do primeiro sample de
                # saude; a epoch de origem vem do ledger de slot-operations (opt-in).
                from ..strata import ledger_epoch, strata_flags
                cfg_b = self.backends_cfg.get(backend)
                if strata_flags(cfg_b) and (any(b.slot_sessions.values())
                                            or any(b.slot_tokens.values())):
                    old_epoch = ledger_epoch(cfg_b, backend)
            if old_epoch is None or old_epoch == sample.engine_epoch:
                b.engine_epoch = sample.engine_epoch
            else:
                # F-995: janela gpu-run observada => salvar antes de limpar o slot.
                # O save v4 e' assincrono; quando ha' ticket real ele corre no loop do
                # scheduler e a invalidacao acontece no fim da tarefa. Sem window ticket,
                # a invalidacao antiga (sincrona, fail-closed) segue intacta.
                b.engine_epoch = sample.engine_epoch
                defer = getattr(self, "_defer_window_epoch_park", None)
                if defer is None or not defer(
                        backend, "health_epoch_changed", old_epoch, sample.engine_epoch):
                    self.invalidate_board_sessions(
                        backend, reason="health_epoch_changed",
                        old_epoch=old_epoch, new_epoch=sample.engine_epoch,
                    )
        # t2160: transicao de disponibilidade e evidencia operacional (a migracao por
        # `board_down` e o caminho que mais surpreende quando a placa oscila). Uma linha
        # por transicao, com o motivo detalhado — sem isso o `update_board_health` ficava
        # silencioso justamente no caso `engine_not_on_gpu`.
        now = b.status
        if now != was:
            log.warning(
                "scheduler: placa %s %s -> %s (%s) http=%s on_gpu=%s vram=%.2f/%.2fGiB "
                "thermal=%s/%s",
                backend, was.value, now.value, b.unavailable_reason() or "ok",
                b.http_healthy, b.engine_on_gpu, b.vram_used_gib, b.vram_total_gib,
                b.thermal.sclk_level or "-", b.thermal.junction_c,
            )
        self._publish_board_metrics()
        self._notify_waiters()

    def set_board_presence(self, backend: str, present: bool) -> None:
        b = self.boards.get(backend)
        if b is None:
            return
        b.unit_present = bool(present)
        self._publish_board_metrics()
        self._notify_waiters()

    def set_board_draining(self, backend: str, draining: bool) -> None:
        b = self.boards.get(backend)
        if b is None:
            return
        b.draining = bool(draining)
        self._publish_board_metrics()
        self._notify_waiters()

    def sync_drain_fence(self, backend: str, drained: bool) -> None:
        """t2154: propaga ao scheduler o fence de manutencao do pool (`/pool/drain`).

        O dreno de manutencao fecha a admissao (`st.drain_until`) mas nao avisava o scheduler:
        a placa seguia `available`, a afinidade mandava o pedido para ela e o `pool.acquire`
        devolvia 503 na hora. Com o status `draining` o caminho de `_choose_dispatch` migra a
        sessao (trigger DRAIN, warm_v4) exatamente como no desenho do R0. Durante uma troca de
        setup quem manda no dreno e a propria troca (`switching`), entao nao mexemos nela.
        """
        b = self.boards.get(backend)
        if b is None or b.switching:
            return
        if b.draining != bool(drained):
            log.info("scheduler: placa %s %s (fence de manutencao)", backend,
                     "drenando" if drained else "readmitida")
            self.set_board_draining(backend, drained)

    async def collect_board_health(self, backend: str, *, http_ok: bool | None = None) -> BoardHealthSample | None:
        """Coleta saude real de uma placa; fail-closed sem coletor ou em falha de coleta."""
        b = self.boards.get(backend)
        if b is None:
            return None
        cur_http = b.http_healthy if http_ok is None else bool(http_ok)
        if self.health_collector is None:
            sample = BoardHealthSample(
                http_ok=cur_http,
                engine_on_gpu=False if self.cfg.health_fail_closed else b.engine_on_gpu,
                vram_used_gib=b.vram_used_gib,
                vram_total_gib=b.vram_total_gib,
                thermal=(
                    ThermalState(
                        required=True,
                        expected_power_cap_w=b.thermal.expected_power_cap_w,
                        expected_sclk_mhz=b.thermal.expected_sclk_mhz,
                    )
                    if b.thermal.required and not self.cfg.health_fail_closed and b.thermal.in_contract
                    else (
                        ThermalState(
                            required=True,
                            expected_power_cap_w=b.thermal.expected_power_cap_w,
                            expected_sclk_mhz=b.thermal.expected_sclk_mhz,
                        )
                        if b.thermal.required
                        else b.thermal
                    )
                ),
            )
            if not self.cfg.health_fail_closed and b.thermal.required and b.thermal.in_contract:
                sample.thermal = b.thermal
            self.update_board_health(backend, sample)
            return sample
        try:
            sample = await self.health_collector.collect(b)
        except Exception as exc:
            log.warning("scheduler: coletor de saude %s falhou (%s); fail-closed", backend, type(exc).__name__)
            sample = None
        if sample is None:
            sample = BoardHealthSample(
                http_ok=cur_http,
                engine_on_gpu=False,
                vram_used_gib=0.0,
                vram_total_gib=b.vram_total_gib,
                thermal=ThermalState(
                    required=b.thermal.required,
                    expected_power_cap_w=b.thermal.expected_power_cap_w,
                    expected_sclk_mhz=b.thermal.expected_sclk_mhz,
                ),
            )
        elif http_ok is not None:
            sample.http_ok = bool(http_ok)
        self.update_board_health(backend, sample)
        return sample

    def _publish_board_metrics(self) -> None:
        if self.metrics is None:
            return
        for b in self.boards.values():
            self.metrics._safe(
                self.metrics.set_scheduler_board,
                b.backend, b.setup, b.product, b.status.value,
                b.thermal_ok if b.thermal.required else None,
            )
            # t2824: o despejo de KV da placa vira CONTADOR acumulado
            # (`pool_board_kv_evictions_total{backend}`). Era so' delta de janela e o sinal
            # de despejo do `load_switch` ficou 4 dias zerado sem aparecer em painel.
            self.metrics._safe(self.metrics.set_board_kv_evictions, b.backend,
                               int(getattr(b, "evicted_lru", 0) or 0))
        self.metrics._safe(self.metrics.set_scheduler_queue_depth, len(self.queue))
        # F-423/t2523: o estado do guard de dono unico vem por PUSH (o `obs/` e' folha e
        # nao pode importar `vault_guard`); o scheduler ja' importa o modulo no pacote.
        # Publicado a cada passe para a gauge existir desde o boot; `dirs` vazio = sem
        # cofre, o setter nao publica nada (nada a proteger, sem alarme falso).
        self._publish_vault_guard()
        if self.virt.enabled:
            snap = self.virt.snapshot(int(self.cfg.vault.max_bytes))
            self.metrics._safe(self.metrics.set_scheduler_virtual,
                               snap["resident"], snap["host"], snap["host_bytes"],
                               snap["stats"].get("refused"))
            # t2413 item 2: pendencia de reconciliacao por placa (0 e' valor legitimo: e' o
            # que o guard le para distinguir "pool subiu e a engine nunca respondeu /slots").
            pend = self.virt_reconcile_pending()
            self.metrics._safe(self.metrics.set_virtual_reconcile_pending,
                               {name: (1 if name in pend else 0) for name in self.boards})
        else:
            # Flag OFF: o G4b nao publica nada (mesma regra do resto do bloco virtual); a
            # gauge nao pode ficar com o ultimo valor de um periodo em que a flag valia.
            self.metrics._safe(self.metrics.set_virtual_reconcile_pending, None)

    def _admission_ok(self, board: BoardState) -> bool:
        adm = self.units_cfg.admission
        if not adm.enabled:
            return True
        if not (board.offload or board.backend in adm.offload_backends):
            return True
        now = self.clock()
        at, cached = self._host_sample
        if cached is None or adm.sample_ttl_s <= 0 or now - at > adm.sample_ttl_s:
            try:
                cached = self.host_probe.sample()
            except Exception:
                cached = None
            self._host_sample = (now, cached)
        if cached is None:
            return bool(adm.fail_open)
        if cached.mem_available_mib < board.working_set_mib + adm.mem_floor_mib:
            return False
        if cached.load_frac > adm.cpu_load_max:
            return False
        return True

    def _victim_rank(self, board: BoardState):
        """Ordena as vitimas ociosas por **custo de despejo** (t2520 #2a).

        O defeito que isto corrige: a vitima era so' a LRU, entao um one-shot curto que
        chegava despejava a sessao longa mais antiga (um save de ~280 MB no 27B / ~1 GiB
        no 35B) mesmo quando havia na placa uma vitima que custava zero — um slot que a
        engine ja' largou ou uma sessao one-shot abaixo de `min_park_tokens`. `None` com a
        flag desligada preserva o LRU puro de antes (rollback sem trocar binario).

        t2589: alem do custo, a nota diz se o slot **pode** ser despejado agora: `None` =
        nao e' vitima (sessao em voo/imovel). Antes o `inflight` virava `(9, 0)` — um numero
        que ainda competia no `min()` e, quando todos os slots livres estavam nessa situacao,
        a admissao escolhia um deles e recusava o pedido (`victim_busy`) com slots ociosos
        ao lado. Slot cuja posse o cofre desconhece (`absent`) e' candidato: o `BoardState`
        e' a autoridade de quem esta no slot e o despejo adota essa posse.
        """
        if not self.virt.applies(board.backend, board.product):
            return None
        min_park = int(getattr(self.cfg.virtual_slots, "min_park_tokens", 0) or 0)

        def rank(slot: int) -> tuple | None:
            sid = board.slot_sessions.get(slot)
            if sid is None:
                return (0, 0)          # slot vazio/desconhecido: nada a salvar
            if self._inflight_sessions.get(sid):
                return None            # em voo: nunca
            if self._slot_owner_is_stale(board, slot, sid):
                return eviction_rank(0, empty=True)   # posse velha local: libera sem save
            rec = self.vault.get(sid)
            vrec = self.virt.get(sid)
            tokens = max(int(getattr(rec, "tokens", 0) or 0),
                         int(getattr(vrec, "tokens", 0) or 0),
                         int(board.slot_tokens.get(slot, 0) or 0))
            nbytes = int(getattr(rec, "v4_bytes", 0) or 0)
            empty = (rec is None and vrec is None
                     and int(board.slot_tokens.get(slot, 0) or 0) <= 0)
            private = bool((vrec is not None and not vrec.movable)
                           or (rec is not None and getattr(rec, "no_kv_persist", False)))
            return eviction_rank(tokens, empty=empty, min_park=min_park, nbytes=nbytes,
                                 private=private)

        return rank

    def _ctx_unreachable(self, product: str, prompt_tokens: int, max_tokens: int) -> str:
        """O setup ativo serve o produto e AINDA ASSIM nenhuma placa aceita este ctx (t2689).

        Devolve a frase da recusa (vazia = nao e' o caso). Tres condicoes, todas necessarias:

        * o produto tem placa no setup ativo (senao a espera tem sentido: e' a vez do
          `on_demand`/`gpu_windows` trocar o arranjo, e o prazo da fila e' o `wait_s`);
        * nenhuma placa aceita o pedido (`board_accepts`: produto, ctx, saude, folga de host);
        * todas as placas `available` do produto recusam POR CTX — se alguma recusa por
          outro motivo (ou nao ha' placa saudavel agora), a fila e' o caminho de sempre.
          E' isto que separa "nao cabe" de "a placa esta' subindo".

        `switching` desarma a recusa: durante uma troca o `boards` esta' no meio do caminho e
        a placa de destino (que ainda nao existe) pode aceitar o pedido.
        """
        if self.switching is not None:
            return ""
        placas = [b for b in self.boards.values() if b.product == product]
        if not placas:
            return ""
        if any(self.board_accepts(b, product, prompt_tokens, max_tokens) for b in placas):
            return ""
        vivas = [b for b in placas if b.status == BoardStatus.AVAILABLE]
        if not vivas:
            return ""
        apertadas = [b for b in vivas if b.ctx_max
                     and prompt_tokens + max_tokens > int(b.ctx_max)]
        if len(apertadas) != len(vivas):
            return ""            # ha' placa saudavel que recusa por outro motivo: fila
        maior = max(int(b.ctx_max) for b in apertadas)
        return (
            f"ctx insuficiente: pedido de {prompt_tokens + max_tokens} tokens "
            f"(prompt {prompt_tokens} + max_tokens {max_tokens}) nao cabe em nenhuma placa "
            f"do setup {getattr(self, 'setup', '?')} para {product} "
            f"(maior ctx/slot: {maior}); repetir neste setup nao resolve"
        )

    def board_accepts(self, board: BoardState, product: str, prompt_tokens: int, max_tokens: int) -> bool:
        if board.status != BoardStatus.AVAILABLE:
            return False
        if board.product != product:
            return False
        if board.ctx_max and prompt_tokens + max_tokens > board.ctx_max:
            return False
        if not self._admission_ok(board):
            return False
        return True
