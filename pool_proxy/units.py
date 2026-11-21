"""Router de unidade do parque heterogeneo — R7/ (codigo, **sem producao**).

Modelo (the project design notes §1/§3.4, fila S2):

* **unidade** = uma placa com pilha propria: `u-3090` (CUDA), `u-rx` (HIP gfx1100),
  `u-mi50` (HIP gfx906);
* **modo do parque** = conjunto fechado de *placements* que rodam juntos: `M-sep`
  (3 processos), `M-HIP` (RX+MI50 num processo HIP multi-arch), `M-RPC` (bloco AMD +
  3090 como estagio `ggml-rpc`);
* **placement** = `(produto, backend do pool, unidades que o processo ocupa, ctx, offload)`;
* **bloco** (`ParkModeCfg.block`) = as unidades dos placements ficam **exclusivas**: nada
  mais nelas ate o modo sair.

O que este modulo faz:

(a) modelo de unidades e modos de bloco com **exclusao mutua**: entrar num modo de bloco
    drena (pedidos em voo + estado de sessao) os produtos que ocupam aquelas unidades e so
    entao ativa o processo unico; voltar reativa os placements e restaura o estado drenado;
(b) **roteamento por produto**: `enter(product, ctx)` e o portao; a troca de modo do parque
    e a troca de produto na unidade compartilhada (S2, hoje o `mi50-router`) usam a mesma
    histerese por demanda (`min_mode_s`/`switch_min_dwell_s`/`busy_threshold_requests`) e
    drenam antes de trocar;
(c) **admissao por RAM/CPU** dos placements de offload (`Admission`: `MemAvailable` +
    `load1/ncpu`), fail-closed sem amostra do host;
(d) **handoff v4 entre unidades** (`plan_handoff`/`execute_handoff`): mesmo GGUF, mesmo
 contrato `state_version 4` (), unidades distintas, destino com slot livre e no
    produto ativo;
(e) `allow_backend` — o filtro que o `Pool` usa para nao oferecer backend cuja unidade esta
    com outro dono (o `Pool.unit_filter` e opcional e inerte por default).

Fronteira deliberada: **o pool nao sobe nem desce processo de engine**. Cada placa e um container
com o seu engine; `ParkOps.activate/deactivate` sao o seam e `PoolParkOps` e o adapter de
producao, que so faz *fence* de admissao (`st.drain_until`) e, em backend router, troca de
modelo pelo `ModeManager` existente. Quem carrega processo (park apply, `amd-engine`,
`prefill35-ctl`) continua fora do pool — o rollback e `resume` do fence.

Tudo inerte sem `settings.units.enabled: true` (`UnitRouter` responde como ausente).
"""
from __future__ import annotations

import asyncio
import logging
import os
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from . import state_contract
from .config import (AdmissionCfg, HandoffV4Cfg, ParkModeCfg, PlacementCfg, ProductCfg,
                     UnitCfg, UnitModePolicy, UnitsCfg)

log = logging.getLogger("pool_proxy.units")

#: TTL do fence de admissao usado por `deactivate` (o `resume` explicito libera antes).
DEACTIVATE_TTL_S = 86400.0


def units_backends(cfg: UnitsCfg) -> dict[str, set[str]]:
    """Mapa unidade -> backends do pool que usam aquela unidade (todos os modos)."""
    out: dict[str, set[str]] = {u: set() for u in cfg.units}
    for mode in cfg.modes.values():
        for p in mode.placements:
            for unit in p.units:
                out.setdefault(unit, set()).add(p.backend)
    return out



#: Page de re-checagem do portao de produto (admissao por RAM/CPU muda fora do `notify`).
GATE_POLL_S = 0.5


class UnitError(Exception):
    """Erro de unidade/modo do parque."""


class ProductUnavailable(UnitError):
    """Nao ha placement servivel para o produto dentro de `mode_switch_timeout_s`."""


class BlockUnavailable(UnitError):
    """O bloco (modo de varias unidades) nao ficou ativo."""


class DrainTimeout(UnitError):
    """Pedidos em voo nao terminaram dentro de `drain_timeout_s`."""


class HandoffRejected(UnitError):
    """O handoff v4 entre unidades nao e possivel (motivo em `str`)."""


# ---- amostra do host / admissao (c) --------------------------------------

@dataclass(frozen=True)
class HostSample:
    """Amostra minima do node: RAM disponivel e carga de CPU normalizada."""
    mem_available_mib: float
    load1: float
    ncpu: int
    at: float = 0.0

    @property
    def load_frac(self) -> float:
        return self.load1 / self.ncpu if self.ncpu > 0 else 1.0


class HostProbe:
    """Le `MemAvailable` de `/proc/meminfo` + `os.getloadavg` (o node do backend).

    Levanta `OSError` quando nao da para amostrar (host sem `/proc`, Windows na bancada):
    a admissao trata isso como **nao sei** e recusa offload (fail-closed).
    """

    def __init__(self, meminfo_path: str = "/proc/meminfo",
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.meminfo_path = meminfo_path
        self.clock = clock

    def sample(self) -> HostSample:
        with open(self.meminfo_path, encoding="ascii") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    kib = float(line.split()[1])
                    break
            else:
                raise OSError("MemAvailable ausente")
        load1 = os.getloadavg()[0]
        return HostSample(mem_available_mib=kib / 1024.0, load1=load1,
                          ncpu=os.cpu_count() or 1, at=self.clock())


class Admission:
    """Portao de admissao dos backends com offload (RAM/CPU), com amostra cacheada.

    Fail-closed: sem amostra, placement de offload nao entra (`fail_open` inverte, explicito).
    Placement residente (sem offload) nunca paga este portao.
    """

    def __init__(self, cfg: AdmissionCfg, probe: Any = None, metrics=None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.cfg = cfg
        self.probe = probe if probe is not None else HostProbe(clock=clock)
        self.metrics = metrics
        self.clock = clock
        self._last: tuple[float, HostSample | None] = (-1.0, None)

    def is_offload(self, placement: "Placement") -> bool:
        return bool(placement.offload or placement.backend in self.cfg.offload_backends)

    def sample(self, force: bool = False) -> HostSample | None:
        at, cached = self._last
        now = self.clock()
        if (not force and cached is not None and self.cfg.sample_ttl_s > 0
                and now - at <= self.cfg.sample_ttl_s):
            return cached
        try:
            sample = self.probe.sample()
        except Exception as exc:          # noqa: BLE001 - amostra ausente = nao sei
            log.debug("admissao: amostra do host indisponivel (%s)", type(exc).__name__)
            self._last = (now, None)
            return None
        self._last = (now, sample)
        return sample

    def check(self, placement: "Placement") -> tuple[bool, str]:
        """(admitido, motivo). Motivo `resident` para placement sem offload."""
        if not self.cfg.enabled:
            return True, "disabled"
        if not self.is_offload(placement):
            return True, "resident"
        ok, reason = self._check_offload(placement)
        if self.metrics is not None:
            self.metrics._safe(self.metrics.unit_admission, placement.backend,
                               "admit" if ok else "refuse", reason)
        return ok, reason

    def _check_offload(self, placement: "Placement") -> tuple[bool, str]:
        sample = self.sample()
        if sample is None:
            ok = bool(self.cfg.fail_open)
            return ok, "probe-unavailable-fail-open" if ok else "probe-unavailable"
        if sample.mem_available_mib < placement.working_set_mib + self.cfg.mem_floor_mib:
            return False, "mem"
        if sample.load_frac > self.cfg.cpu_load_max:
            return False, "cpu"
        return True, "ok"


# ---- placement / lease ---------------------------------------------------

@dataclass(frozen=True)
class Placement:
    """Um produto servido por um backend sobre um conjunto de unidades."""
    mode: str
    product: str
    backend: str
    model: str
    units: tuple[str, ...]
    block: bool
    offload: bool
    working_set_mib: float
    ctx: int

    @property
    def key(self) -> tuple[str, str, tuple[str, ...]]:
        return (self.product, self.backend, self.units)

    def as_dict(self) -> dict:
        return {"mode": self.mode, "product": self.product, "backend": self.backend,
                "model": self.model, "units": list(self.units), "block": self.block,
                "offload": self.offload, "ctx": self.ctx}


@dataclass(frozen=True)
class EndpointFacts:
    """Identidade de uma ponta do handoff, lida do engine (nunca de config)."""
    model_path: str = ""
    gguf_sha256: str = ""
    state_contract: Mapping[str, Any] | None = None
    ctx_slot: int = 0
    np: int = 1
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q4_0"


@dataclass(frozen=True)
class HandoffPlan:
    """Plano aprovado do handoff v4 entre unidades (nada foi executado ainda)."""
    product: str
    source: Placement
    target: Placement
    tokens: int
    contract: Mapping[str, Any]

    def as_dict(self) -> dict:
        return {"product": self.product, "tokens": self.tokens,
                "source": {"backend": self.source.backend, "units": list(self.source.units)},
                "target": {"backend": self.target.backend, "units": list(self.target.units)},
                "contract": {k: self.contract[k] for k in ("family", "kv_layout", "state_version")}}


class Lease:
    """Pedido admitido sobre um placement; `release` libera o dreno."""

    def __init__(self, router: "UnitRouter", placement: Placement) -> None:
        self.router = router
        self.placement = placement
        self._done = False

    @property
    def backend(self) -> str:
        return self.placement.backend

    def release(self) -> None:
        if not self._done:
            self._done = True
            self.router._release(self.placement)

    def __enter__(self) -> "Lease":
        return self

    def __exit__(self, *exc) -> None:
        self.release()


# ---- contrato de servico do parque (adapter de producao = PoolParkOps) ----

class ParkOps:
    """Interface que o router de unidade precisa do parque (implementada por `PoolParkOps`).

    Os testes de fluxo usam um duplo desta interface; a producao, o adapter abaixo.
    """

    def unit_available(self, unit: str) -> bool:            # noqa: D401 - protocolo
        raise NotImplementedError

    def backend_ready(self, backend: str) -> bool:
        raise NotImplementedError

    def running_backends(self) -> set[str]:
        raise NotImplementedError

    async def drain(self, backend: str, timeout: float) -> bool:
        raise NotImplementedError

    async def activate(self, backend: str, model: str = "") -> None:
        raise NotImplementedError

    async def deactivate(self, backend: str) -> None:
        raise NotImplementedError

    async def save_state(self, backend: str, model: str = "") -> Any:
        raise NotImplementedError

    async def restore_state(self, backend: str, state: Any, model: str = "") -> bool:
        raise NotImplementedError

    async def endpoint_facts(self, backend: str, model: str = "") -> EndpointFacts | None:
        """Identidade real da ponta (`/props` + `/slot-operations`) e SHA do GGUF."""
        raise NotImplementedError

    def free_slots(self, backend: str, model: str = "") -> int | None:
        raise NotImplementedError

    async def transfer_state(self, source: str, target: str, tokens: int,
                             model: str = "", timeout: float = 180.0) -> bool:
        raise NotImplementedError


# ---- router --------------------------------------------------------------

class UnitRouter:
    """Router de unidade: modos de bloco, produtos, admissao e handoff v4."""

    def __init__(self, cfg: UnitsCfg, ops: ParkOps, metrics=None,
                 clock: Callable[[], float] = time.monotonic, host: Any = None) -> None:
        self.cfg = cfg
        self.ops = ops
        self.metrics = metrics
        self.clock = clock
        self.policy: UnitModePolicy = cfg.policy
        self.products: dict[str, ProductCfg] = dict(cfg.products)
        self.modes: dict[str, tuple[Placement, ...]] = {
            name: tuple(self._placement(name, mode, p) for p in mode.placements)
            for name, mode in cfg.modes.items()}
        self.admission = Admission(cfg.admission, probe=host, metrics=metrics, clock=clock)
        self.mode: str | None = None
        self.switching: str | None = None
        self.broken = False
        self._mode_since = clock()
        self._last_use = clock()
        self._next_try = 0.0
        self._fails = 0
        self._unit_products: dict[str, str] = {}
        self._unit_switching: dict[str, str] = {}
        self._unit_since: dict[str, float] = {}
        self._unit_next_try: dict[str, float] = {}
        self._unit_fails: dict[str, int] = defaultdict(int)
        self._draining: set[str] = set()
        self._deactivated: set[str] = set()   # backends que ESTE router desligou
        self._inflight: dict[str, int] = defaultdict(int)
        self._saved: dict[tuple[str, str, tuple[str, ...]], Any] = {}
        self._demand: deque[list] = deque()
        self._cond = asyncio.Condition()
        self._lock = asyncio.Lock()
        self._kick = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._fail_open_logged = False
        self._set_gauge()

    # ---- construcao / consulta ------------------------------------------
    def _placement(self, mode: str, mode_cfg: ParkModeCfg, p: PlacementCfg) -> Placement:
        return Placement(mode=mode, product=p.product, backend=p.backend,
                         model=p.model or p.product, units=tuple(p.units),
                         # bloco = processo UNICO sobre varias unidades; um placement de uma
                         # unidade dentro de um modo de bloco (27B na 3090 no M-HIP) nao e bloco
                         block=bool(mode_cfg.block and len(p.units) > 1),
                         offload=bool(p.offload),
                         working_set_mib=float(p.working_set_mib), ctx=int(p.ctx))

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.enabled and self.modes)

    def _mode_placements(self, name: str | None = None) -> tuple[Placement, ...]:
        return self.modes.get(name or self.mode or "", ())

    def placements(self, mode: str | None = None) -> tuple[Placement, ...]:
        return self._mode_placements(mode)

    def shared_units(self) -> list[str]:
        return [u for u, ucfg in self.cfg.units.items() if ucfg.shared]

    def product_of(self, model: str | None) -> str | None:
        """Produto que o alias/modelo do cliente pede (vazio = primeiro produto conhecido)."""
        if not model:
            return None
        for placements in self.modes.values():
            for pl in placements:
                if pl.model == model and pl.backend != "":
                    return pl.product
        return model if model in self.products else None

    def unit_product(self, unit: str) -> str | None:
        return self._unit_products.get(unit)

    def snapshot(self) -> dict:
        return {"enabled": self.enabled, "mode": self.mode, "switching": self.switching,
                "broken": self.broken,
                "unit_products": dict(self._unit_products),
                "unit_switching": dict(self._unit_switching),
                "inflight": {b: n for b, n in self._inflight.items() if n},
                "draining": sorted(self._draining),
                "waiting": [{"product": p, "ctx": c} for _t, p, w, c in self._demand if w],
                "placements": [pl.as_dict() for pl in self._mode_placements()]}

    def _set_gauge(self) -> None:
        if self.metrics is not None:
            self.metrics._safe(self.metrics.set_unit_mode, self.mode or "", self.switching,
                               self.broken)

    # ---- demanda ---------------------------------------------------------
    def record(self, product: str, ctx: int = 0) -> list:
        ent = [self.clock(), product, True, int(ctx)]
        self._demand.append(ent)
        self._trim()
        self._kick.set()
        return ent

    def _trim(self) -> None:
        lim = self.clock() - self.policy.demand_window_s
        while self._demand and self._demand[0][0] < lim:
            self._demand.popleft()

    def _waiting(self, predicate) -> list[float]:
        return [t for t, prod, waiting, ctx in self._demand if waiting and predicate(prod, ctx)]

    # ---- disponibilidade -------------------------------------------------
    def _units_up(self, units: tuple[str, ...] | list[str]) -> bool:
        return all(bool(self.ops.unit_available(u)) for u in units)

    def _shared_ok(self, pl: Placement) -> bool:
        if pl.block:
            return True
        for unit in pl.units:
            ucfg: UnitCfg | None = self.cfg.units.get(unit)
            if ucfg is None or not ucfg.shared:
                continue
            if self._unit_switching.get(unit) is not None:
                return False
            if self._unit_products.get(unit) != pl.product:
                return False
        return True

    def structural_ready(self, pl: Placement, ctx: int = 0) -> bool:
        """Elegivel agora por *estrutura* (modo ativo, unidade, produto ativo, backend).

        Nao olha dreno/troca em curso nem admissao: e o criterio do filtro do `Pool`
        (`allow_backend`), que nao pode sumir com o backend enquanto a troca acontece (o
        portao segura) nem trocar de destino por causa de RAM/CPU (isso e espera/503).
        """
        if self.mode is None or pl.mode != self.mode:
            return False
        if not self._units_up(pl.units):
            return False
        if not self._shared_ok(pl):
            return False
        if ctx and pl.ctx and pl.ctx < ctx:
            return False
        return self.ops.backend_ready(pl.backend)

    def ready(self, pl: Placement, ctx: int = 0) -> bool:
        """Elegivel para um pedido **agora**: estrutura + admissao + sem dreno/troca."""
        if self.switching is not None or pl.backend in self._draining:
            return False
        if not self.structural_ready(pl, ctx):
            return False
        ok, _why = self.admission.check(pl)
        return ok

    def allow_backend(self, backend: str) -> bool:
        """Filtro do `Pool`: False = nao oferecer este backend (unidade com outro dono)."""
        if not self.enabled:
            return True
        if self.mode is None:
            if not self._fail_open_logged:
                self._fail_open_logged = True
                log.warning("units: sem modo sincronizado; filtro de unidade inerte ate o primeiro sync")
            return True
        return any(self.structural_ready(pl) for pl in self._mode_placements()
                   if pl.backend == backend)

    def pick(self, product: str, ctx: int = 0) -> Placement | None:
        """Melhor placement pronto para o produto (respeita `products.<p>.prefer`)."""
        prefer = list(self.products.get(product).prefer) if product in self.products else []
        cands = [pl for pl in self._mode_placements()
                 if pl.product == product and self.ready(pl, ctx)]
        if not cands:
            return None

        def rank(pl: Placement) -> tuple:
            order = [prefer.index(u) for u in pl.units if u in prefer]
            return (min(order) if order else len(prefer), pl.block)

        return min(cands, key=rank)

    def placements_for(self, product: str, ctx: int = 0) -> list[Placement]:
        return [pl for pl in self._mode_placements() if pl.product == product and self.ready(pl, ctx)]

    # ---- sincronizacao ---------------------------------------------------
    def sync(self, running: set[str] | None = None) -> str | None:
        """Alinha o modo ao que ja esta de pe (somente leitura: nao ativa nada)."""
        if not self.enabled:
            self.mode = None
            self._set_gauge()
            return None
        running = set(running if running is not None else self.ops.running_backends())
        best, score = None, -1
        for name, placements in self.modes.items():
            active = {pl.backend for pl in placements if pl.backend in running}
            if len(active) > score:
                best, score = name, len(active)
        self.mode = best if score > 0 else self.cfg.default_mode
        self._mode_since = self._last_use = self.clock()
        self.broken = False
        self._unit_products = {}
        seen: dict[str, list[str]] = {}
        for pl in self._mode_placements():
            if pl.backend in running:
                for unit in pl.units:
                    seen.setdefault(unit, []).append(pl.product)
        for unit, prods in seen.items():
            self._unit_products[unit] = self._active_product(unit, prods) or prods[0]
        self._fill_unit_products()
        self._set_gauge()
        log.info("units: modo %s (de pe: %s)", self.mode, sorted(running) or "nada")
        return self.mode

    def _active_product(self, unit: str, candidates: list[str]) -> str | None:
        """Produto realmente ativo na unidade, se o adapter souber (router: modo carregado)."""
        probe = getattr(self.ops, "active_product", None)
        if probe is None:
            return None
        try:
            product = probe(unit, candidates)
        except Exception:          # noqa: BLE001 - dica opcional, nunca gate
            return None
        return product if product in candidates else None

    def _fill_unit_products(self) -> None:
        """Unidade compartilhada sem produto observado: primeiro produto do modo."""
        for unit, ucfg in self.cfg.units.items():
            if not ucfg.shared or unit in self._unit_products:
                continue
            products = [pl.product for pl in self._mode_placements() if unit in pl.units]
            if products:
                self._unit_products[unit] = products[0]

    async def recover(self) -> bool:
        """Recuperacao: realinha ao que esta de pe e reativa os placements possiveis."""
        self.sync()
        self.broken = False
        self._set_gauge()
        self._deactivated |= {pl.backend for pl in self._mode_placements()}
        await self._reactivate()
        await self._notify()
        return True

    # ---- portao de produto ----------------------------------------------
    async def enter(self, product: str, ctx: int = 0, timeout: float | None = None) -> Lease | None:
        """Registra demanda e espera (ate `mode_switch_timeout_s`) um placement do produto.

        `None` quando o router de unidade esta desligado: o chamador segue o caminho de hoje.
        """
        if not self.enabled:
            return None
        ent = self.record(product, ctx)
        deadline = self.clock() + (self.cfg.mode_switch_timeout_s if timeout is None else timeout)
        try:
            async with self._cond:
                while True:
                    pl = self.pick(product, ctx)
                    if pl is not None:
                        self._inflight[pl.backend] += 1
                        self._last_use = self.clock()
                        return Lease(self, pl)
                    left = deadline - self.clock()
                    if left <= 0:
                        raise ProductUnavailable(
                            f"{product}: sem placement servivel em {self.mode!r} "
                            f"({self._blocked_units_hint(product)})")
                    try:
                        # re-checa a cada 0,5 s: admissao por RAM/CPU e unidade que volta
                        # mudam fora desta condicao (o `notify` nao cobre a amostra do host)
                        await asyncio.wait_for(self._cond.wait(), min(left, GATE_POLL_S))
                    except asyncio.TimeoutError:
                        pass
        finally:
            ent[2] = False

    def _blocked_units_hint(self, product: str) -> str:
        cands = [pl for pl in self._mode_placements() if pl.product == product]
        if not cands:
            return "produto fora do modo"
        for pl in cands:
            ok, why = self.admission.check(pl)
            if not ok:
                return f"{pl.backend}: admissao {why}"
        return ", ".join(f"{u}={'up' if self.ops.unit_available(u) else 'down'}"
                         for pl in cands for u in pl.units)

    def _release(self, placement: Placement) -> None:
        self._inflight[placement.backend] = max(0, self._inflight[placement.backend] - 1)
        self._last_use = self.clock()
        try:
            asyncio.get_running_loop().create_task(self._notify())
        except RuntimeError:      # fora de loop (teste sincrono)
            pass

    async def _notify(self) -> None:
        async with self._cond:
            self._cond.notify_all()

    # ---- decisao ---------------------------------------------------------
    def _serves(self, mode: str, product: str, ctx: int, unit: str | None = None) -> bool:
        return any(pl.product == product and (not ctx or not pl.ctx or pl.ctx >= ctx)
                   and (unit is None or unit in pl.units)
                   for pl in self.modes.get(mode, ()))

    def decide_mode(self) -> str | None:
        """Modo alvo do parque: demanda que o modo atual nao serve, ou bloco ocioso."""
        if not self.enabled or self.mode is None or self.switching is not None or self.broken:
            return None
        now = self.clock()
        if now < self._next_try or now - self._mode_since < self.cfg.mode_min_s:
            return None
        self._trim()
        best: tuple[int, float, str] | None = None
        for name in self.modes:
            if name == self.mode:
                continue
            ts = self._waiting(lambda prod, ctx, name=name: (
                not self._serves(self.mode, prod, ctx) and self._serves(name, prod, ctx)))
            if len(ts) < max(1, self.policy.switch_min_requests):
                continue
            if now - ts[0] < self.cfg.mode_dwell_s:
                continue
            if best is None or (len(ts), -ts[0]) > (best[0], -best[1]):
                best = (len(ts), ts[0], name)
        if best is not None:
            return best[2]
        return self._idle_return(now)

    def _idle_return(self, now: float) -> str | None:
        """Modo de bloco ocioso volta ao default (e o que devolve M-HIP -> M-sep)."""
        mode_cfg = self.cfg.modes.get(self.mode or "")
        if mode_cfg is None or not mode_cfg.block or self.cfg.default_mode == self.mode:
            return None
        if self.cfg.default_mode not in self.modes:
            return None
        if now - max(self._last_use, self._mode_since) < self.policy.demand_window_s:
            return None
        if any(w for _t, _p, w, _c in self._demand) or sum(self._inflight.values()) > 0:
            return None
        return self.cfg.default_mode

    def decide_unit_product(self, unit: str) -> str | None:
        """Troca de produto na unidade compartilhada (S2): histerese por demanda + unidade ociosa."""
        ucfg = self.cfg.units.get(unit)
        if not self.enabled or ucfg is None or not ucfg.shared:
            return None
        if self.mode is None or self.switching is not None or unit in self._unit_switching:
            return None
        now, pol = self.clock(), self.policy
        if now < self._unit_next_try.get(unit, 0.0):
            return None
        if now - self._unit_since.get(unit, self._mode_since) < pol.min_mode_s:
            return None
        self._trim()
        current = self._unit_products.get(unit)
        options = {pl.product for pl in self._mode_placements() if unit in pl.units}
        best: tuple[int, float, str] | None = None
        for product in options:
            if product == current:
                continue
            ts = self._waiting(lambda prod, ctx, product=product: (
                prod == product and self._serves(self.mode, product, ctx, unit)))
            if len(ts) < max(1, pol.switch_min_requests):
                continue
            if now - ts[0] < pol.switch_min_dwell_s:
                continue
            if best is None or (len(ts), -ts[0]) > (best[0], -best[1]):
                best = (len(ts), ts[0], product)
        if best is None:
            return None
        cur_inflight = sum(self._inflight[pl.backend] for pl in self._mode_placements()
                           if unit in pl.units and pl.product == current)
        cur_n = sum(1 for _t, prod, _w, _c in self._demand if prod == current)
        if cur_inflight > 0 and cur_n >= pol.busy_threshold_requests:
            return None
        return best[2]

    # ---- dreno / sessoes -------------------------------------------------
    async def _wait_inflight(self, backends: list[str], deadline: float) -> None:
        async with self._cond:
            while any(self._inflight.get(b, 0) > 0 for b in backends):
                left = deadline - self.clock()
                if left <= 0:
                    raise DrainTimeout("pedidos em voo: " + ", ".join(
                        f"{b}={self._inflight.get(b, 0)}" for b in backends if self._inflight.get(b)))
                try:
                    await asyncio.wait_for(self._cond.wait(), min(1.0, left))
                except asyncio.TimeoutError:
                    pass

    async def _deactivate(self, backend: str) -> None:
        await self.ops.deactivate(backend)
        self._deactivated.add(backend)

    async def _activate(self, pl: Placement) -> None:
        await self.ops.activate(pl.backend, pl.model)
        self._deactivated.discard(pl.backend)

    async def _reactivate(self) -> None:
        """Unidade que volta: religa o que ESTE router desligou (drain do operador fica)."""
        for pl in self._mode_placements():
            if pl.backend not in self._deactivated or self.switching is not None:
                continue
            if (pl.backend in self._draining or not self._units_up(pl.units)
                    or not self._shared_ok(pl)):
                continue
            try:
                await self._activate(pl)
            except Exception as exc:      # noqa: BLE001 - uma unidade nao derruba as outras
                log.info("units: reativacao de %s ainda falha (%s)", pl.backend,
                         type(exc).__name__)
                continue
            log.info("units: %s/%s reativado (unidade voltou)", pl.backend, pl.product)

    async def _drain_all(self, backends: list[str], timeout: float) -> None:
        """Espera os pedidos em voo (leases) e o dreno do backend (adapter)."""
        deadline = self.clock() + timeout
        unique = sorted(set(backends))
        await self._wait_inflight(unique, deadline)
        for backend in unique:
            left = deadline - self.clock()
            if left <= 0:
                raise DrainTimeout(f"{backend}: sem tempo para drenar")
            if not await self.ops.drain(backend, left):
                raise DrainTimeout(f"{backend}: dreno nao terminou em {timeout:.0f}s")

    async def _save_sessions(self, placements: tuple[Placement, ...] | list[Placement]) -> None:
        for pl in placements:
            try:
                handle = await self.ops.save_state(pl.backend, pl.model)
            except Exception as exc:      # noqa: BLE001 - perder estado e pior que falhar o save?
                log.warning("units: save de sessao %s falhou (%s)", pl.backend, type(exc).__name__)
                continue
            if handle is not None:
                self._saved[pl.key] = handle
                if self.metrics is not None:
                    self.metrics._safe(self.metrics.unit_state, pl.backend, "save", "ok")
            elif self.metrics is not None:
                self.metrics._safe(self.metrics.unit_state, pl.backend, "save", "empty")

    async def _restore_sessions(self, placements: tuple[Placement, ...] | list[Placement]) -> None:
        for pl in placements:
            handle = self._saved.pop(pl.key, None)
            if handle is None:
                continue
            try:
                ok = await self.ops.restore_state(pl.backend, handle, pl.model)
            except Exception as exc:      # noqa: BLE001
                log.warning("units: restore de sessao %s falhou (%s)", pl.backend, type(exc).__name__)
                ok = False
            if self.metrics is not None:
                self.metrics._safe(self.metrics.unit_state, pl.backend, "restore",
                                   "ok" if ok else "error")
            if not ok:
                log.info("units: estado drenado de %s nao foi restaurado; prefill normal", pl.backend)

    # ---- troca de produto na unidade compartilhada ------------------------
    async def swap_unit_product(self, unit: str, product: str, reason: str = "demand") -> bool:
        """Troca o produto da unidade compartilhada: drena, salva, troca, restaura."""
        if not self.enabled or self.mode is None:
            return False
        async with self._lock:
            if self.switching is not None or unit in self._unit_switching:
                return False
            old = [pl for pl in self._mode_placements() if unit in pl.units and pl.product != product]
            new = [pl for pl in self._mode_placements() if unit in pl.units and pl.product == product]
            if not old or not new:
                return False
            previous = self._unit_products.get(unit)
            self._unit_switching[unit] = product
            await self._notify()
            t0 = self.clock()
            log.info("units: %s troca produto %s -> %s (%s)", unit, previous, product, reason)
            try:
                await self._drain_all([pl.backend for pl in old], self.policy.drain_timeout_s)
                await self._save_sessions(old)
                self._draining.update(pl.backend for pl in old)
                await self._notify()
                try:
                    for pl in old:
                        await self._deactivate(pl.backend)
                    for pl in new:
                        if not self._units_up(pl.units):
                            continue
                        await self._activate(pl)
                finally:
                    self._draining.difference_update(pl.backend for pl in old)
                dead = [pl.backend for pl in new
                        if self._units_up(pl.units) and not self.ops.backend_ready(pl.backend)]
                if dead:
                    raise BlockUnavailable(f"{unit}: {product} nao ficou servivel em {dead}")
            except asyncio.CancelledError:
                self._unit_next_try[unit] = self.clock() + self.policy.fail_backoff_s
                await self._rollback_unit(unit, old, new, previous, t0)
                raise
            except Exception as exc:          # noqa: BLE001 - adapter quebrado nao trava o parque
                self._unit_fails[unit] += 1
                self._unit_next_try[unit] = self.clock() + self.policy.fail_backoff_s * 2 ** min(
                    self._unit_fails[unit] - 1, 6)
                log.error("units: troca de %s para %s falhou (%s: %s); voltando", unit, product,
                          type(exc).__name__, exc)
                await self._rollback_unit(unit, old, new, previous, t0)
                if self.metrics is not None:
                    self.metrics._safe(self.metrics.unit_switch, previous or "", product, "failed",
                                       self.clock() - t0)
                return False
            finally:
                self._unit_switching.pop(unit, None)
            self._unit_products[unit] = product
            self._unit_since[unit] = self.clock()
            self._unit_fails[unit] = 0
            await self._restore_sessions(new)
            if self.metrics is not None:
                self.metrics._safe(self.metrics.unit_switch, previous or "", product, "ok",
                                   self.clock() - t0)
            self._set_gauge()
            await self._notify()
            return True

    async def _rollback_unit(self, unit: str, old: list[Placement], new: list[Placement],
                             previous: str | None, t0: float) -> None:
        """Reativa o produto anterior da unidade e restaura o que foi salvo."""
        try:
            for pl in new:
                await self._deactivate(pl.backend)
            for pl in old:
                if self._units_up(pl.units):
                    await self._activate(pl)
        except Exception as exc:          # noqa: BLE001
            log.error("units: rollback de %s falhou (%s)", unit, exc)
            self.broken = True
        if previous is not None:
            self._unit_products[unit] = previous
        await self._restore_sessions(old)
        await self._notify()

    # ---- troca de modo do parque (blocos) --------------------------------
    async def switch_mode(self, target: str, reason: str = "manual") -> bool:
        """Entra no modo `target`: drena as unidades que mudam de dono e ativa o bloco."""
        if not self.enabled or self.mode is None:
            return False
        async with self._lock:
            if self.switching is not None or target not in self.modes or target == self.mode:
                return False
            frm = self.mode
            old, new = self._mode_placements(frm), self._mode_placements(target)
            kept = {pl.key for pl in new}
            old_keys = {pl.key for pl in old}
            stop = [pl for pl in old if pl.key not in kept]
            start = [pl for pl in new if pl.key not in old_keys]
            self.switching = target
            await self._notify()
            t0 = self.clock()
            activated: list[Placement] = []
            log.info("units: modo %s -> %s (%s); drenar %s", frm, target, reason,
                     sorted({pl.backend for pl in stop}) or "nada")
            try:
                try:
                    await self._drain_all([pl.backend for pl in stop], self.cfg.drain_timeout_s)
                except DrainTimeout as exc:
                    self._fail_mode(frm, target, "drain", t0, exc)
                    self.switching = None
                    await self._notify()
                    return False
                await self._save_sessions(stop)
                self._draining.update(pl.backend for pl in stop)
                await self._notify()
                try:
                    for pl in stop:
                        await self._deactivate(pl.backend)
                    for pl in start:
                        if not self._units_up(pl.units):
                            # unidade ausente: o modo sobe com o que existe (isola a falta)
                            log.warning("units: %s sem unidade %s; placement %s/%s fica fora",
                                        target, ",".join(u for u in pl.units
                                                         if not self.ops.unit_available(u)),
                                        pl.backend, pl.product)
                            continue
                        await self._activate(pl)
                        activated.append(pl)
                finally:
                    self._draining.difference_update(pl.backend for pl in stop)
                dead = [pl.backend for pl in activated if not self.ops.backend_ready(pl.backend)]
                if dead:
                    raise BlockUnavailable(f"{target}: backends nao ficaram serviveis: {dead}")
            except asyncio.CancelledError:
                self.switching = None
                await self._notify()
                raise
            except Exception as exc:          # noqa: BLE001 - adapter quebrado nao trava o modo
                self._fail_mode(frm, target, "activate", t0, exc)
                await self._rollback_mode(frm, target, stop, activated)
                return False
            dt = self.clock() - t0
            self._next_try, self._fails = self.clock(), 0
            self._unit_products = {}
            running = set(self.ops.running_backends()) | {pl.backend for pl in activated}
            for pl in self._mode_placements(target):
                if pl.backend in running:
                    for unit in pl.units:
                        self._unit_products.setdefault(unit, pl.product)
            for unit, prods in {u: [pl.product for pl in self._mode_placements(target)
                                    if u in pl.units and pl.backend in running]
                                for u in self.cfg.units}.items():
                if prods and unit in self._unit_products:
                    self._unit_products[unit] = self._active_product(unit, prods) or \
                        self._unit_products[unit]
            for unit, ucfg in self.cfg.units.items():
                if ucfg.shared and unit not in self._unit_products:
                    prods = [pl.product for pl in self._mode_placements(target) if unit in pl.units]
                    if prods:
                        self._unit_products[unit] = prods[0]
            # restaura o estado drenado ANTES de publicar o modo (o portao segue fechado)
            await self._restore_sessions(self._mode_placements(target))
            self.mode = target
            self._mode_since = self._last_use = self.clock()
            self.switching = None
            if self.metrics is not None:
                self.metrics._safe(self.metrics.unit_switch, frm, target, "ok", dt)
            self._set_gauge()
            await self._notify()
            return True

    def _fail_mode(self, frm: str, to: str, step: str, t0: float, exc: Exception) -> None:
        self._fails += 1
        self._next_try = self.clock() + self.cfg.mode_fail_backoff_s * 2 ** min(self._fails - 1, 6)
        log.error("units: troca %s -> %s falhou (%s: %s); demanda nova exigida",
                  frm, to, step, exc)
        if self.metrics is not None:
            self.metrics._safe(self.metrics.unit_switch, frm, to, "failed", self.clock() - t0)
            self.metrics._safe(self.metrics.unit_switch_fail, to, step)

    async def _rollback_mode(self, frm: str, to: str, stop: list[Placement],
                             activated: list[Placement]) -> None:
        try:
            for pl in activated:
                await self._deactivate(pl.backend)
            for pl in stop:
                if self._units_up(pl.units):
                    await self._activate(pl)
        except Exception as exc:          # noqa: BLE001
            log.error("units: rollback do modo %s falhou (%s)", frm, exc)
            self.broken = True
        await self._restore_sessions(stop)
        self.mode = frm
        self.switching = None
        if self.metrics is not None:
            self.metrics._safe(self.metrics.unit_switch, frm, to, "rolled_back", 0.0)
        self._set_gauge()
        await self._notify()

    # ---- ciclo de vida ---------------------------------------------------
    def start(self) -> None:
        if not self.enabled or self._task is not None:
            return
        self._task = asyncio.get_running_loop().create_task(self._run())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None

    async def _run(self) -> None:
        while True:
            try:
                await asyncio.wait_for(self._kick.wait(), self.cfg.eval_interval_s)
            except asyncio.TimeoutError:
                pass
            self._kick.clear()
            try:
                await self.step()
            except Exception:             # noqa: BLE001 - worker nunca morre
                log.exception("units: ciclo de decisao")

    async def step(self) -> str | bool | None:
        """Ciclo de decisao: modo de bloco, produto da unidade compartilhada, reativacao."""
        if not self.enabled:
            return None
        target = self.decide_mode()
        if target:
            return await self.switch_mode(target, "demand")
        for unit in self.shared_units():
            product = self.decide_unit_product(unit)
            if product:
                return await self.swap_unit_product(unit, product, "demand")
        if self._deactivated:
            await self._reactivate()
        return None

    # ---- handoff v4 entre unidades (d) -----------------------------------
    def required_contract(self) -> dict:
        h: HandoffV4Cfg = self.cfg.handoff
        return {"contract": f"{h.family}/{h.kv_layout}", "family": h.family,
                "kv_layout": h.kv_layout, "state_version": int(h.state_version),
                "read_versions": [int(h.state_version)],
                "write_versions": [int(h.state_version)]}

    @staticmethod
    def _contract_core(contract: Mapping[str, Any]) -> dict:
        """Campos de compatibilidade do estado; `contract` (revisao) e so auditoria."""
        c = state_contract.normalize(contract)
        return {"family": c["family"], "kv_layout": c["kv_layout"],
                "state_version": c["state_version"],
                "read_versions": c["read_versions"], "write_versions": c["write_versions"]}

    async def plan_handoff(self, product: str, tokens: int, source_unit: str | None = None,
                           target_unit: str | None = None, ctx: int = 0) -> HandoffPlan:
        """Aprova (ou rejeita) o handoff v4 de `product` entre duas unidades.

        Regras (design §1.2/§3.4): mesmo GGUF (SHA256), contrato v4 identico nas duas
        pontas, **unidades distintas**, destino com slot livre no produto ativo. Unidade
        compartilhada em outro produto recusa com `unidade_em_outro_produto` (S2 suspende
        o handoff enquanto a MI50 estiver no 35B).
        """
        h: HandoffV4Cfg = self.cfg.handoff
        if not self.enabled:
            raise HandoffRejected("router de unidade desligado")
        if not h.enabled:
            raise HandoffRejected("handoff v4 desligado")
        if self.mode is None:
            raise HandoffRejected("modo do parque nao sincronizado")
        if tokens < h.min_tokens:
            raise HandoffRejected(f"prompt abaixo do minimo ({tokens} < {h.min_tokens})")
        cands = [pl for pl in self._mode_placements() if pl.product == product]
        if not cands:
            raise HandoffRejected(f"produto {product} fora do modo {self.mode}")
        sources = [pl for pl in cands if source_unit is None or source_unit in pl.units]
        targets = [pl for pl in cands if target_unit is None or target_unit in pl.units]
        source = next((pl for pl in sources if self.ready(pl, ctx)), None)
        if source is None:
            raise HandoffRejected(f"origem de {product} indisponivel")
        target = None
        occupied: list[str] = []
        for pl in targets:
            if pl.key == source.key:
                continue
            if not h.allow_same_unit and set(pl.units) & set(source.units):
                continue
            if not self._shared_ok(pl):
                occupied.extend(u for u in pl.units
                                if self.cfg.units.get(u) is not None
                                and self.cfg.units[u].shared
                                and self._unit_products.get(u) != pl.product)
                continue
            if self.ready(pl, max(ctx, tokens)):
                target = pl
                break
        if target is None:
            if occupied:
                raise HandoffRejected(f"unidade_em_outro_produto:{','.join(sorted(set(occupied)))}")
            raise HandoffRejected(f"destino de {product} indisponivel (unidade ocupada/ctx)")
        src_facts = await self.ops.endpoint_facts(source.backend, source.model)
        dst_facts = await self.ops.endpoint_facts(target.backend, target.model)
        if src_facts is None or dst_facts is None:
            raise HandoffRejected("identidade do engine indisponivel")
        if not src_facts.gguf_sha256 or src_facts.gguf_sha256 != dst_facts.gguf_sha256:
            raise HandoffRejected("GGUF SHA256 diferente")
        if src_facts.model_path != dst_facts.model_path:
            raise HandoffRejected("model_path/GGUF diferente")
        required = self._contract_core(self.required_contract())
        for side, facts in (("origem", src_facts), ("destino", dst_facts)):
            try:
                contract = self._contract_core(facts.state_contract)
            except state_contract.StateContractError as exc:
                raise HandoffRejected(f"contrato de estado {side} invalido: {exc}") from None
            if contract != required:
                raise HandoffRejected(
                    f"contrato {side} fora do v4 ({contract['family']}/v{contract['state_version']})")
            if (facts.cache_type_k, facts.cache_type_v) != (h.cache_type_k, h.cache_type_v):
                raise HandoffRejected(
                    f"cache-type {side} {facts.cache_type_k}/{facts.cache_type_v} "
                    f"!= {h.cache_type_k}/{h.cache_type_v}")
        if state_contract.select(src_facts.state_contract, dst_facts.state_contract) is None:
            raise HandoffRejected("contratos de estado incompativeis")
        capacity = dst_facts.ctx_slot or target.ctx
        if capacity and tokens + 1 > capacity:
            raise HandoffRejected(f"contexto do destino insuficiente ({tokens} > {capacity})")
        free = self.ops.free_slots(target.backend, target.model)
        if free is not None and free <= 0:
            raise HandoffRejected("destino sem slot livre")
        return HandoffPlan(product=product, source=source, target=target, tokens=int(tokens),
                           contract=state_contract.normalize(src_facts.state_contract))

    async def execute_handoff(self, plan: HandoffPlan) -> bool:
        """Executa o plano (save na origem -> restore no destino) pelo adapter do parque."""
        h = self.cfg.handoff
        ok = False
        try:
            ok = await self.ops.transfer_state(plan.source.backend, plan.target.backend,
                                               plan.tokens, plan.target.model, h.timeout_s)
        except Exception as exc:          # noqa: BLE001 - falha cai no roteamento normal
            log.warning("units: handoff %s -> %s falhou (%s)", plan.source.backend,
                        plan.target.backend, type(exc).__name__)
        if self.metrics is not None:
            self.metrics._safe(self.metrics.unit_handoff, "ok" if ok else "failed")
        if ok:
            log.info("units: handoff v4 %s -> %s, %d tokens", plan.source.backend,
                     plan.target.backend, plan.tokens)
        return ok

    async def handoff(self, product: str, tokens: int, **kw) -> bool:
        """Plano + execucao; recusa volta como `False` (nunca derruba o pedido)."""
        try:
            plan = await self.plan_handoff(product, tokens, **kw)
        except HandoffRejected as exc:
            if self.metrics is not None:
                self.metrics._safe(self.metrics.unit_handoff, "rejected")
            log.debug("units: handoff recusado: %s", exc)
            return False
        return await self.execute_handoff(plan)


# ---- adapter de producao -------------------------------------------------


class SlotStateStore:
    """Save/restore do KV residente de UM backend pelos slot-operations do pool.

    Mesmo caminho do `handoff.py`/`modes.py`: `ColdHandoff.req` resolve o cliente do
    backend (router ou engine direta), cria a operacao com `op_id`, valida o envelope
    terminal e so publica o sucesso no `publish`. O filename `unit-*.bin` cai no diretorio
    de slots que a config ja monta (`settings.handoff_target_dir`).
    """

    def __init__(self, app, min_tokens: int = 256) -> None:
        self.app = app
        self.min_tokens = min_tokens

    @staticmethod
    def _pending(st) -> bool:
        return st is None or st.operation_blocked or st.dirty_fenced

    async def _slots(self, st, model: str) -> list[dict]:
        slots = await self.app.cold_handoff.req(st, "GET", "/slots", slot_model=model or None)
        return slots if isinstance(slots, list) else []

    async def save(self, backend: str, model: str = "") -> dict | None:
        st = self.app.pool.states.get(backend)
        if self._pending(st):
            return None
        try:
            slots = await self._slots(st, model)
        except Exception as exc:      # noqa: BLE001 - sem /slots nao ha estado a salvar
            log.info("units: /slots de %s indisponivel (%s); sem save", backend,
                     type(exc).__name__)
            return None
        best = None
        for s in slots:
            if not isinstance(s, dict) or s.get("is_processing"):
                continue
            n = max(int(s.get("n_prompt_tokens") or 0), int(s.get("n_cached_tokens") or 0))
            if n < self.min_tokens:
                continue
            if best is None or n > best[1]:
                best = (int(s["id"]), n)
        if best is None:
            return None
        slot, tokens = best
        filename = f"unit-{backend}-{slot}-{os.urandom(6).hex()}.bin"
        published: dict = {}

        def publish(envelope) -> None:
            if envelope.get("status") == "completed":
                published["ok"] = True

        try:
            await self.app.cold_handoff.req(
                st, "POST", f"/slots/{slot}?action=save", {"filename": filename},
                publish=publish, slot_model=model or None,
                metadata={"kind": "unit", "backend": backend, "slot": slot,
                          "filename": filename, "model": model})
        except Exception as exc:      # noqa: BLE001 - save recusado nao vira erro do pedido
            log.warning("units: save de %s recusado (%s)", backend, type(exc).__name__)
            return None
        if not published.get("ok"):
            return None
        return {"backend": backend, "slot": slot, "filename": filename, "tokens": tokens,
                "model": model}

    async def restore(self, backend: str, state: Any, model: str = "") -> bool:
        if not isinstance(state, dict) or not state.get("filename"):
            return False
        st = self.app.pool.states.get(backend)
        if st is None:
            return False
        published: dict = {}

        def publish(envelope) -> None:
            if envelope.get("status") == "completed":
                published["ok"] = True

        try:
            await self.app.cold_handoff.req(
                st, "POST", f"/slots/{int(state['slot'])}?action=restore",
                {"filename": state["filename"]}, publish=publish,
                slot_model=state.get("model") or model or None,
                metadata={"kind": "unit", "backend": backend, "slot": int(state["slot"]),
                          "filename": state["filename"]})
        except Exception as exc:      # noqa: BLE001
            log.warning("units: restore de %s falhou (%s)", backend, type(exc).__name__)
            return False
        return bool(published.get("ok"))


class PoolParkOps(ParkOps):
    """Adapter do router de unidade para o `App` do pool (producao, sem deploy obrigatorio).

    * `unit_available`: sonda injetada (`unit_probe`) ou presenca declarada, senao "algum
      backend saudavel da unidade". A falta real de uma placa continua derrubando so o
      backend dela no health check: e o que isola a unidade ausente;
    * `activate`/`deactivate`: **fence de admissao** (`st.drain_until`) — o processo e do
      park/`amd-engine`; em backend router a ativacao garante o modelo do placement pelo
      `ModeManager` que ja existe (mesmo hot swap do `mi50-router`);
    * `save_state`/`restore_state`: `SlotStateStore` (slot-operations do pool);
    * `transfer_state`: o handoff v4 precisa de runner (`handoff_runner`), que nesta entrega
      e o `ColdHandoff` ligado pelo chamador; sem ele o handoff e recusado (nunca inventa
 transporte). Ver plano de rollout do.
    """

    def __init__(self, app, cfg: UnitsCfg | None = None,
                 unit_probe: Callable[[str], bool] | None = None,
                 store: SlotStateStore | None = None,
                 backends_by_unit: Mapping[str, set[str]] | None = None,
                 handoff_runner: Callable[..., Any] | None = None) -> None:
        self.app = app
        self.unit_probe = unit_probe
        self.store = store if store is not None else SlotStateStore(app)
        self.handoff_runner = handoff_runner
        self._present: dict[str, bool] = {}
        self._fence: dict[str, float] = {}        # drain_until anterior ao nosso fence
        self._fence_value: dict[str, float] = {}  # valor do NOSSO fence
        self._model_products: dict[tuple[str, str], str] = {}
        if cfg is not None:
            backends_by_unit = backends_by_unit or units_backends(cfg)
            self._model_products = {(p.backend, p.model or p.product): p.product
                                    for mode in cfg.modes.values() for p in mode.placements}
        self._units_backends = {k: set(v) for k, v in (backends_by_unit or {}).items()}

    def active_product(self, unit: str, candidates: list[str]) -> str | None:
        """Produto carregado na unidade (dica do adapter: o modo do router manda no swap)."""
        for backend in sorted(self._units_backends.get(unit, ())):
            manager = self.app.modes.get(backend)
            if manager is not None and manager.mode:
                for model in manager.modes.get(manager.mode, ()):
                    product = self._model_products.get((backend, model))
                    if product in candidates:
                        return product
        for backend in sorted(self._units_backends.get(unit, ())):
            products = {p for (b, _m), p in self._model_products.items() if b == backend}
            if len(products) == 1 and next(iter(products)) in candidates:
                return next(iter(products))
        return None

    # -- presenca ------------------------------------------------------
    def declare_unit(self, unit: str, present: bool) -> None:
        """Presenca declarada (operador/sonda de container): ausente nao derruba as outras."""
        self._present[unit] = bool(present)
        log.info("units: unidade %s declarada %s", unit, "presente" if present else "ausente")

    def unit_available(self, unit: str) -> bool:
        if self.unit_probe is not None:
            try:
                return bool(self.unit_probe(unit))
            except Exception:         # noqa: BLE001 - sonda quebrada = nao sei
                return True
        if unit in self._present:
            return self._present[unit]
        backends = self._units_backends.get(unit) or set()
        if not backends:
            return True               # unidade sem backend mapeado: nao e este router que decide
        return any(bool(self.app.pool.states[b].healthy) for b in backends
                   if b in self.app.pool.states)

    def backend_ready(self, backend: str) -> bool:
        st = self.app.pool.states.get(backend)
        if st is None:
            return False
        return bool(st.healthy and not st.paused and not st.operation_blocked)

    def running_backends(self) -> set[str]:
        return {name for name, st in self.app.pool.states.items()
                if st.healthy and not st.paused}

    # -- dreno / ativacao ----------------------------------------------
    async def drain(self, backend: str, timeout: float) -> bool:
        st = self.app.pool.states.get(backend)
        if st is None:
            return False
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            if st.inflight == 0 and st.queued == 0 and not st.handoff_busy:
                return True
            if time.monotonic() >= deadline:
                return False
            await asyncio.sleep(0.1)

    async def activate(self, backend: str, model: str = "") -> None:
        st = self.app.pool.states.get(backend)
        if st is None:
            raise UnitError(f"backend {backend} inexistente")
        if backend in self._fence:
            previous = self._fence.pop(backend)
            ours = self._fence_value.pop(backend, None)
            if ours is None or abs(st.drain_until - ours) <= 1.0:
                st.drain_until = previous   # ninguem mexeu: devolve o valor anterior
            # se o operador drenou durante o nosso fence, o drain dele vale
        manager = self.app.modes.get(backend)
        if manager is not None and model:
            target = manager.mode_for(model)
            if target and manager.mode != target:
                if not await manager.switch(target, "unit-router"):
                    raise BlockUnavailable(f"{backend}: modelo {model} nao carregou")

    async def deactivate(self, backend: str) -> None:
        st = self.app.pool.states.get(backend)
        if st is None:
            return
        self._fence.setdefault(backend, st.drain_until)
        fence = time.monotonic() + DEACTIVATE_TTL_S
        self._fence_value[backend] = fence
        st.drain_until = fence

    # -- estado de sessao ----------------------------------------------
    async def save_state(self, backend: str, model: str = "") -> Any:
        return await self.store.save(backend, model)

    async def restore_state(self, backend: str, state: Any, model: str = "") -> bool:
        return await self.store.restore(backend, state, model)

    # -- identidade e capacidade ---------------------------------------
    async def endpoint_facts(self, backend: str, model: str = "") -> EndpointFacts | None:
        """`/props` + `/slot-operations` autenticados (`state_contract.discover`) + SHA do GGUF."""
        return await endpoint_facts(self.app, backend, model)

    def free_slots(self, backend: str, model: str = "") -> int | None:
        st = self.app.pool.states.get(backend)
        if st is None:
            return None
        return max(0, st.cfg.np - st.inflight)

    async def transfer_state(self, source: str, target: str, tokens: int,
                             model: str = "", timeout: float = 180.0) -> bool:
        if self.handoff_runner is None:
            log.info("units: sem runner de handoff; %s -> %s recusado", source, target)
            return False
        return bool(await self.handoff_runner(source, target, tokens, model, timeout))


async def endpoint_facts(app, backend: str, model: str = "") -> EndpointFacts | None:
    """Identidade de uma ponta para o handoff: nunca vem da config, sempre do engine.

    `state_contract.discover` exige a epoch autenticada do filho (o mesmo gate do
    `modes.py`); sem ela a identidade e `None` e o handoff e recusado.
    """
    st = app.pool.states.get(backend)
    if st is None:
        return None
    cfg = st.cfg
    if not cfg.handoff_gguf_path or not cfg.handoff_model_path:
        return None
    try:
        if cfg.router:
            manager = app.modes.get(backend)
            if manager is None or not model:
                return None
            request = manager.ctl.slotop_request(model)
            client = manager.ctl.slot_operations_for(model)
        else:
            client = app.cold_handoff.operations_for(st)

            async def request(method, path, body=None, _st=st):
                return await app.cold_handoff.req(_st, method, path, body)

        state = await state_contract.discover(request, client)
        sha = await asyncio.to_thread(app.cold_handoff.digest, cfg.handoff_gguf_path)
    except Exception as exc:          # noqa: BLE001 - sem identidade nao ha handoff
        log.info("units: identidade de %s indisponivel (%s)", backend, type(exc).__name__)
        return None
    return EndpointFacts(
        model_path=cfg.handoff_model_path, gguf_sha256=sha,
        state_contract=state["state_contract"],
        ctx_slot=cfg.ctx_max or cfg.kv_unified_ctx, np=max(1, cfg.np),
        cache_type_k=cfg.handoff_preset.get("cache-type-k") or "q8_0",
        cache_type_v=cfg.handoff_preset.get("cache-type-v") or "q4_0")
