"""Router de unidade do parque heterogeneo — R7/t2098 (codigo, **sem producao**).

Modelo (ai_docs/design/heterogeneo-20261120.md §1/§3.4, fila S2):

* **unidade** = uma placa com pilha propria: `u-3090` (CUDA), `u-rx` (HIP gfx1100),
  `u-backend-e` (HIP gfx906);
* **modo do parque** = conjunto fechado de *placements* que rodam juntos: `M-sep`
  (3 processos), `M-HIP` (RX+backend-e num processo HIP multi-arch), `M-RPC` (bloco AMD +
  3090 como estagio `ggml-rpc`);
* **placement** = `(produto, backend do pool, unidades que o processo ocupa, ctx, offload)`;
* **bloco** (`ParkModeCfg.block`) = as unidades dos placements ficam **exclusivas**: nada
  mais nelas ate o modo sair.

O que este modulo faz:

(a) modelo de unidades e modos de bloco com **exclusao mutua**: entrar num modo de bloco
    drena (pedidos em voo + estado de sessao) os produtos que ocupam aquelas unidades e so
    entao ativa o processo unico; voltar reativa os placements e restaura o estado drenado;
(b) **roteamento por produto**: `enter(product, ctx)` e o portao; a troca de modo do parque
    e a troca de produto na unidade compartilhada (S2, hoje o `backend-u`) usam a mesma
    histerese por demanda (`min_mode_s`/`switch_min_dwell_s`/`busy_threshold_requests`) e
    drenam antes de trocar;
(c) **admissao por RAM/CPU** dos placements de offload (`Admission`: `MemAvailable` +
    `load1/ncpu`), fail-closed sem amostra do host;
(d) **handoff v4 entre unidades** (`plan_handoff`/`execute_handoff`): mesmo GGUF, mesmo
    contrato `state_version 4` (t2041), unidades distintas, destino com slot livre e no
    produto ativo;
(e) `allow_backend` — o filtro que o `Pool` usa para nao oferecer backend cuja unidade esta
    com outro dono (o `Pool.unit_filter` e opcional e inerte por default).

Fronteira deliberada: **o pool nao sobe nem desce processo de engine**. Cada placa e um LXC
com o seu engine; `ParkOps.activate/deactivate` sao o seam e `PoolParkOps` e o adapter de
producao, que so faz *fence* de admissao (`st.drain_until`) e, em backend router, troca de
modelo pelo `ModeManager` existente. Quem carrega processo (park apply, `amd-engine`,
`prefill35-ctl`) continua fora do pool — o rollback e `resume` do fence.

Tudo inerte sem `settings.units.enabled: true` (`UnitRouter` responde como ausente).
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import inspect
import time
from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Mapping

from . import strata as strata_rules
from . import state_contract
from .authdiag import env_key, observer as auth_observer, sent_key_of
from .engine import SLOTS, slot_op_path
from .kv import snapshot as snaps
from .config import (AdmissionCfg, HandoffV4Cfg, ParkModeCfg, PlacementCfg, ProductCfg,
                     UnitCfg, UnitModePolicy, UnitsCfg)
from .virtual_slots import _as_int, slot_tokens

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


class UnitState(Enum):
    STOPPED = "stopped"
    ACTIVE = "active"
    FAILED = "failed"
    NOT_FOUND = "not-found"
    UNKNOWN = "unknown"


class ActuationUncertain(UnitError):
    """The physical unit may have changed without a trustworthy confirmation."""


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


def preset_overflow_product(products: Mapping[str, Any], product: str | None,
                            tokens: int) -> str | None:
    """t2839: produto do preset LONGO do mesmo alias, para um pedido acima do preset padrao.

    Le `products[product].preset_overflow` (`{above_tokens: N, product: <alvo>}`) e devolve
    `<alvo>` quando `tokens > N` (o `prompt + max_tokens` estimado da admissao), senao `None`.
    Funcao pura de proposito: e' a decisao que dispensa o SEGUNDO alias na fachada (o cliente
    pede sempre o mesmo nome e o pool escolhe o perfil pelo tamanho do pedido) e a que precisa
    ser testavel sem router, sem setup e sem placa. Inerte sem o bloco (config antiga).
    """
    cfg = products.get(product or "")
    if cfg is None:
        return None
    ov = getattr(cfg, "preset_overflow", None)
    if not ov:
        return None
    try:
        above = int(ov.get("above_tokens") or 0)
        tokens = int(tokens)
    except (AttributeError, TypeError, ValueError):
        return None
    if above <= 0 or tokens <= above:
        return None
    return str(ov.get("product") or "") or None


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
    engine_epoch: str = ""
    engine_kind: str = ""
    backend: str = ""
    engine_id: str = ""
    model: str = ""
    child: str = ""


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

    async def prefetch(self, backend: str) -> bool:
        """Aquece o page cache do GGUF do `backend` no CT de destino (t2841).

        Opcional por desenho: e' otimizacao de tempo de partida, nunca pre-requisito da
        troca. O default (`False`) mantem vivos os duplos de `ParkOps` que nao a
        implementam.
        """
        return False

    @property
    def controls_engines(self) -> bool:
        """True quando `activate`/`deactivate` movem o PROCESSO da engine (t2160).

        Sem atuador (default) o adapter so faz *fence* de admissao e o processo e do
        operador/park, como antes da t2160; `switch_setup` entao exige a unidade ja de pe
        para ativar um placement novo.
        """
        return False


# ---- router --------------------------------------------------------------

class UnitRouter:
    """Router de unidade: modos de bloco, produtos, admissao e handoff v4."""

    _PUBLIC_ALIASES_27B = (
        "local/pool", "qwen3.8-27b", "model/qwen3.8-27b-gsqrco",
        "task/code", "task/dense", "task/moe-balanced",
        "nvidia/active", "local/active",
        "claude-sonnet-4-5", "claude-sonnet-4-6", "claude-opus-4-8", "claude-haiku-4-5-20251001",
        "amd/qwen38-27b", "amd/qwen38-27b-vision",
        "nvidia/qwen38", "nvidia/qwen38-direto", "test/pool",
        "batch/27b", "batch/27b-private", "Qwen3.8-27B-Q4_K_M.gguf",
    )
    _PUBLIC_ALIASES_35B = (
        "qwen3.6-35b", "model/qwen3.6-35b-moe",
        "task/moe", "task/vision", "amd/active",
        "amd/qwen35b-moe-vision", "amd/qwen35b-moe-mtp",
        "nvidia/qwen36-3090", "batch/35b", "batch/35b-private",
        "Qwen3.6-35B-A3B-IQ4_XS-4.19bpw.gguf",
    )

    def __init__(self, cfg: UnitsCfg, ops: ParkOps, metrics=None,
                 clock: Callable[[], float] = time.monotonic, host: Any = None,
                 backends: Any = None) -> None:
        self.cfg = cfg
        self.ops = ops
        self.metrics = metrics
        self.clock = clock
        self.policy: UnitModePolicy = cfg.policy
        self.products: dict[str, ProductCfg] = dict(cfg.products)
        self.modes: dict[str, tuple[Placement, ...]] = {
            name: tuple(self._placement(name, mode, p) for p in mode.placements)
            for name, mode in cfg.modes.items()}
        self._model_products: dict[str, str] = self._build_model_products(backends or ())
        self.admission = Admission(cfg.admission, probe=host, metrics=metrics, clock=clock)
        self.runtime_modes: dict[str, ParkModeCfg] = {}
        self.mode: str | None = None
        self.switching: str | None = None
        self.broken = False
        self.broken_boot = False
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
        self._scheduler: Any = None
        # t2160: setup escolhido a mao (`POST /pool/setup`) nao volta sozinho ao default
        # quando o bloco fica ocioso; a volta e explicita (outra chamada em /pool/setup).
        self.pinned = False
        self._set_gauge()

    def set_scheduler(self, scheduler: Any) -> None:
        """Registra o GlobalScheduler como dono unico das trocas de modo/setup (F4)."""
        self._scheduler = scheduler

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

    def _build_model_products(self, backends: Any) -> dict[str, str]:
        mapping: dict[str, str] = {}
        backend_products: dict[str, set[str]] = defaultdict(set)
        by_backend_model: dict[tuple[str, str], str] = {}
        for placements in self.modes.values():
            for pl in placements:
                if pl.backend:
                    mapping.setdefault(pl.model, pl.product)
                    backend_products[pl.backend].add(pl.product)
                    by_backend_model.setdefault((pl.backend, pl.model), pl.product)
        for prod_name, pcfg in self.products.items():
            for m in getattr(pcfg, "models", ()) or ():
                if m:
                    mapping.setdefault(m, prod_name)
        for b in backends:
            bname = getattr(b, "name", "")
            for alias, target in (getattr(b, "model_aliases", {}) or {}).items():
                prod = by_backend_model.get((bname, target)) or mapping.get(target)
                if prod:
                    mapping.setdefault(alias, prod)
            prods = backend_products.get(bname, set())
            if len(prods) == 1:
                only_prod = next(iter(prods))
                for m in getattr(b, "models", ()) or ():
                    if m:
                        mapping.setdefault(m, only_prod)
        if "27b" in self.products:
            for alias in self._PUBLIC_ALIASES_27B:
                mapping.setdefault(alias, "27b")
        if "35b" in self.products:
            for alias in self._PUBLIC_ALIASES_35B:
                mapping.setdefault(alias, "35b")
        return mapping

    def product_of(self, model: str | None) -> str | None:
        """Produto que o alias/modelo do cliente pede (vazio = primeiro produto conhecido)."""
        if not model:
            return None
        clean = model.removeprefix("openai/")
        if clean in self.products:
            return clean
        if clean in self._model_products:
            return self._model_products[clean]
        for placements in self.modes.values():
            for pl in placements:
                if pl.model == clean and pl.backend != "":
                    return pl.product
        return None

    def preset_overflow(self, product: str | None, tokens: int) -> str | None:
        """t2839: preset LONGO do MESMO alias para um pedido que nao cabe no padrao.

        Delega para `preset_overflow_product` (funcao pura, testavel sem router). A
        resolucao acontece UMA vez, na admissao (`routing.admission._chat_scheduled`), antes
        de olhar setup/placa: daqui para frente e' um pedido normal do produto do preset
        longo, e o perfil `on_demand` DELE faz a troca (`hold`) e devolve o parque pela
        ociosidade (t2826). Inerte sem o bloco `products.<p>.preset_overflow`.
        """
        return preset_overflow_product(self.products, product, tokens)

    def is_any_loaded(self, product: str | None) -> bool:
        """O produto e' um PSEUDO-produto `any_loaded` (t2689)?

        Ele nao tem placa: `ProductCfg.any_loaded` diz que a admissao deve resolve-lo para o
        produto da placa **mais ociosa ja carregada** do setup ativo. E' o alias do auxiliar
        de aprovacao (Hermes smart): pedido assim nunca espera troca de setup nem cria
        demanda de `on_demand`.
        """
        pcfg = self.products.get(product) if product else None
        return bool(pcfg is not None and getattr(pcfg, "any_loaded", False))

    def unit_product(self, unit: str) -> str | None:
        return self._unit_products.get(unit)

    def fallback_products(self, product: str | None) -> tuple[str, ...]:
        """F-421/t2523: produtos que podem servir `product` fora do setup ativo.

        Lista da config (`units.products.<p>.fallback_products`), validada no `config/`
        (produto declarado, diferente de si). Vazia = comportamento anterior (503
        `setup_unavailable`). Um passo so': quem decide trocar de setup continua sendo o
        scheduler/`on_demand`, nunca uma chamada auxiliar.
        """
        if not product:
            return ()
        pcfg = self.products.get(product)
        if pcfg is None:
            return ()
        return tuple(p for p in (getattr(pcfg, "fallback_products", ()) or ())
                     if p and p != product)

    def route_chain(self, model: str | None) -> tuple[str | None, tuple[str, ...]]:
        """Alias do cliente -> (produto, fallbacks) numa leitura so' (F-421/t2523)."""
        produto = self.product_of(model)
        return produto, self.fallback_products(produto)

    def snapshot(self) -> dict:
        mode_cfg = self.cfg.modes.get(self.mode or "")
        return {"enabled": self.enabled, "mode": self.mode, "switching": self.switching,
                "broken": self.broken,
                # t2160: setup fixado a mao nao volta sozinho ao default.
                "pinned": bool(self.pinned),
                # t2155: setup declarado e rotulo do modo ativo (para o /stats nao ficar ambiguo
                # entre modos com placements identicos).
                "mode_declared": self.cfg.default_mode,
                "mode_block": bool(getattr(mode_cfg, "block", False)),
                "mode_description": getattr(mode_cfg, "description", ""),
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
    def record_occupancy(self, placements: list[PlacementCfg]) -> str:
        """Internal identity; do not add this mode to the manual setup catalog."""
        names = sorted(p.backend for p in placements)
        name = "modular:" + ",".join(names)
        mode = ParkModeCfg(placements=list(placements), block=any(len(p.units) > 1
                                                                  for p in placements))
        self.runtime_modes[name] = mode
        self.modes[name] = tuple(self._placement(name, mode, p) for p in placements)
        return name

    async def sync_physical(self, involved: Iterable[str] | None = None) -> str | None:
        """Boot adoption uses systemd proofs plus /health readiness for ACTIVE units.

        Falha aqui marca `broken` E `broken_boot` (F-936 follow-up): o tick do modular
        re-tenta a mesma prova (/health) em vez de deixar o router quebrado ate restart.
        """
        if not self.ops.controls_engines:
            self.broken = True
            self.broken_boot = True
            return None
        scope = (set(involved) if involved is not None
                 else {p.backend for m in self.cfg.modes.values() for p in m.placements})
        inv_fn = self.ops.physical_inventory
        if "involved" in inspect.signature(inv_fn).parameters:
            running = await inv_fn(involved=scope)
        else:
            running = await inv_fn()
        if running is None:
            self.broken = True
            self.broken_boot = True
            return None
        probe = getattr(self.ops, "backend_healthy", None)
        if callable(probe) and running:
            checks = await asyncio.gather(*(probe(b) for b in sorted(running)))
            if not all(checks):
                self.broken = True
                self.broken_boot = True
                return None
        return self.sync(running, exact=True)

    def _exact_occupancy(self, running: set[str]) -> str | None:
        ready = getattr(self.ops, "backend_ready", None)
        placements = []
        occupied: set[str] = set()
        for backend in sorted(running):
            if callable(ready) and not ready(backend):
                return None
            options = [p for mode in self.cfg.modes.values() for p in mode.placements
                       if p.backend == backend]
            if (not options or any(p != options[0] for p in options)
                    or occupied.intersection(options[0].units)):
                return None
            placements.append(options[0])
            occupied.update(options[0].units)
        declared = self.cfg.default_mode
        exact = [n for n, m in self.cfg.modes.items()
                 if {p.backend for p in m.placements} == running]
        if exact:
            return declared if declared in exact else exact[0]
        return self.record_occupancy(placements)

    def sync(self, running: set[str] | None = None, *, exact: bool = False) -> str | None:
        """Alinha o modo ao que ja esta de pe (somente leitura: nao ativa nada)."""
        if not self.enabled:
            self.mode = None
            self._set_gauge()
            return None
        running = set(running if running is not None else self.ops.running_backends())
        self.mode = self._exact_occupancy(running) if exact else self._legacy_sync_mode(running)
        if exact and self.mode is None:
            self.broken = True
            self._unit_products.clear()
            self._set_gauge()
            return None
        self._mode_since = self._last_use = self.clock()
        self.broken = False
        self.broken_boot = False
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

    def _legacy_sync_mode(self, running: set[str]) -> str | None:
        best, score = None, -1
        for name in self.cfg.modes:
            placements = self.modes[name]
            active = {pl.backend for pl in placements if pl.backend in running}
            if len(active) > score:
                best, score = name, len(active)
        declared = self.cfg.default_mode
        # t2635 (F-522): o setup DECLARADO ganha sempre que ele inteiro esta' de pe.
        #
        # O defeito que isto fecha: o score e' "quantos backends do modo estao em
        # `running`" e, no boot, `running_backends()` ainda devolve tudo que o health
        # default marca saudavel (as sondas nao rodaram). Com os modos multi-placa do
        # Inkling (`S-INK-AMD`/`S-INK-3` tem 3 placements contra 2 do `S-MIX`), o modo de
        # 3 placements vencia o desempate e o pool passava a se declarar `S-INK-AMD` num
        # parque que esta' em `S-MIX` — e ai o 35B saia do conjunto de boards (503 em
        # producao) sem ninguem ter pedido a troca. Regra nova: se TODOS os placements do
        # declarado estao de pe, e' ele — setup alternativo so' rotula quando de fato
        # substituiu alguma placa do declarado (que e' o que `switch_setup` faz).
        if declared in self.modes:
            d_all = {pl.backend for pl in self.modes[declared]}
            if d_all and d_all <= running:
                best, score = declared, len(d_all & running)
        # t2155: desempate pelo modo declarado. Modos funcionalmente identicos (ex.: `M-sep`
        # e `S-AG` com os mesmos dois placements) empatavam no numero de placas de pe e o
        # primeiro do YAML (`M-sep`) rotulava o `/stats` e as metricas do setup ativo.
        if score > 0 and declared in self.modes:
            d_active = {pl.backend for pl in self.modes[declared] if pl.backend in running}
            if len(d_active) == score:
                best = declared
        # t2169: o default declarado passou a ser `S-MIX`, entao o empate M-sep x S-AG
        # deixou de ser resolvido por ele: um parque rodando S-AG (dois 27B de pe) era
        # rotulado `M-sep` — modo legado FORA do escopo do scheduler. Quando o declarado
        # nao empata, o desempate e por `block`: setup de bloco (`S-AG`/`S-MIX`/`S-35N`)
        # ganha do fallback nao-blocado, e entre blocos vale a ordem do YAML (deterministico).
        if score > 0 and best is not None and not self.cfg.modes[best].block:
            blocks = [n for n in self.cfg.modes
                      for pls in (self.modes[n],)
                      if pls and self.cfg.modes[n].block
                      and len({pl.backend for pl in pls if pl.backend in running}) == score]
            if blocks:
                best = blocks[0]
        return best if score > 0 else self.cfg.default_mode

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
        if self.cfg.scheduler.modular_slots:
            return False  # recovery must not turn a health-only guess into engine starts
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
        # t2160: setup fixado a mao (S-MIX/S-35N) permanece ate um novo /pool/setup.
        if self.pinned:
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
        if not self.enabled or self.mode is None or self._scheduler is not None:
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
        if self._scheduler is not None:
            return await self._scheduler.switch_setup(target, reason)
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
        if self._scheduler is not None:
            return None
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
        versions = state_contract.accepted_versions(h) or (int(h.state_version),)
        return {"contract": f"{h.family}/{h.kv_layout}", "family": h.family,
                "kv_layout": h.kv_layout, "state_version": int(h.state_version),
                "read_versions": list(versions),
                "write_versions": list(versions)}

    def accepted_versions(self, product: str | None = None) -> tuple[int, ...]:
        """t2415: versoes de estado aceitas na origem e no destino do handoff deste produto.

        `units.handoff.state_versions_aceitos` (ou o do `per_product`) e uma lista; vazia, vale
        so `state_version`. Sem isso, um engine que passa a publicar `state_version 5` era
        recusado com "contrato ... fora do v4" mesmo com layout e GGUF identicos.
        """
        h: HandoffV4Cfg = self.cfg.handoff
        pc = h.per_product.get(product) if product else None
        return state_contract.accepted_versions(h, product_cfg=pc)

    @staticmethod
    def _contract_core(contract: Mapping[str, Any]) -> dict:
        """Campos de compatibilidade do estado; `contract` (revisao) e so auditoria.

        O `kv_layout` entra pelo BASE (prefixo antes do '+'): o identificador derivado do
        layout do estado viaja no sufixo e e comparado entre as duas PONTAS (F-055/t2405), nao
        contra a configuracao -- ele depende do modelo/tipos de cada engine.
        """
        c = state_contract.normalize(contract)
        return {"family": c["family"], "kv_layout": state_contract.base_layout(c["kv_layout"]),
                "state_version": c["state_version"],
                "read_versions": c["read_versions"], "write_versions": c["write_versions"]}

    def _declared_versions(self, product: str | None = None) -> bool:
        """A config declara uma LISTA de versoes para este produto? (senao vale a nativa)"""
        h: HandoffV4Cfg = self.cfg.handoff
        pc = h.per_product.get(product) if product else None
        return bool(getattr(pc, "state_versions_aceitos", None)) \
            or bool(getattr(h, "state_versions_aceitos", None))

    async def plan_handoff(self, product: str, tokens: int, source_unit: str | None = None,
                           target_unit: str | None = None, ctx: int = 0) -> HandoffPlan:
        """Aprova (ou rejeita) o handoff v4 de `product` entre duas unidades.

        Regras (design §1.2/§3.4): mesmo GGUF (SHA256), contrato v4 identico nas duas
        pontas, **unidades distintas**, destino com slot livre no produto ativo. Unidade
        compartilhada em outro produto recusa com `unidade_em_outro_produto` (S2 suspende
        o handoff enquanto a backend-e estiver no 35B).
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
        pc = h.per_product.get(product)
        limit = pc.handoff_max_tokens if pc else 0
        if limit and tokens > limit:
            raise HandoffRejected(f"handoff_max_tokens:{tokens}>{limit}")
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
        if src_facts.engine_kind != dst_facts.engine_kind:
            raise HandoffRejected("engine_kind_mismatch")
        if not src_facts.gguf_sha256 or src_facts.gguf_sha256 != dst_facts.gguf_sha256:
            raise HandoffRejected("GGUF SHA256 diferente")
        if src_facts.model_path != dst_facts.model_path:
            raise HandoffRejected("model_path/GGUF diferente")
        required = self._contract_core(self.required_contract())
        accepted = self.accepted_versions(product)
        for side, facts in (("origem", src_facts), ("destino", dst_facts)):
            try:
                contract = self._contract_core(facts.state_contract)
            except state_contract.StateContractError as exc:
                raise HandoffRejected(f"contrato de estado {side} invalido: {exc}") from None
            # t2415: a versao nativa entra por LISTA (`state_versions_aceitos`); familia,
            # layout base e cache-type continuam exatos. O par ainda tem de negociar
            # leitura/escrita em `select()` abaixo (blob v4 x engine v5 e recusado).
            if not state_contract.contract_accepted(required, contract, accepted):
                # Mensagem antiga quando nao ha lista (compatibilidade de log/teste); com lista
                # configurada, o motivo diz o que esta sendo aceito (t2415).
                if not self._declared_versions(product):
                    raise HandoffRejected(
                        f"contrato {side} fora do v4 "
                        f"({contract['family']}/v{contract['state_version']})")
                accepted_txt = ",".join(f"v{v}" for v in accepted) or "(sem versao)"
                raise HandoffRejected(
                    f"contrato {side} fora do aceito ({contract['family']}/v{contract['state_version']}; "
                    f"aceitos {accepted_txt})")
            if (facts.cache_type_k, facts.cache_type_v) != (h.cache_type_k, h.cache_type_v):
                raise HandoffRejected(
                    f"cache-type {side} {facts.cache_type_k}/{facts.cache_type_v} "
                    f"!= {h.cache_type_k}/{h.cache_type_v}")
        layout_ok, layout_why = state_contract.check_layout(src_facts.state_contract,
                                                            dst_facts.state_contract)
        if not layout_ok:
            raise HandoffRejected(layout_why)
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
        self._last_save_refusal: dict[tuple[str, int | None], str] = {}

    def last_save_refusal(self, backend: str, slot: int | None = None) -> str:
        """Return the last refusal reason recorded for ``(backend, slot)``."""
        return self._last_save_refusal.get((backend, slot), "")

    @staticmethod
    def _pending(st) -> bool:
        return st is None or st.operation_blocked or st.dirty_fenced

    async def slot_view(self, backend: str, model: str = "") -> list[dict] | None:
        """Leitura crua de `/slots` do backend (`None` = sem leitura confiavel).

        Usada pela reconciliacao das sessoes virtuais (t2395/F-051 sug. 5): e' leitura pura,
        nao cria operacao de slot nem toca no KV. Devolve `None` (nunca `[]`) quando o
        backend esta sob fence/troca ou o engine nao responde — "nao sei" e' diferente de
        "nenhum slot ocupado" e a reconciliacao nunca age por duvida.
        """
        st = self.app.pool.states.get(backend)
        if self._pending(st):
            return None
        try:
            return await self._slots(st, model)
        except Exception as exc:      # noqa: BLE001 - sem leitura nao se reconcilia nada
            log.info("units: /slots de %s indisponivel na reconciliacao (%s)", backend,
                     type(exc).__name__)
            return None

    async def _slots(self, st, model: str) -> list[dict]:
        slots = await self.app.cold_handoff.req(st, "GET", SLOTS, slot_model=model or None)
        return slots if isinstance(slots, list) else []

    @staticmethod
    def _refusal_reason(why: str) -> str:
        """Classifica a recusa de save para o `/stats` e para o alerta (t2509 #1).

        `engine` e' o `save_recusado`: a engine respondeu erro/terminal sem `completed` ao
        POST `action=save` (foi a recusa de 30/11 18:21, ENOSPC). `envelope` e' a operacao
        que terminou sem `completed` (sem prova de bytes gravados). `precheck` sao as
        recusas do proprio pool ANTES de chamar a engine (fence, slot ocupado, sem tokens).
        """
        if why.startswith("save_recusado"):
            return "engine"
        if why.startswith("envelope"):
            return "envelope"
        return "precheck"

    def _refuse_save(self, backend: str, slot: int | None, why: str,
                     session_id: str | None = None) -> None:
        """Toda recusa de save vira log **com o motivo** e metrica (t2395/F-051).

        `return None` em silencio foi o BUG-1 da t2393: 0 parks, 87 `park_failed` e a 4a
        sessao em 503 por 95 s, sem uma linha no journal dizendo por que.

        t2509 #1: a recusa tambem entra no contador de saves do cofre
        (`pool_scheduler_vault_saves_total{result="refused",reason=...}` e
        `/stats.scheduler.vault.saves`). Antes ela so' existia como `unit_state_ops` e no
        journal — o 503 de 30/11 18:21 custou 20 min de `grep`.
        """
        self._last_save_refusal[(backend, slot)] = why
        level = log.warning if why.startswith("sem_tokens") else log.info
        level("units: save de %s slot %s recusado: %s (sessao=%s)", backend,
              "-" if slot is None else slot, why, session_id or "-")
        metrics = getattr(self.app, "metrics", None)
        if metrics is not None:
            metrics._safe(metrics.unit_state, backend, "save", f"refused:{why.split()[0]}")
            metrics._safe(metrics.scheduler_vault_save, "refused", self._refusal_reason(why))

    def _skip_empty_save(self, backend: str, slot: int | None,
                         session_id: str | None = None) -> None:
        """t2520: o engine diz que o slot esta VAZIO — nao ha save a fazer.

        Diferente de `_refuse_save`: recusa e' "pedi e nao deu" (conta no
        `pool_scheduler_vault_saves_total{result="refused"}`, que e' alerta); este e'
        "nao havia o que salvar". O contador proprio e' `unit_state_ops_total{op="save",
        result="empty"}` e o journal sai em INFO — em 01/12 a linha de WARNING aparecia a
        cada 10-20 s no 27B sem nada de errado com o cofre.
        """
        log.info("units: save de %s slot %s ignorado: o engine diz slot vazio (kv_vazio; "
                 "nada a gravar; sessao=%s)", backend, "-" if slot is None else slot,
                 session_id or "-")
        metrics = getattr(self.app, "metrics", None)
        if metrics is not None:
            metrics._safe(metrics.unit_state, backend, "save", "empty")

    def _vault_tokens(self, session_id: str | None) -> int:
        """Ultimo recurso do `tokens`: o que o cofre ja registrou para a sessao (t2395).

        So vale quando o `/slots` nao traz **nenhum** dado de ocupacao (nem contadores de
        tarefa, nem `kv_capacity`): com `kv_capacity.known` e `used_cells == 0` o engine
        esta afirmando que o slot esta vazio e o numero do cofre seria invencao.
        """
        if not session_id:
            return 0
        vault = getattr(getattr(self.app, "scheduler", None), "vault", None)
        get = getattr(vault, "get", None)
        if get is None:
            return 0
        try:
            rec = get(session_id)
        except Exception:             # noqa: BLE001 - o fallback e' otimista, nunca fatal
            return 0
        return max(0, _as_int(getattr(rec, "tokens", 0)))

    def _saved_bytes(self, resp: Any, filename: str) -> int:
        """Bytes reais do snapshot v4 gravado (t2311).

        Duas fontes, nesta ordem: ``n_written`` do envelope terminal (o que a engine
        de fato gravou) e o ``stat`` do arquivo no tmpfs de slots. Zero quando nenhuma
        responde: **nunca** estimar por tokens. A heuristica antiga do pool (1 KiB por
        token, `ParkStateTransport.save_v4`) subestima o KV do 35B em ~10x (10 880 B por
        token, t2283/t2299), e o cofre/migracao contabilizavam esse valor errado.
        """
        if isinstance(resp, dict):
            n = resp.get("n_written")
            if type(n) is int and n > 0:
                return n
        settings = getattr(getattr(self.app, "cfg", None), "settings", None)
        base = getattr(settings, "handoff_target_dir", "") or ""
        if not base or not filename:
            return 0
        try:
            return max(0, int(os.stat(os.path.join(base, filename)).st_size))
        except OSError:
            return 0

    async def save(
        self, backend: str, model: str = "", *, slot: int | None = None, session_id: str | None = None,
        filename: str = "") -> dict | None:
        self._last_save_refusal.pop((backend, slot), None)
        st = self.app.pool.states.get(backend)
        if self._pending(st):
            self._refuse_save(backend, slot, "backend_sob_fence/operacao_bloqueada", session_id)
            return None
        try:
            slots = await self._slots(st, model)
        except Exception as exc:      # noqa: BLE001 - sem /slots nao ha estado a salvar
            self._refuse_save(backend, slot, f"slots_indisponivel ({type(exc).__name__})",
                              session_id)
            return None
        if slot is not None:
            match = next(
                (s for s in slots if isinstance(s, dict) and int(s.get("id", -1)) == int(slot)),
                None,
            )
            if match is None:
                self._refuse_save(backend, slot, "slot_inexistente_no_engine", session_id)
                return None
            if match.get("is_processing"):
                self._refuse_save(backend, slot, "slot_com_tarefa_em_voo", session_id)
                return None
            tokens, source = slot_tokens(match)
            if tokens <= 0 and source == "sem_contadores":
                # slot RESTAURADO e ainda nao servido (t2393/BUG-1): o engine nao publica
                # contadores de tarefa, so `kv_capacity`; sem ele, o cofre e' o ultimo dado.
                tokens = self._vault_tokens(session_id)
                source = "vault" if tokens > 0 else source
            if tokens <= 0:
                # t2520: `kv_vazio` e' dado, nao recusa: save ignorado com motivo `empty`,
                # sem refused/alerta; a sessao segue fria e o pedido nao morre por isso.
                if source == "kv_vazio":
                    self._skip_empty_save(backend, slot, session_id)
                    return None
                self._refuse_save(
                    backend, slot,
                    f"sem_tokens ({source}: slot restaurado sem tarefa e sem kv_capacity)",
                    session_id)
                return None
            if source != "task":
                log.info("units: save de %s slot %s derivou %d tokens de %s "
                         "(slot sem tarefa; t2395)", backend, slot, tokens, source)
            slot = int(slot)
        else:
            best = None
            vazio_conhecido = False
            for s in slots:
                if not isinstance(s, dict) or s.get("is_processing"):
                    continue
                n, _src = slot_tokens(s)
                if n <= 0 and _src == "kv_vazio":
                    vazio_conhecido = True
                if n < self.min_tokens:
                    continue
                if best is None or n > best[1]:
                    best = (int(s["id"]), n, _src)
            if best is None:
                if vazio_conhecido:
                    # t2520: so' havia slot que o engine diz vazio -> nada a salvar.
                    self._skip_empty_save(backend, None, session_id)
                    return None
                self._refuse_save(backend, None,
                                  f"nenhum_slot_ocioso_com >= {self.min_tokens} tokens",
                                  session_id)
                return None
            slot, tokens, source = best
        # t2401 (t2395 sug. 1): o save que **derivou** os tokens do `kv_capacity` (o caminho
        # do BUG-1 da t2393) passa a ter contador proprio; antes so o journal dizia.
        metrics = getattr(self.app, "metrics", None)
        if metrics is not None:
            metrics._safe(metrics.unit_save_result,
                          "task" if source == "task" else f"derived_{source}")
        filename = filename or snaps.unit_filename(backend, slot)
        published: dict = {}

        def publish(envelope) -> None:
            if envelope.get("status") == "completed":
                published["ok"] = True

        meta = {"kind": "unit", "backend": backend, "slot": slot,
                "filename": filename, "model": model}
        if session_id is not None:
            meta["session_id"] = session_id
        try:
            resp = await self.app.cold_handoff.req(
                st, "POST", slot_op_path("save", slot), {"filename": filename},
                publish=publish, slot_model=model or None, metadata=meta)
        except Exception as exc:      # noqa: BLE001 - save recusado nao vira erro do pedido
            done = " terminal_failed" if getattr(exc.__cause__, "outcome", "") == "terminal_failed" else ""
            self._refuse_save(backend, slot, f"save_recusado ({type(exc).__name__}{done})", session_id)
            return None
        if not published.get("ok"):
            self._refuse_save(backend, slot, "envelope_sem_terminal_completed", session_id)
            return None
        # (o `pool_unit_state_ops_total{op="save",result="ok"|"empty"}` continua sendo
        # publicado pelo chamador `UnitRouter._save_sessions`; aqui so as recusas, que
        # antes nao deixavam rastro nenhum — t2395/F-051.)
        if metrics is not None:
            metrics._safe(metrics.scheduler_vault_save, "ok", "ok")
        out = {"backend": backend, "slot": slot, "filename": filename, "tokens": tokens,
               "bytes": self._saved_bytes(resp, filename), "model": model}
        if session_id is not None:
            out["session_id"] = session_id
        return out

    async def restore(
        self, backend: str, state: Any, model: str = "", *,
        target_slot: int | None = None, session_id: str | None = None,
    ) -> bool:
        if not isinstance(state, dict) or not state.get("filename"):
            return False
        if session_id is not None and state.get("session_id") and state.get("session_id") != session_id:
            log.warning("units: restore recusado em %s por dono divergente (%s != %s)",
                        backend, state.get("session_id"), session_id)
            return False
        st = self.app.pool.states.get(backend)
        if st is None:
            return False
        dst_slot = int(target_slot) if target_slot is not None else int(state["slot"])
        published: dict = {}

        def publish(envelope) -> None:
            if envelope.get("status") == "completed":
                published["ok"] = True

        meta = {"kind": "unit", "backend": backend, "slot": dst_slot,
                "filename": state["filename"]}
        owner = session_id or state.get("session_id")
        if owner:
            meta["session_id"] = owner
        try:
            await self.app.cold_handoff.req(
                st, "POST", slot_op_path("restore", dst_slot),
                {"filename": state["filename"]}, publish=publish,
                slot_model=state.get("model") or model or None, metadata=meta)
        except Exception as exc:      # noqa: BLE001
            log.warning("units: restore de %s falhou (%s)", backend, type(exc).__name__)
            return False
        if not published.get("ok"):
            log.warning("units: restore de %s slot %s recusado: envelope sem terminal "
                        "completed (t2395)", backend, dst_slot)
            return False
        return True

    async def erase(self, backend: str, slot: int, model: str = "") -> bool:
        st = self.app.pool.states.get(backend)
        if st is None:
            return False
        try:
            res = await self.app.cold_handoff.req(
                st, "POST", slot_op_path("erase", int(slot)), {},
                slot_model=model or None,
            )
            return not (isinstance(res, dict) and res.get("erase_unsupported"))
        except Exception as exc:      # noqa: BLE001
            log.debug("units: erase slot %s em %s falhou (%s)", slot, backend, type(exc).__name__)
            return False


class EngineActuator:
    """Sobe/desce a engine de um backend por argv (t2160), via `engine-ctl` remoto.

    O pool roda no container-test e as engines sao units systemd nos LXCs de GPU. O caminho e o
    mesmo do `scripts/lib/coord-exec.sh`: `ssh engine-<ct> unit <start|stop|is-active>
    <unit>`, onde o forced-command do SSH e o `engine-ctl` (allowlist de unit por LXC).
    Nada aqui passa por shell: `asyncio.create_subprocess_exec` com a lista final de
    tokens, `host`/`unit` validados na config (`_NAME_RE`).

    Falha de qualquer acao e logada e tratada como falha da troca (fail-closed): o
    `switch_setup` faz rollback e devolve `False`.
    """

    _ACTIONS = ("start", "stop", "is-active", "state", "prefetch")

    def __init__(self, cfg: Any, clock: Callable[[], float] = time.monotonic) -> None:
        self.cfg = cfg
        self.clock = clock
        self.last_error: str | None = None

    @property
    def enabled(self) -> bool:
        return bool(getattr(self.cfg, "enabled", False) and getattr(self.cfg, "engines", None))

    def engine_for(self, backend: str) -> Any | None:
        return (getattr(self.cfg, "engines", None) or {}).get(backend)

    def argv(self, action: str, backend: str) -> list[str] | None:
        eng = self.engine_for(backend)
        if eng is None:
            return None
        if action not in self._ACTIONS:
            raise ValueError(f"acao invalida para o atuador: {action}")
        return [tok.replace("{host}", eng.host).replace("{action}", action)
                .replace("{unit}", eng.unit) for tok in self.cfg.command]

    async def state(self, backend: str) -> UnitState:
        rc, text = await self._execute("state", backend)
        if rc == 0 and text in ("stopped", "active", "failed", "not-found"):
            return UnitState(text)
        return UnitState.UNKNOWN

    async def run(self, action: str, backend: str) -> bool:
        rc, _ = await self._execute(action, backend)
        return rc == 0

    async def _execute(self, action: str, backend: str) -> tuple[int | None, str]:
        argv = self.argv(action, backend)
        if argv is None:
            log.warning("units: atuador sem engine mapeada para o backend %s", backend)
            return None, ""
        timeout = float(self.cfg.action_timeout_s)
        t0 = self.clock()
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            )
            try:
                out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                await proc.wait()
                if isinstance(exc, asyncio.CancelledError):
                    raise
                self.last_error = "timeout"
                log.error("units: atuador %s %s estourou %.0fs", action, backend, timeout)
                return None, ""
        except Exception as exc:      # noqa: BLE001 - host sem ssh/comando quebrado
            self.last_error = type(exc).__name__
            log.error("units: atuador %s %s nao executou (%s)", action, backend, exc)
            return None, ""
        text = (out or b"").decode("utf-8", "replace").strip()
        ok = proc.returncode == 0
        self.last_error = None if ok else f"rc={proc.returncode}"
        log.info("units: atuador %s %s rc=%s em %.1fs%s", action, backend, proc.returncode,
                 self.clock() - t0, f" ({text[-200:]})" if text else "")
        return proc.returncode, text

    def prefetch_argv(self, backend: str) -> list[str] | None:
        """argv do `prefetch` de `backend` (mesma forma de `unit <action> <unit>`)."""
        return self.argv("prefetch", backend)

    async def prefetch(self, backend: str) -> bool:
        """Aquece o GGUF do `backend` no page cache do CT (t2841; nao muda estado).

        `engine-ctl unit prefetch <unit>` resolve os `*_MODEL=` da unit, le com
        `nice`/`ionice` e tem teto proprio; rc 3 = teto estourado (parcial), que aqui e'
        um aviso, nao uma falha. Nada disto toca a engine: a troca nunca depende disto.
        """
        ok = await self.run("prefetch", backend)
        if not ok:
            log.warning("units: prefetch de %s nao aquecido (%s); a troca segue",
                        backend, self.last_error or "rc!=0")
        return ok


class PoolParkOps(ParkOps):
    """Adapter do router de unidade para o `App` do pool (producao, sem deploy obrigatorio).

    * `unit_available`: sonda injetada (`unit_probe`) ou presenca declarada, senao "algum
      backend saudavel da unidade". A falta real de uma placa continua derrubando so o
      backend dela no health check: e o que isola a unidade ausente;
    * `activate`/`deactivate`: **fence de admissao** (`st.drain_until`) — o processo e do
      park/`amd-engine`; em backend router a ativacao garante o modelo do placement pelo
      `ModeManager` que ja existe (mesmo hot swap do `backend-u`);
    * `save_state`/`restore_state`: `SlotStateStore` (slot-operations do pool);
    * `transfer_state`: o handoff v4 precisa de runner (`handoff_runner`), que nesta entrega
      e o `ColdHandoff` ligado pelo chamador; sem ele o handoff e recusado (nunca inventa
      transporte). Ver plano de rollout do t2098.
    """

    def __init__(self, app, cfg: UnitsCfg | None = None,
                 unit_probe: Callable[[str], bool] | None = None,
                 store: SlotStateStore | None = None,
                 backends_by_unit: Mapping[str, set[str]] | None = None,
                 handoff_runner: Callable[..., Any] | None = None,
                 actuator: EngineActuator | None = None) -> None:
        self.app = app
        self.unit_probe = unit_probe
        self.store = store if store is not None else SlotStateStore(app)
        self.handoff_runner = handoff_runner
        # t2160: atuador opcional (liga/desliga a engine no switch_setup).
        self.actuator = actuator or (EngineActuator(cfg.actuator) if cfg is not None else None)
        self.strict_unit_state = bool(cfg and cfg.scheduler.modular_slots)
        self._present: dict[str, bool] = {}
        self._fence: dict[str, float] = {}        # drain_until anterior ao nosso fence
        self._fence_value: dict[str, float] = {}  # valor do NOSSO fence
        # t2841: quando o prefetch do GGUF foi feito, por backend (dedupe do `activate`):
        # instante da TENTATIVA e resultado (t2844) — falha tambem deduplica.
        self._prefetched: dict[str, float] = {}
        self._prefetch_ok: dict[str, bool] = {}
        self._prefetch_ttl_s = 120.0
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
        """Presenca declarada (operador/sonda de LXC): ausente nao derruba as outras."""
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

    async def backend_healthy(self, backend: str) -> bool:
        st = self.app.pool.states.get(backend)
        if st is None:
            return False
        check = getattr(self.app, "_check", None)
        if callable(check):
            sample = await check(st)
            if sample is None or not sample.ok:
                return False
        return self.backend_ready(backend)

    def running_backends(self) -> set[str]:
        return {name for name, st in self.app.pool.states.items()
                if st.healthy and not st.paused}

    async def physical_inventory(self, involved: Iterable[str] | None = None) -> set[str] | None:
        if not self.controls_engines:
            return None
        backends = sorted(self.actuator.cfg.engines)
        states = await asyncio.gather(*(self.actuator.state(b) for b in backends))
        plan_set = set(involved) if involved is not None else None
        running: set[str] = set()
        for b, state in zip(backends, states):
            if state is UnitState.ACTIVE:
                running.add(b)
            elif state is UnitState.STOPPED:
                continue
            elif state in (UnitState.FAILED, UnitState.NOT_FOUND) and (
                    plan_set is not None and b not in plan_set):
                log.warning("units: %s em estado %s fora do plano; tratando como stopped",
                            b, state.value)
            else:
                return None
        return running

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

    @property
    def controls_engines(self) -> bool:
        return bool(self.actuator is not None and self.actuator.enabled)

    async def _wait_backend(self, backend: str, *, up: bool, timeout: float) -> bool:
        """Espera o backend ficar saudavel (up) ou de sair (stop) a nivel de /health.

        `app._check` atualiza `pool.states` e (se o backend tem board) o scheduler na
        hora, sem esperar o ciclo de `health_interval_s`: a troca de setup nao paga 10 s
        de atraso por transicao.

        t2841: na DESCIDA este caminho nao e' mais o do stop proprio — com a engine morta
        cada amostra custa o `health_timeout_s` inteiro (5 s) e a histerese pede 2, ou seja
        12,5 s de ocio por troca (t2839 §1.3). Quem fomos NOS que paramos usa
        `_announce_stopped` + `_wait_unit_inactive` (systemd, nao /health).

        t2869: o prazo deixa de ser cego. Cada **progresso novo** na amostra (`Health.progress`,
        fonte = `GET /models` do router mode) empurra o deadline por mais `timeout`, com um
        teto absoluto (`settings.start_timeout_max_s`, `-1` = 3 x `timeout`, `0` = sem teto).
        Sem fonte de progresso (llama-server simples), a unica prova aceita e' a amostra
        `loading` — e ela estica o prazo **uma unica vez**, como o llama-swap faz.
        """
        st = self.app.pool.states.get(backend)
        if st is None:
            return False
        intervalo = max(0.1, float(timeout))
        inicio = time.monotonic()
        deadline = inicio + intervalo
        teto = self._wait_ceiling(intervalo, inicio)
        ultimo_progresso = getattr(st, "health_progress", None)
        loading_esticou = False
        while True:
            sample = None
            with contextlib.suppress(Exception):
                sample = await self.app._check(st)
            if bool(st.healthy) is bool(up):
                return True
            agora = time.monotonic()
            progresso = getattr(sample, "progress", None)
            esticou = False
            if progresso is not None and progresso != ultimo_progresso:
                ultimo_progresso = progresso          # avançou: prova de vida, nao de trave
                esticou = True
            elif (progresso is None and not loading_esticou
                  and getattr(st, "loading_since", None) is not None):
                loading_esticou = True                # sem fonte: a propria carga conta, uma vez
                esticou = True
            if esticou:
                novo = agora + intervalo
                if teto is not None:
                    novo = min(novo, teto)
                if novo > deadline:
                    deadline = novo
                    log.info("units: backend %s progredindo (progress=%s): prazo da espera "
                             "esticado ate %.0fs do inicio", backend, progresso,
                             deadline - inicio)
            if agora >= deadline:
                log.warning("units: backend %s nao ficou %s em %.0fs (prazo final %.0fs)",
                            backend, "saudavel" if up else "parado", intervalo,
                            deadline - inicio)
                return False
            # polling de 1 s (como antes), mas nunca dorme alem do prazo que sobrou.
            await asyncio.sleep(max(0.05, min(1.0, deadline - agora)))

    def _wait_ceiling(self, intervalo: float, inicio: float) -> float | None:
        """Teto ABSOLUTO (time.monotonic) do prazo que estica com progresso (t2869).

        `settings.start_timeout_max_s`: `-1` (default) = 3 x o prazo da propria espera,
        `0` = sem teto (so' o progresso manda), `> 0` = segundos desde o inicio da espera.
        Tolerante a `App` de teste sem `cfg` (os dublês de `units` montam so' `pool`).
        """
        settings = getattr(getattr(self.app, "cfg", None), "settings", None)
        cfg = getattr(settings, "start_timeout_max_s", -1.0)
        try:
            valor = float(cfg)
        except (TypeError, ValueError):
            valor = -1.0
        if valor < 0:
            valor = 3.0 * intervalo
        elif valor == 0:
            return None
        return inicio + valor

    async def _announce_stopped(self, backend: str, reason: str = "unit_stop") -> None:
        """Marca o backend `absent` na hora: o stop foi NOSSO, e' evidencia (t2841).

        A histerese de saude (`health_failures` amostras + `health_absent_hold_s`) existe
        para duvidar de uma queda que nao entendemos (rede, restart de 1-3 s). Depois de
        um `engine-ctl unit stop` com rc 0 nao ha' duvida a resolver: `hard=True` derruba
        agora e invalida a ultima amostra boa (senao a proxima leitura ressuscitava a
        engine que a gente mesmo parou). Queda ALHEIA continua na regra de amostras.
        """
        st = self.app.pool.states.get(backend)
        if st is None:
            return
        with contextlib.suppress(Exception):
            self.app.pool.mark_failure(st, hard=True, reason=reason)
        scheduler = getattr(self.app, "scheduler", None)
        if scheduler is not None and backend in getattr(scheduler, "boards", {}):
            with contextlib.suppress(Exception):
                await scheduler.collect_board_health(backend, http_ok=False)

    async def _legacy_wait_unit_inactive(self, backend: str, timeout: float) -> None:
        deadline = time.monotonic() + max(0.0, float(timeout))
        while await self.actuator.run("is-active", backend):
            if time.monotonic() >= deadline:
                log.warning("units: unit de %s ainda ativa depois do stop", backend)
                break
            await asyncio.sleep(0.2)

    async def _wait_unit_inactive(self, backend: str, timeout: float) -> UnitState:
        """Only an explicit stopped proof authorizes moving to the next placement."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            state = await self.actuator.state(backend)
            if state is not UnitState.ACTIVE or time.monotonic() >= deadline:
                return state
            await asyncio.sleep(0.2)

    async def prefetch(self, backend: str) -> bool:
        """Aquece o GGUF do `backend` no page cache do CT de destino (t2841).

        Medido na t2839 §3: a MESMA carga do Inkling custa 19,9 s com o arquivo frio e
        4,5-6,3 s com ele em cache; os 11,4 GB cabem nos segundos que a troca ja' passa
        sem GPU. Dedupe por `_prefetch_ttl_s` para o `switch_setup` poder pedir o prefetch
        no comeco da troca e o `activate` repetir a chamada sem ler o arquivo duas vezes.

        A TENTATIVA entra no dedupe, nao so' o sucesso (t2844): no aceite da t2841 a
        leitura falhou (rc 1, 2,5 s) na fase 3 e o `activate` repetiu a mesma leitura
        2,5 s depois — mesma unit, mesma troca, duas chamadas. Otimizacao que falhou
        nao fica melhor insistindo dentro da mesma janela; o TTL deixa a proxima troca
        tentar de novo.
        """
        if not self.controls_engines:
            return False
        if self.actuator.engine_for(backend) is None:
            return False
        key = self._prefetch_key(backend)
        now = time.monotonic()
        last = self._prefetched.get(key)
        if last is not None and now - last <= self._prefetch_ttl_s:
            return bool(self._prefetch_ok.get(key, False))
        t0 = time.monotonic()
        # registra a tentativa ANTES de rodar: o dedupe vale tambem para o que esta' em
        # voo (duas chamadas simultaneas da mesma unit) e para o que vai falhar.
        self._prefetched[key] = now
        self._prefetch_ok[key] = False
        try:
            ok = await self.actuator.prefetch(backend)
        except Exception as exc:          # noqa: BLE001 - prefetch nunca derruba a troca
            log.warning("units: prefetch de %s falhou (%s); a troca segue",
                        backend, type(exc).__name__)
            return False
        seconds = time.monotonic() - t0
        self._prefetch_ok[key] = bool(ok)
        log.info("units: prefetch %s %s em %.1fs", backend, "aquecido" if ok else "nao aquecido",
                 seconds)
        return ok

    def _prefetch_key(self, backend: str) -> str:
        """Chave do dedupe do prefetch: a UNIT (host+unit), nao o backend do pool.

        O custo e' a leitura do arquivo no CT, entao dois backends que apontam para a
        mesma unit nao podem gerar duas leituras na mesma troca (t2844).
        """
        eng = self.actuator.engine_for(backend)
        return f"{getattr(eng, 'host', '')}|{getattr(eng, 'unit', '')}"

    def forget_prefetch(self, backend: str) -> None:
        """Esquece o registro de prefetch da unit do `backend` (fim de ciclo de vida).

        O page cache nao "desaquece" por decisao nossa: um 13 GB lido ha 30 s continua
        em cache depois do stop (t2844). Por isso o `deactivate` NAO invalida — a fase 3
        da troca corrente prefaz o destino ANTES do stop e uma segunda leitura no
        `activate` era 2,6 s jogados fora. Quem invalida e' este metodo, no fim do
        `activate` (engine nova no ar) e no TTL de `_prefetch_ttl_s`.
        """
        key = self._prefetch_key(backend)
        self._prefetched.pop(key, None)
        self._prefetch_ok.pop(key, None)

    async def activate(self, backend: str, model: str = "", *, actuation=None) -> None:
        st = self.app.pool.states.get(backend)
        if st is None:
            raise UnitError(f"backend {backend} inexistente")
        if backend in self._fence:
            previous = self._fence.pop(backend)
            ours = self._fence_value.pop(backend, None)
            if ours is None or abs(st.drain_until - ours) <= 1.0:
                st.drain_until = previous   # ninguem mexeu: devolve o valor anterior
            # se o operador drenou durante o nosso fence, o drain dele vale
        if self.controls_engines:
            cfg = self.actuator.cfg
            # t2841: aquece o GGUF ANTES do start (o `switch_setup` ja' disparou isto no
            # comeco da troca; aqui e' a rede de seguranca para quem chama `activate`
            # direto e o dedupe evita a segunda leitura).
            await self.prefetch(backend)
            if actuation is not None:
                await actuation("start", backend)
            elif not await self.actuator.run("start", backend):
                error = ActuationUncertain if self.strict_unit_state else BlockUnavailable
                raise error(f"{backend}: atuador nao confirmou start "
                                       f"({self.actuator.last_error})")
            if not await self._wait_backend(backend, up=True, timeout=cfg.start_timeout_s):
                error = ActuationUncertain if self.strict_unit_state else BlockUnavailable
                raise error(f"{backend}: engine nao ficou saudavel")
            if self.strict_unit_state and await self.actuator.state(backend) is not UnitState.ACTIVE:
                raise ActuationUncertain(f"{backend}: sem prova de unit ativa apos start")
            # o backend voltou: o page cache recem-aquecido nao serve de prova para o
            # proximo ciclo de vida (uma troca futura pode acontecer com o arquivo frio).
            self.forget_prefetch(backend)
        manager = self.app.modes.get(backend)
        if manager is not None and model:
            target = manager.mode_for(model)
            if target and manager.mode != target:
                if not await manager.switch(target, "unit-router"):
                    raise BlockUnavailable(f"{backend}: modelo {model} nao carregou")

    async def deactivate(self, backend: str, *, actuation=None) -> None:
        st = self.app.pool.states.get(backend)
        if self.strict_unit_state and (st is None or not self.controls_engines
                or self.actuator.engine_for(backend) is None):
            raise ActuationUncertain(f"{backend}: sem atuador para confirmar parada")
        if st is None:
            return
        self._fence.setdefault(backend, st.drain_until)
        fence = time.monotonic() + DEACTIVATE_TTL_S
        self._fence_value[backend] = fence
        st.drain_until = fence
        if self.controls_engines and self.actuator.engine_for(backend) is not None:
            cfg = self.actuator.cfg
            if actuation is not None:
                await actuation("stop", backend)
            elif not await self.actuator.run("stop", backend):
                error = ActuationUncertain if self.strict_unit_state else UnitError
                raise error(f"{backend}: atuador nao confirmou stop "
                                f"({self.actuator.last_error})")
            # t2841: o stop foi nosso => `absent` na hora + confirmacao no systemd. Antes
            # disto a troca esperava 2 amostras de `/health` (12,5 s de ocio em TODA troca).
            # t2844: NAO esquece o prefetch aqui. A fase 3 da troca corrente prefaz o
            # destino antes deste stop, e quando o MESMO backend troca de produto
            # (stop + start na mesma troca) o `activate` reaquecia o arquivo recem-lido.
            if self.strict_unit_state:
                proof = await self._wait_unit_inactive(backend, timeout=cfg.stop_timeout_s)
                if proof is not UnitState.STOPPED:
                    raise ActuationUncertain(f"{backend}: confirmacao de parada: {proof.value}")
                await self._announce_stopped(backend)
            else:
                await self._announce_stopped(backend)
                await self._legacy_wait_unit_inactive(backend, cfg.stop_timeout_s)

    # -- estado de sessao ----------------------------------------------
    async def save_state(self, backend: str, model: str = "", **kw) -> Any:
        return await self.store.save(backend, model, **kw)

    def last_save_refusal(self, backend: str, slot: int | None = None) -> str:
        """Return the last save refusal reason for ``(backend, slot)``."""
        return self.store.last_save_refusal(backend, slot)

    async def restore_state(
        self, backend: str, state: Any, model: str = "", *,
        target_slot: int | None = None, session_id: str | None = None,
    ) -> bool:
        return await self.store.restore(backend, state, model, target_slot=target_slot, session_id=session_id)

    async def erase_slot(self, backend: str, slot: int, model: str = "") -> bool:
        return await self.store.erase(backend, slot, model)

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


async def _gguf_sha256(app, path: str) -> str:
    """SHA256 do GGUF com o cache validado do `ColdHandoff` (t2154/R1).

    `ColdHandoff.digest` le o arquivo INTEIRO a cada chamada (12,1 GB no 27B). O scheduler do
    R1 chama a identidade a cada turno (checkpoint v4 pos-turno) e duas vezes por migracao,
    o que custava ~35 s de disco DENTRO do caminho do pedido (medido no control-host em 22/11: turno
    termico de 0,3 s com 39 s de parede). O cache do proprio `ColdHandoff` guarda o sha por
    `(caminho, tamanho, mtime_ns)`, a mesma garantia que o `digest` confere antes/depois de
    ler; reusa-lo nao afrouxa nada e tira o disco do caminho.
    """
    ch = getattr(app, "cold_handoff", None)
    if ch is None:
        raise RuntimeError("cold_handoff ausente")
    key = ch.hash_key(path)
    sha = ch.hashes.get(key)
    if sha:
        return sha
    ch.ready_digest(path)                     # agenda o hash (idempotente) e devolve o cache
    task = ch.hash_tasks.get(key[0])
    if task is not None:
        try:
            await asyncio.shield(task)
        except Exception:                     # noqa: BLE001 - cache e otimizacao; falha cai no erro
            pass
        if ch.hash_key(path) == key and ch.hashes.get(key):
            return ch.hashes[key]
    raise RuntimeError("gguf sha256 indisponivel no cache")


async def _engine_model_sha(app, engine_path: str, fallback: str) -> tuple[str, str]:
    """`(sha256, caminho)` do GGUF **que a engine carregou** (t2616/C10).

    `engine_path` = `model_path` que o engine publica em `/props`; `fallback` = o caminho
    montado read-only no pool (`handoff_gguf_path`). O sha sai do arquivo que o pool CONSEGUE
    ler: se o path da engine existir localmente (mesmo mount), e' ele que manda; senao o
    fallback, que a config afirma ser o mesmo arquivo. Devolve `("", fallback)` quando nao
    houver como provar — quem chama decide entre recusar (`require`) e seguir na config.
    """
    for caminho in (engine_path, fallback):
        if not caminho:
            continue
        try:
            import os

            if not os.path.exists(caminho):
                continue
            return await _gguf_sha256(app, caminho), caminho
        except Exception:                     # noqa: BLE001 - proximo candidato
            continue
    return "", fallback


def _engine_identity(cfg, props: dict) -> dict | None:
    """Prova de identidade da ponta lida do `/props` (t2616/C10).

    Devolve `{"model_path", "ctx_slot", "np", "proof"}` com `proof` em `"engine"` (a engine
    publicou `model_path`), `"partial"` (publicou ctx/slots mas nao o path) ou `None` quando o
    `/props` nao prova nada. `ctx_slot` real = `n_ctx_slot` do `ik_llama`; senao `n_ctx // n_slots`
    (o `llama-server` de linha publica `default_generation_settings.n_ctx` por slot).
    """
    if not isinstance(props, dict) or not props:
        return None
    raw = props.get("model_path")
    model_path = raw.strip() if isinstance(raw, str) else ""
    slot = props.get("default_generation_settings")
    n_ctx_slot = 0
    for campo in ("n_ctx_slot",):
        valor = props.get(campo)
        if type(valor) is int and valor > 0:
            n_ctx_slot = int(valor)
    if n_ctx_slot <= 0 and isinstance(slot, dict):
        n_ctx = slot.get("n_ctx")
        if type(n_ctx) is int and n_ctx > 0:
            n_ctx_slot = int(n_ctx)
    np_real = 0
    for campo in ("n_slots",):
        valor = props.get(campo)
        if type(valor) is int and valor > 0:
            np_real = int(valor)
    if n_ctx_slot <= 0 and np_real > 0:
        total = props.get("n_ctx")
        if type(total) is int and total > 0:
            n_ctx_slot = int(total) // max(1, np_real)
    proof = "engine" if model_path else ("partial" if n_ctx_slot else None)
    if proof is None:
        return None
    return {"model_path": model_path, "ctx_slot": n_ctx_slot, "np": np_real, "proof": proof}


async def endpoint_facts(app, backend: str, model: str = "") -> EndpointFacts | None:
    """Identidade de uma ponta para o handoff: nunca vem da config, sempre do engine.
    Sem a epoch autenticada do filho (`state_contract.discover`) e `None`: handoff recusado."""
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
            # t2420: a chave efetivamente enviada vem do proprio cliente do router.
            sent_key = sent_key_of(manager.ctl)
        else:
            client = app.cold_handoff.operations_for(st)

            async def request(method, path, body=None, _st=st):
                return await app.cold_handoff.req(_st, method, path, body)

            key_env = getattr(cfg, "key_env", "") or ""
            sent_key = env_key(key_env)

        # t2420: 401 da descoberta vai ao journal.
        obs = auth_observer(backend=cfg.name, key=sent_key,
                            engine_epoch=lambda: getattr(st, "engine_epoch", None))
        extra = {"require_published": True} if getattr(cfg, "state_contract_require_published", False) else {}
        state = await state_contract.discover(request, client, observe=obs, **extra)
        # t2616/C10: a identidade sai do ENGINE quando ele a publica, nao so' da config.
        modo = str(getattr(cfg, "handoff_engine_identity", "off") or "off")
        prova = _engine_identity(cfg, state.get("props") or {})
        if modo != "off":
            recusa = _identity_refusal(modo, cfg, prova)
            if recusa:
                log.warning("units: identidade de %s recusada (%s): a engine nao provou o "
                            "modelo/ctx que a config declara; handoff e migracao ficam "
                            "recusados (t2616/C10)", backend, recusa)
                return None
        engine_path = str((prova or {}).get("model_path") or "")
        sha = ""
        if engine_path and engine_path != cfg.handoff_model_path and modo == "off":
            # sem prova exigida, um path divergente nao muda o comportamento anterior
            engine_path = ""
        if modo != "off" and engine_path:
            sha, _ = await _engine_model_sha(app, engine_path, cfg.handoff_gguf_path)
        if not sha:
            sha = await _gguf_sha256(app, cfg.handoff_gguf_path)
        ctx_slot = cfg.ctx_max or cfg.kv_unified_ctx
        np_slots = max(1, cfg.np)
        if modo != "off" and prova:
            if prova.get("ctx_slot"):
                ctx_slot = int(prova["ctx_slot"])
            if prova.get("np"):
                np_slots = max(1, int(prova["np"]))
    except Exception as exc:          # noqa: BLE001 - sem identidade nao ha handoff
        log.info("units: identidade de %s indisponivel (%s)", backend, type(exc).__name__)
        return None
    return EndpointFacts(
        model_path=(engine_path or cfg.handoff_model_path), gguf_sha256=sha,
        state_contract=state["state_contract"],
        ctx_slot=ctx_slot, np=np_slots,
        cache_type_k=cfg.handoff_preset.get("cache-type-k") or "q8_0",
        cache_type_v=cfg.handoff_preset.get("cache-type-v") or "q4_0",
        engine_epoch=str(state.get("engine_epoch") or ""),
        engine_kind=("strata" if getattr(cfg, "engine_kind", "") == "strata" else "fork"), **strata_rules.endpoint_identity(app, backend, model, cfg, client, state))


def _identity_refusal(modo: str, cfg, prova: dict | None) -> str:
    """Motivo pelo qual a prova de identidade do engine NAO serve ("" = serve) — t2616/C10.

    `require` e' fail-closed: sem `model_path` da engine igual ao que a config declara (nome do
    arquivo; o diretorio pode mudar entre CTs, o ARQUIVO nao), ou com ctx/slot real MENOR que o
    configurado, a ponta nao prova o que promete e o `endpoint_facts` devolve `None`. `prefer`
    aceita qualquer prova parcial e cai na config no que faltar.

    Por que pelo basename do arquivo: `model_path` e' o caminho DENTRO da engine (`/models/...`)
    e a config declara o mesmo arquivo no pool; dois quants diferentes do mesmo modelo tem nomes
    diferentes, dois paths do mesmo arquivo tem o mesmo nome. O sha256 continua sendo o gate
    entre as duas pontas (`check_v4_compatibility`).
    """
    nome_cfg = str(getattr(cfg, "handoff_model_path", "") or "").replace("\\", "/").rsplit("/", 1)[-1]
    if prova is None:
        return "props_sem_identidade" if modo == "require" else ""
    if modo == "prefer":
        return ""
    nome_engine = str(prova.get("model_path") or "").replace("\\", "/").rsplit("/", 1)[-1]
    if not nome_engine:
        return "engine_sem_model_path"
    if nome_cfg and nome_engine != nome_cfg:
        return f"engine_model_path_mismatch:{nome_engine}!={nome_cfg}"
    raio = int(prova.get("ctx_slot") or 0)
    esperado = int(getattr(cfg, "ctx_max", 0) or getattr(cfg, "kv_unified_ctx", 0) or 0)
    if esperado and raio and raio < esperado:
        return f"engine_ctx_slot_insuficiente:{raio}<{esperado}"
    return ""
