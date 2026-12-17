"""F-870: pool por placas modulares — presets por placa combinados por demanda.

Desenho: `ai_docs/design/pool-placas-modulares-20261210.md`. Flag
`units.scheduler.modular: off|shadow|active` (default `off` = este modulo nem e' instanciado).

Tres camadas, as duas primeiras PURAS (sem I/O, testaveis em CPU):

* `build_cfg(units_cfg)`  — traduz `units.modes` + `units.actuator` + bloco `units.modular`
  em slots (placas logicas), presets e combinacoes nomeadas (os setups antigos, compat).
* `plan(cfg, state, now)` — decide o alvo por placa (enumeracao + pontuacao + histerese).
* `ModularShadow`         — liga o planner ao `GlobalScheduler`: sombra (loga divergencia) ou
  ativo-compat (executa so' alvos que sao uma combinacao nomeada).
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

log = logging.getLogger("pool_proxy.modular")

from .config.modular import (  # noqa: F401  (superficie publica do planner)
    DEFAULT_EXCLUDE_NAMED, DEFAULT_EXTRA_PRESETS, DEFAULT_SLOTS, MODES, ModularCfg, Preset,
    SlotCfg, Weights, build_cfg, combo_of, named_for,
)


# --------------------------------------------------------------------------- estado

@dataclass
class ProductDemand:
    queued: int = 0                 # pedidos na fila (ou recusados aguardando) agora
    waiting_s: float = 0.0          # espera do mais antigo
    rate: float = 0.0               # trafego recente normalizado (ex.: pedidos/min na janela)
    live_sessions: int = 0          # sessoes vivas (KV quente) do produto
    ctx_need: int = 0               # maior ctx pedido na fila (0 = qualquer)
    idle_s: float = math.inf        # desde o ultimo uso do produto


@dataclass
class ParkState:
    assign: dict[str, str] = field(default_factory=dict)        # slot -> preset atual
    last_switch_end: dict[str, float] = field(default_factory=dict)  # unidade fisica -> ts
    fenced: set[str] = field(default_factory=set)              # unidades com ticket gpu-run
    switching: bool = False
    demand: dict[str, ProductDemand] = field(default_factory=dict)
    live: dict[str, int] = field(default_factory=dict)          # preset -> sessoes vivas
    busy: set[str] = field(default_factory=set)
    entered_at: float = 0.0
    preset_since: dict[str, float] = field(default_factory=dict)


@dataclass
class Plan:
    target: dict[str, str]
    current: dict[str, str]
    changes: list[tuple[str, str | None, str | None, float]] = field(default_factory=list)
    migrations: list[tuple[str, str, str, bool]] = field(default_factory=list)
    prefetch: list[str] = field(default_factory=list)
    held: list[str] = field(default_factory=list)
    named: str | None = None
    score: float = 0.0
    current_score: float = 0.0
    reason: str = "keep"

    @property
    def switch(self) -> bool:
        return bool(self.changes)

    def as_dict(self) -> dict[str, Any]:
        return {"target": dict(self.target), "current": dict(self.current),
                "changes": [list(c) for c in self.changes],
                "migrations": [list(m) for m in self.migrations],
                "prefetch": list(self.prefetch), "held": list(self.held),
                "named": self.named, "score": round(self.score, 4),
                "current_score": round(self.current_score, 4), "reason": self.reason}


# --------------------------------------------------------------------------- planner

def _frozen_units(cfg: ModularCfg, st: ParkState, now: float,
                  target_hint: dict[str, str] | None = None) -> dict[str, str]:
    """Unidade fisica -> motivo do congelamento (fence, troca em curso, histerese)."""
    out: dict[str, str] = {}
    all_units = {u for s in cfg.slots.values() for u in s.units}
    occupied = {u for s, p in st.assign.items() if p for u in cfg.phys(s)}
    for u in all_units:
        if u in st.fenced:
            out[u] = "fence"
            continue
        if st.switching:
            out[u] = "switching"
            continue
        end = st.last_switch_end.get(u)
        if end is None:
            continue
        # piso da placa: o maior entre os slots que a contem; entrada (placa vazia) usa o
        # piso de entrada.
        ivs = []
        for s in cfg.slots.values():
            if u in s.units:
                ivs.append(s.min_switch_interval_s if u in occupied else s.entry_interval())
        iv = max(ivs) if ivs else 0.0
        if now - end < iv:
            out[u] = f"hysteresis:{iv - (now - end):.0f}s"
    return out


def _candidates(cfg: ModularCfg, current: dict[str, str],
                frozen: set[str]) -> list[dict[str, str]]:
    """Todas as combinacoes viaveis que mantem intactas as unidades congeladas."""
    slots = sorted(cfg.slots)
    by_slot: dict[str, list[str]] = {s: [] for s in slots}
    for p in cfg.presets.values():
        if not p.declared_only and (not cfg.modular_slots or
                                    (p.kind == "engine" and p.backend and p.systemd_unit)):
            by_slot[p.slot].append(p.name)
    # Slots atuais que tocam unidade congelada sao FIXOS (o preset fica onde esta').
    fixed = {s: p for s, p in current.items() if p and cfg.phys(s) & frozen}
    fixed_units = {u for s in fixed for u in cfg.phys(s)}
    out: list[dict[str, str]] = []

    def rec(i: int, used: frozenset[str], acc: dict[str, str]) -> None:
        if i == len(slots):
            # unidade congelada VAZIA tem de continuar vazia
            if (used - fixed_units) & frozen:
                return
            names = set(acc.values())
            if cfg.modular_slots and acc in cfg.excluded and acc not in cfg.named.values():
                return
            if any(ex <= names for ex in cfg.exclusions):
                return
            out.append(dict(acc))
            return
        s = slots[i]
        if s in fixed:
            acc[s] = fixed[s]
            rec(i + 1, used | cfg.phys(s), acc)
            del acc[s]
            return
        rec(i + 1, used, acc)   # slot vazio
        ph = cfg.phys(s)
        if ph & used or ph & fixed_units:
            return
        for p in sorted(by_slot[s]):
            acc[s] = p
            rec(i + 1, used | ph, acc)
            del acc[s]

    rec(0, frozenset(), {})
    return out


def _weight(cfg: ModularCfg, d: ProductDemand) -> float:
    base = d.queued + d.rate
    if base <= 0:
        return 0.0
    return base * (1.0 + d.waiting_s / cfg.weights.starvation_s)


def score(cfg: ModularCfg, st: ParkState, combo: dict[str, str]) -> float:
    w = cfg.weights
    total = 0.0
    for prod, d in st.demand.items():
        wp = _weight(cfg, d)
        if wp <= 0:
            continue
        cap = 0.0
        for s, pn in combo.items():
            p = cfg.presets[pn]
            if p.product != prod or cfg.phys(s) & st.fenced:
                continue
            if d.ctx_need and p.ctx and p.ctx < d.ctx_need:
                continue
            cap += p.capacity
        need = max(1, d.queued + d.live_sessions)
        total += wp * min(1.0, cap / need)
    # custo de troca
    cur = {s: p for s, p in st.assign.items() if p}
    entering = [p for s, p in combo.items() if cur.get(s) != p]
    leaving = [p for s, p in cur.items() if combo.get(s) != p]
    cost_s = sum(cfg.presets[p].switch_in_s for p in entering) + \
        sum(cfg.presets[p].stop_s for p in leaving if p in cfg.presets)
    total -= w.switch_cost * cost_s
    if cfg.modular_slots:
        base_products = {cfg.presets[p].product for p in combo_of(cfg, cfg.base).values()}
        missing = base_products - {cfg.presets[p].product for p in combo.values()}
        total -= len(missing) * (1.0 + w.margin)
    # sessoes vivas
    keep = set(combo.values())
    for pn in leaving:
        n = st.live.get(pn, 0)
        if not n or pn not in cfg.presets:
            continue
        total -= n * (w.live_warm if _warm_dest(cfg, pn, keep) else w.live_cold)
    return total


def _warm_dest(cfg: ModularCfg, pn: str, keep: Iterable[str]) -> str | None:
    src = cfg.presets[pn]
    for k in sorted(keep):
        if k == pn:
            continue
        dst = cfg.presets[k]
        if dst.product == src.product and dst.gguf == src.gguf and dst.kind == "engine":
            return k
    return None


def _idle_protected(cfg: ModularCfg, st: ParkState, combo: dict[str, str]) -> str:
    """Preset usado ha' menos de `idle_s` so' sai se o SUBSTITUTO tem fila real."""
    for s, pn in st.assign.items():
        if not pn or combo.get(s) == pn or pn not in cfg.presets:
            continue
        p = cfg.presets[pn]
        d = st.demand.get(p.product)
        if d is None or d.idle_s >= cfg.slots[s].idle_s:
            continue
        # algum preset do mesmo produto continua? entao a saida nao tira o produto do ar
        if any(cfg.presets[q].product == p.product for q in combo.values()):
            continue
        newcomers = [cfg.presets[q] for t, q in combo.items()
                     if st.assign.get(t) != q and cfg.phys(t) & cfg.phys(s)]
        if not any(st.demand.get(n.product, ProductDemand()).queued > 0 for n in newcomers):
            return f"idle_protect:{pn}"
    return ""


def _best(cfg: ModularCfg, st: ParkState, cands: list[dict[str, str]]):
    best, best_sc = None, -math.inf
    for c in cands:
        if _idle_protected(cfg, st, c):
            continue
        sc = score(cfg, st, c)
        # desempate deterministico: menos trocas, depois nome
        key = (sc, -sum(1 for s, p in c.items() if st.assign.get(s) != p),
               tuple(sorted(c.items())))
        if best is None or key > best[0]:
            best, best_sc = (key, c), sc
    return (best[1] if best else None), best_sc


def plan(cfg: ModularCfg, st: ParkState, now: float) -> Plan:
    cur = {s: p for s, p in st.assign.items() if p}
    cur_sc = score(cfg, st, cur)
    frozen = _frozen_units(cfg, st, now)
    cands = _candidates(cfg, cur, set(frozen))
    if cur not in cands:
        cands.append(dict(cur))
    tgt, sc = _best(cfg, st, cands)
    if tgt is None:
        tgt, sc = dict(cur), cur_sc
    pl = Plan(target=dict(cur), current=dict(cur), score=cur_sc, current_score=cur_sc)

    # alvo ideal ignorando histerese (mas nunca fence): base do prefetch/held
    hard = {u for u, why in frozen.items() if why == "fence" or why == "switching"}
    free, free_sc = _best(cfg, st, _candidates(cfg, cur, hard) + [dict(cur)])

    if tgt != cur and sc - cur_sc > cfg.weights.margin:
        pl.target, pl.score, pl.reason = tgt, sc, "demand"
    elif free and free != cur and free_sc - cur_sc > cfg.weights.margin:
        pl.held = sorted({f"{u}:{why}" for u, why in frozen.items()
                          if any(u in cfg.phys(s) for s in set(free) | set(cur)
                                 if free.get(s) != cur.get(s))})
        pl.prefetch = sorted(p for s, p in free.items() if cur.get(s) != p)
        pl.reason = "held"
    if cfg.modular_slots:
        base = combo_of(cfg, cfg.base)
        displaced = [(s, p) for s, p in cur.items() if base.get(s) != p]
        idle = all(p not in st.busy and st.demand.get(cfg.presets[p].product,
                   ProductDemand()).queued == 0 and min(now - st.preset_since.get(p, st.entered_at),
                   st.demand.get(cfg.presets[p].product, ProductDemand()).idle_s)
                   >= cfg.slots[s].idle_s for s, p in displaced)
        needs = [d for prod, d in st.demand.items() if d.queued and not any(
            cfg.presets[p].product == prod and cfg.presets[p].ctx >= d.ctx_need
            for p in base.values())]
        has_demand = any(_weight(cfg, d) > 0 for d in st.demand.values()) or any(st.live.values())
        if base and cur != base and idle and not needs:
            if base in cands and (pl.reason != "demand" or not has_demand):
                pl.target, pl.score, pl.reason = base, score(cfg, st, base), "idle_base"
                pl.held.clear()
            elif pl.reason != "demand":
                pl.target, pl.reason = cur, "held"
                pl.held.append("idle_base_fenced")
    for s in sorted(set(cur) | set(pl.target)):
        a, b = cur.get(s), pl.target.get(s)
        if a != b:
            cost = (cfg.presets[b].switch_in_s if b else 0.0) + \
                (cfg.presets[a].stop_s if a in cfg.presets else 0.0)
            pl.changes.append((s, a, b, cost))
    keep = set(pl.target.values())
    for s, a, b, _ in pl.changes:
        if a and a in cfg.presets and st.live.get(a):
            dst = _warm_dest(cfg, a, keep)
            pl.migrations.append((cfg.presets[a].product, a, dst or "vault", bool(dst)))
    pl.named = named_for(cfg, pl.target)
    return pl


# --------------------------------------------------------------------------- scheduler

class ModularShadow:
    """Liga o planner ao `GlobalScheduler`. Sombra: loga divergencia; ativo: compat."""

    def __init__(self, cfg: ModularCfg, scheduler: Any,
                 clock: Callable[[], float] | None = None) -> None:
        import time
        self.cfg = cfg
        self.sched = scheduler
        self.clock = clock or time.monotonic
        self.last: Plan | None = None
        self.last_eval = -math.inf
        self.last_setup: str | None = getattr(scheduler, "setup", None)
        self.last_switch_end: dict[str, float] = {}
        self.last_use: dict[str, float] = {}
        self.agree = 0
        self.diverge = 0
        self.divergences = 0
        self.applied = 0
        self.failed = 0
        self.held_unnamed = 0
        self._last_logged: tuple | None = None
        self.entered_at = self.clock()
        self.preset_since: dict[str, float] = {}
        self.non_base_since: float | None = None
        self.held_reason: tuple[str, ...] = ()

    def _assignment(self, setup):
        if self.cfg.modular_slots:
            runtime = getattr(getattr(self.sched, "unit_router", None), "runtime_modes", {})
            if setup in runtime:
                presets = (self.cfg.presets.get(p.backend) for p in runtime[setup].placements)
                return {p.slot: p.name for p in presets if p is not None}
        return combo_of(self.cfg, setup)

    def _observe_held(self, pl):
        reasons = tuple(sorted(set(pl.held)))
        if reasons != self.held_reason and reasons:
            log.warning("modular: held setup=%s motivo=%s non_base_age_s=%s",
                        self.last_setup, reasons, self._non_base_age())
        self.held_reason = reasons

    def _non_base_age(self):
        return None if self.non_base_since is None else max(0., self.clock() - self.non_base_since)

    @property
    def active(self) -> bool:
        return self.cfg.mode == "active"

    def note_use(self, product: str | None) -> None:
        if product:
            self.last_use[product] = self.clock()

    def note_demand(self, product: str | None) -> None:
        self.note_use(product)

    # ---- estado ------------------------------------------------------------
    def state(self, now: float) -> ParkState:
        sch = self.sched
        setup = getattr(sch, "setup", None)
        if setup != self.last_setup:
            self._observe_switch(self.last_setup, setup, now)
        assign = self._assignment(setup)
        if self.cfg.modular_slots:
            if assign == combo_of(self.cfg, self.cfg.base):
                self.non_base_since = None
            elif self.non_base_since is None:
                self.non_base_since = now
        fenced: set[str] = set()
        gw = getattr(sch, "gpu_windows", None)
        for s in self.cfg.slots.values():
            for u in s.units:
                try:
                    if gw is not None and gw.blocked([u]):
                        fenced.add(u)
                except Exception:
                    if self.cfg.modular_slots:
                        fenced.add(u)
        demand: dict[str, ProductDemand] = {}
        for q in list(getattr(sch, "queue", ()) or ()):
            prod = getattr(q, "product", None)
            if not prod or getattr(q, "dispatched", False) or getattr(q, "cancelled", False):
                continue
            d = demand.setdefault(prod, ProductDemand())
            d.queued += 1
            d.waiting_s = max(d.waiting_s, now - float(getattr(q, "enqueued_at", now)))
            d.ctx_need = max(d.ctx_need, int(getattr(q, "prompt_tokens", 0)) +
                             int(getattr(q, "max_tokens", 0)))
        tr = getattr(sch, "traffic", None)
        if tr is not None:
            try:
                for prod, info in (tr.win.demand() or {}).items():
                    d = demand.setdefault(prod, ProductDemand())
                    d.rate += float(info.get("requests", 0)) / 10.0
                    d.queued += int(info.get("unserved", 0))
            except Exception:
                pass
        for prod, ts in self.last_use.items():
            demand.setdefault(prod, ProductDemand()).idle_s = now - ts
        self.preset_since = {p: self.preset_since.get(p, now) for p in assign.values()}
        boards = getattr(sch, "boards", {})
        busy = {pn for pn in assign.values() if (b := boards.get(self.cfg.presets[pn].backend))
                and (b.inflight or b.queued)}
        return ParkState(assign=assign, busy=busy, entered_at=self.entered_at,
                         preset_since=dict(self.preset_since), last_switch_end=dict(self.last_switch_end),
                         fenced=fenced, switching=bool(getattr(sch, "switching", False)),
                         demand=demand)

    def _observe_switch(self, frm: str | None, to: str | None, now: float) -> None:
        a, b = self._assignment(frm), self._assignment(to)
        self.entered_at = now
        for s in set(a) | set(b):
            if a.get(s) != b.get(s):
                for u in self.cfg.phys(s):
                    self.last_switch_end[u] = now
        if self.last is not None and self.last.switch:
            if self.last.named == to or (self.cfg.modular_slots and self.last.target == b):
                self.agree += 1
            else:
                self.diverge += 1
                log.info("modular: dono trocou %s -> %s; modular queria %s (%s)",
                         frm, to, self.last.named or self.last.target, self.last.reason)
        self.last_setup = to

    # ---- ciclo -------------------------------------------------------------
    async def tick(self) -> Plan | None:
        """Um ciclo da sombra. NUNCA levanta: e' observacao, nao pode derrubar o dono.

        Quem chama e' o laco do `GlobalScheduler`, no MESMO `try` de `_on_demand_tick` e
        `_load_switch_tick` e ANTES deles — uma excecao aqui pularia a decisao do dono
        naquele ciclo e, se fosse sistemica (estado inesperado de fila/placa), para sempre.
        Falhou: loga o traceback e devolve None; o proximo ciclo tenta de novo.
        """
        try:
            return await self._tick()
        except Exception:                      # noqa: BLE001 — sombra nao derruba o pool
            log.exception("modular: erro no ciclo da sombra (seguindo)")
            return None

    async def _tick(self) -> Plan | None:
        now = self.clock()
        if now - self.last_eval < self.cfg.eval_interval_s:
            return None
        self.last_eval = now
        st = self.state(now)
        pl = plan(self.cfg, st, now)
        self.last = pl
        if pl.switch:
            key = (tuple(sorted(pl.target.items())), pl.reason)
            if key != self._last_logged:
                self.divergences += 1
                log.info("modular: divergencia setup=%s alvo=%s (%s) mudancas=%s migr=%s",
                         self.last_setup, pl.named or pl.target, pl.reason, pl.changes,
                         pl.migrations)
                self._last_logged = key
        if self.active and self.cfg.modular_slots and getattr(self.sched, "actuation_uncertain", False):
            reconcile = getattr(self.sched, "reconcile_physical_occupancy", None)
            if reconcile is not None:
                await reconcile()
            if getattr(self.sched, "actuation_uncertain", False):
                pl.held.append("physical_state_unknown")
            else:
                pl.held.append("physical_reconciled")
            self._observe_held(pl)
            return pl
        broken = getattr(getattr(self.sched, "unit_router", None), "broken", False)
        if self.cfg.modular_slots and broken and getattr(
                self.sched.unit_router, "broken_boot", False):
            # F-936 follow-up: boot falhou (engine ainda carregando /health nao pronto).
            # Re-tenta a mesma prova; `broken` so' limpa com ocupacao exata provada.
            reconcile = getattr(self.sched, "reconcile_physical_occupancy", None)
            if reconcile is not None:
                await reconcile()
        broken = getattr(getattr(self.sched, "unit_router", None), "broken", False)
        if self.cfg.modular_slots and (broken or (not st.assign and self.last_setup != "modular:")):
            pl.held.append("unknown_or_excluded_occupancy")
            self._observe_held(pl)
            return pl
        if not self.active or not pl.switch:
            self._observe_held(pl)
            return pl
        if getattr(getattr(self.sched, "unit_router", None), "pinned", False):
            pl.held.append("pinned")
            self._observe_held(pl)
            return pl
        if self.cfg.modular_slots:
            ok = await self.sched.switch_modular_slots(self.last_setup, pl)
            if not ok:
                pl.held.append(getattr(getattr(self.sched, "last_refusal", None),
                                        "reason", "slot_preflight"))
                self.failed += 1
            else:
                self.applied += 1
                self.state(self.clock())  # update age and changed-unit dwell at completion
            self._observe_held(pl)
            return pl
        if not pl.named:
            self.held_unnamed += 1
            pl.held.append("sem_combinacao_nomeada")
            self._observe_held(pl)
            return pl
        run = getattr(self.sched, "_run_setup_switch", None)
        if run is None:
            return pl
        ok = await run(pl.named, "modular:" + pl.reason, origin="modular")
        if ok:
            self.applied += 1
        else:
            self.failed += 1
        return pl

    def snapshot(self) -> dict[str, Any]:
        return {"mode": self.cfg.mode, "last": self.last.as_dict() if self.last else None,
                "agree": self.agree, "diverge": self.diverge,
                "divergences": self.divergences, "applied": self.applied,
                **({"base": self.cfg.base, "non_base_age_s": self._non_base_age(),
                    "held_reason": list(self.held_reason)} if self.cfg.modular_slots else {}),
                "failed": self.failed, "held_unnamed": self.held_unnamed,
                "slots": {n: list(s.units) for n, s in self.cfg.slots.items()},
                "presets": sorted(self.cfg.presets), "named": sorted(self.cfg.named)}
