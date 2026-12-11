"""Broker local de placas para a midia (implementacao da `CardBroker` ate' o F-870).

Regras (§6 do plano): uma placa, um dono — a midia so' entra se o `gate` do pool (janela
`gpu-run`, setup, turno de LLM) liberar e a soma dos leases couber na VRAM da placa; lease
`exclusive` (ComfyUI) nao divide placa com outro lease de midia. `cpu` nunca recusa.
"""
from __future__ import annotations

import itertools
from typing import Any, Callable

from .presets import card_vram
from .product import CardDemand, Lease, Refusal

#: gate(unit) -> motivo de recusa do POOL (window/busy/setup/unavailable) ou None.
Gate = Callable[[str], "str | None"]


class LocalCardBroker:
    def __init__(self, gate: Gate | None = None, cards: dict[str, int] | None = None,
                 retry_after_s: Callable[[str, str], int] | None = None, *,
                 demand_gate: Callable[[CardDemand], str | None] | None = None,
                 exclusive_cards: dict[str, int] | None = None) -> None:
        self.gate = gate or (lambda unit: None)
        self.demand_gate = demand_gate or (lambda demand: None)
        self.cards = dict(cards or {})
        self.exclusive_cards = self.cards if exclusive_cards is None else dict(exclusive_cards)
        self.retry_after_s = retry_after_s or (lambda unit, reason: 10)
        self._leases: dict[str, dict[int, Lease]] = {}
        self._ids = itertools.count(1)

    def _held(self, unit: str) -> list[Lease]:
        return list(self._leases.get(unit, {}).values())

    def check(self, demand: CardDemand) -> Refusal | None:
        if demand.unit == "cpu":
            return None
        reason = self.gate(demand.unit) or self.demand_gate(demand)
        if reason:
            return Refusal(reason, self.retry_after_s(demand.unit, reason))
        held = [l for l in self._held(demand.unit) if l.demand.owner != demand.owner]
        if held and (demand.exclusive or any(l.demand.exclusive for l in held)):
            return Refusal("lease", self.retry_after_s(demand.unit, "lease"),
                           detail=",".join(l.demand.owner for l in held))
        total = card_vram(demand.unit, self.exclusive_cards if demand.exclusive else self.cards)
        used = sum(l.demand.vram_mib for l in held)
        if total <= 0 or used + demand.vram_mib > total:
            return Refusal("vram", self.retry_after_s(demand.unit, "vram"),
                           detail=f"{used}+{demand.vram_mib}>{total}")
        return None

    def acquire(self, demand: CardDemand) -> Lease | Refusal:
        for lease in self._held(demand.unit):
            if lease.demand.owner == demand.owner:
                return lease          # idempotente por dono
        why = self.check(demand)
        if why is not None:
            return why
        lease = Lease(demand, next(self._ids))
        self._leases.setdefault(demand.unit, {})[lease.token] = lease
        return lease

    def release(self, lease: Lease) -> None:
        self._leases.get(lease.demand.unit, {}).pop(lease.token, None)

    def snapshot(self) -> dict[str, Any]:
        return {unit: [{"owner": l.demand.owner, "vram_mib": l.demand.vram_mib,
                        "exclusive": l.demand.exclusive} for l in ls.values()]
                for unit, ls in self._leases.items() if ls}


def scheduler_gate(app: Any, setups: list[str] | None = None) -> Gate:
    """Gate a partir do `GlobalScheduler` do pool (mesmas travas do `embed._refusal`).

    Fail-closed: sem scheduler ou sem a fila `gpu-run` legivel, placa de GPU e' `window`.
    """
    def gate(unit: str) -> str | None:
        s = getattr(app, "scheduler", None)
        if s is None or not getattr(app, "_started", False):
            return "setup"
        if getattr(s, "switching", False):
            return "setup"
        if setups and getattr(s, "setup", None) not in setups:
            return "setup"
        w = getattr(s, "gpu_windows", None)
        try:
            if w is None or not w.enabled or w.fine_active or w.blocked((unit,)):
                return "window"
        except Exception:      # noqa: BLE001 - leitura da fila nunca derruba o pedido
            return "window"
        board = (getattr(s, "boards", None) or {}).get(unit)
        if board is not None:
            if getattr(board, "draining", False) or getattr(board, "switching", False):
                return "busy"
            if getattr(board, "inflight", 0):
                return "busy"
        return None
    return gate
