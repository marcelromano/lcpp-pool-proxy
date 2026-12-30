"""Interface de produto do pool, vista da midia (F-106 <-> F-870).

O F-870 (pool com unidades de placa modulares combinadas por demanda, design em
`ai_docs/design/pool-placas-modulares-20261210.md`) define a "Interface de produto". Ate'
o branch `fila-f870` publicar a dele, este modulo e' a PROPOSTA minima que os produtos de
midia consomem — tudo o que a midia pede do pool passa por `CardBroker`, e tudo o que o
pool pede da midia passa por `Product`. Trocar o broker local pelo do F-870 e' trocar uma
instancia, nao reescrever produto.

Contrato:

* `CardDemand(unit, vram_mib, owner, exclusive)` — o que um backend/estagio precisa;
* `CardBroker.acquire(demand) -> Lease | Refusal` — o pool decide (janela `gpu-run`,
  setup, turno de LLM, VRAM). `Refusal.reason` e' do vocabulario comum (`REASONS`);
* `Product.demands(...)`, `.fence(unit)`, `.stats()`, `.close()` — o pool consegue
  derrubar a midia antes de uma troca de setup e ler o estado sem conhecer o tipo.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

#: Recusas transitorias (valem espera com orcamento por motivo).
WAITABLE = ("window", "busy", "loading", "lease")
#: Recusas que nao voltam sozinhas dentro do orcamento.
FINAL = ("disabled", "setup", "vram", "start_failed", "backoff", "unknown_alias",
         "kill_switch", "queue_full", "unavailable")
REASONS = WAITABLE + FINAL


@dataclass(frozen=True)
class CardDemand:
    unit: str                 # `u-3090`, `u-rx`, `u-backend-e` ou `cpu`
    vram_mib: int
    owner: str                # backend/estagio que segura o lease
    exclusive: bool = False   # True = ninguem mais de midia na placa (ComfyUI grande)


@dataclass
class Lease:
    demand: CardDemand
    token: int


@dataclass(frozen=True)
class Refusal:
    reason: str
    retry_after_s: int = 10
    detail: str = ""

    @property
    def waitable(self) -> bool:
        return self.reason in WAITABLE


class CardBroker(Protocol):
    def check(self, demand: CardDemand) -> Refusal | None: ...
    def acquire(self, demand: CardDemand) -> Lease | Refusal: ...
    def release(self, lease: Lease) -> None: ...
    def snapshot(self) -> dict[str, Any]: ...


class Product(Protocol):
    name: str
    kind: str

    def demands(self) -> list[CardDemand]: ...
    async def fence(self, unit: str | None = None) -> bool: ...
    def stats(self) -> dict[str, Any]: ...
    async def close(self) -> None: ...


@dataclass
class ProductStats:
    """Contador comum (alimenta `/pool/media/stats` e `/metrics`)."""
    requests: int = 0
    served: int = 0
    refused: dict[str, int] = field(default_factory=dict)
    waits_s: list[float] = field(default_factory=list)
    last_reason: str = ""
    last_backend: str = ""

    def refuse(self, reason: str) -> None:
        self.refused[reason] = self.refused.get(reason, 0) + 1
        self.last_reason = reason

    def wait(self, s: float) -> None:
        self.waits_s.append(round(s, 3))
        del self.waits_s[:-200]

    def as_dict(self) -> dict[str, Any]:
        w = sorted(self.waits_s)
        p50 = w[len(w) // 2] if w else None
        return {"requests": self.requests, "served": self.served, "refused": dict(self.refused),
                "wait_p50_s": p50, "wait_max_s": (w[-1] if w else None),
                "last_reason": self.last_reason, "last_backend": self.last_backend}
