"""Ganchos de extensao.

SlotProbe (implementado em probe.py): consulta o `prefix_hash` do /slots (patch exp24 do
llama-server) para saber qual backend ja tem o prefixo da conversa em cache.

O antigo `HandoffPlanner`/`NullHandoff` foi removido na F1 (t1937): o ponto de chamada
`before_forward` nunca teve implementacao (era um no-op) e o handoff real e o
`ColdHandoff` (`handoff.py`), chamado direto pelo `App`.
"""
from __future__ import annotations

from typing import Any, Protocol, Sequence


class SlotProbe(Protocol):
    async def analyze(self, backends: Sequence[Any], body: dict) -> Any:
        """ProbeResult (pool_proxy.probe): tokens exatos do prompt e afinidade por backend."""


class NullSlotProbe:
    async def analyze(self, backends, body):
        from .probe import ProbeResult
        return ProbeResult()
