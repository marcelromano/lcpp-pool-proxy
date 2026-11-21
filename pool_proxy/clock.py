"""Relógio injetável (DESENHO §4.3).

Contrato mínimo (`Clock`): `now()` e `sleep(s)`. O default é `SystemClock`, que é
exatamente `time.monotonic`/`asyncio.sleep` — injetar nada mantém o comportamento
atual. A bancada (`bench/clock.py`) fornece um relógio virtual determinístico; a
injeção é opt-in: `App(cfg, clock=...)`.

Regra do DESENHO (vale a partir das fatias que migram o caminho quente): nenhum
`time.monotonic()`/`asyncio.sleep()` cru dentro de `routing/`, `kv/dirty.py`,
`modes/` e `testjobs/`. Nesta fatia (F0) só a composição recebe o relógio.
"""
from __future__ import annotations

import asyncio
import time
from typing import Protocol


class Clock(Protocol):
    def now(self) -> float:
        """Instante monotônico em segundos (nunca anda para trás)."""
        ...

    async def sleep(self, s: float) -> None:
        """Espera `s` segundos no relógio deste Clock."""
        ...


class SystemClock:
    """Relógio de produção: idêntico a `time.monotonic` + `asyncio.sleep`."""

    def now(self) -> float:
        return time.monotonic()

    async def sleep(self, s: float) -> None:
        await asyncio.sleep(s)


SYSTEM = SystemClock()
