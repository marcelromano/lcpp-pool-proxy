"""Relógio virtual da bancada (DESENHO §4.3).

`VirtualClock` cumpre o mesmo contrato de `pool_proxy.clock.Clock` e é **opt-in**
(`App(cfg, clock=VirtualClock())`, `FakeEngine(clock=...)`). Duas formas de uso:

* `VirtualClock()` — modo automático (default): `sleep(s)` soma `s` ao instante
  lógico e devolve o controle ao loop (`await asyncio.sleep(0)`), sem espera de
  parede. O tempo lógico anda exatamente pelo custo modelado, na ordem em que as
  tarefas rodam -> determinístico e instantâneo.
* `VirtualClock(auto_advance=False)` — `sleep` fica pendente até `advance(dt)`
  (testes que querem controlar o instante manualmente).

`now()` nunca anda para trás e `advance()` resolve os sleeps vencidos em ordem de
prazo, então o resultado não depende do relógio de parede.
"""
from __future__ import annotations

import asyncio
import heapq


class VirtualClock:
    def __init__(self, start: float = 0.0, auto_advance: bool = True) -> None:
        self._now = float(start)
        self.auto_advance = auto_advance
        self._pending: list[tuple[float, int, asyncio.Future]] = []
        self._seq = 0
        self.sleeps = 0

    def now(self) -> float:
        return self._now

    async def sleep(self, s: float) -> None:
        s = max(0.0, float(s))
        self.sleeps += 1
        if self.auto_advance:
            self._now += s
            await asyncio.sleep(0)      # deixa as outras tarefas rodarem neste instante
            return
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        heapq.heappush(self._pending, (self._now + s, self._seq, fut))
        self._seq += 1
        await fut

    def advance(self, dt: float) -> float:
        """Avança o instante lógico em `dt`, resolvendo sleeps vencidos em ordem."""
        target = self._now + max(0.0, float(dt))
        while self._pending and self._pending[0][0] <= target:
            deadline, _, fut = heapq.heappop(self._pending)
            self._now = max(self._now, deadline)
            if not fut.done():
                fut.set_result(None)
        self._now = max(self._now, target)
        return self._now

    def pending(self) -> int:
        """Quantos `sleep` ainda estão pendentes (modo manual)."""
        return len(self._pending)
