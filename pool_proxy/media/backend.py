"""Ciclo de vida de um backend de midia: lease -> unit start -> health -> uso -> idle stop.

Uma unit por backend (opcao A da §3.2.3): o pool e' o controlador, o executor (estudio-voz,
ComfyUI) so' carrega e serve. Single-flight: pedidos concorrentes esperam o MESMO start.
Falha de start arma `backoff` (nao martela a unit). A descarga por ociosidade solta a unit
E o lease da placa. `fence()` derruba tudo antes de troca de setup.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Awaitable, Callable

from ..config.media import CPU, MediaBackendCfg
from .product import CardDemand, Lease, Refusal

log = logging.getLogger("pool_proxy.media")

#: run(action, backend_name) -> ok  (compativel com `units.EngineActuator.run`)
Actuator = Callable[[str, str], Awaitable[bool]]
#: probe(url) -> True se 200
Probe = Callable[[str], Awaitable[bool]]


class ManagedBackend:
    HEALTH_POLL_S = 1.0
    START_BACKOFF_S = 30.0

    def __init__(self, cfg: MediaBackendCfg, broker: Any, actuator: Actuator | None,
                 probe: Probe, *, idle_s: float = 300.0, exclusive: bool = False,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.cfg = cfg
        self.broker = broker
        self.actuator = actuator
        self.probe = probe
        self.idle_s = idle_s
        self.exclusive = exclusive
        self.clock = clock
        self.lock = asyncio.Lock()
        self.load_task: asyncio.Task | None = None
        self.ttl_task: asyncio.Task | None = None
        self.lease: Lease | None = None
        self.warm = bool(cfg.always_on)
        self.inflight = 0
        self.last_use = 0.0
        self.retry_at = 0.0
        self.last_load_s: float | None = None
        self.starts = 0
        self.stops = 0
        self.failures = 0
        self.last_error = ""
        #: unit possivelmente de pe (crash anterior): o 1o fence/stop reconcilia.
        self.need_stop = not cfg.always_on

    @property
    def name(self) -> str:
        return self.cfg.name

    @property
    def card(self) -> str:
        return self.cfg.card

    def demand(self, vram_mib: int | None = None) -> CardDemand:
        return CardDemand(self.cfg.card, int(self.cfg.vram_mib if vram_mib is None else vram_mib),
                          self.cfg.name, self.exclusive)

    @property
    def loading(self) -> bool:
        return self.load_task is not None and not self.load_task.done()

    def refusal(self) -> Refusal | None:
        """Motivo de recusa AGORA, sem efeito colateral (`None` = pode servir/subir)."""
        if self.warm:
            return None
        if self.exclusive and self.need_stop and self.lease is not None and not self.loading:
            return Refusal("unavailable", 10, "exclusive backend not stopped")
        if self.clock() < self.retry_at:
            return Refusal("backoff", max(1, int(self.retry_at - self.clock()) + 1),
                           self.last_error)
        if self.loading:
            return Refusal("loading", 5)
        if self.cfg.card == CPU and self.cfg.always_on:
            return None
        return self.broker.check(self.demand()) if self.lease is None else None

    async def ensure(self) -> Refusal | None:
        """Garante o backend pronto. Dispara/junta-se ao start; devolve recusa ou None."""
        if self.warm:
            return None
        async with self.lock:
            if self.warm:
                return None
            if self.clock() < self.retry_at:
                return Refusal("backoff", max(1, int(self.retry_at - self.clock()) + 1),
                               self.last_error)
            if not self.loading:
                if self.exclusive and self.need_stop and self.lease is not None:
                    return Refusal("unavailable", 10, "exclusive backend not stopped")
                if self.lease is None:
                    got = self.broker.acquire(self.demand())
                    if isinstance(got, Refusal):
                        return got
                    self.lease = got
                self.load_task = asyncio.ensure_future(self._start())
            task = self.load_task
        await asyncio.shield(task)
        if self.warm:
            return None
        return Refusal("start_failed", max(1, int(self.retry_at - self.clock()) + 1),
                       self.last_error)

    async def _start(self) -> None:
        t0 = self.clock()
        self.starts += 1
        ok = True
        if self.actuator is not None and not self.cfg.always_on:
            if self.exclusive and self.need_stop:
                # Recover a dedicated executor left active by a previous pool process.
                if not await self._stop_locked_free(release=False):
                    self.last_error = "orphan_stop_failed"
                    self.failures += 1
                    return
            self.need_stop = True
            ok = await self.actuator("start", self.cfg.name)
            if not ok:
                self.last_error = "unit_start"
        if ok:
            url = self.cfg.url.rstrip("/") + self.cfg.health_path
            deadline = t0 + float(self.cfg.ready_s)
            ok = False
            while self.clock() < deadline:
                if await self.probe(url):
                    ok = True
                    break
                await asyncio.sleep(self.HEALTH_POLL_S)
            if not ok:
                self.last_error = "ready_timeout"
        if ok:
            self.warm = True
            self.last_use = self.clock()
            self.last_load_s = self.clock() - t0
            self._arm_ttl()
            log.info("media: %s pronto em %.1fs", self.cfg.name, self.last_load_s)
            return
        self.failures += 1
        self.retry_at = self.clock() + self.START_BACKOFF_S
        log.error("media: start de %s falhou (%s)", self.cfg.name, self.last_error)
        await self._stop_locked_free()

    # ---- uso --------------------------------------------------------------
    def enter(self) -> None:
        self.inflight += 1
        self.last_use = self.clock()

    def leave(self) -> None:
        self.inflight = max(0, self.inflight - 1)
        self.last_use = self.clock()

    def _arm_ttl(self) -> None:
        if self.idle_s <= 0 or self.cfg.always_on:
            return
        if self.ttl_task is None or self.ttl_task.done():
            self.ttl_task = asyncio.ensure_future(self._ttl())

    async def _ttl(self) -> None:
        while self.warm:
            idle_for = self.clock() - self.last_use
            if self.inflight == 0 and idle_for >= self.idle_s:
                async with self.lock:
                    if self.warm and self.inflight == 0 and self.clock() - self.last_use >= self.idle_s:
                        log.info("media: %s ocioso %.0fs, descarregando", self.cfg.name, idle_for)
                        await self._stop_locked_free()
                return
            await asyncio.sleep(max(0.05, min(self.idle_s - idle_for, self.idle_s, 10.0)))

    async def _stop_locked_free(self, *, release: bool = True) -> bool:
        """Para a unit (se precisa) e solta o lease. Chamar com `self.lock` ou no start."""
        self.warm = bool(self.cfg.always_on)
        ok = True
        if self.need_stop and self.actuator is not None and not self.cfg.always_on:
            ok = await self.actuator("stop", self.cfg.name)
            self.stops += 1
            self.need_stop = not ok
        if release and self.lease is not None and (ok or not self.exclusive):
            self.broker.release(self.lease)
            self.lease = None
        return ok

    async def stop(self) -> bool:
        async with self.lock:
            return await self._stop_locked_free()

    async def fence(self, unit: str | None = None) -> bool:
        if unit is not None and unit not in (self.cfg.card, self.cfg.unit, self.cfg.name):
            return True
        if self.cfg.always_on:
            return True
        task = self.load_task
        if task is not None and not task.done():
            await asyncio.gather(asyncio.shield(task), return_exceptions=True)
        return await self.stop()

    async def close(self) -> None:
        if self.ttl_task is not None:
            self.ttl_task.cancel()
            await asyncio.gather(self.ttl_task, return_exceptions=True)
        await self.fence()

    def stats(self) -> dict[str, Any]:
        return {"card": self.cfg.card, "unit": self.cfg.unit, "warm": self.warm,
                "loading": self.loading, "inflight": self.inflight,
                "lease": self.lease is not None, "starts": self.starts, "stops": self.stops,
                "failures": self.failures, "last_load_s": self.last_load_s,
                "last_error": self.last_error,
                "backoff_s": max(0.0, round(self.retry_at - self.clock(), 1))}
