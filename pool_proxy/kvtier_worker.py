"""Event-driven LRU demoter; no polling, no engine actions, no cold eviction.

``retention_s`` (t1780) e o prazo entre dois passes de retencao; ``interval_s`` antigo
continua valendo como fallback.
"""
import asyncio

from .kvtier_phase import PhaseClock, engine_timings  # noqa: F401  (reexport para testes)


class TierWorker:
    def __init__(self, store, low_water_bytes=6*1024**3, collector=None, interval_s: float = 300.0,
                 recorder=None):
        if not 0 <= low_water_bytes < store.cap:
            raise ValueError('low water must be below hot cap')
        self.store, self.low_water = store, low_water_bytes
        self.collector = collector
        self.recorder = recorder  # PhaseRecorder do adapter (t1780/P5), opcional
        self.interval_s = interval_s
        self.event = asyncio.Event()
        self.idle = asyncio.Event()
        self.idle.set()
        self.required = 0
        self.stopping = False
        self.task = None
        self.last_error = None
        self.loop = None

    def start(self):
        if self.task is not None:
            raise RuntimeError('already started')
        self.loop = asyncio.get_running_loop()
        self.task = asyncio.create_task(self.run())

    def request(self, required_bytes=0):
        if self.stopping:
            return
        try:
            current = asyncio.get_running_loop()
        except RuntimeError:
            current = None
        if self.loop is not None and current is not self.loop:
            self.loop.call_soon_threadsafe(self._request, required_bytes)
        else:
            self._request(required_bytes)

    def _request(self, required_bytes):
        self.required = max(self.required, required_bytes)
        self.idle.clear()
        self.event.set()

    async def run(self):
        while True:
            try:
                await asyncio.wait_for(self.event.wait(), timeout=self.interval_s)
            except asyncio.TimeoutError:
                pass
            self.event.clear()
            required, self.required = self.required, 0
            if self.stopping:
                return
            try:
                if self.last_error:
                    continue  # explicit recovery/review must clear the error latch
                if hasattr(self.store, 'expire_retention'):
                    await asyncio.to_thread(self.store.expire_retention)
                if self.collector:
                    await asyncio.to_thread(self.collector)
                while not self.stopping:
                    stats = await asyncio.to_thread(self.store.stats)
                    target = min(self.low_water, max(0, self.store.cap-required-stats['reserved_bytes']))
                    if stats['hot_bytes'] <= target:
                        break
                    # t1780/P1: nao pedir MAIS demotion enquanto uma copia em voo ja
                    # vai liberar espaco. Sem isto o worker ve menos espaco livre do
                    # que vera depois e amplifica o trafego (modo de falha medido no
                    # fork: prefill 1,4k -> 34-77 tok/s).
                    if (getattr(self.store, 'inflight_accounting', False)
                            and stats.get('inflight_bytes')
                            and stats['hot_bytes'] - stats['inflight_bytes'] <= target):
                        await asyncio.to_thread(self.store.settle_inflight, 1.0)
                        continue
                    with PhaseClock() as clock:
                        try:
                            demoted = await self.store.demote_async()
                        except BaseException as exc:
                            self._record(clock, 'error', extra={'error': type(exc).__name__})
                            raise
                    self._record(clock, 'ok' if demoted else 'noop')
                    if demoted is None:
                        break  # all generations pinned/saving: explicit backpressure
                self.last_error = None
            except Exception as exc:
                # Owned copy intent is recovered before retry. Never spin on
                # disk-full or remove the only source to make room.
                self.last_error = repr(exc)
            finally:
                if not self.event.is_set():
                    self.idle.set()

    def _record(self, clock, outcome, extra=None):
        if self.recorder is None:
            return
        try:
            self.recorder.record('demote', outcome, clock.snapshot(),
                                 backend=None, key=None, extra=extra)
        except Exception:
            pass

    async def close(self):
        self.stopping = True
        self.event.set()
        if self.task:
            # Do not cancel a to_thread copy: drain it before releasing service.
            await asyncio.shield(self.task)
