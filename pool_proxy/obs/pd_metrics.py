"""Metricas do share automatico do `/pd` (mixin do `Metrics`, fora do ratchet)."""
from __future__ import annotations

from collections import defaultdict


def _lbl(**kw) -> str:
    return "{" + ",".join(f'{k}="{v}"' for k, v in kw.items()) + "}"


class PdMetricsMixin:
    def _pd_metrics_store(self) -> dict:
        store = self.__dict__.get("_pd_metrics_data")
        if store is None:
            store = {"switches": defaultdict(int),
                     "failures": defaultdict(int),
                     "state": {},
                     "on_seconds": defaultdict(float)}
            self.__dict__["_pd_metrics_data"] = store
        return store

    @property
    def pd_switches(self) -> dict[str, int]:
        return self._pd_metrics_store()["switches"]

    @property
    def pd_failures(self) -> dict[str, int]:
        return self._pd_metrics_store()["failures"]

    @property
    def pd_state(self) -> dict[str, int]:
        return self._pd_metrics_store()["state"]

    @property
    def pd_on_seconds(self) -> dict[str, float]:
        return self._pd_metrics_store()["on_seconds"]

    def pd_switch(self, backend: str, on: bool, on_seconds: float = 0.0) -> None:
        """Registra uma transicao do share automatico do `/pd`."""
        self.pd_switches[str(backend)] += 1
        self.pd_state[str(backend)] = 1 if on else 0
        if on_seconds and float(on_seconds) > 0.0:
            self.pd_on_seconds[str(backend)] += float(on_seconds)

    def pd_failure(self, backend: str) -> None:
        """Registra falha/timeout/400 no POST `/pd` do share automatico."""
        self.pd_failures[str(backend)] += 1

    def _pd_metrics_render(self) -> list[str]:
        data = self.__dict__.get("_pd_metrics_data")
        if not data:
            return []
        switches, failures = data["switches"], data["failures"]
        state, on_seconds = data["state"], data["on_seconds"]
        if not (switches or failures or state or on_seconds):
            return []
        o: list[str] = []
        o.append("# TYPE pool_pd_switches_total counter")
        for backend, n in sorted(switches.items()):
            o.append(f"pool_pd_switches_total{_lbl(backend=backend)} {n}")
        o.append("# TYPE pool_pd_failures_total counter")
        for backend, n in sorted(failures.items()):
            o.append(f"pool_pd_failures_total{_lbl(backend=backend)} {n}")
        o.append("# TYPE pool_pd_state gauge")
        for backend, n in sorted(state.items()):
            o.append(f"pool_pd_state{_lbl(backend=backend)} {int(n)}")
        o.append("# TYPE pool_pd_on_seconds_total counter")
        for backend, seconds in sorted(on_seconds.items()):
            o.append(f"pool_pd_on_seconds_total{_lbl(backend=backend)} {seconds:.3f}")
        return o
