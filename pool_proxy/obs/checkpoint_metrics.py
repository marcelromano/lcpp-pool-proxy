"""Metricas da politica 1 (save adiado): mixin do `Metrics` (fora do ratchet de metrics.py)."""
from __future__ import annotations

import math
from collections import defaultdict


class CheckpointMetricsMixin:
    def _checkpoint_metrics_store(self) -> dict:
        store = self.__dict__.get("_checkpoint_metrics_data")
        if store is None:
            store = {"events": defaultdict(int),
                     "pause_s": defaultdict(float),
                     "pause_n": defaultdict(int)}
            self.__dict__["_checkpoint_metrics_data"] = store
        return store

    @property
    def scheduler_checkpoint_events(self) -> dict:
        return self._checkpoint_metrics_store()["events"]

    @property
    def scheduler_checkpoint_pause_seconds(self) -> dict:
        return self._checkpoint_metrics_store()["pause_s"]

    @property
    def scheduler_checkpoint_pause_count(self) -> dict:
        return self._checkpoint_metrics_store()["pause_n"]

    def scheduler_checkpoint_event(self, event: str, reason: str, n: int = 1) -> None:
        try:
            passo = int(n)
        except (TypeError, ValueError):
            return
        if passo > 0:
            self.scheduler_checkpoint_events[(str(event), str(reason))] += passo

    def scheduler_checkpoint_pause(self, reason: str, seconds: float) -> None:
        try:
            segundos = float(seconds)
        except (TypeError, ValueError):
            return
        if not math.isfinite(segundos) or segundos < 0:
            return
        r = str(reason)
        self.scheduler_checkpoint_pause_seconds[r] += segundos
        self.scheduler_checkpoint_pause_count[r] += 1

    def _checkpoint_counters_payload(self) -> dict:
        data = self.__dict__.get("_checkpoint_metrics_data")
        if not data:
            return {"checkpoint_idle": [], "checkpoint_pause": []}
        ev, ps, pn = data["events"], data["pause_s"], data["pause_n"]
        return {
            "checkpoint_idle": [[e, r, n] for (e, r), n in sorted(ev.items())],
            "checkpoint_pause": [[r, round(float(ps.get(r, 0.0) or 0.0), 6), int(pn.get(r, 0) or 0)]
                                 for r in sorted(set(ps) | set(pn))],
        }

    def _restore_checkpoint_counters(self, data: dict) -> int:
        if not isinstance(data, dict):
            return 0
        restored = 0
        for row in data.get("checkpoint_idle") or ():
            try:
                event, reason, n = row
                n = int(n)
            except (TypeError, ValueError):
                continue
            if n > 0:
                self.scheduler_checkpoint_events[(str(event), str(reason))] += n
                restored += 1
        for row in data.get("checkpoint_pause") or ():
            try:
                reason, total, n = row
                total, n = float(total), int(n)
            except (TypeError, ValueError):
                continue
            if math.isfinite(total) and total >= 0 and n > 0:
                key = str(reason)
                self.scheduler_checkpoint_pause_seconds[key] += total
                self.scheduler_checkpoint_pause_count[key] += n
                restored += 1
        return restored

    def _checkpoint_metrics_render(self) -> list[str]:
        data = self.__dict__.get("_checkpoint_metrics_data")
        if not data:
            return []
        o: list[str] = []
        ev, ps, pn = data["events"], data["pause_s"], data["pause_n"]
        if ev:
            o.append("# HELP pool_scheduler_checkpoint_idle_total Decisoes da politica 1 "
                     "(save do turno adiado/ocioso/teto): event=saved|deferred|dropped|failed.")
            o.append("# TYPE pool_scheduler_checkpoint_idle_total counter")
            for (event, reason), v in sorted(ev.items()):
                o.append(f'pool_scheduler_checkpoint_idle_total'
                         f'{{event="{event}",reason="{reason}"}} {v}')
        if pn:
            o.append("# HELP pool_scheduler_checkpoint_pause_seconds Pausa (s) aguardando o "
                     "save do KV na engine, por caminho (turn|idle|max_age).")
            o.append("# TYPE pool_scheduler_checkpoint_pause_seconds summary")
            for reason, n in sorted(pn.items()):
                o.append(f'pool_scheduler_checkpoint_pause_seconds_sum{{reason="{reason}"}} '
                         f'{float(ps.get(reason, 0.0) or 0.0):.6f}')
                o.append(f'pool_scheduler_checkpoint_pause_seconds_count{{reason="{reason}"}} {n}')
        return o
