"""Despacho da saude por **ponte** (R1c/t2156).

O R1 tem duas maquinas de GPU e cada uma publica a propria telemetria em HTTP read-only:

* rx-host (`containers/amd/health-bridge/`, `u-health-bridge.service`, :8010) — sysfs da
  RX 7900 XT + estado/VRAM das engines `:8002`/`:8005` (R1a, t2151);
* rtx3090-host (`containers/nvidia/health-bridge/`, `nvidia-health-bridge.service`, :8011) —
  `nvidia-smi` da RTX 3090 + estado/VRAM da `nvidia-ik` `:8001` (R1c, t2156).

`HttpHealthCollector` (t2151) ja fala o contrato de uma ponte: URL, mapa
`backend -> unit` e o UUID da placa daquela maquina. O que faltava era o pool servir as
duas ao mesmo tempo — este modulo faz so o despacho, sem tocar no coletor:

* backend publicado por uma ponte -> aquela ponte (fail-closed dela);
* backend fora de todas as pontes -> `fallback` (coletores locais, ex.: log/sysfs quando o
  pool roda na propria maquina da GPU); sem `fallback`, `None` (o scheduler aplica o
  fail-closed).

A config `units.scheduler.health_bridges` (lista de `HealthBridgeCfg`) e a forma multipla;
a forma antiga (`health_bridge_url` + `health_bridge_engines`) continua valendo para uma
unica ponte e e montada pelo mesmo caminho (`bridges_from_scheduler_cfg`).
"""
from __future__ import annotations

from typing import Callable, Iterable, Mapping, Sequence

from .config.schema import HealthBridgeCfg
from .scheduler import BoardHealthCollector, BoardHealthSample, BoardState, HttpHealthCollector

FetcherFactory = Callable[[str], Callable[[str, float], dict | None] | None]


def bridges_from_scheduler_cfg(sc: object) -> list[HealthBridgeCfg]:
    """Lista de pontes efetiva da config do scheduler (forma nova ou antiga)."""
    bridges = list(getattr(sc, "health_bridges", None) or [])
    if bridges:
        return bridges
    url = str(getattr(sc, "health_bridge_url", "") or "").strip()
    if not url:
        return []
    return [HealthBridgeCfg(
        url=url,
        engines=dict(getattr(sc, "health_bridge_engines", None) or {}),
        timeout_s=float(getattr(sc, "health_bridge_timeout_s", 2.0)),
        max_age_s=float(getattr(sc, "health_bridge_max_age_s", 10.0)),
        expected_uuid=str(getattr(sc, "health_bridge_expected_uuid", "") or ""),
        min_vram_gib=float(getattr(sc, "gpu_vram_min_gib", 0.5)),
        # t2413/F-086: histerese do coletor na forma antiga (uma ponte).
        absent_after=int(getattr(sc, "health_bridge_absent_after", 2)),
        absent_hold_s=float(getattr(sc, "health_bridge_absent_hold_s", 45.0)),
    )]


def make_collectors(
    bridges: Sequence[HealthBridgeCfg],
    *,
    min_vram_gib: float = 0.5,
    fetcher_factory: FetcherFactory | None = None,
    metrics: object | None = None,
) -> list[HttpHealthCollector]:
    """Um `HttpHealthCollector` por ponte (mesmo contrato da t2151).

    t2413/F-086: cada coletor leva a histerese da ponte (`absent_after`/`absent_hold_s`,
    com clamps na config) e, se receber `metrics`, espelha os contadores de journal que a
    ponte publica em `/health`.
    """
    out: list[HttpHealthCollector] = []
    for b in bridges:
        fetcher = fetcher_factory(b.url) if fetcher_factory is not None else None
        out.append(HttpHealthCollector(
            b.url,
            engines=b.engines,
            timeout_s=b.timeout_s,
            max_age_s=b.max_age_s,
            expected_uuid=b.expected_uuid,
            min_vram_gib=b.min_vram_gib if b.min_vram_gib > 0 else min_vram_gib,
            fetcher=fetcher,
            absent_after=int(getattr(b, "absent_after", 2)),
            absent_hold_s=float(getattr(b, "absent_hold_s", 45.0)),
            metrics=metrics,
        ))
    return out


class MultiBridgeHealthCollector:
    """Coletor composto: cada backend vai para a ponte que o publica (fail-closed)."""

    def __init__(
        self,
        collectors: Iterable[HttpHealthCollector],
        *,
        fallback: BoardHealthCollector | None = None,
    ) -> None:
        self.collectors: list[HttpHealthCollector] = list(collectors)
        self.fallback = fallback
        self._by_backend: dict[str, HttpHealthCollector] = {}
        for col in self.collectors:
            for backend in col.engines:
                self._by_backend[backend] = col

    @property
    def urls(self) -> list[str]:
        return [col.url for col in self.collectors]

    @property
    def engines(self) -> dict[str, str]:
        """Mapa agregado backend -> unit (util para log/diagnostico)."""
        merged: dict[str, str] = {}
        for col in self.collectors:
            merged.update(col.engines)
        return merged

    @property
    def last_error(self) -> str | None:
        errors = [col.last_error for col in self.collectors if col.last_error]
        return "; ".join(errors) if errors else None

    def collector_for(self, backend: str) -> HttpHealthCollector | None:
        return self._by_backend.get(backend)

    async def collect(self, board: BoardState) -> BoardHealthSample | None:
        col = self._by_backend.get(board.backend)
        if col is not None:
            return await col.collect(board)
        if self.fallback is not None:
            return await self.fallback.collect(board)
        return None


def build_health_collector(
    bridges: Sequence[HealthBridgeCfg],
    *,
    fallback: BoardHealthCollector | None = None,
    min_vram_gib: float = 0.5,
    fetcher_factory: FetcherFactory | None = None,
    metrics: object | None = None,
) -> BoardHealthCollector | None:
    """Uma ponte -> `HttpHealthCollector` (compat t2151); varias -> despacho por backend."""
    collectors = make_collectors(bridges, min_vram_gib=min_vram_gib,
                                 fetcher_factory=fetcher_factory, metrics=metrics)
    if not collectors:
        return fallback
    if len(collectors) == 1:
        single = collectors[0]
        single.fallback = fallback
        return single
    return MultiBridgeHealthCollector(collectors, fallback=fallback)
