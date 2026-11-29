"""Escalonador global por sessao, estado das placas e migracao any-to-any (R0).

Implementa os quatro pilares pedidos em ``ai_docs/briefs/t-r0-scheduler.md``:

1. **Modelo de estado das placas** (``BoardState``, ``ThermalState``, ``BoardStatus``):
   setup ativo, produto/modelo carregado, slots livres/ocupados, VRAM, saude
   (``/health`` + prova de engine em GPU — isola fallback em CPU como o da mi50-host),
   termica da RX 7900 XT (gate 238 W / 2075 MHz / ``manual``), e estado operacional
   (``available`` | ``draining`` | ``absent``).
2. **Fila global por sessao** (``GlobalScheduler``): afinidade a placa com o KV da
   sessao, admissao por capacidade/ctx/offload, prioridade (``INTERACTIVE`` vs
   ``AGENTIC_BATCH``), fairness com anti-starvation e round-robin por sessao,
   timeouts e backpressure ao cliente sem erro transitorio.
3. **Migracao any-to-any** (``StateTransport``, ``SessionVault``, ``SessionMigrator``):
   quando a placa satura, entra em drain, cai ou troca de setup, salva estado v4 e
   restaura noutra placa compativel (contrato v4 **por produto**, ex. 27B ``q8_0/q4_0``
   vs 35B ``q8_0/q8_0``); fallback explicito para prefill frio **somente** quando o
   contrato nao permite (marcando o motivo e o que pende da compatibilidade entre
   forks levantada pela t2136); metricas de custo da migracao.
4. **Troca de setup sem perder sessoes** (``switch_setup``):
   ``drain -> migra -> recarrega -> readmite``, mantendo intactas as placas que nao
   mudam de placement (ex.: 3090 em ``S-AG -> S-MIX``).
"""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
import re
import time
import urllib.error
import urllib.request
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field, replace
from enum import Enum, IntEnum
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Protocol

from . import state_contract
from .clock import SystemClock
from .config import Config, PlacementCfg, ProductContractCfg, SchedulerCfg, UnitsCfg
from .config.schema import (DEFAULT_BRIDGE_ABSENT_AFTER,
                            DEFAULT_BRIDGE_ABSENT_HOLD_S)
from .units import EndpointFacts, HostProbe, HostSample, ParkOps, UnitRouter
from .virtual_slots import (ABSENT, HOST, VRAM, VirtualSlotPolicy,
                            VirtualSlotRefused, slot_tokens)

log = logging.getLogger("pool_proxy.scheduler")


# ---------------------------------------------------------------------------
# 1. Estado das placas e termica da RX
# ---------------------------------------------------------------------------


class BoardStatus(str, Enum):
    AVAILABLE = "available"
    DRAINING = "draining"
    ABSENT = "absent"
    WINDOW = "gpu_window"


@dataclass
class ThermalState:
    """Telemetria termica e de regime (RX 7900 XT: 238 W / 2075 MHz / manual)."""
    required: bool = False
    power_cap_w: float | None = None
    sclk_mhz: int | None = None
    sclk_level: str = ""
    perf_level: str = ""
    junction_c: float | None = None
    expected_power_cap_w: float = 238.0
    expected_sclk_mhz: int = 2075
    expected_perf_level: str = "manual"
    # t2160: lista separada por virgula. O indice de `pp_dpm_sclk` NAO e estavel entre
    # kernels/drivers (t2143: no host de 2026-11 o topo 2075 MHz aparece como nivel **1**,
    # nao 2); a config declara os niveis que contam como regime nominal. "S" (repouso) e
    # sempre aceito e um nivel fora da lista ainda pode ser provado pelo MHz equivalente.
    expected_sclk_level: str = "2"

    @property
    def expected_sclk_levels(self) -> frozenset[str]:
        return frozenset(x.strip() for x in str(self.expected_sclk_level).split(",") if x.strip())

    @property
    def in_contract(self) -> bool:
        return self.violation_reason() is None

    def violation_reason(self) -> str | None:
        if not self.required:
            return None
        if self.power_cap_w is None or not self.perf_level:
            return "thermal_telemetry_missing"
        if abs(self.power_cap_w - self.expected_power_cap_w) > 1.0:
            return f"thermal_power_cap:{self.power_cap_w}W!={self.expected_power_cap_w}W"
        if self.perf_level != self.expected_perf_level:
            return f"thermal_perf_level:{self.perf_level}!={self.expected_perf_level}"
        # RDNA3 em repouso marca nivel "S" mesmo com manual forcado (t2119)
        if self.sclk_level:
            if self.sclk_level not in (self.expected_sclk_levels | {"S"}):
                # O indice do nivel em `pp_dpm_sclk` nao e estavel entre kernels/drivers
                # (no host de 2026-11 o topo 2075 MHz aparece como nivel 1). O contrato e
                # o regime nominal, entao o MHz equivalente tambem vale como prova.
                if not (self.sclk_mhz is not None
                        and abs(self.sclk_mhz - self.expected_sclk_mhz) <= 10):
                    return (f"thermal_sclk_level:{self.sclk_level}!"
                            f"={self.expected_sclk_level}")
        elif self.sclk_mhz is not None:
            if abs(self.sclk_mhz - self.expected_sclk_mhz) > 10:
                return f"thermal_sclk_mhz:{self.sclk_mhz}!={self.expected_sclk_mhz}"
        else:
            return "thermal_sclk_missing"
        return None


@dataclass
class BoardHealthSample:
    """Amostra combinada de saude: /health + prova de GPU + VRAM + termica."""
    http_ok: bool = True
    engine_on_gpu: bool = True
    vram_used_gib: float = 0.0
    vram_total_gib: float = 0.0
    thermal: ThermalState | None = None
    engine_epoch: str | None = None


class BoardHealthCollector(Protocol):
    """Interface plugavel de coleta real de saude (engine_on_gpu + VRAM + termica RX)."""

    async def collect(self, board: "BoardState") -> BoardHealthSample | None:
        ...


_GPU_LOG_OK_RE = re.compile(
    r"(ggml_cuda_init|ggml_hip_init|offloaded\s+\d+/\d+\s+layers\s+to\s+GPU|using\s+(?:CUDA|ROCm|HIP)\s+backend)",
    re.IGNORECASE,
)
_GPU_LOG_FAIL_RE = re.compile(
    r"(no CUDA-capable device|found\s+0\s+(?:CUDA|HIP|ROCm)\s+devices|falling back to CPU|ROCR_VISIBLE_DEVICES.*invalid)",
    re.IGNORECASE,
)


class RxSysfsThermalCollector:
    """Coletor real de regime termico e VRAM da RX 7900 XT via sysfs (fail-closed)."""

    def __init__(
        self,
        drm_root: str = "/sys/class/drm",
        *,
        expected_uuid: str = "",
        expected_device: str = "0x744c",
        expected_power_cap_w: float = 238.0,
        expected_sclk_mhz: int = 2075,
        expected_perf_level: str = "manual",
        expected_sclk_level: str = "2",
    ) -> None:
        self.drm_root = Path(drm_root)
        self.expected_uuid = expected_uuid.removeprefix("GPU-").removeprefix("0x").lower()
        self.expected_device = expected_device.lower()
        self.expected_power_cap_w = float(expected_power_cap_w)
        self.expected_sclk_mhz = int(expected_sclk_mhz)
        self.expected_perf_level = expected_perf_level
        self.expected_sclk_level = expected_sclk_level

    @staticmethod
    def _read_text(path: Path) -> str:
        return path.read_text(encoding="ascii", errors="replace").strip()

    def _find_card_device(self) -> Path | None:
        if not self.drm_root.is_dir():
            return None
        candidates: list[Path] = []
        # Suporta caminho PCI direto (ex.: /sys/bus/pci/devices/0000:85:00.0) e /sys/class/drm (cardN/device).
        if (self.drm_root / "device").is_file() or (self.drm_root / "unique_id").is_file():
            candidates.append(self.drm_root)
        candidates.extend(cand / "device" for cand in sorted(self.drm_root.glob("card[0-9]*")))
        for dev in candidates:
            if not dev.is_dir():
                continue
            dev_id = ""
            try:
                dev_id = self._read_text(dev / "device").lower()
            except OSError:
                continue
            if self.expected_device and dev_id != self.expected_device:
                continue
            if self.expected_uuid:
                try:
                    uid = self._read_text(dev / "unique_id").removeprefix("0x").lower()
                except OSError:
                    continue
                if uid != self.expected_uuid:
                    continue
            return dev
        return None

    def sample_sync(self) -> tuple[ThermalState, float, float]:
        """Le sysfs da RX; retorna ``(ThermalState, vram_used_gib, vram_total_gib)`` fail-closed."""
        empty = ThermalState(
            required=True,
            expected_power_cap_w=self.expected_power_cap_w,
            expected_sclk_mhz=self.expected_sclk_mhz,
            expected_perf_level=self.expected_perf_level,
            expected_sclk_level=self.expected_sclk_level,
        )
        dev = self._find_card_device()
        if dev is None:
            return empty, 0.0, 0.0
        cap_w: float | None = None
        for cap_path in sorted(dev.glob("hwmon/hwmon*/power1_cap")):
            try:
                cap_uw = float(self._read_text(cap_path))
                cap_w = cap_uw / 1_000_000.0
                break
            except (OSError, ValueError):
                continue
        perf = ""
        try:
            perf = self._read_text(dev / "power_dpm_force_performance_level")
        except OSError:
            perf = ""
        sclk_level = ""
        sclk_mhz: int | None = None
        try:
            for line in self._read_text(dev / "pp_dpm_sclk").splitlines():
                if "*" in line:
                    head, _, rest = line.partition(":")
                    sclk_level = head.strip()
                    m = re.search(r"(\d+)\s*Mhz", rest, re.IGNORECASE)
                    if m:
                        sclk_mhz = int(m.group(1))
                    break
        except OSError:
            pass
        junction_c: float | None = None
        for temp_path in sorted(dev.glob("hwmon/hwmon*/temp*_input")):
            try:
                junction_c = float(self._read_text(temp_path)) / 1000.0
                break
            except (OSError, ValueError):
                continue
        vram_used_gib = 0.0
        vram_total_gib = 0.0
        try:
            vram_used_gib = float(self._read_text(dev / "mem_info_vram_used")) / (1024 ** 3)
        except (OSError, ValueError):
            pass
        try:
            vram_total_gib = float(self._read_text(dev / "mem_info_vram_total")) / (1024 ** 3)
        except (OSError, ValueError):
            pass
        return (
            ThermalState(
                required=True,
                power_cap_w=cap_w,
                sclk_mhz=sclk_mhz,
                sclk_level=sclk_level,
                perf_level=perf,
                junction_c=junction_c,
                expected_power_cap_w=self.expected_power_cap_w,
                expected_sclk_mhz=self.expected_sclk_mhz,
                expected_perf_level=self.expected_perf_level,
                expected_sclk_level=self.expected_sclk_level,
            ),
            vram_used_gib,
            vram_total_gib,
        )

    async def collect(self, board: "BoardState") -> BoardHealthSample | None:
        thermal, used_gib, total_gib = await asyncio.to_thread(self.sample_sync)
        return BoardHealthSample(
            http_ok=board.http_healthy,
            engine_on_gpu=board.engine_on_gpu,
            vram_used_gib=used_gib,
            vram_total_gib=total_gib,
            thermal=thermal,
        )


class EngineGpuLogVramCollector:
    """Coletor real de ``engine_on_gpu`` via log da engine e/ou VRAM residente (fail-closed)."""

    def __init__(
        self,
        log_paths: Mapping[str, str] | None = None,
        *,
        vram_probe: Callable[["BoardState"], tuple[float, float] | None] | None = None,
        log_reader: Callable[["BoardState"], str | None] | None = None,
        min_vram_gib: float = 0.5,
        tail_bytes: int = 65536,
    ) -> None:
        self.log_paths = dict(log_paths or {})
        self.vram_probe = vram_probe
        self.log_reader = log_reader
        self.min_vram_gib = float(min_vram_gib)
        self.tail_bytes = int(tail_bytes)

    def _read_log_tail(self, board: "BoardState") -> str | None:
        if self.log_reader is not None:
            return self.log_reader(board)
        path_str = self.log_paths.get(board.backend)
        if not path_str:
            return None
        path = Path(path_str)
        if not path.is_file():
            return None
        try:
            data = path.read_bytes()
        except OSError:
            return None
        if len(data) > self.tail_bytes:
            data = data[-self.tail_bytes:]
        return data.decode("utf-8", errors="replace")

    def sample_sync(self, board: "BoardState") -> tuple[bool, float, float]:
        """Retorna ``(engine_on_gpu, vram_used_gib, vram_total_gib)`` fail-closed."""
        used_gib, total_gib = 0.0, board.vram_total_gib
        vram_proven = False
        if self.vram_probe is not None:
            try:
                res = self.vram_probe(board)
            except Exception:
                res = None
            if res is not None:
                used_gib, total_gib = float(res[0]), float(res[1])
                vram_proven = used_gib >= self.min_vram_gib

        log_proven = False
        text = self._read_log_tail(board)
        if text:
            # Avalia da ocorrencia mais recente para detectar fallback de CPU apos restart
            ok_matches = list(_GPU_LOG_OK_RE.finditer(text))
            fail_matches = list(_GPU_LOG_FAIL_RE.finditer(text))
            last_ok = ok_matches[-1].end() if ok_matches else -1
            last_fail = fail_matches[-1].end() if fail_matches else -1
            if last_fail > last_ok:
                return False, used_gib, total_gib
            if last_ok >= 0:
                log_proven = True

        # Se vram_probe existe e mostra VRAM insuficiente, nao aceita so o log antigo
        if self.vram_probe is not None and not vram_proven:
            return False, used_gib, total_gib
        return bool(log_proven or vram_proven), used_gib, total_gib

    async def collect(self, board: "BoardState") -> BoardHealthSample | None:
        on_gpu, used_gib, total_gib = await asyncio.to_thread(self.sample_sync, board)
        return BoardHealthSample(
            http_ok=board.http_healthy,
            engine_on_gpu=on_gpu,
            vram_used_gib=used_gib,
            vram_total_gib=total_gib,
            thermal=None,
        )


class CompositeHealthCollector:
    """Combina coletor de ``engine_on_gpu`` (log/VRAM) e coletor sysfs da RX (fail-closed)."""

    def __init__(
        self,
        *,
        gpu_collector: BoardHealthCollector | None = None,
        rx_collector: BoardHealthCollector | None = None,
    ) -> None:
        self.gpu_collector = gpu_collector
        self.rx_collector = rx_collector

    async def collect(self, board: "BoardState") -> BoardHealthSample | None:
        on_gpu = False
        used_gib = 0.0
        total_gib = board.vram_total_gib
        if self.gpu_collector is not None:
            gs = await self.gpu_collector.collect(board)
            if gs is None:
                on_gpu = False
            else:
                on_gpu = bool(gs.engine_on_gpu)
                used_gib = float(gs.vram_used_gib)
                if gs.vram_total_gib > 0:
                    total_gib = float(gs.vram_total_gib)
        elif not board.require_engine_on_gpu:
            on_gpu = True

        thermal: ThermalState | None = None
        if board.thermal.required:
            if self.rx_collector is None:
                thermal = ThermalState(
                    required=True,
                    expected_power_cap_w=board.thermal.expected_power_cap_w,
                    expected_sclk_mhz=board.thermal.expected_sclk_mhz,
                    expected_perf_level=board.thermal.expected_perf_level,
                    expected_sclk_level=board.thermal.expected_sclk_level,
                )
            else:
                rs = await self.rx_collector.collect(board)
                if rs is None or rs.thermal is None:
                    thermal = ThermalState(
                        required=True,
                        expected_power_cap_w=board.thermal.expected_power_cap_w,
                        expected_sclk_mhz=board.thermal.expected_sclk_mhz,
                        expected_perf_level=board.thermal.expected_perf_level,
                        expected_sclk_level=board.thermal.expected_sclk_level,
                    )
                else:
                    thermal = rs.thermal
                    if used_gib <= 0 and rs.vram_used_gib > 0:
                        used_gib = float(rs.vram_used_gib)
                    if rs.vram_total_gib > 0 and total_gib <= 0:
                        total_gib = float(rs.vram_total_gib)
        return BoardHealthSample(
            http_ok=board.http_healthy,
            engine_on_gpu=on_gpu,
            vram_used_gib=used_gib,
            vram_total_gib=total_gib,
            thermal=thermal,
        )


class HttpHealthCollector:
    """Coletor remoto de saude/termica via ponte HTTP read-only (R1a, fail-closed).

    O `pool-proxy` roda no control-host e nao monta o sysfs da RX (`0000:85:00.0`) nem le os
    logs/processos das engines do rx-host. A ponte (`containers/amd/health-bridge/`,
    unit `u-health-bridge.service`, porta 8010) publica um JSON com o sysfs da RX e o
    estado de cada engine (`:8002` u-rx-27b, `:8005` u-hip-35b).

    Contrato (mesma interface `BoardHealthCollector`):

    * `engines` mapeia **backend do pool** -> **unit do rx-host** (ex.:
      `{"rx-27b": "u-rx-27b", "amd-block-35b": "u-hip-35b"}`). Backend fora do
      mapa vai para o `fallback` (ou devolve `None`).
    * **fail-closed** em timeout, erro HTTP, JSON invalido, `schema` desconhecido,
      timestamp velho (`max_age_s`), UUID diferente do esperado, engine ausente no
      payload ou VRAM abaixo de `min_vram_gib` — nesses casos a amostra volta com
      `engine_on_gpu=False` e `ThermalState` sem telemetria (`thermal_telemetry_missing`).
    * a prova de "engine em GPU" e do lado da ponte (VRAM do processo em
      `/proc/<pid>/fdinfo` + ausencia de fallback de CPU no journal desde o start).

    **Histerese (t2413/F-086).** Fail-closed continua sendo o default, mas uma amostra
    **sem prova** isolada nao derruba mais a placa: a ponte morre e volta em 1-3 s no
    restart/deploy/reboot do CT e o pool a via `absent` na primeira leitura perdida
    (cascata 503 em todo cliente — a sugestao 2 da t2410). Agora:

    * amostra **sem prova** (transporte/contrato: timeout, HTTP != 200, JSON invalido,
      `schema`/`ts`/UUID errados, engine ausente) conta para um **streak por backend**;
    * com `streak < absent_after` **e** a ultima amostra boa mais nova que
      `absent_hold_s`, devolve a **ultima amostra boa** (`held`) — a placa segue
      `available` com a prova de 1-2 amostras atras e o journal registra a transicao
      com o motivo;
    * o streak que fecha (`absent_after`) ou a ultima amostra boa vencida
      (`absent_hold_s`) devolvem o fail-closed de sempre (`absent`, com o motivo e o
      streak no log e em `last_transition`);
    * **volta na primeira amostra boa** (streak zerado, transicao `ok` no log);
    * prova **positiva** de problema (payload valido com `on_gpu=false`: fallback de CPU
      no journal, unit parada, VRAM abaixo do piso) continua derrubando **na hora** —
      histerese e' para duvida (sem leitura), nunca para evidencia.
    """

    #: Campos (nome local -> campo do `/health`) que a ponte publica por engine e o pool
    #: espelha como metrica propria (t2413 item 3). Ausentes numa ponte antiga = nada sai.
    JOURNAL_FIELDS = (("reads", "journal_reads"),
                      ("degraded", "journal_degraded_total"),
                      ("failed", "journal_failed_total"),
                      ("bytes_last", "journal_bytes_last"))

    def __init__(
        self,
        url: str,
        *,
        engines: Mapping[str, str] | None = None,
        timeout_s: float = 2.0,
        max_age_s: float = 10.0,
        expected_uuid: str = "",
        min_vram_gib: float = 0.5,
        fallback: BoardHealthCollector | None = None,
        fetcher: Callable[[str, float], dict | None] | None = None,
        absent_after: int = DEFAULT_BRIDGE_ABSENT_AFTER,
        absent_hold_s: float = DEFAULT_BRIDGE_ABSENT_HOLD_S,
        metrics: Any = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.url = str(url)
        self.engines = {str(k): str(v) for k, v in (engines or {}).items()}
        self.timeout_s = float(timeout_s)
        self.max_age_s = float(max_age_s)
        self.expected_uuid = expected_uuid.strip().removeprefix("GPU-").removeprefix("0x").lower()
        self.min_vram_gib = float(min_vram_gib)
        self.fallback = fallback
        self.fetcher = fetcher
        # t2413/F-086: histerese (2 amostras sem prova; teto curto de 45 s por default).
        self.absent_after = max(1, int(absent_after))
        self.absent_hold_s = max(0.0, float(absent_hold_s))
        self.metrics = metrics
        self.clock = clock
        self.last_error: str | None = None
        #: backend -> quantas amostras SEGUIDAS voltaram sem prova (0 = provado agora).
        self.absent_streak: dict[str, int] = {}
        #: backend -> (amostra boa, relogio em que ela foi medida).
        self._last_good: dict[str, tuple[BoardHealthSample, float]] = {}
        #: backend -> retrato da ultima transicao (`ok|held|absent`) com motivo e streak.
        self.last_transition: dict[str, dict[str, Any]] = {}

    # -- transporte ---------------------------------------------------------

    def _fetch_sync(self) -> dict | None:
        if self.fetcher is not None:
            try:
                data = self.fetcher(self.url, self.timeout_s)
            except Exception as exc:  # noqa: BLE001 - fail-closed
                self.last_error = type(exc).__name__
                return None
            if not isinstance(data, dict):
                self.last_error = "fetcher_returned_none" if data is None else "json_not_object"
                return None
            self.last_error = None
            return data
        req = urllib.request.Request(self.url, headers={"accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:  # noqa: S310 - URL da config
                if int(getattr(resp, "status", 0)) != 200:
                    self.last_error = f"http_{getattr(resp, 'status', '?')}"
                    return None
                body = resp.read(1 << 20)
        except urllib.error.HTTPError as exc:
            self.last_error = f"http_{exc.code}"
            return None
        except Exception as exc:  # noqa: BLE001 - fail-closed
            self.last_error = type(exc).__name__
            return None
        try:
            data = json.loads(body.decode("utf-8", errors="replace"))
        except ValueError:
            self.last_error = "json_invalid"
            return None
        if not isinstance(data, dict):
            self.last_error = "json_not_object"
            return None
        self.last_error = None
        return data

    # -- amostras -----------------------------------------------------------

    def _empty_thermal(self, board: "BoardState") -> ThermalState:
        return ThermalState(
            required=bool(board.thermal.required),
            expected_power_cap_w=board.thermal.expected_power_cap_w,
            expected_sclk_mhz=board.thermal.expected_sclk_mhz,
            expected_perf_level=board.thermal.expected_perf_level,
            expected_sclk_level=board.thermal.expected_sclk_level,
        )

    def _fail_closed(self, board: "BoardState", reason: str) -> BoardHealthSample:
        """Amostra sem prova (fail-closed cru) — o que a placa ve quando o streak fecha."""
        return BoardHealthSample(
            http_ok=False,
            engine_on_gpu=False,
            vram_used_gib=0.0,
            vram_total_gib=board.vram_total_gib,
            thermal=self._empty_thermal(board) if board.thermal.required else None,
        )

    def _transition(self, backend: str, state: str, reason: str, streak: int) -> None:
        """t2413: registra (e loga, uma vez por mudanca) a transicao da placa.

        `ok` = amostra com prova; `held` = sem leitura, mantendo a ultima amostra boa;
        `absent` = sem prova (streak fechado, espera vencida ou prova positiva de problema).
        O `last_transition` fica legivel para o `/metrics`/teste sem varrer o journal.
        """
        last = self.last_transition.get(backend) or {}
        self.last_transition[backend] = {
            "state": state,
            "reason": reason,
            "streak": int(streak),
            "absent_after": int(self.absent_after),
            "absent_hold_s": float(self.absent_hold_s),
            "at": round(self.clock(), 3),
        }
        prev = last.get("state")
        if prev == state:
            return
        if state == "held":
            good, at = self._last_good[backend]
            log.warning(
                "scheduler: ponte de saude %s sem leitura (%s; %d/%d amostra(s) ruim(ns) "
                "seguida(s)); mantendo a ultima amostra boa de %.1fs atras "
                "(on_gpu=%s vram=%.2fGiB) por ate %.0fs",
                backend, reason, streak, self.absent_after, max(0.0, self.clock() - at),
                good.engine_on_gpu, good.vram_used_gib, self.absent_hold_s)
        elif state == "absent":
            log.warning(
                "scheduler: placa %s marcada absent (%s; %d amostra(s) sem prova seguida(s), "
                "limiar %d, ultima amostra boa ha %s)",
                backend, reason, streak, self.absent_after,
                "nunca" if backend not in self._last_good
                else f"{max(0.0, self.clock() - self._last_good[backend][1]):.1f}s")
        else:
            log.info("scheduler: ponte de saude %s de volta (%s); prova nova depois de %s "
                     "amostra(s) sem leitura",
                     backend, reason, (last.get("streak") or 0) if prev == "absent" else 0)

    def _no_proof(self, board: "BoardState", reason: str) -> BoardHealthSample:
        """t2413: amostra SEM prova — histerese antes de derrubar a placa.

        Duas saidas: `held` (streak abaixo de `absent_after` e ultima amostra boa dentro de
        `absent_hold_s`) devolve a amostra boa anterior; `absent` devolve o fail-closed.
        """
        backend = board.backend
        streak = int(self.absent_streak.get(backend, 0)) + 1
        self.absent_streak[backend] = streak
        now = self.clock()
        good = self._last_good.get(backend)
        fresh = (good is not None and self.absent_hold_s > 0
                 and (now - good[1]) <= self.absent_hold_s)
        if streak < self.absent_after and fresh:
            self.last_error = reason
            self._transition(backend, "held", reason, streak)
            return replace(good[0])       # copia: o chamador muta `http_ok`
        self.last_error = reason
        self._transition(backend, "absent", reason, streak)
        return self._fail_closed(board, reason)

    def _proven(self, backend: str, sample: BoardHealthSample, reason: str = "on_gpu") -> None:
        """t2413: amostra boa — zera o streak, guarda a amostra e loga a volta."""
        self.absent_streak[backend] = 0
        self._last_good[backend] = (replace(sample), self.clock())
        self.last_error = None
        self._transition(backend, "ok", reason, 0)

    def _positive_absent(self, backend: str, reason: str) -> None:
        """t2413: prova POSITIVA de problema (payload valido, `on_gpu=false`).

        Nao passa por histerese: e' medicao, nao duvida, e invalida a ultima amostra boa
        (senao uma falha de leitura seguinte ressuscitaria uma prova que ja caiu).
        """
        self._last_good.pop(backend, None)
        self.absent_streak[backend] = 0
        self._transition(backend, "absent", reason, 0)

    def _publish_journal_counters(self, backend: str, eng: Mapping[str, Any]) -> None:
        """t2413 item 3: espelha os contadores da ponte como metrica do pool."""
        metrics = self.metrics
        if metrics is None:
            return
        vals: dict[str, int] = {}
        for name, field in self.JOURNAL_FIELDS:
            raw = eng.get(field)
            if raw is None:
                return                    # ponte antiga (sem os campos): nao inventa numero
            try:
                vals[name] = max(0, int(raw))
            except (TypeError, ValueError):
                return
        metrics._safe(lambda: metrics.set_health_bridge_journal(backend, **vals))

    def _thermal_from(self, gpu: Mapping[str, Any], board: "BoardState") -> ThermalState:
        temps = gpu.get("temps_c") if isinstance(gpu.get("temps_c"), dict) else {}
        try:
            junction = temps.get("junction")
            junction_c = None if junction is None else float(junction)
        except (TypeError, ValueError):
            junction_c = None
        try:
            sclk_mhz = gpu.get("sclk_mhz")
            sclk_mhz = None if sclk_mhz is None else int(sclk_mhz)
        except (TypeError, ValueError):
            sclk_mhz = None
        try:
            cap = gpu.get("power_cap_w")
            power_cap_w = None if cap is None else float(cap)
        except (TypeError, ValueError):
            power_cap_w = None
        return ThermalState(
            required=True,
            power_cap_w=power_cap_w,
            sclk_mhz=sclk_mhz,
            sclk_level=str(gpu.get("sclk_level") or ""),
            perf_level=str(gpu.get("perf_level") or ""),
            junction_c=junction_c,
            expected_power_cap_w=board.thermal.expected_power_cap_w,
            expected_sclk_mhz=board.thermal.expected_sclk_mhz,
            expected_perf_level=board.thermal.expected_perf_level,
            expected_sclk_level=board.thermal.expected_sclk_level,
        )

    async def collect(self, board: "BoardState") -> BoardHealthSample | None:
        unit = self.engines.get(board.backend)
        if unit is None:
            if self.fallback is not None:
                return await self.fallback.collect(board)
            return None
        data = await asyncio.to_thread(self._fetch_sync)
        if data is None:
            return self._no_proof(board, self.last_error or "bridge_unreachable")
        if data.get("schema") != 1:
            return self._no_proof(board, f"schema:{data.get('schema')!r}")
        try:
            ts = float(data.get("ts"))
        except (TypeError, ValueError):
            return self._no_proof(board, "ts_missing")
        age = self.clock() - ts
        if self.max_age_s > 0 and (age > self.max_age_s or age < -self.max_age_s):
            return self._no_proof(board, f"stale:{age:.1f}s")
        gpu = data.get("gpu") if isinstance(data.get("gpu"), dict) else {}
        if self.expected_uuid:
            got_uuid = str(gpu.get("uuid") or "").removeprefix("GPU-").removeprefix("0x").lower()
            if got_uuid != self.expected_uuid:
                return self._no_proof(board, f"uuid:{got_uuid or 'missing'}")
        engines = data.get("engines") if isinstance(data.get("engines"), dict) else {}
        eng = engines.get(unit)
        if not isinstance(eng, dict):
            return self._no_proof(board, f"engine_missing:{unit}")
        self._publish_journal_counters(board.backend, eng)
        try:
            vram_used_gib = float(eng.get("vram_gib") or 0.0)
        except (TypeError, ValueError):
            vram_used_gib = 0.0
        on_gpu = bool(eng.get("on_gpu")) and vram_used_gib >= self.min_vram_gib
        try:
            vram_total_gib = float(gpu.get("vram_total_gib") or 0.0)
        except (TypeError, ValueError):
            vram_total_gib = 0.0
        if vram_total_gib <= 0:
            vram_total_gib = board.vram_total_gib
        thermal = self._thermal_from(gpu, board) if board.thermal.required else None
        if not on_gpu:
            self.last_error = (
                f"engine_not_on_gpu:{unit}"
                f"(vram={vram_used_gib:.2f}G journal={eng.get('journal_checked')!r}"
                f" cpu_fallback={eng.get('cpu_fallback')!r} active={eng.get('active')!r})"
            )
        else:
            self.last_error = None
        pid_raw = eng.get("pid")
        started_at = eng.get("started_at")
        engine_epoch: str | None = None
        try:
            pid_val = int(pid_raw) if pid_raw is not None else 0
        except (TypeError, ValueError):
            pid_val = 0
        if pid_val > 0:
            engine_epoch = f"{pid_val}:{started_at}" if started_at is not None else f"pid:{pid_val}"
        sample = BoardHealthSample(
            http_ok=bool(eng.get("health_ok")),
            engine_on_gpu=on_gpu,
            vram_used_gib=vram_used_gib,
            vram_total_gib=vram_total_gib,
            thermal=thermal,
            engine_epoch=engine_epoch,
        )
        # t2413: prova positiva derruba/renova na hora; sem prova, histerese em `_no_proof`.
        if on_gpu:
            self._proven(board.backend, sample)
        else:
            self._positive_absent(board.backend, self.last_error or "engine_not_on_gpu")
        return sample


@dataclass
class BoardState:
    """Estado operacional completo de uma placa (ou bloco multi-unidade)."""
    backend: str
    units: tuple[str, ...]
    arch: str
    setup: str
    product: str
    model: str
    slots_total: int = 1
    ctx_max: int = 0
    kv_unified_ctx: int = 0
    prefill_tps: float = 500.0
    decode_tps: float = 30.0
    offload: bool = False
    working_set_mib: float = 0.0
    unit_present: bool = True
    http_healthy: bool = True
    engine_on_gpu: bool = True
    require_engine_on_gpu: bool = True
    health_reconciled: bool = True
    draining: bool = False
    switching: bool = False
    gpu_window: bool = False
    vram_total_gib: float = 0.0
    vram_used_gib: float = 0.0
    thermal: ThermalState = field(default_factory=ThermalState)
    exclusive_with: tuple[str, ...] = ()
    slot_sessions: dict[int, str | None] = field(default_factory=dict)
    slot_tokens: dict[int, int] = field(default_factory=dict)
    slot_busy: set[int] = field(default_factory=set)
    slot_used_seq: dict[int, int] = field(default_factory=dict)
    inflight: int = 0
    queued: int = 0
    engine_epoch: str | None = None
    slotops_epoch: str | None = None
    slot_pick: str = "proxy"
    # Atomic (product, session) reservations, including before owner binding.
    # Unlike _inflight_sessions (vault protection), these let admission enforce
    # serialization only across proxy-mode destinations of the same product.
    slot_requests: dict[int, tuple[str, str]] = field(default_factory=dict)
    _seq: int = 0

    def __post_init__(self) -> None:
        self.slots_total = max(1, int(self.slots_total))
        for i in range(self.slots_total):
            self.slot_sessions.setdefault(i, None)
            self.slot_tokens.setdefault(i, 0)
            self.slot_used_seq.setdefault(i, 0)

    @property
    def vram_free_gib(self) -> float:
        return max(0.0, self.vram_total_gib - self.vram_used_gib)

    @property
    def slots_occupied(self) -> int:
        return max(self.inflight, len(self.slot_busy))

    @property
    def slots_free(self) -> int:
        return max(0, self.slots_total - self.slots_occupied)

    @property
    def thermal_ok(self) -> bool:
        return self.thermal.in_contract

    @property
    def gpu_ok(self) -> bool:
        return self.engine_on_gpu if self.require_engine_on_gpu else True

    @property
    def healthy(self) -> bool:
        return self.unit_present and self.http_healthy and self.gpu_ok and self.thermal_ok

    @property
    def status(self) -> BoardStatus:
        if self.gpu_window:
            return BoardStatus.WINDOW
        if not self.healthy:
            return BoardStatus.ABSENT
        if self.draining or self.switching:
            return BoardStatus.DRAINING
        return BoardStatus.AVAILABLE

    def unavailable_reason(self) -> str | None:
        if self.gpu_window:
            return "gpu_run_window"
        if not self.unit_present:
            return "unit_absent"
        if not self.http_healthy:
            return "health_down"
        if not self.gpu_ok:
            return "engine_not_on_gpu"
        tv = self.thermal.violation_reason()
        if tv is not None:
            return tv
        if self.draining:
            return "draining"
        if self.switching:
            return "switching"
        return None

    def free_slot_ids(self) -> list[int]:
        return [i for i in range(self.slots_total) if i not in self.slot_busy]

    def resident_slot_for(self, session_id: str) -> int | None:
        for i in range(self.slots_total):
            if self.slot_sessions.get(i) == session_id:
                return i
        return None

    def pick_slot_for(self, session_id: str) -> int | None:
        # Only proxy-selected slots require stable ownership (t2232). Engine
        # selection retains the historical ability to use another free slot.
        own = self.resident_slot_for(session_id)
        if self.slot_pick == "proxy" and own is not None:
            return own if own not in self.slot_busy else None
        free = self.free_slot_ids()
        if not free:
            return None
        for s in free:
            if self.slot_sessions.get(s) == session_id:
                return s
        empty = [s for s in free if self.slot_sessions.get(s) is None]
        if empty:
            return min(empty)
        # Capacity exhausted: explicitly evict the least recently used IDLE
        # resident. Never evict an in-flight slot; empty/own slots win above.
        return min(free, key=lambda s: (self.slot_used_seq.get(s, 0), s))

    def mark_slot_used(self, slot: int, session_id: str, tokens: int) -> None:
        self._seq += 1
        self.slot_sessions[slot] = session_id
        self.slot_tokens[slot] = max(0, int(tokens))
        self.slot_used_seq[slot] = self._seq

    def clear_slot(self, slot: int) -> None:
        self.slot_sessions[slot] = None
        self.slot_tokens[slot] = 0

    def evict_unified_if_needed(self, target_slot: int, need_tokens: int) -> list[tuple[int, str, int]]:
        """Quando `kv_unified_ctx > 0`, identifica slots livres LRU a despejar para caber."""
        if self.kv_unified_ctx <= 0 or self.slots_total < 2:
            return []
        used = sum(self.slot_tokens.get(k, 0) for k in range(self.slots_total) if k != target_slot)
        if need_tokens + used <= self.kv_unified_ctx:
            return []
        others = sorted(
            (k for k in range(self.slots_total)
             if k != target_slot and k not in self.slot_busy and self.slot_sessions.get(k) is not None),
            key=lambda k: (self.slot_used_seq.get(k, 0), k),
        )
        evicted: list[tuple[int, str, int]] = []
        for k in others:
            if need_tokens + used <= self.kv_unified_ctx:
                break
            sid = self.slot_sessions.get(k)
            toks = self.slot_tokens.get(k, 0)
            used -= toks
            self.clear_slot(k)
            if sid is not None:
                evicted.append((k, sid, toks))
        return evicted

    def est_service_s(self, prompt_tokens: int, max_tokens: int, reuse_tokens: int = 0) -> float:
        fresh = max(0, int(prompt_tokens) - max(0, int(reuse_tokens)))
        p = fresh / max(self.prefill_tps, 1.0)
        d = max(0, int(max_tokens)) / max(self.decode_tps, 1.0)
        ahead = max(0, self.inflight + self.queued - self.slots_total + 1)
        wait = ahead * (p + d) / max(1, self.slots_total)
        return wait + p + d

    def as_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "units": list(self.units),
            "arch": self.arch,
            "setup": self.setup,
            "product": self.product,
            "model": self.model,
            "status": self.status.value,
            "reason": self.unavailable_reason(),
            "healthy": self.healthy,
            "http_healthy": self.http_healthy,
            "engine_on_gpu": self.engine_on_gpu,
            "thermal_ok": self.thermal_ok,
            "thermal": {
                "required": self.thermal.required,
                "power_cap_w": self.thermal.power_cap_w,
                "sclk_mhz": self.thermal.sclk_mhz,
                "sclk_level": self.thermal.sclk_level,
                "perf_level": self.thermal.perf_level,
                "junction_c": self.thermal.junction_c,
                "in_contract": self.thermal.in_contract,
            },
            "slots_total": self.slots_total,
            "slots_occupied": self.slots_occupied,
            "slots_free": self.slots_free,
            "inflight": self.inflight,
            "queued": self.queued,
            "vram_total_gib": round(self.vram_total_gib, 3),
            "vram_used_gib": round(self.vram_used_gib, 3),
            "vram_free_gib": round(self.vram_free_gib, 3),
            "engine_epoch": self.engine_epoch,
            "slotops_epoch": self.slotops_epoch,
            "gpu_window": self.gpu_window,
            "resident_sessions": {
                str(s): {"session_id": sid, "tokens": self.slot_tokens.get(s, 0),
                         "resident": "vram"}
                for s, sid in self.slot_sessions.items() if sid is not None
            },
        }


# ---------------------------------------------------------------------------
# 2. Contrato v4 por produto & compatibilidade entre forks (premissas G4a/G4b)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProductContract:
    """Contrato v4 esperado para um produto (27b: q8_0/q4_0; 35b: q8_0/q8_0).

    `state_versions_aceitos` (t2415): versoes nativas aceitas nesta placa/produto. Vazio, vale
    so `state_version` -- a config antiga nao muda de semantica. Na transicao de um fork que
    passou a publicar `state_version 5`, `[4, 5]` deixa as duas versoes conviverem na frota.
    """
    product: str
    family: str = "mainline-v1.0.0+fork"
    kv_layout: str = "upstream-v1.0.0-rotation"
    state_version: int = 4
    state_versions_aceitos: tuple[int, ...] = ()
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q4_0"
    allow_cold_fallback: bool = True

    def versions(self) -> tuple[int, ...]:
        """Versoes aceitas: a lista da config ou, vazia, a versao nativa declarada."""
        out: list[int] = []
        for value in self.state_versions_aceitos or ():
            if type(value) is int and value >= 1 and value not in out:
                out.append(value)
        if out:
            return tuple(out)
        return (self.state_version,) if type(self.state_version) is int else ()

    def accepts(self, version) -> bool:
        """A versao anunciada pela engine cabe neste contrato?"""
        return type(version) is int and version in self.versions()


@dataclass(frozen=True)
class CompatibilityVerdict:
    """Veredito explicito de compatibilidade v4 entre duas pontas/snapshots."""
    compatible: bool
    reason: str
    # unica pendencia de compatibilidade que resta entre os forks: o contrato exige o MESMO
    # sha256 de GGUF nas duas pontas (pesos diferentes = KV incompativel). Todo o resto
    # (layout, versao de estado, cache type) e incompatibilidade real, nao divida de fork
    pending_fork_compat: bool = False
    pending_detail: str = ""
    # G4a: o estado do draft MTP viaja no MESMO arquivo v4 (o .ckpt e o draft vao anexados ao
    # snapshot e o destino os restaura: `restored the draft state` nos logs). Fica False e
    # documenta que a retomada nao perde o draft; a t2136 presumia o contrario
    mtp_draft_reset_expected: bool = False


def check_v4_compatibility(
    contract: ProductContract,
    source_facts: EndpointFacts | None,
    target_facts: EndpointFacts | None,
    tokens: int,
    target_ctx_fallback: int = 0,
) -> CompatibilityVerdict:
    """Valida contrato v4 entre duas pontas.

    Premissas atualizadas pelo G4a (fonte do fork multi-arch) e pelo G4b (router que repassa o
    contrato do filho):

    * o fork multi-arch AMD **anuncia v4** (`mainline-v1.0.0+fork`, `state_version=4`,
      `compat_v2=false`) e o `mi50-router` passou a repassar o `state_contract` do filho ativo em
      `/props` e `/slot-operations`; logo uma leitura v2 significa engine legada ou router antigo,
      nao "porte pendente";
    * o estado do draft MTP viaja no snapshot v4;
    * resta **uma** pendencia de compatibilidade entre pontas: GGUF com sha256 diferente (o
      contrato exige o mesmo arquivo nas duas pontas).
    """
    if source_facts is None or target_facts is None:
        return CompatibilityVerdict(
            compatible=False,
            reason="missing_endpoint_facts",
            pending_fork_compat=False,
        )
    if not source_facts.gguf_sha256 or not target_facts.gguf_sha256:
        return CompatibilityVerdict(
            compatible=False,
            reason="missing_gguf_sha256",
        )
    if source_facts.gguf_sha256 != target_facts.gguf_sha256:
        return CompatibilityVerdict(
            compatible=False,
            reason="gguf_sha256_mismatch",
            pending_fork_compat=True,
            pending_detail=(
                "G4b: GGUF diferente entre as pontas (o contrato exige o mesmo sha256; "
                "unificar o 27B no Swift 1.5 nas tres placas)"
            ),
        )
    if (source_facts.model_path and target_facts.model_path
            and source_facts.model_path != target_facts.model_path):
        return CompatibilityVerdict(
            compatible=False,
            reason="model_path_mismatch",
            pending_detail="G4b: mesmo GGUF montado em caminhos diferentes entre pontas",
        )
    try:
        src_c = state_contract.normalize(source_facts.state_contract)
        dst_c = state_contract.normalize(target_facts.state_contract)
    except state_contract.StateContractError as exc:
        return CompatibilityVerdict(compatible=False, reason=f"invalid_state_contract:{exc}")

    for side, c in (("source", src_c), ("target", dst_c)):
        if not contract.accepts(c["state_version"]):
            is_v2 = c["state_version"] < 4
            accepted = ",".join(f"v{v}" for v in contract.versions()) or "(sem versao)"
            return CompatibilityVerdict(
                compatible=False,
                reason=f"{side}_fork_state_version_v{c['state_version']}",
                pending_detail=(
                    f"{side}: anuncia state_version={c['state_version']}; aceitos {accepted}"
                    + ("; o fork multi-arch anuncia v4 (G4a) e o mi50-router repassa o contrato do "
                       "filho (G4b) — conferir engine/build instalado e a versao do router"
                       if is_v2 else
                       "; configurar `units.handoff.state_versions_aceitos` (t2415) se a engine "
                       "nova for legitima")
                ),
            )
        if (c["family"] != contract.family
                or state_contract.base_layout(c["kv_layout"]) != state_contract.base_layout(contract.kv_layout)):
            return CompatibilityVerdict(
                compatible=False,
                reason=f"{side}_contract_layout_mismatch",
                pending_detail=f"{side}: {c['family']}/{c['kv_layout']}",
            )
        facts = source_facts if side == "source" else target_facts
        if (facts.cache_type_k, facts.cache_type_v) != (contract.cache_type_k, contract.cache_type_v):
            return CompatibilityVerdict(
                compatible=False,
                reason=f"{side}_cache_type_mismatch",
                pending_detail=(
                    f"{side} {facts.cache_type_k}/{facts.cache_type_v} != "
                    f"{contract.cache_type_k}/{contract.cache_type_v}"
                ),
            )

    # F-055/t2405: o identificador derivado do layout do estado tem de ser o MESMO nas duas
    # pontas; e o caso que a t2391 viu passar (mesmo `state_version`/`kv_layout`, bytes
    # incompativeis). Antes de qualquer restore, com motivo proprio.
    layout_ok, layout_why = state_contract.check_layout(src_c, dst_c)
    if not layout_ok:
        return CompatibilityVerdict(
            compatible=False,
            reason=layout_why,
            pending_detail=(
                f"source {state_contract.layout_of(src_c) or '(sem id)'} != "
                f"target {state_contract.layout_of(dst_c) or '(sem id)'}"
            ),
        )

    if state_contract.select(src_c, dst_c) is None:
        return CompatibilityVerdict(
            compatible=False,
            reason="state_contract_unnegotiable",
        )

    cap = target_facts.ctx_slot or target_ctx_fallback
    if cap and tokens + 1 > cap:
        return CompatibilityVerdict(
            compatible=False,
            reason=f"ctx_insufficient:{tokens + 1}>{cap}",
        )

    return CompatibilityVerdict(
        compatible=True,
        reason="ok",
        # G4a: o draft MTP viaja no snapshot v4 (nao ha retomada fria do draft a esperar)
        mtp_draft_reset_expected=False,
    )


# ---------------------------------------------------------------------------
# 3. Transporte de estado, cofre de sessoes e migracao any-to-any
# ---------------------------------------------------------------------------


class StateTransport(Protocol):
    """Interface de transporte de estado v4 entre quaisquer placas do parque."""

    async def endpoint_facts(self, backend: str, model: str = "") -> EndpointFacts | None:
        ...

    async def save_v4(
        self, backend: str, slot: int, session_id: str, model: str = ""
    ) -> tuple[Any, int, float]:
        """Salva KV do slot e devolve ``(state_handle, bytes, elapsed_s)``."""
        ...

    async def restore_v4(
        self, backend: str, slot: int, session_id: str, state: Any, model: str = ""
    ) -> tuple[bool, float]:
        """Restaura ``state_handle`` no slot de destino; devolve ``(ok, elapsed_s)``."""
        ...

    async def erase_slot(self, backend: str, slot: int, model: str = "") -> None:
        ...


class ParkStateTransport:
    """Adaptador de ``StateTransport`` sobre ``ParkOps`` (ou ``UnitRouter.ops``)."""

    def __init__(self, ops: ParkOps, clock: Callable[[], float] = time.monotonic) -> None:
        self.ops = ops
        self.clock = clock

    @staticmethod
    def _supports_kw(fn: Any, name: str) -> bool:
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return False
        if name in sig.parameters:
            return True
        return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

    async def endpoint_facts(self, backend: str, model: str = "") -> EndpointFacts | None:
        return await self.ops.endpoint_facts(backend, model)

    async def save_v4(
        self, backend: str, slot: int, session_id: str, model: str = ""
    ) -> tuple[Any, int, float]:
        t0 = self.clock()
        kw: dict[str, Any] = {}
        if self._supports_kw(self.ops.save_state, "slot"):
            kw["slot"] = slot
        if self._supports_kw(self.ops.save_state, "session_id"):
            kw["session_id"] = session_id
        handle = await self.ops.save_state(backend, model, **kw)
        dt = max(0.0, self.clock() - t0)
        nbytes = 0
        if isinstance(handle, dict):
            handle.setdefault("session_id", session_id)
            handle.setdefault("slot", slot)
            handle.setdefault("origin", backend)
            # t2311: `bytes` e o tamanho REAL do arquivo v4 (stat/`n_written` no
            # `SlotStateStore`); a heuristica de 1 KiB/token fica so como ultimo recurso
            # para transportes antigos — no 35B ela errava por ~10x (10 880 B/token).
            nbytes = int(handle.get("bytes") or 0)
            if nbytes <= 0:
                nbytes = int(handle.get("tokens", 0) * 1024)
        return handle, nbytes, dt

    async def restore_v4(
        self, backend: str, slot: int, session_id: str, state: Any, model: str = ""
    ) -> tuple[bool, float]:
        t0 = self.clock()
        if isinstance(state, dict):
            owner = state.get("session_id")
            if owner and owner != session_id:
                log.warning("scheduler: restore_v4 recusado por dono divergente (%s != %s)", owner, session_id)
                return False, 0.0
        kw: dict[str, Any] = {}
        if self._supports_kw(self.ops.restore_state, "target_slot"):
            kw["target_slot"] = slot
        if self._supports_kw(self.ops.restore_state, "session_id"):
            kw["session_id"] = session_id
        ok = await self.ops.restore_state(backend, state, model, **kw)
        return bool(ok), max(0.0, self.clock() - t0)

    async def erase_slot(self, backend: str, slot: int, model: str = "") -> None:
        fn = getattr(self.ops, "erase_slot", None)
        if fn is not None:
            await fn(backend, slot, model)


class MigrationTrigger(str, Enum):
    SATURATION = "saturation"
    DRAIN = "drain"
    BOARD_DOWN = "board_down"
    SETUP_SWITCH = "setup_switch"
    MANUAL = "manual"


class MigrationOutcome(str, Enum):
    WARM_V4 = "warm_v4"
    PARKED_V4 = "parked_v4"
    COLD_FALLBACK = "cold_fallback"
    REJECTED = "rejected"
    FAILED = "failed"


class MigrationRejected(RuntimeError):
    """Recusa explicita quando o contrato proibe prefill frio."""


@dataclass
class SessionRecord:
    """Estado logico + ultimo snapshot v4 conhecido de uma sessao."""
    session_id: str
    product: str
    board: str | None = None
    slot: int | None = None
    tokens: int = 0
    prefix_tokens: int = 0
    last_active_at: float = 0.0
    v4_snapshot: Any = None
    v4_owner: str = ""
    v4_facts: EndpointFacts | None = None
    v4_bytes: int = 0
    cold_fallback_reason: str = ""
    dispatch_count: int = 0
    no_kv_persist: bool = False


@dataclass(frozen=True)
class MigrationPlan:
    session_id: str
    product: str
    source_board: str | None
    target_board: str | None
    source_slot: int | None
    target_slot: int | None
    tokens: int
    trigger: MigrationTrigger
    mode: str  # warm_v4 | park_v4 | cold_fallback
    compatibility: CompatibilityVerdict
    cold_fallback_reason: str = ""


@dataclass(frozen=True)
class MigrationResult:
    plan: MigrationPlan
    outcome: MigrationOutcome
    save_s: float = 0.0
    transfer_s: float = 0.0
    restore_s: float = 0.0
    total_s: float = 0.0
    bytes_transferred: int = 0
    tokens_migrated: int = 0
    tokens_saved: int = 0
    cold_fallback_reason: str = ""
    error: str = ""


class SessionVault:
    """Indice em memoria das sessoes ativas e seus snapshots v4."""

    def __init__(self) -> None:
        self.records: dict[str, SessionRecord] = {}

    def get(self, session_id: str) -> SessionRecord | None:
        return self.records.get(session_id)

    def ensure(self, session_id: str, product: str, now: float = 0.0) -> SessionRecord:
        rec = self.records.get(session_id)
        if rec is None:
            rec = SessionRecord(session_id=session_id, product=product, last_active_at=now)
            self.records[session_id] = rec
        return rec

    def sessions_on(self, backend: str) -> list[SessionRecord]:
        return [r for r in self.records.values() if r.board == backend]

    def drop(self, session_id: str) -> None:
        """Remove a sessao do indice (TTL do cofre; nao toca em KV residente)."""
        self.records.pop(session_id, None)

    def snapshotted(self) -> list[SessionRecord]:
        return [r for r in self.records.values() if r.v4_snapshot is not None]


# ---------------------------------------------------------------------------
# 4. Fila global, prioridade, fairness e backpressure
# ---------------------------------------------------------------------------


class Priority(IntEnum):
    INTERACTIVE = 0
    AGENTIC_BATCH = 1


class BackpressureReject(RuntimeError):
    """Fila global cheia: cliente recebe 503 com Retry-After explicito (sem erro 500).

    t2395 (F-051 sug. 4): carrega o motivo REAL em `reason`, que o 503 de admissao publica
    no corpo e no header `X-Pool-Reason`. Antes, `absent (engine_not_on_gpu)` era
    respondido como "sem placement fora da janela gpu-run; ETA 1200s" — 8,5 min de
    diagnostico errado na t2393 (§4).
    """

    def __init__(self, message: str = "", *, reason: str = "") -> None:
        self.reason = reason
        super().__init__(message)


# t2318 (adendo do dono): trocas de setup autorizadas a atravessar uma janela nativa. O
# `blocked_starts` continua sendo filtrado: a placa com ticket NUNCA sobe engine.
GPU_WINDOW_SWITCH_REASONS = ("gpu-window-failover", "gpu-window-failover-on-demand",
                             "gpu-window-idle-return")


class WindowUnavailable(BackpressureReject):
    def __init__(self, product: str, retry_after_s: int, detail: str = ""):
        self.retry_after_s = retry_after_s
        self.product = product
        self.detail = detail
        msg = f"{product}: sem placement fora da janela gpu-run"
        if detail:
            msg += f" ({detail})"
        super().__init__(msg + f"; ETA {retry_after_s}s",
                         reason=(f"gpu_window:{detail}" if detail else "gpu_window"))


class QueueTimeoutError(TimeoutError):
    """Tempo maximo na fila global excedido antes de conseguir admissao."""


@dataclass
class QueuedRequest:
    request_id: str
    session_id: str
    product: str
    prompt_tokens: int
    max_tokens: int
    priority: Priority
    enqueued_at: float
    deadline: float
    allow_cold_fallback: bool | None
    future: asyncio.Future["AdmissionLease"]
    exclude: frozenset[str] = frozenset()
    no_kv_persist: bool = False
    require_cache_n: bool = False
    enq_seq: int = 0
    dispatched: bool = False
    cancelled: bool = False
    # t2198: motivo (ex.: troca automatica de setup falhou) para a mensagem do 503.
    blocked_reason: str = ""


@dataclass
class AdmissionLease:
    """Permissao emitida pelo ``GlobalScheduler`` para executar 1 turno numa placa/slot."""
    scheduler: "GlobalScheduler"
    request_id: str
    session_id: str
    board: str
    slot: int
    product: str
    model: str
    migrated: bool = False
    migration_result: MigrationResult | None = None
    cache_reuse_tokens: int = 0
    cold_fallback_reason: str = ""
    # t2196: prazo (relogio do scheduler) que o pedido ja tinha na fila global. Com
    # `permit_wait: deadline` a espera pelo permit do backend usa `remaining()` como teto.
    deadline: float = 0.0
    _released: bool = False

    def remaining(self) -> float | None:
        """Segundos ate o prazo da fila global (None = lease sem prazo, ex. testes)."""
        if not self.deadline:
            return None
        return max(0.0, float(self.deadline) - float(self.scheduler.clock()))

    def release(self) -> None:
        if not self._released:
            self._released = True
            self.scheduler.release_lease(self)

    def __enter__(self) -> "AdmissionLease":
        return self

    def __exit__(self, *exc) -> None:
        self.release()


# ---------------------------------------------------------------------------
# 5. GlobalScheduler
# ---------------------------------------------------------------------------


class GlobalScheduler:
    """Scheduler central do pool-proxy (estado de placas, fila global, migracao v4, setups)."""

    def __init__(
        self,
        units_cfg: UnitsCfg,
        backends_cfg: Mapping[str, Any],
        ops: ParkOps | None = None,
        transport: StateTransport | None = None,
        metrics: Any = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        host_probe: Any = None,
        unit_router: UnitRouter | None = None,
        health_collector: BoardHealthCollector | None = None,
        snapshot_dir: str = "",
    ) -> None:
        self.units_cfg = units_cfg
        self.cfg: SchedulerCfg = units_cfg.scheduler
        self.backends_cfg = dict(backends_cfg)
        self.ops = ops
        self.transport: StateTransport | None = (
            transport if transport is not None
            else (ParkStateTransport(ops, clock=clock) if ops is not None else None)
        )
        self.metrics = metrics
        self.clock = clock
        self.sleep = sleep
        self.host_probe = host_probe if host_probe is not None else HostProbe(clock=clock)
        self.unit_router = unit_router
        self.health_collector = health_collector
        # t2154: diretorio compartilhado dos snapshots v4 (`settings.handoff_target_dir`).
        # Serve para podar o snapshot ANTERIOR da sessao: um arquivo de ~1 GB por turno enchia
        # o tmpfs de 32 GB em poucas horas e o save passava a falhar com ENOSPC.
        self.snapshot_dir = str(snapshot_dir or "")

        self.setup: str = units_cfg.default_mode or next(iter(units_cfg.modes), "")
        self.switching: str | None = None
        self.before_setup_switch = None  # optional sidecar fence (STT)
        self.boards: dict[str, BoardState] = {}
        self.vault = SessionVault()
        # G4b/t2299: politica de sessoes virtuais (flag OFF; ver `virtual_slots.py`).
        self.virt = VirtualSlotPolicy(getattr(self.cfg, "virtual_slots", None), clock=clock)
        self.queue: deque[QueuedRequest] = deque()
        self._dispatched_ids: OrderedDict[str, float] = OrderedDict()
        self._inflight_ids: set[str] = set()
        self._enq_seq = 0
        self._pending_migrations: dict[str, MigrationResult] = {}
        # t2155/R1d: cofre de snapshots v4 — quem esta em uso (lease em voo, migracao em
        # curso/pendente) nunca e despejado por TTL/LRU; o gauge anda junto da varredura.
        self._inflight_sessions: dict[str, int] = {}
        self._migrating_session: str | None = None
        self._vault_bytes = 0
        self._vault_next_sweep = 0.0
        self.vault_evictions: dict[str, int] = {}
        self._session_serve_seq: dict[str, int] = {}
        self._serve_counter = 0
        self._consecutive_interactive = 0
        # t2395: placas cuja epoch mudou e cuja tabela de sessoes virtuais precisa ser
        # reconciliada com o `/slots` no proximo ciclo do worker (o health check e' sync).
        self._virt_reconcile_pending: set[str] = set()
        # t2409 (t2401 sug. 6): placas cujo `/slots` NAO pode ser lido na ultima reconciliacao
        # (engine subindo no boot). "Nao sei" nao reconcilia nada, mas tambem nao pode ser
        # esquecido: o App retoma no primeiro sample de saude bom.
        self._virt_reconcile_unread: set[str] = set()
        # t2446/F-148: `/slots` mudos por placa (prazo da leitura estourado) — a causa da
        # pendencia de reconciliacao; vai no `snapshot()["virtual_slots"]`.
        self._virt_view_timeouts: dict[str, int] = {}
        # t2413 item 2: pendencia vinda do BOOT (o `App` retoma na saude boa). Fica no
        # scheduler para o `snapshot()["virtual_slots"]` e a gauge a verem sem espelho.
        self._virt_boot_pending: set[str] = set()
        self._lock = asyncio.Lock()
        self._switch_lock = asyncio.Lock()
        self._waiters: set[asyncio.Event] = set()
        self._task: asyncio.Task | None = None
        self._host_sample: tuple[float, HostSample | None] = (-1.0, None)
        self.migration_history: list[MigrationResult] = []
        # t2198: sessoes que uma troca de setup estacionou no cofre (voltam sozinhas quando
        # um setup que serve o produto delas entra — ex.: 35B no retorno S-FN -> S-MIX).
        self._parked_by_switch: set[str] = set()
        self.duplicate_requests_blocked = 0
        self.backpressure_waits = 0
        self.backpressure_rejects = 0
        # t2160: ultima troca de setup pedida por `/pool/setup` (observabilidade) e a task
        # de fundo que a executa (o endpoint responde 202 e a troca corre no scheduler).
        self.last_switch: dict[str, Any] | None = None
        self._switch_tasks: set[asyncio.Task] = set()
        # t2198/P1: troca automatica de setup por demanda (`units.on_demand`, opt-in).
        # Nasce depois das placas: `decide()` le fila + `boards` do scheduler.
        from .gpu_windows import GpuWindows
        self.gpu_windows = GpuWindows(self)
        self.on_demand = None
        # t2317: `on_demand` passou a ser uma LISTA de perfis (`profiles:`), um por produto
        # sob demanda; `OnDemandSet` guarda a mesma API de quando havia um perfil so'.
        if units_cfg.on_demand.enabled and units_cfg.on_demand.profiles:
            from .ondemand import OnDemandSet
            self.on_demand = OnDemandSet(units_cfg.on_demand.profiles, self, clock=clock)

        if self.unit_router is not None and hasattr(self.unit_router, "set_scheduler"):
            self.unit_router.set_scheduler(self)
        self._init_boards_for_setup(self.setup)
        # t2155: gauge do cofre existe desde a subida (0 = cofre vazio), antes da 1a varredura.
        self._publish_vault_metrics()

    @classmethod
    def from_app(
        cls,
        app: Any,
        cfg: Config,
        unit_router: UnitRouter | None = None,
        health_collector: BoardHealthCollector | None = None,
    ) -> "GlobalScheduler":
        backends_cfg = {b.name: b for b in cfg.backends}
        ops = unit_router.ops if unit_router is not None else None
        scheduler = cls(
            units_cfg=cfg.settings.units,
            backends_cfg=backends_cfg,
            ops=ops,
            metrics=app.metrics,
            clock=app.clock.now,
            sleep=asyncio.sleep if isinstance(app.clock, SystemClock) else app.clock.sleep,
            unit_router=unit_router,
            health_collector=health_collector,
            snapshot_dir=str(getattr(cfg.settings, "handoff_target_dir", "") or ""),
        )
        async def fetch_queue(unit):
            runtime = getattr(app, "testjobs", None)
            board = scheduler.cfg.gpu_queue_sources[unit]
            client = runtime.executors.get(board) if runtime is not None else None
            return await client.queue() if client is not None else None
        scheduler.gpu_windows.fetch = fetch_queue
        return scheduler

    # ---- setup / boards ---------------------------------------------------

    def _is_rx_thermal_unit(self, units: tuple[str, ...] | list[str]) -> bool:
        if not self.cfg.rx_thermal_gate:
            return False
        rx_units = set(self.cfg.rx_thermal_units)
        for u in units:
            ucfg = self.units_cfg.units.get(u)
            if u in rx_units or (ucfg is not None and ucfg.thermal_gate):
                return True
        return False

    def _build_board(self, setup: str, pl: PlacementCfg) -> BoardState:
        bcfg = self.backends_cfg.get(pl.backend)
        np = max(1, int(getattr(bcfg, "np", 1) if bcfg else 1))
        ctx_max = int(pl.ctx or (getattr(bcfg, "ctx_max", 0) if bcfg else 0))
        kv_uni = int(getattr(bcfg, "kv_unified_ctx", 0) if bcfg else 0)
        prefill_tps = float(getattr(bcfg, "prefill_tps", 500.0) if bcfg else 500.0)
        decode_tps = float(getattr(bcfg, "decode_tps", 30.0) if bcfg else 30.0)
        vram_total = sum(
            float(self.units_cfg.units[u].vram_gib)
            for u in pl.units if u in self.units_cfg.units
        )
        arches = {self.units_cfg.units[u].arch for u in pl.units if u in self.units_cfg.units}
        arch = next(iter(arches)) if len(arches) == 1 else "hip"
        thermal_req = self._is_rx_thermal_unit(pl.units)
        # F5: termica RX nunca fabrica telemetria otimista; com coletor/health_fail_closed,
        # engine_on_gpu tambem inicia fail-closed ate prova real.
        thermal = ThermalState(
            required=thermal_req,
            expected_power_cap_w=self.cfg.rx_thermal_power_cap_w,
            expected_sclk_mhz=self.cfg.rx_thermal_sclk_mhz,
            expected_sclk_level=",".join(self.cfg.rx_thermal_sclk_levels) or "2",
        )
        initial_gpu_ok = not (self.health_collector is not None or self.cfg.health_fail_closed)
        pl_units = set(pl.units)
        exclusive = tuple(sorted({
            other.backend
            for mode in self.units_cfg.modes.values()
            for other in mode.placements
            if other.backend and other.backend != pl.backend and (pl_units & set(other.units))
        }))
        return BoardState(
            backend=pl.backend,
            units=tuple(pl.units),
            arch=arch,
            setup=setup,
            product=pl.product,
            model=pl.model or pl.product,
            slots_total=np,
            slot_pick=getattr(bcfg, "slot_pick", "proxy"),
            ctx_max=ctx_max,
            kv_unified_ctx=kv_uni,
            prefill_tps=prefill_tps,
            decode_tps=decode_tps,
            offload=bool(pl.offload),
            working_set_mib=float(pl.working_set_mib),
            engine_on_gpu=initial_gpu_ok,
            require_engine_on_gpu=self.cfg.require_engine_on_gpu,
            health_reconciled=initial_gpu_ok,
            vram_total_gib=vram_total,
            thermal=thermal,
            exclusive_with=exclusive,
        )

    def _init_boards_for_setup(self, setup: str) -> None:
        mode_cfg = self.units_cfg.modes.get(setup)
        if mode_cfg is None:
            return
        new_boards: dict[str, BoardState] = {}
        for pl in mode_cfg.placements:
            if pl.backend in new_boards:
                continue  # router multi-produto (ex.: mi50-router em M-sep) tem 1 BoardState
            b = self._build_board(setup, pl)
            if self.ops is not None:
                b.unit_present = all(bool(self.ops.unit_available(u)) for u in pl.units)
                b.http_healthy = bool(self.ops.backend_ready(pl.backend))
            new_boards[pl.backend] = b
        self.boards = new_boards
        self._publish_board_metrics()

    def sync_from_units(self) -> None:
        """Sincroniza placas ativas com o modo corrente do UnitRouter."""
        if self.unit_router is not None:
            if hasattr(self.unit_router, "set_scheduler"):
                self.unit_router.set_scheduler(self)
            if self.unit_router.mode:
                self.setup = self.unit_router.mode
        self._init_boards_for_setup(self.setup)
        if self.unit_router is not None:
            for bname, b in self.boards.items():
                for u in b.units:
                    up = self.unit_router.unit_product(u)
                    if up and self._board_serves_product(b, up):
                        b.product = up
                        for pl in self.units_cfg.modes.get(self.setup, ()).placements:
                            if pl.backend == bname and pl.product == up:
                                b.model = pl.model or up

    def _board_serves_product(self, board: BoardState, product: str) -> bool:
        if board.product == product:
            return True
        mode_cfg = self.units_cfg.modes.get(self.setup)
        if mode_cfg is None:
            return False
        return any(pl.backend == board.backend and pl.product == product for pl in mode_cfg.placements)

    def placements_for_setup(self, setup: str) -> list[PlacementCfg]:
        m = self.units_cfg.modes.get(setup)
        return list(m.placements) if m else []

    def _notify_waiters(self) -> None:
        for ev in list(self._waiters):
            ev.set()

    def invalidate_board_sessions(
        self,
        backend: str,
        *,
        reason: str = "epoch_changed",
        old_epoch: str | None = None,
        new_epoch: str | None = None,
    ) -> int:
        """Invalida sessoes residentes apos troca de epoch (restart da engine).

        Limpa ``slot_sessions``/``slot_tokens`` da placa e marca sessoes vinculadas a ela
        como estacionadas (``board=None, slot=None``): com snapshot v4 no cofre o proximo
        turno restaura via ``warm_v4``; sem snapshot, segue como cold explicito.
        """
        b = self.boards.get(backend)
        if b is None:
            return 0
        cleared = 0
        for s in range(b.slots_total):
            if b.slot_sessions.get(s) is not None or b.slot_tokens.get(s, 0) > 0:
                cleared += 1
            b.clear_slot(s)
        parked = 0
        cold = 0
        for rec in self.vault.sessions_on(backend):
            rec.board = None
            rec.slot = None
            if not rec.no_kv_persist and self._snapshot_belongs_to(rec, rec.session_id):
                parked += 1
            else:
                cold += 1
        if self.virt.enabled:
            self.virt.drop_backend(backend)
            # t2395 (F-051 sug. 5): o `/slots` da engine nova e' a verdade final. O drop acima
            # ja limpa o que aponta para esta placa; a reconciliacao no worker confere a
            # tabela contra o que o engine publica (sem sessao `vram` fantasma).
            self._virt_reconcile_pending.add(backend)
        if cleared or parked or cold:
            log.warning(
                "scheduler: placa %s trocou de epoch (%s -> %s, %s); %d slot(s) limpos, "
                "%d sessao(oes) estacionadas (warm_v4), %d cold",
                backend, old_epoch or "-", new_epoch or "-", reason, cleared, parked, cold,
            )
            self._notify_waiters()
        return parked + cold

    def update_board_health(self, backend: str, sample: BoardHealthSample) -> None:
        b = self.boards.get(backend)
        if b is None:
            return
        was = b.status
        b.http_healthy = bool(sample.http_ok)
        b.engine_on_gpu = bool(sample.engine_on_gpu)
        b.health_reconciled = True
        if sample.vram_total_gib > 0:
            b.vram_total_gib = float(sample.vram_total_gib)
        b.vram_used_gib = float(sample.vram_used_gib)
        if sample.thermal is not None:
            b.thermal = sample.thermal
        if sample.engine_epoch:
            if b.engine_epoch is None:
                b.engine_epoch = sample.engine_epoch
            elif sample.engine_epoch != b.engine_epoch:
                old_epoch = b.engine_epoch
                b.engine_epoch = sample.engine_epoch
                self.invalidate_board_sessions(
                    backend, reason="health_epoch_changed",
                    old_epoch=old_epoch, new_epoch=sample.engine_epoch,
                )
        # t2160: transicao de disponibilidade e evidencia operacional (a migracao por
        # `board_down` e o caminho que mais surpreende quando a placa oscila). Uma linha
        # por transicao, com o motivo detalhado — sem isso o `update_board_health` ficava
        # silencioso justamente no caso `engine_not_on_gpu`.
        now = b.status
        if now != was:
            log.warning(
                "scheduler: placa %s %s -> %s (%s) http=%s on_gpu=%s vram=%.2f/%.2fGiB "
                "thermal=%s/%s",
                backend, was.value, now.value, b.unavailable_reason() or "ok",
                b.http_healthy, b.engine_on_gpu, b.vram_used_gib, b.vram_total_gib,
                b.thermal.sclk_level or "-", b.thermal.junction_c,
            )
        self._publish_board_metrics()
        self._notify_waiters()

    def set_board_presence(self, backend: str, present: bool) -> None:
        b = self.boards.get(backend)
        if b is None:
            return
        b.unit_present = bool(present)
        self._publish_board_metrics()
        self._notify_waiters()

    def set_board_draining(self, backend: str, draining: bool) -> None:
        b = self.boards.get(backend)
        if b is None:
            return
        b.draining = bool(draining)
        self._publish_board_metrics()
        self._notify_waiters()

    def sync_drain_fence(self, backend: str, drained: bool) -> None:
        """t2154: propaga ao scheduler o fence de manutencao do pool (`/pool/drain`).

        O dreno de manutencao fecha a admissao (`st.drain_until`) mas nao avisava o scheduler:
        a placa seguia `available`, a afinidade mandava o pedido para ela e o `pool.acquire`
        devolvia 503 na hora. Com o status `draining` o caminho de `_choose_dispatch` migra a
        sessao (trigger DRAIN, warm_v4) exatamente como no desenho do R0. Durante uma troca de
        setup quem manda no dreno e a propria troca (`switching`), entao nao mexemos nela.
        """
        b = self.boards.get(backend)
        if b is None or b.switching:
            return
        if b.draining != bool(drained):
            log.info("scheduler: placa %s %s (fence de manutencao)", backend,
                     "drenando" if drained else "readmitida")
            self.set_board_draining(backend, drained)

    async def collect_board_health(self, backend: str, *, http_ok: bool | None = None) -> BoardHealthSample | None:
        """Coleta saude real de uma placa; fail-closed sem coletor ou em falha de coleta."""
        b = self.boards.get(backend)
        if b is None:
            return None
        cur_http = b.http_healthy if http_ok is None else bool(http_ok)
        if self.health_collector is None:
            sample = BoardHealthSample(
                http_ok=cur_http,
                engine_on_gpu=False if self.cfg.health_fail_closed else b.engine_on_gpu,
                vram_used_gib=b.vram_used_gib,
                vram_total_gib=b.vram_total_gib,
                thermal=(
                    ThermalState(
                        required=True,
                        expected_power_cap_w=b.thermal.expected_power_cap_w,
                        expected_sclk_mhz=b.thermal.expected_sclk_mhz,
                    )
                    if b.thermal.required and not self.cfg.health_fail_closed and b.thermal.in_contract
                    else (
                        ThermalState(
                            required=True,
                            expected_power_cap_w=b.thermal.expected_power_cap_w,
                            expected_sclk_mhz=b.thermal.expected_sclk_mhz,
                        )
                        if b.thermal.required
                        else b.thermal
                    )
                ),
            )
            if not self.cfg.health_fail_closed and b.thermal.required and b.thermal.in_contract:
                sample.thermal = b.thermal
            self.update_board_health(backend, sample)
            return sample
        try:
            sample = await self.health_collector.collect(b)
        except Exception as exc:
            log.warning("scheduler: coletor de saude %s falhou (%s); fail-closed", backend, type(exc).__name__)
            sample = None
        if sample is None:
            sample = BoardHealthSample(
                http_ok=cur_http,
                engine_on_gpu=False,
                vram_used_gib=0.0,
                vram_total_gib=b.vram_total_gib,
                thermal=ThermalState(
                    required=b.thermal.required,
                    expected_power_cap_w=b.thermal.expected_power_cap_w,
                    expected_sclk_mhz=b.thermal.expected_sclk_mhz,
                ),
            )
        elif http_ok is not None:
            sample.http_ok = bool(http_ok)
        self.update_board_health(backend, sample)
        return sample

    def _publish_board_metrics(self) -> None:
        if self.metrics is None:
            return
        for b in self.boards.values():
            self.metrics._safe(
                self.metrics.set_scheduler_board,
                b.backend, b.setup, b.product, b.status.value,
                b.thermal_ok if b.thermal.required else None,
            )
        self.metrics._safe(self.metrics.set_scheduler_queue_depth, len(self.queue))
        if self.virt.enabled:
            snap = self.virt.snapshot(int(self.cfg.vault.max_bytes))
            self.metrics._safe(self.metrics.set_scheduler_virtual,
                               snap["resident"], snap["host"], snap["host_bytes"],
                               snap["stats"].get("refused"))
            # t2413 item 2: pendencia de reconciliacao por placa (0 e' valor legitimo: e' o
            # que o guard le para distinguir "pool subiu e a engine nunca respondeu /slots").
            pend = self.virt_reconcile_pending()
            self.metrics._safe(self.metrics.set_virtual_reconcile_pending,
                               {name: (1 if name in pend else 0) for name in self.boards})
        else:
            # Flag OFF: o G4b nao publica nada (mesma regra do resto do bloco virtual); a
            # gauge nao pode ficar com o ultimo valor de um periodo em que a flag valia.
            self.metrics._safe(self.metrics.set_virtual_reconcile_pending, None)

    # ---- admissao RAM/CPU -------------------------------------------------

    def _admission_ok(self, board: BoardState) -> bool:
        adm = self.units_cfg.admission
        if not adm.enabled:
            return True
        if not (board.offload or board.backend in adm.offload_backends):
            return True
        now = self.clock()
        at, cached = self._host_sample
        if cached is None or adm.sample_ttl_s <= 0 or now - at > adm.sample_ttl_s:
            try:
                cached = self.host_probe.sample()
            except Exception:
                cached = None
            self._host_sample = (now, cached)
        if cached is None:
            return bool(adm.fail_open)
        if cached.mem_available_mib < board.working_set_mib + adm.mem_floor_mib:
            return False
        if cached.load_frac > adm.cpu_load_max:
            return False
        return True

    def board_accepts(self, board: BoardState, product: str, prompt_tokens: int, max_tokens: int) -> bool:
        if board.status != BoardStatus.AVAILABLE:
            return False
        if board.product != product:
            return False
        if board.ctx_max and prompt_tokens + max_tokens > board.ctx_max:
            return False
        if not self._admission_ok(board):
            return False
        return True

    # ---- contratos e migracao any-to-any ----------------------------------

    def contract_for(self, product: str) -> ProductContract:
        h = self.units_cfg.handoff
        pc: ProductContractCfg | None = h.per_product.get(product)
        if pc is not None:
            return ProductContract(
                product=product,
                family=pc.family,
                kv_layout=pc.kv_layout,
                state_version=pc.state_version,
                state_versions_aceitos=tuple(pc.state_versions_aceitos or ()),
                cache_type_k=pc.cache_type_k,
                cache_type_v=pc.cache_type_v,
                allow_cold_fallback=pc.allow_cold_fallback,
            )
        # Defaults por produto conhecidos no parque (35b usa q8_0/q8_0, 27b usa q8_0/q4_0)
        if product == "35b" and not h.per_product:
            return ProductContract(
                product=product,
                family=h.family,
                kv_layout=h.kv_layout,
                state_version=h.state_version,
                state_versions_aceitos=tuple(h.state_versions_aceitos or ()),
                cache_type_k="q8_0",
                cache_type_v="q8_0",
                allow_cold_fallback=self.cfg.allow_cold_fallback,
            )
        return ProductContract(
            product=product,
            family=h.family,
            kv_layout=h.kv_layout,
            state_version=h.state_version,
            state_versions_aceitos=tuple(h.state_versions_aceitos or ()),
            cache_type_k=h.cache_type_k,
            cache_type_v=h.cache_type_v,
            allow_cold_fallback=self.cfg.allow_cold_fallback,
        )

    async def _facts_for(self, backend: str, model: str = "") -> EndpointFacts | None:
        if self.transport is None:
            return None
        try:
            facts = await self.transport.endpoint_facts(backend, model)
        except Exception as exc:
            log.debug("scheduler: endpoint_facts %s falhou (%s)", backend, type(exc).__name__)
            return None
        if facts is not None and facts.engine_epoch:
            b = self.boards.get(backend)
            if b is not None:
                if not b.slotops_epoch:
                    b.slotops_epoch = facts.engine_epoch
                elif facts.engine_epoch != b.slotops_epoch:
                    old_epoch = b.slotops_epoch
                    b.slotops_epoch = facts.engine_epoch
                    self.invalidate_board_sessions(
                        backend, reason="slotops_epoch_changed",
                        old_epoch=old_epoch, new_epoch=facts.engine_epoch,
                    )
        return facts

    def _bind_slot_owner(self, board: BoardState, slot: int, session_id: str, tokens: int) -> None:
        """Atualiza posse; o cofre conserva a localizacao historica para restore."""
        previous = board.slot_sessions.get(slot)
        if previous is not None and previous != session_id:
            log.info("scheduler: idle LRU eviction backend=%s slot=%s session=%s replacement=%s",
                     board.backend, slot, previous, session_id)
        board.mark_slot_used(slot, session_id, tokens)
        # t2314: `applies` respeita o escopo do canario (`backends`/`products`).
        if self.virt.applies(board.backend, board.product):
            self.virt.note_request(session_id, now=self.clock())
            rec = self.vault.get(session_id)
            self.virt.mark_resident(
                session_id, board.backend, slot, tokens,
                nbytes=int(getattr(rec, "v4_bytes", 0) or 0) if rec is not None else 0,
                movable=not bool(getattr(rec, "no_kv_persist", False)),
            )

    def mark_session_private(self, session_id: str) -> None:
        rec = self.vault.get(session_id)
        if rec is not None:
            rec.no_kv_persist = True
            rec.v4_snapshot = None
            rec.v4_owner = ""
            rec.v4_facts = None
            rec.v4_bytes = 0

    def _snapshot_belongs_to(self, rec: SessionRecord, session_id: str) -> bool:
        if rec.v4_snapshot is None:
            return False
        if rec.v4_owner and rec.v4_owner != session_id:
            return False
        if isinstance(rec.v4_snapshot, dict):
            snap_sid = rec.v4_snapshot.get("session_id")
            if snap_sid and snap_sid != session_id:
                return False
        return True


    # ---- G4b/t2299: sessoes virtuais (flag OFF por padrao) ----------------

    # -- t2395/F-051: motivo real no 503 e reconciliacao com o `/slots` ----

    def product_board_reason(self, product: str) -> str:
        """Motivo REAL (`board.reason`) de cada placa do produto — texto do 503 (t2395).

        `absent (engine_not_on_gpu)` foi respondido como "sem placement fora da janela
        gpu-run" por 8,5 min na t2393 §4; a causa estava no `reason` da placa.
        """
        boards = sorted((b for b in self.boards.values() if b.product == product),
                        key=lambda b: b.backend)
        if not boards:
            return f"sem placa para o produto {product} no setup {self.setup!r}"
        return ", ".join(f"{b.backend}:{b.unavailable_reason() or 'ok'}" for b in boards)

    def window_unavailable(self, product: str) -> WindowUnavailable:
        """O 503 da janela gpu-run com o motivo real da placa (t2395/F-051 sug. 4)."""
        return WindowUnavailable(product, self.gpu_windows.retry_after(),
                                 detail=self.product_board_reason(product))

    # -- t2401: observabilidade do canal G4b -----------------------------

    def virtual_residency(self, session_id: str | None) -> str:
        """Residencia da sessao na tabela virtual (`vram|host|absent`) — t2401 item 1.

        Flag desligada = `absent`: nenhuma sessao tem residencia virtual (a tabela so e'
        mantida com a flag ligada); o request-log registra o valor na admissao.
        """
        if not session_id or not self.virt.enabled:
            return ABSENT
        return self.virt.residency(session_id)

    def canary_counters(self) -> dict:
        """Contadores que provam que o canario G4b **trabalhou** (t2401 item 3).

        `parks`/`restores`/`park_failures`/`refused` — ver `pool_proxy.canary`.
        """
        stats = self.virt.stats
        return {"parks": int(stats.parks), "restores": int(stats.restores),
                "park_failures": int(stats.park_failures),
                "refused": int(sum(stats.refused.values()))}

    def virt_counters(self) -> dict:
        """Retrato dos contadores de `virtual_slots` para o `CounterStore` (t2401 item 2)."""
        stats = self.virt.stats
        return {
            "evictions": int(stats.evictions), "parks": int(stats.parks),
            "park_failures": int(stats.park_failures), "restores": int(stats.restores),
            "restore_bytes": int(stats.restore_bytes),
            "restore_s": float(stats.restore_s), "reconciled": int(stats.reconciled),
            "refused": dict(sorted(stats.refused.items())),
        }

    def restore_virt_counters(self, data: dict | None) -> int:
        """Soma o retrato do processo anterior nos contadores de `virtual_slots` (restart)."""
        if not isinstance(data, dict):
            return 0
        stats = self.virt.stats
        restored = 0

        def _add(attr: str, raw) -> None:
            nonlocal restored
            try:
                n = int(raw or 0)
            except (TypeError, ValueError):
                return
            if n <= 0:
                return
            setattr(stats, attr, int(getattr(stats, attr, 0) or 0) + n)
            restored += 1

        for attr in ("evictions", "parks", "park_failures", "restores", "restore_bytes",
                     "reconciled"):
            _add(attr, data.get(attr))
        try:
            restore_s = float(data.get("restore_s") or 0.0)
        except (TypeError, ValueError):
            restore_s = 0.0
        if restore_s > 0:
            stats.restore_s = float(stats.restore_s or 0.0) + restore_s
            restored += 1
        for reason, raw in dict(data.get("refused") or {}).items():
            try:
                n = int(raw or 0)
            except (TypeError, ValueError):
                continue
            if n > 0:
                stats.refused[str(reason)] = stats.refused.get(str(reason), 0) + n
                restored += 1
        return restored

    async def slot_view(self, backend: str, model: str = "") -> list[dict] | None:
        """`/slots` do backend pela loja de slot-operations do parque (t2395).

        `None` = sem leitura confiavel (sem store, backend sob fence, engine mudo): a
        reconciliacao nunca age por duvida. Leitura pura, nao cria operacao de slot.

        t2446/F-148: a leitura tem prazo (`virtual_slots.reconcile_timeout_s`). Backend que
        aceita a conexao e nunca responde (engine carregando, LXC parado sem RST) prendia o
        `await` sem teto — e a reconciliacao do boot roda **antes** de o pool ficar pronto,
        entao um `/slots` mudo segurava a subida inteira. Estourar o prazo e' o mesmo que
        "nao sei": `None`, placa pendente, nova tentativa no laco de saude.
        """
        ops = getattr(self.unit_router, "ops", None)
        store = getattr(ops, "store", None)
        fn = getattr(store, "slot_view", None)
        if fn is None:
            return None
        limite = float(getattr(getattr(self.virt, "cfg", None),
                             "reconcile_timeout_s", 0.0) or 0.0)
        try:
            if limite > 0:
                async with asyncio.timeout(limite):
                    return await fn(backend, model)
            return await fn(backend, model)
        except (asyncio.TimeoutError, TimeoutError):
            # t2460/F-152: duas formas da mesma verdade — o dicionario local (bancada/stub,
            # lido pelo `/stats`) e o contador do `Metrics`, **persistido** (t2401), que vira
            # a serie `pool_virtual_slots_view_timeout_total{backend}`. O incremento fica
            # aqui (e nao num metodo auxiliar) porque o `slot_view` tambem roda sobre um
            # stub de teste que so' tem `_virt_view_timeouts`.
            self._virt_view_timeouts[backend] = self._virt_view_timeouts.get(backend, 0) + 1
            metrics = getattr(self, "metrics", None)
            if metrics is not None:
                metrics._safe(metrics.virtual_view_timeout, backend)
            log.warning("scheduler: /slots de %s nao respondeu em %.1fs na reconciliacao "
                        "(t2446); a placa fica pendente", backend, limite)
            return None
        except Exception as exc:      # noqa: BLE001 - reconciliacao e' observacao
            log.info("scheduler: /slots de %s indisponivel na reconciliacao (%s)",
                     backend, type(exc).__name__)
            return None

    def virt_view_timeouts(self) -> dict[str, int]:
        """Leituras de `/slots` estouradas, por placa (t2460/F-152).

        Fonte unica e' o contador persistido do `Metrics` quando existe (sobrevive ao
        restart e e' o mesmo numero do Prometheus); sem `Metrics` (stub/bancada) vale o
        dicionario local, que e' o que os testes de unidade montam.
        """
        metrics = getattr(self, "metrics", None)
        origem = getattr(metrics, "virtual_view_timeouts", None) if metrics is not None else None
        dados = origem if isinstance(origem, dict) else self._virt_view_timeouts
        return dict(sorted(dados.items()))

    def virt_reconcile_scope(self) -> set[str]:
        """Placas que a reconciliacao teria de conferir (t2446/F-148).

        Usado quando o boot desiste por prazo: o que nao foi lido nao pode ser dado como
        conferido, entao **todas** entram como pendentes para o laco de saude repetir.
        """
        if not self.virt.enabled:
            return set()
        return {name for name, board in self.boards.items()
                if self.virt.applies(board.backend, board.product)}

    def virt_reconcile_unread(self) -> set[str]:
        """Placas sem leitura confiavel de `/slots` na ultima reconciliacao (t2409)."""
        return set(self._virt_reconcile_unread)

    # -- t2413 item 2: observabilidade da pendencia de reconciliacao ----------

    def virt_boot_pending(self) -> set[str]:
        """Placas com a reconciliacao do **boot** ainda pendente (t2409/t2413).

        O `App` e' quem retoma (no primeiro sample de saude bom); o conjunto mora aqui
        para aparecer no `snapshot()["virtual_slots"]` e na gauge
        `pool_virtual_reconcile_pending{backend}` sem uma segunda fonte de verdade.
        """
        return set(self._virt_boot_pending)

    def set_virt_boot_pending(self, backends) -> set[str]:
        """Troca o conjunto da pendencia do boot e publica a gauge (t2413 item 2)."""
        novo = {str(b) for b in (backends or ()) if str(b)}
        if novo != self._virt_boot_pending:
            self._virt_boot_pending = novo
        self._publish_board_metrics()
        return set(novo)

    def virt_reconcile_pending(self) -> set[str]:
        """Uniao do que esta pendente de reconciliacao (epoch + boot + `/slots` ilegivel).

        E' o numero que a gauge `pool_virtual_reconcile_pending{backend}` publica: qualquer
        uma das tres origens significa "a tabela de sessoes virtuais desta placa ainda nao
        foi conferida contra o `/slots`".
        """
        return set(self._virt_reconcile_pending) | set(self._virt_reconcile_unread) \
            | set(self._virt_boot_pending)

    async def reconcile_virtual_sessions(self, backend: str = "", backends=None) -> int:
        """Reconcilia `sessions_state` com o `/slots` depois de epoch/setup (t2395).

        Sem isso sobra **sessao `vram` fantasma**: a t2393 §5.2 viu 3 sessoes `vram`
        (duas com `tokens: 0`) num board com 0 slots ocupados depois de a engine
        reiniciar — o mesmo estado sem tarefa que fez o `save()` do despejo falhar
        (BUG-1). Aqui a tabela de posse e' confrontada com a ocupacao real do KV e com
        o dono do slot no board; quem nao confere vira `absent` com log.

        t2460/F-151: as placas sao reconciliadas **em paralelo** (uma leitura de `/slots`
        por placa, `asyncio.gather`), entao o tempo da reconciliacao e' ~1 x
        `reconcile_timeout_s` e nao N x — a soma das leituras mudas comia o
        `boot_timeout_s` e marcava pendente placa que nem tinha sido tentada. Cada placa
        mexe so' nas **suas** sessoes (`VirtualSlots.reconcile` filtra por `backend`), a
        tabela compartilhada nao e' desempatada por corrotina; `reconcile_parallel: false`
        volta ao laco sequencial (rollback).

        Devolve quantas sessoes foram corrigidas. Flag OFF ou sem `/slots` = 0.

        t2471/F-197: `backends=[...]` reconcilia VARIAS placas numa chamada (o filtro que
        faltava para o laco de saude). Sem ele o chamador tinha de chamar o metodo uma vez por
        placa — e cada chamada zera `_virt_reconcile_unread`, entao nao dava para disparar
        varias leituras concorrentes por fora. Lista vazia = nada a fazer (0).
        """
        if not self.virt.enabled:
            self._virt_reconcile_unread = set()
            self._publish_board_metrics()
            return 0
        self._virt_reconcile_unread = set()
        alvo = None if backends is None else {str(n) for n in backends if str(n)}
        if alvo is None and backend:
            alvo = {str(backend)}
        if alvo is not None and not alvo:
            self._publish_board_metrics()
            return 0
        alvos = [(name, board) for name, board in list(self.boards.items())
                 if (alvo is None or name in alvo)
                 and self.virt.applies(board.backend, board.product)]
        paralelo = bool(getattr(getattr(self.virt, "cfg", None), "reconcile_parallel", True))
        fixed = 0
        if paralelo and len(alvos) > 1:
            # `return_exceptions=True`: todas as placas terminam (uma falha nao cancela as
            # outras) e a primeira excecao e' relancada depois, como no laco sequencial.
            resultados = await asyncio.gather(
                *(self._reconcile_virtual_board(name, board) for name, board in alvos),
                return_exceptions=True)
            falhas = []
            for (name, _board), res in zip(alvos, resultados):
                if isinstance(res, BaseException):
                    log.error("scheduler: reconciliacao das sessoes virtuais falhou em %s (%s)",
                              name, type(res).__name__)
                    falhas.append(res)
                else:
                    fixed += int(res or 0)
            if falhas:
                raise falhas[0]
        else:
            for name, board in alvos:
                fixed += await self._reconcile_virtual_board(name, board)
        # t2413 item 2: o gauge de pendencia acompanha a reconciliacao (nao so a saude).
        self._publish_board_metrics()
        return fixed

    async def _reconcile_virtual_board(self, name: str, board: BoardState) -> int:
        """Reconcilia UMA placa (t2395; paralelizavel na t2460/F-151). Devolve #corrigidas."""
        slots = await self.slot_view(name, board.model)
        if not slots:
            # t2409: "nao sei" (None/vazio = engine subindo ou sem /slots) fica registrado;
            # o chamador decide quando tentar de novo (boot -> primeiro sample de saude bom).
            self._virt_reconcile_unread.add(name)
            log.info("scheduler: /slots de %s ilegivel; reconciliacao das sessoes virtuais "
                     "fica pendente", name)
            return 0
        occupied: dict[int, int] = {}
        for s in slots:
            if not isinstance(s, dict):
                continue
            try:
                sid = int(s.get("id", -1))
            except (TypeError, ValueError):
                continue
            if sid < 0:
                continue
            occupied[sid] = slot_tokens(s)[0]
        owners = {int(k): v for k, v in board.slot_sessions.items() if v}
        gone = self.virt.reconcile(name, slots_total=board.slots_total,
                                   occupied=occupied, owners=owners)
        if not gone:
            return 0
        if self.metrics is not None:
            self.metrics._safe(self.metrics.scheduler_virtual_reconcile, name, len(gone))
        log.warning("scheduler: reconciliacao de sessoes virtuais em %s corrigiu %d "
                    "sessao(oes) fantasma (%s)", name, len(gone), ",".join(gone))
        return len(gone)

    async def _reconcile_pending_virtual(self) -> None:
        """Epoch mudou (t2395): roda a reconciliacao das placas marcadas."""
        for backend in sorted(self._virt_reconcile_pending):
            self._virt_reconcile_pending.discard(backend)
            try:
                await self.reconcile_virtual_sessions(backend)
            except Exception:         # noqa: BLE001 - observacao nao derruba o despacho
                log.exception("scheduler: reconciliacao das sessoes virtuais falhou em %s",
                              backend)

    def _virt_busy_sessions(self, board: BoardState, exclude_slot: int | None = None,
                            ) -> tuple[set[str], set[str]]:
        """Sessoes que a politica NAO pode despejar: slot em uso e lease em voo.

        `exclude_slot` e o slot que a admissao acabou de reservar para a sessao que esta
        ENTRANDO: ele ja esta em `slot_busy`, mas o dono antigo dele e justamente a vitima.
        """
        busy = {sid for s in board.slot_busy if s != exclude_slot
                for sid in [board.slot_sessions.get(s)] if sid}
        return busy, set(self._inflight_sessions)

    async def _park_session(self, backend: str, slot: int, session_id: str,
                            model: str = "", *, reason: str = "eviction") -> bool:
        """Despeja a sessao inteira para o cofre v4 (host) e libera o slot.

        Nunca e chamado com a flag desligada. Falha de save: com
        `refuse_on_save_failure` a admissao e recusada (o KV nao se perde em silencio);
        sem ela a sessao vira cold, que e o comportamento anterior a esta politica.
        """
        rec = self.vault.get(session_id)
        if rec is not None and rec.no_kv_persist:
            self.virt.note_refused("no_kv_persist")
            return False
        if self.transport is not None:
            try:
                state, nbytes, _save_s = await self.transport.save_v4(
                    backend, slot, session_id, model,
                )
            except Exception as exc:                     # noqa: BLE001 - save recusado
                log.warning("scheduler: despejo de %s/%s falhou (%s)",
                            backend, session_id, type(exc).__name__)
                state, nbytes = None, 0
            if state:
                if rec is None:
                    rec = self.vault.ensure(session_id, "", now=self.clock())
                rec.v4_snapshot = state
                rec.v4_owner = session_id
                rec.v4_facts = await self._facts_for(backend, model)
                real = self._snapshot_size_of(rec)
                rec.v4_bytes = real or int(nbytes or 0)
                rec.board = None
                rec.slot = None
                rec.last_active_at = self.clock()
                self.virt.mark_parked(session_id, rec.v4_bytes, rec.tokens, now=self.clock())
                if self.metrics is not None:
                    self.metrics._safe(self.metrics.scheduler_virtual_eviction,
                                       backend, reason, "host")
                log.info("scheduler: sessoes virtuais: %s despejada de %s/%s para o cofre "
                         "(%s, %d bytes)", session_id, backend, slot, reason, rec.v4_bytes)
                return True
        self.virt.note_park_failure()
        if self.metrics is not None:
            self.metrics._safe(self.metrics.scheduler_virtual_eviction, backend, reason, "failed")
        if bool(getattr(self.cfg.virtual_slots, "refuse_on_save_failure", True)):
            self.virt.note_refused("park_failed")
            raise VirtualSlotRefused("park_failed")
        # comportamento anterior: a sessao perde o KV residente e volta fria
        if rec is not None:
            rec.board = None
            rec.slot = None
        self.virt.forget(session_id)
        return False

    async def _park_slot_for(self, board: BoardState, slot: int, session_id: str) -> None:
        """Antes de ligar `session_id` ao slot, tira de la a sessao residente (se houver).

        O despejo so cai sobre sessao **ociosa** (nunca em voo/fila/migracao) e respeita o
        teto do cofre; sem vitima possivel a admissao recusa em vez de sobrescrever.
        """
        if not self.virt.applies(board.backend, board.product):
            return
        previous = board.slot_sessions.get(slot)
        if previous is None or previous == session_id:
            return
        busy, inflight = self._virt_busy_sessions(board, exclude_slot=slot)
        victim = self.virt.ensure(previous)
        if not self.virt.is_evictable(victim, busy, inflight):
            self.virt.note_refused("victim_busy")
            raise VirtualSlotRefused("victim_busy")
        reclaim = victim.nbytes or self.virt.kv_bytes(victim.tokens, victim.product)
        park_teto = int(getattr(self.cfg.virtual_slots, "max_park_bytes", 0) or 0)
        if park_teto > 0 and reclaim > park_teto:
            self.virt.note_refused("too_large")
            raise VirtualSlotRefused("too_large")
        cap = self.virt.host_cap_bytes(int(self.cfg.vault.max_bytes))
        if cap > 0 and self.vault_bytes() + reclaim > cap:
            self.virt.note_refused("host_cap")
            raise VirtualSlotRefused("host_cap")
        await self._park_session(board.backend, slot, previous, board.model, reason="eviction")
        if board.slot_sessions.get(slot) == previous:
            board.clear_slot(slot)

    async def plan_migration(
        self,
        session_id: str,
        target_board: str | None,
        trigger: MigrationTrigger,
        *,
        source_board: str | None = None,
        target_slot: int | None = None,
        allow_cold_fallback: bool | None = None,
    ) -> MigrationPlan:
        rec = self.vault.get(session_id)
        if rec is None:
            raise MigrationRejected(f"sessao {session_id} desconhecida")
        product = rec.product
        contract = self.contract_for(product)
        allow_cold = contract.allow_cold_fallback if allow_cold_fallback is None else allow_cold_fallback
        src_name = source_board if source_board is not None else rec.board
        src_slot = rec.slot
        tokens = rec.tokens
        src_b = self.boards.get(src_name) if src_name else None
        src_slot_valid = (
            src_b is not None and src_slot is not None
            and src_b.slot_sessions.get(src_slot) == session_id
        )
        has_own_snapshot = self._snapshot_belongs_to(rec, session_id)

        if rec.no_kv_persist:
            reason = "no_kv_persist"
            if not allow_cold:
                raise MigrationRejected(f"migracao v4 recusada: {reason}")
            return MigrationPlan(
                session_id=session_id, product=product, source_board=src_name,
                target_board=target_board, source_slot=src_slot, target_slot=target_slot,
                tokens=tokens, trigger=trigger, mode="cold_fallback",
                compatibility=CompatibilityVerdict(False, reason),
                cold_fallback_reason=reason,
            )

        # Caminho 1: apenas estacionar no cofre (ex.: troca de setup antes da subida do destino)
        if target_board is None:
            if has_own_snapshot and (src_b is None or not src_b.healthy or not src_slot_valid):
                return MigrationPlan(
                    session_id=session_id, product=product, source_board=src_name,
                    target_board=None, source_slot=src_slot, target_slot=None,
                    tokens=tokens, trigger=trigger, mode="park_v4",
                    compatibility=CompatibilityVerdict(True, "ok"),
                )
            if src_b is None or not src_b.healthy:
                reason = "source_unavailable"
                if not allow_cold:
                    raise MigrationRejected(f"park v4 recusado: {reason}")
                return MigrationPlan(
                    session_id=session_id, product=product, source_board=src_name,
                    target_board=None, source_slot=src_slot, target_slot=None,
                    tokens=tokens, trigger=trigger, mode="cold_fallback",
                    compatibility=CompatibilityVerdict(False, reason),
                    cold_fallback_reason=reason,
                )
            if not src_slot_valid:
                reason = "slot_owner_mismatch"
                if not allow_cold:
                    raise MigrationRejected(f"park v4 recusado: {reason}")
                return MigrationPlan(
                    session_id=session_id, product=product, source_board=src_name,
                    target_board=None, source_slot=src_slot, target_slot=None,
                    tokens=tokens, trigger=trigger, mode="cold_fallback",
                    compatibility=CompatibilityVerdict(False, reason),
                    cold_fallback_reason=reason,
                )
            src_facts = await self._facts_for(src_name, src_b.model)
            if src_facts is not None and contract.accepts((src_facts.state_contract or {}).get("state_version")):
                return MigrationPlan(
                    session_id=session_id, product=product, source_board=src_name,
                    target_board=None, source_slot=src_slot, target_slot=None,
                    tokens=tokens, trigger=trigger, mode="park_v4",
                    compatibility=CompatibilityVerdict(True, "ok"),
                )
            reason = "fork_state_version_v2" if src_facts is not None else "missing_endpoint_facts"
            if not allow_cold:
                raise MigrationRejected(f"park v4 recusado: {reason}")
            return MigrationPlan(
                session_id=session_id, product=product, source_board=src_name,
                target_board=None, source_slot=src_slot, target_slot=None,
                tokens=tokens, trigger=trigger, mode="cold_fallback",
                compatibility=CompatibilityVerdict(False, reason, pending_fork_compat=False),
                cold_fallback_reason=reason,
            )

        dst_b = self.boards.get(target_board)
        if dst_b is None:
            raise MigrationRejected(f"placa destino {target_board} ausente")
        if src_name == target_board and not has_own_snapshot:
            raise MigrationRejected("origem e destino identicos")

        # Caminho 2: ja existe snapshot v4 proprio no cofre e origem caiu ou perdeu o slot vivo
        use_vault = has_own_snapshot and (
            src_b is None or not src_b.healthy or trigger == MigrationTrigger.BOARD_DOWN
            or src_name is None or not src_slot_valid
        )
        if use_vault:
            src_facts = rec.v4_facts
            dst_facts = await self._facts_for(target_board, dst_b.model)
            verdict = check_v4_compatibility(contract, src_facts, dst_facts, tokens, dst_b.ctx_max)
            if verdict.compatible:
                return MigrationPlan(
                    session_id=session_id, product=product, source_board=src_name,
                    target_board=target_board, source_slot=src_slot, target_slot=target_slot,
                    tokens=tokens, trigger=trigger, mode="warm_v4",
                    compatibility=verdict,
                )
            if not allow_cold:
                raise MigrationRejected(f"migracao v4 recusada ({verdict.reason})")
            return MigrationPlan(
                session_id=session_id, product=product, source_board=src_name,
                target_board=target_board, source_slot=src_slot, target_slot=target_slot,
                tokens=tokens, trigger=trigger, mode="cold_fallback",
                compatibility=verdict, cold_fallback_reason=verdict.reason,
            )

        # Caminho 3: origem fora sem snapshot previo (queda abrupta) ou slot ja perdido sem cofre
        if src_b is not None and not src_b.healthy:
            reason = "board_down_no_snapshot"
            if not allow_cold:
                raise MigrationRejected(f"migracao v4 impossivel: {reason}")
            return MigrationPlan(
                session_id=session_id, product=product, source_board=src_name,
                target_board=target_board, source_slot=src_slot, target_slot=target_slot,
                tokens=tokens, trigger=trigger, mode="cold_fallback",
                compatibility=CompatibilityVerdict(False, reason),
                cold_fallback_reason=reason,
            )
        if not src_slot_valid:
            reason = "slot_owner_mismatch"
            if not allow_cold:
                raise MigrationRejected(f"migracao v4 recusada: {reason}")
            return MigrationPlan(
                session_id=session_id, product=product, source_board=src_name,
                target_board=target_board, source_slot=src_slot, target_slot=target_slot,
                tokens=tokens, trigger=trigger, mode="cold_fallback",
                compatibility=CompatibilityVerdict(False, reason),
                cold_fallback_reason=reason,
            )

        # Caminho 4: any-to-any ao vivo (save v4 na origem -> restore v4 no destino)
        src_facts = await self._facts_for(src_b.backend, src_b.model)
        dst_facts = await self._facts_for(dst_b.backend, dst_b.model)
        verdict = check_v4_compatibility(contract, src_facts, dst_facts, tokens, dst_b.ctx_max)
        if verdict.compatible:
            return MigrationPlan(
                session_id=session_id, product=product, source_board=src_b.backend,
                target_board=dst_b.backend, source_slot=src_slot, target_slot=target_slot,
                tokens=tokens, trigger=trigger, mode="warm_v4",
                compatibility=verdict,
            )
        if not allow_cold:
            raise MigrationRejected(f"migracao v4 recusada ({verdict.reason})")
        return MigrationPlan(
            session_id=session_id, product=product, source_board=src_b.backend,
            target_board=dst_b.backend, source_slot=src_slot, target_slot=target_slot,
            tokens=tokens, trigger=trigger, mode="cold_fallback",
            compatibility=verdict, cold_fallback_reason=verdict.reason,
        )

    async def execute_migration(self, plan: MigrationPlan, *, record_now: bool = True) -> MigrationResult:
        t0 = self.clock()
        rec = self.vault.get(plan.session_id)
        if rec is None:
            res = MigrationResult(
                plan=plan, outcome=MigrationOutcome.FAILED,
                error="session_missing", total_s=max(0.0, self.clock() - t0),
            )
            self._record_migration(res)
            return res
        if record_now:
            # LRU do cofre: usar o snapshot (salvar de novo ou restaurar) conta como acesso.
            rec.last_active_at = self.clock()
        # t2155: sessao em migracao ativa nunca e despejada pelo TTL/LRU do cofre.
        self._migrating_session = plan.session_id
        try:
            return await self._execute_migration(plan, rec, t0, record_now=record_now)
        finally:
            if self._migrating_session == plan.session_id:
                self._migrating_session = None

    async def _execute_migration(
        self, plan: MigrationPlan, rec: SessionRecord, t0: float, *, record_now: bool = True,
    ) -> MigrationResult:
        if plan.mode == "cold_fallback":
            # Atualiza o vinculo logico sem perder a sessao; so limpa o slot de origem se ainda for da sessao!
            if plan.source_board and plan.source_board in self.boards and plan.source_slot is not None:
                sb = self.boards[plan.source_board]
                if sb.slot_sessions.get(plan.source_slot) == plan.session_id:
                    sb.clear_slot(plan.source_slot)
            rec.board = plan.target_board
            rec.slot = plan.target_slot
            rec.v4_snapshot = None
            rec.v4_owner = ""
            rec.cold_fallback_reason = plan.cold_fallback_reason
            if plan.target_board and plan.target_board in self.boards and plan.target_slot is not None:
                self._bind_slot_owner(self.boards[plan.target_board], plan.target_slot, plan.session_id, 0)
            res = MigrationResult(
                plan=plan, outcome=MigrationOutcome.COLD_FALLBACK,
                total_s=max(0.0, self.clock() - t0),
                tokens_migrated=0, tokens_saved=0,
                cold_fallback_reason=plan.cold_fallback_reason,
            )
            self._record_migration(res)
            return res

        if rec.no_kv_persist:
            res = MigrationResult(
                plan=plan, outcome=MigrationOutcome.COLD_FALLBACK,
                total_s=max(0.0, self.clock() - t0),
                cold_fallback_reason="no_kv_persist",
            )
            self._record_migration(res)
            return res

        if self.transport is None:
            res = MigrationResult(
                plan=plan, outcome=MigrationOutcome.FAILED,
                error="no_transport", total_s=max(0.0, self.clock() - t0),
            )
            self._record_migration(res)
            return res

        save_s, transfer_s, restore_s = 0.0, 0.0, 0.0
        has_own = self._snapshot_belongs_to(rec, plan.session_id)
        nbytes = rec.v4_bytes if has_own else 0
        state_handle = rec.v4_snapshot if has_own else None
        src_facts = rec.v4_facts if has_own else None

        try:
            # Precisa salvar da origem se nao veio pronto do cofre (ou se e park_v4)
            need_save = (plan.mode == "park_v4" and state_handle is None) or (
                state_handle is None and plan.source_board is not None
            )
            if need_save and plan.source_board is not None:
                src_b = self.boards.get(plan.source_board)
                src_slot = plan.source_slot
                if src_b is None or src_slot is None or src_b.slot_sessions.get(src_slot) != plan.session_id:
                    raise RuntimeError("slot_owner_mismatch")
                src_model = src_b.model
                state_handle, nbytes, save_s = await self.transport.save_v4(
                    plan.source_board, src_slot, plan.session_id, src_model,
                )
                if state_handle is None:
                    raise RuntimeError("save_v4_returned_none")
                # Revalida dono do cofre apos save
                if isinstance(state_handle, dict):
                    snap_owner = state_handle.get("session_id")
                    if snap_owner and snap_owner != plan.session_id:
                        raise RuntimeError("vault_owner_mismatch")
                src_facts = await self._facts_for(plan.source_board, src_model) or src_facts
                rec.v4_snapshot = state_handle
                rec.v4_owner = plan.session_id
                rec.v4_facts = src_facts
                rec.v4_bytes = nbytes
                # Ordem: nao limpar a origem aqui; no warm_v4 ela so e liberada APOS o ACK do destino!

            if plan.mode == "park_v4":
                if plan.source_board and plan.source_board in self.boards and plan.source_slot is not None:
                    sb = self.boards[plan.source_board]
                    if sb.slot_sessions.get(plan.source_slot) == plan.session_id:
                        sb.clear_slot(plan.source_slot)
                rec.board = None
                rec.slot = None
                res = MigrationResult(
                    plan=plan, outcome=MigrationOutcome.PARKED_V4,
                    save_s=save_s, total_s=max(0.0, self.clock() - t0),
                    bytes_transferred=nbytes, tokens_migrated=plan.tokens,
                    tokens_saved=0,
                )
                self._record_migration(res)
                return res

            # Restaurar no destino (antes de liberar o slot na origem)
            assert plan.target_board is not None
            dst_b = self.boards[plan.target_board]
            dst_slot = plan.target_slot if plan.target_slot is not None else (
                dst_b.pick_slot_for(plan.session_id) or 0
            )
            if state_handle is None:
                raise RuntimeError("missing_state_handle")
            # G4b/t2299 (flag OFF = no-op): o slot de destino tambem tem dono — despeja a
            # sessao residente ociosa dele antes de restaurar por cima.
            if self.virt.enabled:
                await self._park_slot_for(dst_b, dst_slot, plan.session_id)
            t_tr = self.clock()
            ok, restore_s = await self.transport.restore_v4(
                dst_b.backend, dst_slot, plan.session_id, state_handle, dst_b.model,
            )
            transfer_s = max(0.0, (self.clock() - t_tr) - restore_s)
            if not ok:
                raise RuntimeError("restore_v4_failed")

            # ACK do destino confirmado: agora sim libera o slot de origem (se ainda for da sessao)
            if plan.source_board and plan.source_board in self.boards and plan.source_slot is not None:
                sb = self.boards[plan.source_board]
                if (plan.source_board != dst_b.backend or plan.source_slot != dst_slot) and sb.slot_sessions.get(plan.source_slot) == plan.session_id:
                    sb.clear_slot(plan.source_slot)
            if self.virt.enabled:
                self.virt.note_restore(plan.session_id, nbytes, restore_s)
                if self.metrics is not None:
                    self.metrics._safe(self.metrics.scheduler_virtual_restore,
                                       dst_b.backend, "ok")
            self._bind_slot_owner(dst_b, dst_slot, plan.session_id, plan.tokens)
            rec.board = dst_b.backend
            rec.slot = dst_slot
            rec.cold_fallback_reason = ""
            res = MigrationResult(
                plan=plan, outcome=MigrationOutcome.WARM_V4,
                save_s=save_s, transfer_s=transfer_s, restore_s=restore_s,
                total_s=max(0.0, self.clock() - t0),
                bytes_transferred=nbytes,
                tokens_migrated=plan.tokens,
                tokens_saved=plan.tokens,
            )
            if record_now:
                self._record_migration(res)
            return res
        except Exception as exc:
            contract = self.contract_for(plan.product)
            if contract.allow_cold_fallback:
                rec.board = plan.target_board
                rec.slot = plan.target_slot
                rec.cold_fallback_reason = f"migration_error:{exc}"
                if plan.target_board and plan.target_board in self.boards and plan.target_slot is not None:
                    self._bind_slot_owner(self.boards[plan.target_board], plan.target_slot, plan.session_id, 0)
                res = MigrationResult(
                    plan=plan, outcome=MigrationOutcome.COLD_FALLBACK,
                    save_s=save_s, transfer_s=transfer_s, restore_s=restore_s,
                    total_s=max(0.0, self.clock() - t0),
                    cold_fallback_reason=rec.cold_fallback_reason, error=str(exc),
                )
            else:
                res = MigrationResult(
                    plan=plan, outcome=MigrationOutcome.FAILED,
                    save_s=save_s, transfer_s=transfer_s, restore_s=restore_s,
                    total_s=max(0.0, self.clock() - t0), error=str(exc),
                )
            self._record_migration(res)
            return res

    def _record_migration(self, res: MigrationResult) -> None:
        self.migration_history.append(res)
        if self.metrics is not None:
            self.metrics._safe(
                self.metrics.scheduler_migration,
                res.plan.trigger.value, res.outcome.value,
                res.total_s, res.tokens_saved, res.cold_fallback_reason,
            )

    # ---- fila global, prioridade, fairness e despacho ---------------------

    def _product_prefer(self, product: str) -> list[str]:
        pcfg = self.units_cfg.products.get(product)
        return list(pcfg.prefer) if pcfg else []

    def _rank_board(self, board: BoardState, product: str, prompt_tokens: int, max_tokens: int,
                    reuse: int = 0) -> tuple:
        prefer = self._product_prefer(product)
        orders = [prefer.index(u) for u in board.units if u in prefer]
        pref_rank = min(orders) if orders else len(prefer)
        est_s = board.est_service_s(prompt_tokens, max_tokens, reuse_tokens=reuse)
        return (-reuse, pref_rank, est_s, -board.slots_free, board.backend)

    def _compatible_boards(
        self, product: str, prompt_tokens: int, max_tokens: int,
        exclude: frozenset[str] = frozenset(),
    ) -> list[BoardState]:
        return [
            b for b in self.boards.values()
            if b.backend not in exclude
            and self.board_accepts(b, product, prompt_tokens, max_tokens)
            and b.slots_free > 0
        ]

    def _choose_dispatch(self, now: float) -> tuple[QueuedRequest, BoardState, int, bool, MigrationTrigger | None] | None:
        """Escolhe o proximo pedido + placa/slot garantindo prioridade, fairness e afinidade."""
        active = [q for q in self.queue if not q.dispatched and not q.cancelled]
        if not active:
            return None

        # Calcula prioridade efetiva (anti-starvation de batch: -1 garante passagem na vez)
        def effective_prio(q: QueuedRequest) -> int:
            if q.priority == Priority.INTERACTIVE:
                return 0
            waited = now - q.enqueued_at
            if waited >= self.cfg.batch_max_wait_boost_s:
                return -1
            if self._consecutive_interactive >= self.cfg.max_consecutive_interactive:
                return -1
            return 1

        # Avalia candidatos admitiveis agora
        admissible: list[tuple[tuple, QueuedRequest, BoardState, int, bool, MigrationTrigger | None]] = []
        for q in active:
            cands = self._compatible_boards(q.product, q.prompt_tokens, q.max_tokens, exclude=q.exclude)
            if not cands:
                continue
            rec = self.vault.get(q.session_id)
            aff_board = rec.board if rec is not None else None
            board: BoardState | None = None
            migrated = False
            trigger: MigrationTrigger | None = None

            if aff_board and aff_board not in q.exclude and aff_board in self.boards:
                ab = self.boards[aff_board]
                if ab in cands:
                    board = ab
                elif ab.status == BoardStatus.DRAINING:
                    board = min(cands, key=lambda b: self._rank_board(b, q.product, q.prompt_tokens, q.max_tokens))
                    migrated, trigger = True, MigrationTrigger.DRAIN
                elif ab.status == BoardStatus.ABSENT:
                    board = min(cands, key=lambda b: self._rank_board(b, q.product, q.prompt_tokens, q.max_tokens))
                    migrated, trigger = True, MigrationTrigger.BOARD_DOWN
                elif (now - q.enqueued_at) >= self.cfg.migration_saturation_wait_s:
                    # Placa de afinidade saturada (slots_free == 0): migra para outra placa livre
                    board = min(cands, key=lambda b: self._rank_board(b, q.product, q.prompt_tokens, q.max_tokens))
                    migrated, trigger = True, MigrationTrigger.SATURATION
                else:
                    # Aguarda brevemente pela placa de afinidade antes de migrar por saturacao
                    continue
            elif aff_board and aff_board in q.exclude:
                board = min(cands, key=lambda b: self._rank_board(b, q.product, q.prompt_tokens, q.max_tokens))
                migrated, trigger = True, MigrationTrigger.DRAIN
            elif rec is not None and self._snapshot_belongs_to(rec, q.session_id):
                # Sessao estacionada no cofre apos troca de setup ou despejo -> restaurar na melhor placa
                board = min(cands, key=lambda b: self._rank_board(b, q.product, q.prompt_tokens, q.max_tokens))
                migrated, trigger = True, MigrationTrigger.SETUP_SWITCH
            else:
                board = min(cands, key=lambda b: self._rank_board(b, q.product, q.prompt_tokens, q.max_tokens))

            # Scope serialization to proxy-selected destinations and matching
            # products. A shared fallback prefix must NOT serialize engine-mode
            # requests, nor an unrelated product using the same session key.
            if board.slot_pick == "proxy" and any(
                b.slot_pick == "proxy"
                and (q.product, q.session_id) in b.slot_requests.values()
                for b in self.boards.values()
            ):
                continue
            slot = board.pick_slot_for(q.session_id)
            if slot is None:
                continue
            eprio = effective_prio(q)
            sess_seq = self._session_serve_seq.get(q.session_id, 0)
            aff_bonus = 0 if (not migrated and aff_board == board.backend) else 1
            rank = (eprio, sess_seq, q.enqueued_at, aff_bonus, q.enq_seq, q.request_id)
            admissible.append((rank, q, board, slot, migrated, trigger))

        if not admissible:
            return None
        admissible.sort(key=lambda item: item[0])
        _rank, req, board, slot, migrated, trigger = admissible[0]
        return req, board, slot, migrated, trigger

    def _prune_request_ids(self, now: float) -> None:
        """Expira request_ids antigos por TTL e limita o conjunto em memoria."""
        ttl = float(self.cfg.request_id_ttl_s)
        cap = int(self.cfg.request_id_max_entries)
        for rid, ts in list(self._dispatched_ids.items()):
            if rid in self._inflight_ids:
                continue
            if ttl > 0 and (now - ts) >= ttl:
                del self._dispatched_ids[rid]
            else:
                break
        if len(self._dispatched_ids) > cap:
            for rid in list(self._dispatched_ids.keys()):
                if len(self._dispatched_ids) <= cap:
                    break
                if rid not in self._inflight_ids:
                    del self._dispatched_ids[rid]

    def _is_real_sleep(self) -> bool:
        return self.sleep is asyncio.sleep or isinstance(getattr(self.sleep, "__self__", None), SystemClock)

    async def _wait_event_or_sleep(self, ev: asyncio.Event, timeout_s: float) -> None:
        """Usa wait_for em producao; em clock virtual cede o loop sem inflar o tempo dos outros."""
        if self._is_real_sleep():
            try:
                await asyncio.wait_for(ev.wait(), timeout_s)
            except asyncio.TimeoutError:
                pass
            return
        await asyncio.sleep(0)

    async def submit(
        self,
        session_id: str,
        product: str,
        prompt_tokens: int,
        max_tokens: int = 512,
        *,
        priority: Priority = Priority.INTERACTIVE,
        timeout_s: float | None = None,
        allow_cold_fallback: bool | None = None,
        request_id: str | None = None,
        exclude: set[str] | frozenset[str] = frozenset(),
        no_kv_persist: bool = False,
        require_cache_n: bool = False,
    ) -> AdmissionLease:
        """Enfileira o turno na fila global e aguarda admissao (ou estoura timeout/backpressure)."""
        await self.gpu_windows.tick(product)
        if (self.gpu_windows.enabled and self.gpu_windows.active
                and product not in self.gpu_windows.available_products(prompt_tokens + max_tokens)):
            # t2318 (adendo do dono): failover sob demanda. Com plano possivel o pedido
            # FICA NA FILA e espera a troca (`gpu_window_demand_hold_s`); sem plano,
            # 503 + Retry-After como sempre. Nada sobe por causa do ticket sozinho.
            if not self.gpu_windows.hold_ok(product):
                # t2395: a recusa leva o motivo REAL da placa (`board.reason`) no corpo e no
                # `X-Pool-Reason`, nao so o ETA da janela.
                raise self.window_unavailable(product)
        rid = request_id or uuid.uuid4().hex
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[AdmissionLease] = loop.create_future()

        async with self._lock:
            now = self.clock()
            self._prune_request_ids(now)
            if rid in self._inflight_ids or rid in self._dispatched_ids or any(q.request_id == rid for q in self.queue):
                self.duplicate_requests_blocked += 1
                raise ValueError(f"request_id duplicado bloqueado: {rid}")
            if len(self.queue) >= self.cfg.max_queue_depth:
                self.backpressure_rejects += 1
                if self.metrics is not None:
                    self.metrics._safe(self.metrics.scheduler_backpressure, "reject")
                raise BackpressureReject(
                    f"fila global cheia ({len(self.queue)}/{self.cfg.max_queue_depth})"
                )
            to = (
                timeout_s if timeout_s is not None
                else (self.cfg.interactive_timeout_s if priority == Priority.INTERACTIVE
                      else self.cfg.batch_timeout_s)
            )
            rec = self.vault.ensure(session_id, product, now=now)
            if no_kv_persist:
                rec.no_kv_persist = True
                rec.v4_snapshot = None
                rec.v4_owner = ""
            self._enq_seq += 1
            req = QueuedRequest(
                request_id=rid,
                session_id=session_id,
                product=product,
                prompt_tokens=int(prompt_tokens),
                max_tokens=int(max_tokens),
                priority=priority,
                enqueued_at=now,
                deadline=now + max(0.001, float(to)),
                allow_cold_fallback=allow_cold_fallback,
                future=fut,
                exclude=frozenset(exclude),
                no_kv_persist=bool(no_kv_persist),
                require_cache_n=bool(require_cache_n),
                enq_seq=self._enq_seq,
            )
            self.queue.append(req)
            if self.on_demand is not None:
                self.on_demand.note_use(product)
            if len(self.queue) > 1:
                self.backpressure_waits += 1
                if self.metrics is not None:
                    self.metrics._safe(self.metrics.scheduler_backpressure, "wait")
            self._publish_board_metrics()

        await self._dispatch_pending()

        poll_s = 0.01
        ev = asyncio.Event()
        self._waiters.add(ev)
        last_now = self.clock()
        stale_ticks = 0
        try:
            while not fut.done():
                now = self.clock()
                if now >= req.deadline:
                    async with self._lock:
                        if fut.done():
                            break
                        if not req.dispatched:
                            req.cancelled = True
                            self._remove_req(req)
                            raise QueueTimeoutError(
                                f"timeout na fila global ({product}, sid={session_id})"
                                + (f"; {req.blocked_reason}" if req.blocked_reason else ""))
                await self._dispatch_pending()
                if fut.done():
                    break
                ev.clear()
                if now == last_now:
                    stale_ticks += 1
                else:
                    last_now = now
                    stale_ticks = 0
                if not self._is_real_sleep() and stale_ticks >= 200:
                    await self.sleep(poll_s)
                    stale_ticks = 0
                else:
                    await self._wait_event_or_sleep(ev, poll_s)
            return await fut
        except BaseException:
            async with self._lock:
                if not req.dispatched:
                    req.cancelled = True
                    self._remove_req(req)
                elif fut.done() and not fut.cancelled() and fut.exception() is None:
                    fut.result().release()
            raise
        finally:
            self._waiters.discard(ev)

    def _remove_req(self, req: QueuedRequest) -> None:
        try:
            self.queue.remove(req)
        except ValueError:
            pass
        self._publish_board_metrics()

    def queue_budget_s(self, product: str) -> float | None:
        """Prazo da fila global para quem espera uma troca automatica de setup (t2198).

        Pedido de produto do par `S-MIX`/`S-FN` espera a troca inteira na fila: o prazo de
        240 s do `interactive_timeout_s` morreria no meio dela (~300 s medidos, t2191 §4).
        Produto fora do par mantem o prazo normal (`None`).
        """
        if self.on_demand is None:
            return None
        return self.on_demand.wait_s_for(product)

    async def _on_demand_tick(self) -> None:
        """Uma decisao de troca automatica de setup por ciclo (t2198/P1)."""
        decision = self.on_demand.decide()
        if decision is None:
            return
        target, reason = decision
        if await self._run_setup_switch(target, reason):
            self.on_demand.note_success()
        else:
            self.on_demand.note_failure(reason)

    async def _dispatch_pending(self) -> int:
        """Despacha todos os pedidos que cabem agora nas placas disponiveis."""
        dispatched = 0
        while True:
            async with self._lock:
                now = self.clock()
                # A native window must not leave already-queued clients waiting
                # for the generic 4-minute deadline when no safe placement fits.
                if self.gpu_windows.enabled and self.gpu_windows.active and not self.switching:
                    available = self.gpu_windows.available_products()
                    for q in list(self.queue):
                        if (q.product not in available and not q.dispatched and not q.cancelled
                                and (self.gpu_windows.plan(q.product) is None
                                     or not self.gpu_windows.hold_ok(q.product))):
                            q.cancelled = True
                            self._remove_req(q)
                            if not q.future.done():
                                q.future.set_exception(self.window_unavailable(q.product))
                # Expira vencidos antes de escolher
                for q in list(self.queue):
                    if not q.dispatched and not q.cancelled and now >= q.deadline:
                        q.cancelled = True
                        self._remove_req(q)
                        if not q.future.done():
                            q.future.set_exception(
                                QueueTimeoutError(
                                    f"timeout na fila global ({q.product}, sid={q.session_id})"
                                    + (f"; {q.blocked_reason}" if q.blocked_reason else ""))
                            )
                pick = self._choose_dispatch(now)
                if pick is None:
                    break
                req, board, slot, migrated, trigger = pick
                self._prune_request_ids(now)
                if req.dispatched or req.request_id in self._inflight_ids or req.request_id in self._dispatched_ids:
                    self.duplicate_requests_blocked += 1
                    self._remove_req(req)
                    continue
                # Reserva atomica antes de qualquer await
                req.dispatched = True
                self._inflight_ids.add(req.request_id)
                self._inflight_sessions[req.session_id] = (
                    self._inflight_sessions.get(req.session_id, 0) + 1
                )
                self._dispatched_ids[req.request_id] = now
                self._dispatched_ids.move_to_end(req.request_id)
                self._prune_request_ids(now)
                batch_waiting = any(
                    q is not req and not q.dispatched and not q.cancelled and q.priority == Priority.AGENTIC_BATCH
                    for q in self.queue
                )
                self._remove_req(req)
                board.slot_busy.add(slot)
                board.slot_requests[slot] = (req.product, req.session_id)
                board.inflight += 1
                self._serve_counter += 1
                self._session_serve_seq[req.session_id] = self._serve_counter
                if req.priority == Priority.INTERACTIVE:
                    if batch_waiting:
                        self._consecutive_interactive += 1
                else:
                    self._consecutive_interactive = 0
                evicted = board.evict_unified_if_needed(slot, req.prompt_tokens)
                self._publish_board_metrics()

            dispatched += 1
            # Executa migracao/despejo fora do lock principal (slot ja reservado)
            await self._finalize_dispatch(req, board, slot, migrated, trigger, evicted)
        return dispatched

    async def _finalize_dispatch(
        self,
        req: QueuedRequest,
        board: BoardState,
        slot: int,
        migrated: bool,
        trigger: MigrationTrigger | None,
        evicted: list[tuple[int, str, int]],
    ) -> None:
        mig_res: MigrationResult | None = None
        reuse_tokens = 0
        cold_reason = ""
        try:
            if evicted:
                for ev_slot, ev_sid, _ev_toks in evicted:
                    if self.virt.applies(board.backend, board.product):
                        # G4b/t2299: o KV unificado despejado vai para o cofre, nao para o lixo.
                        try:
                            await self._park_session(board.backend, ev_slot, ev_sid,
                                                     board.model, reason="unified")
                        except VirtualSlotRefused:
                            log.warning("scheduler: despejo de %s recusado (unified); KV perdido",
                                        ev_sid)
                    ev_rec = self.vault.get(ev_sid)
                    if ev_rec is not None and ev_rec.board == board.backend and ev_rec.slot == ev_slot:
                        ev_rec.board = None
                        ev_rec.slot = None
                    if self.transport is not None:
                        try:
                            await self.transport.erase_slot(board.backend, ev_slot, board.model)
                        except Exception:
                            pass

            rec = self.vault.ensure(req.session_id, req.product, now=self.clock())
            if migrated and trigger is not None:
                plan = await self.plan_migration(
                    req.session_id, board.backend, trigger,
                    target_slot=slot, allow_cold_fallback=req.allow_cold_fallback,
                )
                mig_res = await self.execute_migration(plan, record_now=not req.require_cache_n)
                if mig_res.outcome == MigrationOutcome.FAILED:
                    raise RuntimeError(mig_res.error or "migration_failed")
                if mig_res.outcome == MigrationOutcome.WARM_V4:
                    reuse_tokens = min(req.prompt_tokens, mig_res.tokens_saved)
                    if req.require_cache_n:
                        self._pending_migrations[req.request_id] = mig_res
                else:
                    cold_reason = mig_res.cold_fallback_reason
            else:
                # G4b/t2299 (flag OFF = no-op): despeja a sessao residente ociosa para o
                # cofre antes de o slot ser reaproveitado por esta sessao.
                if self.virt.enabled:
                    await self._park_slot_for(board, slot, req.session_id)
                if board.slot_sessions.get(slot) == req.session_id and self.transport is not None:
                    await self._facts_for(board.backend, board.model)
                if board.slot_sessions.get(slot) == req.session_id:
                    reuse_tokens = min(req.prompt_tokens, board.slot_tokens.get(slot, 0))
                elif (not rec.no_kv_persist and self._snapshot_belongs_to(rec, req.session_id)
                      and self.transport is not None):
                    # Slot residente foi sobrescrito por outra sessao (ou engine trocou de epoch):
                    # restaura snapshot v4 do cofre
                    dst_facts = await self._facts_for(board.backend, board.model)
                    verdict = check_v4_compatibility(
                        self.contract_for(req.product),
                        rec.v4_facts,
                        dst_facts,
                        rec.tokens,
                        board.ctx_max,
                    )
                    if verdict.compatible:
                        ok, _rs = await self.transport.restore_v4(
                            board.backend, slot, req.session_id, rec.v4_snapshot, board.model,
                        )
                        if ok:
                            reuse_tokens = min(req.prompt_tokens, rec.tokens)
                            migrated = True
                            if self.virt.enabled:
                                self.virt.note_restore(req.session_id, rec.v4_bytes, _rs)
                                if self.metrics is not None:
                                    self.metrics._safe(self.metrics.scheduler_virtual_restore,
                                                       board.backend, "ok")
                            mig_res = MigrationResult(
                                plan=MigrationPlan(
                                    session_id=req.session_id, product=req.product,
                                    source_board=None, target_board=board.backend,
                                    source_slot=None, target_slot=slot,
                                    tokens=rec.tokens, trigger=MigrationTrigger.BOARD_DOWN,
                                    mode="warm_v4", compatibility=verdict,
                                ),
                                outcome=MigrationOutcome.WARM_V4,
                                restore_s=_rs,
                                total_s=_rs,
                                bytes_transferred=rec.v4_bytes,
                                tokens_migrated=rec.tokens,
                                tokens_saved=reuse_tokens,
                            )
                            if req.require_cache_n:
                                self._pending_migrations[req.request_id] = mig_res
                            else:
                                self._record_migration(mig_res)
                self._bind_slot_owner(board, slot, req.session_id, req.prompt_tokens)
                rec.board = board.backend
                rec.slot = slot

            if self.metrics is not None:
                self.metrics._safe(
                    self.metrics.scheduler_admission,
                    board.backend, req.priority.name.lower(),
                    "migrated" if migrated else ("hit" if reuse_tokens > 0 else "cold"),
                )
            lease = AdmissionLease(
                scheduler=self,
                request_id=req.request_id,
                session_id=req.session_id,
                board=board.backend,
                slot=slot,
                product=req.product,
                model=board.model,
                migrated=migrated,
                migration_result=mig_res,
                cache_reuse_tokens=reuse_tokens,
                cold_fallback_reason=cold_reason,
                deadline=req.deadline,
            )
            if not req.future.done():
                req.future.set_result(lease)
            else:
                lease.release()
        except Exception as exc:
            if isinstance(exc, VirtualSlotRefused):
                # G4b/t2299: recusa limpa (503 com motivo), nunca 500 nem KV sobrescrito.
                log.info("scheduler: sessoes virtuais recusaram %s (%s)",
                         req.session_id, exc.reason)
                exc = BackpressureReject(f"sessoes virtuais: {exc.reason}",
                                         reason=f"virtual_slots:{exc.reason}")
            self._inflight_ids.discard(req.request_id)
            self._inflight_sessions.pop(req.session_id, None)
            self._pending_migrations.pop(req.request_id, None)
            board.slot_busy.discard(slot)
            board.slot_requests.pop(slot, None)
            board.inflight = max(0, board.inflight - 1)
            self._publish_board_metrics()
            self._notify_waiters()
            if not req.future.done():
                req.future.set_exception(exc)

    def confirm_migration(
        self,
        lease: AdmissionLease,
        cache_n: int | None,
        *,
        ok: bool = True,
    ) -> MigrationResult | None:
        """Confirma migracao WARM_V4 pendente somente quando ``cache_n`` do destino comprova reuso (F9)."""
        pending = self._pending_migrations.pop(lease.request_id, None)
        if pending is None:
            return lease.migration_result
        if ok and cache_n is not None and int(cache_n) > 0:
            saved = min(pending.plan.tokens, int(cache_n)) if pending.plan.tokens > 0 else int(cache_n)
            confirmed = MigrationResult(
                plan=pending.plan,
                outcome=MigrationOutcome.WARM_V4,
                save_s=pending.save_s,
                transfer_s=pending.transfer_s,
                restore_s=pending.restore_s,
                total_s=pending.total_s,
                bytes_transferred=pending.bytes_transferred,
                tokens_migrated=pending.tokens_migrated,
                tokens_saved=saved,
            )
            lease.cache_reuse_tokens = saved
        else:
            reason = "cache_n_zero" if cache_n == 0 else ("cache_n_missing" if ok else "forward_failed")
            confirmed = MigrationResult(
                plan=pending.plan,
                outcome=MigrationOutcome.COLD_FALLBACK,
                save_s=pending.save_s,
                transfer_s=pending.transfer_s,
                restore_s=pending.restore_s,
                total_s=pending.total_s,
                bytes_transferred=pending.bytes_transferred,
                tokens_migrated=0,
                tokens_saved=0,
                cold_fallback_reason=reason,
            )
            lease.cache_reuse_tokens = 0
            lease.cold_fallback_reason = reason
        lease.migration_result = confirmed
        self._record_migration(confirmed)
        return confirmed

    async def complete_turn(
        self,
        lease: AdmissionLease,
        total_tokens: int,
        *,
        save_checkpoint: bool | None = None,
    ) -> None:
        """Atualiza o KV residente e (opcionalmente) salva checkpoint v4 da sessao."""
        b = self.boards.get(lease.board)
        rec = self.vault.ensure(lease.session_id, lease.product, now=self.clock())
        rec.board = lease.board
        rec.slot = lease.slot
        rec.tokens = max(0, int(total_tokens))
        rec.last_active_at = self.clock()
        if b is not None:
            self._bind_slot_owner(b, lease.slot, lease.session_id, total_tokens)
        if rec.no_kv_persist:
            return
        do_ckpt = self.cfg.checkpoint_on_turn if save_checkpoint is None else save_checkpoint
        if (do_ckpt and self.transport is not None and b is not None and b.healthy
                and b.slot_sessions.get(lease.slot) == lease.session_id):
            facts = await self._facts_for(b.backend, b.model)
            contract = self.contract_for(lease.product)
            if facts is not None and contract.accepts((facts.state_contract or {}).get("state_version")):
                old = rec.v4_snapshot if isinstance(rec.v4_snapshot, dict) else None
                try:
                    handle, nbytes, _dt = await self.transport.save_v4(
                        b.backend, lease.slot, lease.session_id, b.model,
                    )
                    if handle is not None:
                        rec.v4_snapshot = handle
                        rec.v4_owner = lease.session_id
                        rec.v4_facts = facts
                        rec.v4_bytes = nbytes
                        # t2154: um snapshot por sessao. O anterior sai do tmpfs compartilhado
                        # (sem isso, 1 GB por turno enchia /kvslots e o save caia em ENOSPC).
                        if old and old.get("filename") != handle.get("filename"):
                            self.drop_snapshot_file(old.get("filename"))
                        # t2155: checkpoint e o momento em que o cofre cresce — aplica TTL/teto
                        # aqui tambem (nao so no tick) para o tmpfs nunca passar do limite.
                        self.sweep_vault()
                except Exception as exc:
                    log.debug("scheduler: checkpoint pos-turno falhou (%s)", type(exc).__name__)

    # ---- cofre de snapshots v4: TTL, LRU e teto em bytes (t2155/R1d) ------

    def _snapshot_path(self, filename: Any) -> Path | None:
        """Caminho de UM snapshot `unit-*.bin` dentro do diretorio compartilhado.

        Nao e API de remocao generica: so o formato que o `SlotStateStore` gera, e sempre
        filho direto do diretorio configurado (`unit-*.bin`).
        """
        if not self.snapshot_dir or not isinstance(filename, str) or not filename:
            return None
        if not filename.startswith("unit-") or "/" in filename or filename.startswith("."):
            return None
        path = Path(self.snapshot_dir) / filename
        if path.parent != Path(self.snapshot_dir):
            return None
        return path

    def _snapshot_file_of(self, rec: SessionRecord) -> Path | None:
        if not isinstance(rec.v4_snapshot, dict):
            return None
        return self._snapshot_path(rec.v4_snapshot.get("filename"))

    def _snapshot_size_of(self, rec: SessionRecord) -> int:
        """Bytes que o snapshot da sessao ocupa no tmpfs (stat; estimativa so como fallback)."""
        path = self._snapshot_file_of(rec)
        if path is not None:
            try:
                return max(0, int(path.stat().st_size))
            except OSError:
                pass
        return max(0, int(rec.v4_bytes))

    def vault_bytes(self) -> int:
        """Uso real do cofre: soma dos snapshots das sessoes indexadas."""
        return sum(self._snapshot_size_of(rec) for rec in self.vault.records.values())

    def _session_resident(self, rec: SessionRecord) -> bool:
        b = self.boards.get(rec.board) if rec.board else None
        return bool(b is not None and rec.slot is not None
                    and b.slot_sessions.get(rec.slot) == rec.session_id)

    def _vault_protected(self) -> set[str]:
        """Sessoes que o cofre NAO pode despejar: em uso, na fila ou em migracao ativa."""
        prot = {q.session_id for q in self.queue if not q.cancelled}
        prot |= {sid for sid, n in self._inflight_sessions.items() if n > 0}
        prot |= {res.plan.session_id for res in self._pending_migrations.values()}
        if self._migrating_session:
            prot.add(self._migrating_session)
        return prot

    def _evict_snapshot(self, rec: SessionRecord, reason: str) -> int:
        """Despeja o snapshot v4 da sessao. Nunca levanta; devolve os bytes liberados (-1 = falhou).

        A remocao e por **unlink no caminho compartilhado**, nao por `/slots` da engine: o
        arquivo do tmpfs e a copia estacionada, enquanto o KV residente (o que o `erase`
        destruiria) continua valido na placa — e o despejo precisa funcionar tambem com a
        placa caida, quando nao ha HTTP para ela. Fail-safe: se o unlink falhar a sessao
        vira cold na mesma hora (o registro nunca aponta para arquivo ausente/parcial).
        """
        sid = rec.session_id
        path = self._snapshot_file_of(rec)
        freed = self._snapshot_size_of(rec)
        ok = path is None
        if path is not None:
            try:
                path.unlink()
                ok = True
            except FileNotFoundError:
                ok = True
            except OSError as exc:
                log.warning("scheduler: cofre nao apagou %s (%s); sessao %s vira cold",
                            path, type(exc).__name__, sid)
        rec.v4_snapshot = None
        rec.v4_owner = ""
        rec.v4_facts = None
        rec.v4_bytes = 0
        if not ok:
            reason = "unlink_failed"
            freed = -1
        else:
            log.info("scheduler: cofre despejou snapshot de %s (%s, %d bytes)",
                     sid, reason, freed)
        self.vault_evictions[reason] = self.vault_evictions.get(reason, 0) + 1
        if self.metrics is not None:
            self.metrics._safe(self.metrics.scheduler_vault_eviction, reason)
        if self.virt.enabled and self.virt.residency(sid) == "host":
            self.virt.forget(sid)
        return freed

    def sweep_vault(self, now: float | None = None) -> dict[str, int]:
        """Aplica TTL + teto em bytes (LRU por ultimo acesso) ao cofre de snapshots v4.

        Nunca toca em sessao protegida (fila, lease em voo, migracao pendente/em curso) nem
        durante troca de setup. `max_bytes <= 0` e `ttl_s <= 0` desligam a politica
        correspondente. Idempotente e sem excecao: `/pool` e o ciclo do scheduler confiam nisso.
        """
        now = self.clock() if now is None else float(now)
        cap = int(self.cfg.vault.max_bytes)
        ttl = float(self.cfg.vault.ttl_s)
        out = {"bytes": 0, "sessions": 0, "snapshots": 0,
               "evicted_ttl": 0, "evicted_lru": 0}
        if self.switching is not None:
            # Troca de setup esta drenando/migrando/estacionando sessoes: nada e ocioso agora.
            self._publish_vault_metrics()
        else:
            protected = self._vault_protected()
            if ttl > 0:
                for sid, rec in list(self.vault.records.items()):
                    if sid in protected:
                        continue
                    idle = now - float(rec.last_active_at or 0.0)
                    if idle < ttl:
                        continue
                    if rec.v4_snapshot is None:
                        # Indice ocioso sem snapshot: so memoria, nada a liberar no tmpfs.
                        if not self._session_resident(rec):
                            self.vault.drop(sid)
                            if self.virt.enabled:
                                self.virt.forget(sid)
                        continue
                    freed = self._evict_snapshot(rec, "ttl")
                    out["evicted_ttl"] += 1
                    # Indice some junto quando o despejo deu certo; se o unlink falhou a
                    # sessao fica no cofre marcada cold (visivel no /stats, sem snapshot).
                    if freed >= 0 and not self._session_resident(rec):
                        self.vault.drop(sid)
                        if self.virt.enabled:
                            self.virt.forget(sid)
            if cap > 0 and self.vault_bytes() > cap:
                candidates = [
                    rec for sid, rec in self.vault.records.items()
                    if sid not in protected and self._snapshot_file_of(rec) is not None
                ]
                candidates.sort(key=lambda r: (float(r.last_active_at or 0.0), r.session_id))
                for rec in candidates:
                    if self.vault_bytes() <= cap:
                        break
                    self._evict_snapshot(rec, "lru_bytes")
                    out["evicted_lru"] += 1
            # Orfaos de um processo anterior (indice em memoria perdido no restart): sem isso
            # os `unit-*.bin` de antes do deploy nunca sairiam do tmpfs.
            self.prune_orphan_snapshots()
            self._publish_vault_metrics()
        out["bytes"] = self._vault_bytes
        out["sessions"] = len(self.vault.records)
        out["snapshots"] = len(self.vault.snapshotted())
        return out

    def prune_orphan_snapshots(self, grace_s: float = 60.0) -> int:
        """Apaga `unit-*.bin` que nenhum registro do cofre referencia (orfaos de restart).

        O indice do cofre e **em memoria**: um restart do pool esquece as sessoes e os handles,
        e os arquivos ficam sem dono no tmpfs para sempre (era o caminho que enchia o
        `/kvslots/handoff` a cada deploy/reapply). O namespace `unit-` e do pool, entao todo
        arquivo nao referenciado e lixo — com carencia de `grace_s` para nao tocar em save em
        curso (arquivo recem-escrito tem mtime novo). Nunca levanta.
        """
        if not self.snapshot_dir:
            return 0
        refs = {p.name for p in (self._snapshot_file_of(r) for r in self.vault.records.values())
                if p is not None}
        removed = 0
        try:
            entries = list(Path(self.snapshot_dir).iterdir())
        except OSError as exc:
            log.debug("scheduler: cofre nao listou %s (%s)", self.snapshot_dir, type(exc).__name__)
            return 0
        now_wall = time.time()
        for path in entries:
            if self._snapshot_path(path.name) is None or path.name in refs:
                continue
            try:
                if (now_wall - path.stat().st_mtime) < float(grace_s):
                    continue
                path.unlink()
                removed += 1
                log.info("scheduler: cofre removeu snapshot orfao %s", path.name)
            except FileNotFoundError:
                continue
            except OSError as exc:
                log.warning("scheduler: cofre nao removeu orfao %s (%s)",
                            path.name, type(exc).__name__)
        if removed:
            self.vault_evictions["orphan"] = self.vault_evictions.get("orphan", 0) + removed
            if self.metrics is not None:
                for _ in range(removed):
                    self.metrics._safe(self.metrics.scheduler_vault_eviction, "orphan")
        return removed

    def _publish_vault_metrics(self) -> None:
        self._vault_bytes = self.vault_bytes()
        if self.metrics is not None:
            self.metrics._safe(self.metrics.set_scheduler_vault, self._vault_bytes)

    def drop_snapshot_file(self, filename: Any) -> bool:
        """Apaga um snapshot v4 do diretorio compartilhado (t2154). Nunca levanta.

        So aceita o formato que o `SlotStateStore` gera (`unit-*.bin`), dentro do proprio
        diretorio: e poda de cache, nao API de remocao generica.
        """
        path = self._snapshot_path(filename)
        if path is None:
            return False
        try:
            path.unlink()
            return True
        except FileNotFoundError:
            return False
        except OSError as exc:            # pragma: no cover - permissao/IO
            log.debug("scheduler: poda de snapshot %s falhou (%s)", filename, type(exc).__name__)
            return False

    def release_lease(self, lease: AdmissionLease) -> None:
        self._parked_by_switch.discard(lease.session_id)
        if self.on_demand is not None:
            self.on_demand.note_use(lease.product)
        if lease.request_id in self._pending_migrations:
            self.confirm_migration(lease, None, ok=False)
        self._inflight_ids.discard(lease.request_id)
        left = self._inflight_sessions.get(lease.session_id, 0) - 1
        if left > 0:
            self._inflight_sessions[lease.session_id] = left
        else:
            self._inflight_sessions.pop(lease.session_id, None)
        if lease.request_id in self._dispatched_ids:
            self._dispatched_ids[lease.request_id] = self.clock()
            self._dispatched_ids.move_to_end(lease.request_id)
        b = self.boards.get(lease.board)
        if b is not None:
            b.slot_busy.discard(lease.slot)
            b.slot_requests.pop(lease.slot, None)
            b.inflight = max(0, b.inflight - 1)
        self._publish_board_metrics()
        self._notify_waiters()

    # ---- troca de setup (drain -> migra -> recarrega -> readmite) ----------

    def serves_product(self, product: str) -> bool:
        """O setup ATIVO tem placa para este produto (t2160)."""
        return any(b.product == product for b in self.boards.values())

    def setup_modes(self) -> list[str]:
        return sorted(self.units_cfg.modes)

    def start_setup_switch(self, target_setup: str, reason: str = "manual") -> dict[str, Any]:
        """Agenda a troca de setup e devolve na hora o estado aceito (t2160).

        O endpoint (`POST /pool/setup`) nao pode ficar aberto os 20–60 s de uma troca com
        parada/subida de engine: aceita (202), a troca corre em background e o cliente
        acompanha `/stats` (`scheduler.setup`, `scheduler.switching`,
        `scheduler.last_switch`). Uma troca por vez (`_switch_lock` + `self.switching`).
        """
        if target_setup not in self.units_cfg.modes:
            raise ValueError(f"setup desconhecido: {target_setup}")
        if self.switching is not None:
            raise RuntimeError(f"troca em andamento para {self.switching}")
        task = asyncio.get_running_loop().create_task(
            self._run_setup_switch(target_setup, reason, pin=True))
        self._switch_tasks.add(task)
        task.add_done_callback(self._switch_tasks.discard)
        return {"accepted": True, "from": self.setup, "to": target_setup, "reason": reason}

    async def _run_setup_switch(self, target_setup: str, reason: str, *,
                                pin: bool = False) -> bool:
        started = self.clock()
        info: dict[str, Any] = {"from": self.setup, "to": target_setup, "reason": reason,
                                "started_at": time.time(), "ok": None, "error": None}
        try:
            info["ok"] = await self.switch_setup(target_setup, reason)
        except Exception as exc:          # noqa: BLE001 - a task nao pode morrer sem registro
            info["ok"] = False
            info["error"] = f"{type(exc).__name__}: {exc}"
            log.exception("scheduler: troca de setup %s falhou", target_setup)
        info["finished_at"] = time.time()
        info["seconds"] = round(self.clock() - started, 3)
        info["setup"] = self.setup
        if info["ok"] and pin and self.unit_router is not None:
            # t2160: setup escolhido a mao (`/pool/setup`) fica fixado ate um novo pedido;
            # troca por demanda/idle (worker) nao fixa nada.
            self.unit_router.pinned = target_setup != self.units_cfg.default_mode
        self.last_switch = info
        return bool(info["ok"])

    async def switch_setup(
        self,
        target_setup: str,
        reason: str = "manual",
        drain_timeout_s: float | None = None,
    ) -> bool:
        """Troca o setup do parque sem perder sessoes: drain -> migra -> recarrega -> readmite."""
        if target_setup not in self.units_cfg.modes:
            raise ValueError(f"setup desconhecido: {target_setup}")
        if target_setup == self.setup:
            return True

        async with self._switch_lock:
            await self.gpu_windows.refresh(force=True)
            frm = self.setup
            if target_setup == frm:
                return True
            self.switching = target_setup
            if self.before_setup_switch is not None:
                fenced = False
                try:
                    fenced = await self.before_setup_switch()
                finally:
                    if not fenced:
                        self.switching = None
                        self._notify_waiters()
                if not fenced:
                    return False
            t0 = self.clock()
            old_pls = self.placements_for_setup(frm)
            new_pls = self.placements_for_setup(target_setup)
            old_keys = {(p.product, p.backend, tuple(p.units)): p for p in old_pls}
            new_keys = {(p.product, p.backend, tuple(p.units)): p for p in new_pls}
            kept_backends = {k[1] for k in old_keys.keys() & new_keys.keys()}
            stop_backends = sorted({k[1] for k in old_keys.keys() - new_keys.keys()} - kept_backends)
            start_pls = [p for k, p in new_keys.items() if k not in old_keys]
            # No stop, drain, save or start is permitted on a ceded board (t2272).
            # t2275: the exclusion is UNCONDITIONAL (not limited to the non-failover
            # reasons) so a failover can never carry a placement on a board that
            # holds a running/reserved/hold ticket into `start_pls`.
            blocked_starts = [p for p in start_pls if self.gpu_windows.blocked(p.units)]
            # t2318: failover sob demanda e volta por inatividade sao as duas unicas trocas
            # que PODEM tocar um setup com placement cercado — e mesmo nelas o start do
            # placement cercado e' filtrado abaixo (`blocked` nunca sobe engine).
            if blocked_starts and reason not in GPU_WINDOW_SWITCH_REASONS:
                self.switching = None
                return False
            start_pls = [p for p in start_pls if not self.gpu_windows.blocked(p.units)]
            stop_backends = [b for b in stop_backends if not any(
                p.backend == b and self.gpu_windows.blocked(p.units) for p in old_pls)]
            # t2169: placement MANTIDO pelos dois setups mas com a engine fora do ar (ex.:
            # `u-rx-27b` parada pelo watchdog termico, unit `failed`) nao era religado — a
            # troca so ativava placement NOVO. Sem isto o `reset-failed` + `start` do
            # `engine-ctl` (que o atuador chama) nunca era alcancado e o setup entrava com
            # uma placa a menos (S-35N -> S-AG em 22/11, t2168).
            kept_down = [p for k, p in new_keys.items()
                         if k in old_keys and not self._kept_ready(p)]

            log.info("scheduler: troca setup %s -> %s (%s); drenar %s",
                     frm, target_setup, reason, stop_backends or "nada")

            # 1. DRAIN (fecha admissao nas placas que saem; as que ficam seguem servindo)
            for bname in stop_backends:
                if bname in self.boards:
                    self.boards[bname].draining = True
                    self.boards[bname].switching = True
            self._publish_board_metrics()

            drain_budget = float(
                self.units_cfg.drain_timeout_s if drain_timeout_s is None else drain_timeout_s
            )
            drain_deadline = self.clock() + drain_budget
            while any(self.boards[b].inflight > 0 for b in stop_backends if b in self.boards):
                if self.clock() >= drain_deadline:
                    for bname in stop_backends:
                        if bname in self.boards:
                            self.boards[bname].draining = False
                            self.boards[bname].switching = False
                    self.switching = None
                    self._publish_board_metrics()
                    self._notify_waiters()
                    if self.metrics is not None:
                        self.metrics._safe(self.metrics.scheduler_setup_switch, frm, target_setup, "drain_timeout")
                    return False
                await self.sleep(0.02)

            if self.ops is not None:
                for bname in stop_backends:
                    left = max(0.01, drain_deadline - self.clock())
                    ok = await self.ops.drain(bname, left)
                    if not ok:
                        for rb in stop_backends:
                            if rb in self.boards:
                                self.boards[rb].draining = False
                                self.boards[rb].switching = False
                        self.switching = None
                        self._publish_board_metrics()
                        self._notify_waiters()
                        return False

            # 2. MIGRA sessoes residentes nas placas drenadas
            parked_for_restore: list[str] = []
            for bname in stop_backends:
                sessions = list(self.vault.sessions_on(bname))
                for rec in sessions:
                    # Verifica se alguma placa que PERMANECE no ar serve o mesmo produto com slot livre
                    survivor = next(
                        (
                            self.boards[k] for k in kept_backends
                            if k in self.boards and self.boards[k].product == rec.product
                            and self.boards[k].status == BoardStatus.AVAILABLE
                            and self.boards[k].slots_free > 0
                        ),
                        None,
                    )
                    if survivor is not None:
                        target_slot = survivor.pick_slot_for(rec.session_id)
                        plan = await self.plan_migration(
                            rec.session_id, survivor.backend, MigrationTrigger.SETUP_SWITCH,
                            source_board=bname, target_slot=target_slot,
                        )
                        await self.execute_migration(plan)
                    else:
                        plan = await self.plan_migration(
                            rec.session_id, None, MigrationTrigger.SETUP_SWITCH,
                            source_board=bname,
                        )
                        await self.execute_migration(plan)
                        parked_for_restore.append(rec.session_id)
                        self._parked_by_switch.add(rec.session_id)

            # 3. RECARREGA (desativa antigas, ativa novas)
            activated: list[PlacementCfg] = []
            try:
                if self.ops is not None:
                    for bname in stop_backends:
                        await self.gpu_windows.refresh(force=True)
                        old_pl = next(p for p in old_pls if p.backend == bname)
                        if not self.gpu_windows.blocked(old_pl.units):
                            await self.ops.deactivate(bname)
                    for pl in start_pls:
                        await self.gpu_windows.refresh(force=True)
                        if self._can_activate(pl):
                            await self.ops.activate(pl.backend, pl.model or pl.product)
                            activated.append(pl)
                    # t2169: religa o placement mantido que ficou sem engine. Melhor esforco:
                    # se a placa nao subir (termica/ssh), o setup ainda entra e a placa fica
                    # ABSENT pelo health check — o rollback por causa dela faria churn de
                    # engine e poderia repetir o gatilho termico.
                    for pl in kept_down:
                        await self.gpu_windows.refresh(force=True)
                        if not self._can_activate(pl):
                            continue
                        try:
                            await self.ops.activate(pl.backend, pl.model or pl.product)
                            activated.append(pl)
                        except Exception as exc:      # noqa: BLE001 - placa segue ausente
                            log.warning("scheduler: placement mantido %s nao religou (%s); "
                                        "placa segue fora do setup", pl.backend, exc)
                # Reconstroi dicionario de placas preservando as mantidas intactas
                next_boards: dict[str, BoardState] = {}
                for pl in new_pls:
                    if pl.backend in kept_backends and pl.backend in self.boards:
                        b = self.boards[pl.backend]
                        b.setup = target_setup
                        next_boards[pl.backend] = b
                    elif pl.backend not in next_boards:
                        nb = self._build_board(target_setup, pl)
                        if self.ops is not None:
                            nb.unit_present = all(bool(self.ops.unit_available(u)) for u in pl.units)
                            nb.http_healthy = bool(self.ops.backend_ready(pl.backend))
                        next_boards[pl.backend] = nb
                self.boards = next_boards
                self.gpu_windows.mark_boards()
                self.setup = target_setup
                if self.unit_router is not None:
                    self.unit_router.mode = target_setup
                    self.unit_router._mode_since = self.clock()
                    self.unit_router._last_use = self.clock()
                    self.unit_router._unit_products = {}
                    for b in next_boards.values():
                        for u in b.units:
                            self.unit_router._unit_products.setdefault(u, b.product)
                    if hasattr(self.unit_router, "_set_gauge"):
                        self.unit_router._set_gauge()
                if self.health_collector is not None:
                    for pl in new_pls:
                        if (pl.backend not in kept_backends
                                or pl in kept_down) and pl.backend in self.boards:
                            await self.collect_board_health(pl.backend)
            except Exception as exc:
                log.error("scheduler: falha ao recarregar setup %s (%s); rollback", target_setup, exc)
                # t2160: fecha o estado ANTES do rollback. Se a reativacao da engine antiga
                # tambem falhar (ssh/unit), o scheduler nao pode ficar preso em `switching`
                # para sempre (o `/pool/setup` seguinte levava 409 ate um restart do pool).
                for bname in stop_backends:
                    if bname in self.boards:
                        self.boards[bname].draining = False
                        self.boards[bname].switching = False
                self.switching = None
                self._publish_board_metrics()
                self._notify_waiters()
                if self.ops is not None:
                    for pl in activated:
                        try:
                            await self.gpu_windows.refresh(force=True)
                            if not self.gpu_windows.blocked(pl.units):
                                await self.ops.deactivate(pl.backend)
                        except Exception:
                            log.exception("scheduler: rollback de %s falhou", pl.backend)
                    for pl in old_pls:
                        await self.gpu_windows.refresh(force=True)
                        if pl.backend in stop_backends and self._can_activate(pl):
                            try:
                                await self.ops.activate(pl.backend, pl.model or pl.product)
                            except Exception:
                                log.exception("scheduler: reativacao de %s no rollback falhou",
                                              pl.backend)
                if self.metrics is not None:
                    self.metrics._safe(self.metrics.scheduler_setup_switch, frm, target_setup, "failed")
                return False

            # 4. READMITE sessoes estacionadas para as novas placas + acorda fila global
            # t2198: uma sessao estacionada por uma troca ANTERIOR (ex.: o 35B que saiu no
            # S-MIX -> S-FN) volta aqui, quando um setup que serve o produto dela entra —
            # sem esperar o proximo turno para o restore do cofre.
            for sid in sorted(self._parked_by_switch - set(parked_for_restore)):
                rec = self.vault.get(sid)
                if rec is None:
                    self._parked_by_switch.discard(sid)      # saida do cofre: nao ha o que voltar
                elif self._setup_serves_product(target_setup, rec.product):
                    parked_for_restore.append(sid)
            for sid in parked_for_restore:
                rec = self.vault.get(sid)
                if rec is None:
                    continue
                cands = [
                    b for b in self.boards.values()
                    if b.product == rec.product and b.status == BoardStatus.AVAILABLE and b.slots_free > 0
                ]
                if cands:
                    dst = min(cands, key=lambda b: self._rank_board(b, rec.product, rec.tokens, 0))
                    dst_slot = dst.pick_slot_for(sid)
                    if dst_slot is not None:
                        plan = await self.plan_migration(
                            sid, dst.backend, MigrationTrigger.SETUP_SWITCH, target_slot=dst_slot,
                        )
                        await self.execute_migration(plan)
                        self._parked_by_switch.discard(sid)

            # t2395 (F-051 sug. 5): a readmissao acima restaura sessoes em slots que a
            # engine nao reconhece como "com tarefa". Depois da troca, a tabela de posse e'
            # confrontada com o `/slots` do setup novo: nenhuma sessao `vram` fantasma.
            try:
                await self.reconcile_virtual_sessions()
            except Exception:         # noqa: BLE001 - observacao nao derruba a troca de setup
                log.exception("scheduler: reconciliacao das sessoes virtuais falhou apos a troca")
            self.switching = None
            if self.on_demand is not None:
                # t2198: o relogio da troca automatica comeca a contar daqui (nao da
                # primeira vez que o ciclo do worker observar o setup novo).
                self.on_demand.note_switch(target_setup)
            self._publish_board_metrics()
            self._notify_waiters()
            await self._dispatch_pending()
            if self.metrics is not None:
                self.metrics._safe(self.metrics.scheduler_setup_switch, frm, target_setup, "ok")
            log.info("scheduler: setup %s -> %s concluido em %.3fs", frm, target_setup, self.clock() - t0)
            return True

    def _setup_serves_product(self, setup: str, product: str) -> bool:
        """O setup tem placa para o produto? (t2198: readmissao de sessao estacionada)."""
        mode = self.units_cfg.modes.get(setup)
        return bool(mode) and any(p.product == product for p in mode.placements)

    def _kept_ready(self, pl: PlacementCfg) -> bool:
        """O placement mantido esta de pe? (t2169) Sem `ops`/duvida, vale "sim".

        `backend_ready` ja e fail-closed no caminho de admissao: aqui ele so decide se a
        troca de setup precisa chamar `activate` de novo na placa que os dois setups tem.
        """
        if self.ops is None:
            return True
        try:
            return bool(self.ops.backend_ready(pl.backend))
        except Exception:          # noqa: BLE001 - sem resposta, nao religa por conta propria
            return True

    def _can_activate(self, pl: PlacementCfg) -> bool:
        """Pode ativar o placement? (t2160)

        Com atuador (`ops.controls_engines`) o pool sobe a engine: a unidade nao precisa
        estar de pe agora — so existir (host alcancavel). Sem atuador mantem-se o gate da
        t2154: so ativa placement cujas unidades ja tem algum backend saudavel.
        """
        if self.gpu_windows.blocked(pl.units):
            return False
        if getattr(self.ops, "controls_engines", False):
            return True
        return all(bool(self.ops.unit_available(u)) for u in pl.units)

    # ---- ciclo de vida e snapshot -----------------------------------------

    def start(self) -> None:
        if self._task is not None:
            return
        self._task = asyncio.get_running_loop().create_task(self._worker())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None

    async def _worker(self) -> None:
        ev = asyncio.Event()
        self._waiters.add(ev)
        try:
            while True:
                ev.clear()
                try:
                    await self.gpu_windows.tick()
                    window_policy = self.gpu_windows.enabled and (
                        self.gpu_windows.active or self.gpu_windows.return_setup)
                    if self.unit_router is not None and self.unit_router.enabled \
                            and self.on_demand is None and not window_policy:
                        target = self.unit_router.decide_mode()
                        if target:
                            await self.switch_setup(target, "demand")
                    if self.on_demand is not None and not window_policy:
                        # t2198/P1: dono UNICO da troca automatica quando ligado (o
                        # `UnitRouter._idle_return` voltaria por um relogio fixo de
                        # `demand_window_s` sem olhar pedido em voo nem `idle_s`).
                        await self._on_demand_tick()
                    await self._dispatch_pending()
                    if self._virt_reconcile_pending:
                        # t2395: epoch trocou -> tabela de sessoes virtuais x `/slots`.
                        await self._reconcile_pending_virtual()
                    now = self.clock()
                    if now >= self._vault_next_sweep:
                        # t2155: TTL/teto do cofre de snapshots v4 no ciclo do scheduler.
                        self._vault_next_sweep = now + float(self.cfg.vault.sweep_s)
                        self.sweep_vault(now)
                except Exception:
                    log.exception("scheduler: erro no ciclo de despacho")
                await self._wait_event_or_sleep(ev, 0.25)
        finally:
            self._waiters.discard(ev)

    def snapshot(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.cfg.enabled),
            "setup": self.setup,
            "setup_declared": self.units_cfg.default_mode,
            "switching": self.switching,
            "switch_modes": self.setup_modes(),
            "last_switch": dict(self.last_switch) if self.last_switch else None,
            "on_demand": self.on_demand.snapshot() if self.on_demand is not None else None,
            "gpu_windows": self.gpu_windows.snapshot(),
            "queue_depth": len(self.queue),
            "sessions_tracked": len(self.vault.records),
            "duplicate_requests_blocked": self.duplicate_requests_blocked,
            "backpressure_waits": self.backpressure_waits,
            "backpressure_rejects": self.backpressure_rejects,
            # t2155: cofre de snapshots v4 (TTL 6 h / teto 20 GiB / LRU por ultimo acesso).
            "vault": {
                "bytes": self.vault_bytes(),
                "max_bytes": int(self.cfg.vault.max_bytes),
                "ttl_s": float(self.cfg.vault.ttl_s),
                "sweep_s": float(self.cfg.vault.sweep_s),
                "sessions": len(self.vault.records),
                "snapshots": len(self.vault.snapshotted()),
                "evictions": dict(sorted(self.vault_evictions.items())),
            },
            # G4b/t2299: tabela de posse (vram|host) + CLOCK. `enabled: false` = producao.
            # t2413 item 2: `reconcile_pending` (lista de backends) e' a mesma pendencia da
            # gauge `pool_virtual_reconcile_pending{backend}` — epoch, boot e `/slots` ilegivel.
            "virtual_slots": {
                **self.virt.snapshot(int(self.cfg.vault.max_bytes)),
                "reconcile_pending": sorted(self.virt_reconcile_pending()),
                # t2446/F-148: `/slots` que estourou o prazo por placa (a causa da pendencia).
                "slots_view_timeouts": self.virt_view_timeouts(),
            },
            "migrations": {
                "total": len(self.migration_history),
                "warm_v4": sum(1 for m in self.migration_history if m.outcome == MigrationOutcome.WARM_V4),
                "parked_v4": sum(1 for m in self.migration_history if m.outcome == MigrationOutcome.PARKED_V4),
                "cold_fallback": sum(1 for m in self.migration_history if m.outcome == MigrationOutcome.COLD_FALLBACK),
                "tokens_saved": sum(m.tokens_saved for m in self.migration_history),
            },
            "boards": {name: b.as_dict() for name, b in sorted(self.boards.items())},
        }

    # ---- visao de residencia por sessao (t2311) ---------------------------

    def slots_view(self) -> dict[str, Any]:
        """`resident: vram|host|absent` por sessao — leitura pura, sem flag.

        Uma linha por sessao **conhecida** pelo pool, agregando as duas fontes de verdade
        que ja existem: a posse do slot fisico (`BoardState.slot_sessions`, residente em
        VRAM) e o indice do cofre v4 (`SessionVault`, residente em host). Com
        `virtual_slots.enabled` a tabela de posse mandante e o `virt`, que sabe tambem
        `absent` (sessao conhecida, sem KV em lugar nenhum).

        Nada aqui executa save/restore: e a visao que faltava para o operador e para o
        guard (t2299 §"o que fica aberto" e a sugestao 4 do RESULT da t2299). `bytes` e o
        tamanho do snapshot v4 quando existe arquivo (medido desde a t2311: `stat`/
        `n_written`); residente em VRAM nao tem arquivo e devolve 0.
        """
        rows: dict[str, dict[str, Any]] = {}
        for name, board in sorted(self.boards.items()):
            for slot, sid in sorted(board.slot_sessions.items()):
                if sid is None:
                    continue
                rec = self.vault.get(sid)
                rows[sid] = {
                    "session_id": sid,
                    "resident": VRAM,
                    "backend": name,
                    "slot": int(slot),
                    "tokens": int(board.slot_tokens.get(slot, 0)
                                  or (rec.tokens if rec is not None else 0)),
                    "bytes": 0,
                    "product": ((rec.product if rec is not None else "") or board.product),
                    "movable": not bool(rec is not None and rec.no_kv_persist),
                    "engine_epoch": board.engine_epoch,
                }
        for sid, rec in sorted(self.vault.records.items()):
            if sid in rows:
                continue
            rows[sid] = {
                "session_id": sid,
                "resident": HOST if rec.v4_snapshot is not None else ABSENT,
                "backend": rec.board,
                "slot": None,
                "tokens": int(rec.tokens),
                "bytes": int(rec.v4_bytes) if rec.v4_snapshot is not None else 0,
                "product": rec.product,
                "movable": not bool(rec.no_kv_persist),
                "engine_epoch": None,
            }
        if self.virt.enabled:
            # A tabela de posse do G4b manda quando ligada: ela distingue despejo
            # (vram->host), readmissao (host->vram) e sessao sem KV (absent).
            for sid, st in self.virt.snapshot(int(self.cfg.vault.max_bytes))["sessions_state"].items():
                row = rows.setdefault(sid, {"session_id": sid, "backend": None, "slot": None,
                                            "tokens": 0, "bytes": 0, "product": "",
                                            "movable": True, "engine_epoch": None})
                row["resident"] = str(st.get("state") or ABSENT)
                row["backend"] = st.get("backend") or row.get("backend")
                row["slot"] = st.get("slot")
                row["tokens"] = int(st.get("tokens") or 0)
                row["bytes"] = int(st.get("bytes") or 0)
                row["movable"] = bool(st.get("movable", True))
        sessions = [rows[k] for k in sorted(rows)]
        counts = {"vram": 0, "host": 0, "absent": 0}
        for row in sessions:
            if row["resident"] in counts:
                counts[row["resident"]] += 1
        return {
            "enabled": bool(self.virt.enabled),
            "counts": counts,
            "host_bytes": sum(int(r["bytes"]) for r in sessions if r["resident"] == HOST),
            "sessions": sessions,
        }
