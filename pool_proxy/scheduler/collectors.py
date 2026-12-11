"""Coletores concretos de saude das placas (RESTRUCTURE §4 S5).

Quatro implementacoes de `BoardHealthCollector`: sysfs da RX 7900 XT (fail-closed),
VRAM pelo log da engine, HTTP `/health` + `/props` e a composicao dos dois ultimos.
Separados de `boards.py` para o arquivo do estado das placas continuar abaixo do teto
de 900 linhas da onda 2; o movimento e' puro (mesmos metodos, mesmo logger).
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
import urllib.error
import urllib.request

from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Mapping

from ..config.schema import DEFAULT_BRIDGE_ABSENT_AFTER, DEFAULT_BRIDGE_ABSENT_HOLD_S
from .boards import BoardHealthCollector, BoardHealthSample, BoardState, ThermalState

log = logging.getLogger("pool_proxy.scheduler")


def _num(valor) -> float | None:
    """Numero FINITO do payload (`None` para ausente/lixo) — o expositor nunca ve `NaN`."""
    if valor is None:
        return None
    try:
        numero = float(valor)
    except (TypeError, ValueError):
        return None
    return numero if math.isfinite(numero) else None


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

    #: L5/t2875: campos de POTENCIA que as pontes publicam (`power_avg_w` na da RX, medida
    #: por `power1_average`; `power_draw_w` na da 3090, por `nvidia-smi`). Ausentes = o gauge
    #: `pool_gpu_power_watts` nao sai para aquele backend (nunca 0 inventado).
    POWER_FIELDS = ("power_avg_w", "power_draw_w")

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

    @staticmethod
    def _temp_max_from(gpu: Mapping[str, Any]) -> float | None:
        """Maior sensor do payload: `temp_max_c` (o que a ponte ja' calcula) ou o maximo.

        E' o numero conservador para alerta — na RX inclui `mem` (98 °C no incidente da
        t2422/F-097); na 3090 o payload so' tem `gpu`. Sem leitura = `None` (sem gauge).
        """
        direto = _num(gpu.get("temp_max_c"))
        if direto is not None:
            return direto
        temps = gpu.get("temps_c") if isinstance(gpu.get("temps_c"), dict) else {}
        valores = [v for v in (_num(t) for t in temps.values()) if v is not None]
        return max(valores) if valores else None

    @classmethod
    def _power_from(cls, gpu: Mapping[str, Any]) -> float | None:
        """Potencia da placa no payload (primeiro campo presente em `POWER_FIELDS`)."""
        for campo in cls.POWER_FIELDS:
            valor = _num(gpu.get(campo))
            if valor is not None:
                return valor
        return None

    def _publish_gpu_gauges(self, backend: str, unit: str, *, on_gpu: bool,
                            vram_used_gib: float, vram_total_gib: float,
                            gpu: Mapping[str, Any]) -> None:
        """L5/t2875: espelha a amostra de PLACA no `/metrics` (mesma leitura do gate/board).

        So' e' chamado com payload VALIDO (schema/ts/UUID conferidos) — amostra sem leitura
        nao vira numero: o retrato anterior envelhece e o `render()` o omite quando passa do
        `absent_hold_s` desta ponte. Nenhuma coleta nova acontece no caminho do scrap.
        """
        metrics = self.metrics
        if metrics is None:
            return
        metrics._safe(lambda: metrics.set_gpu_sample(
            backend, unit=unit, at=self.clock(), engine_on_gpu=on_gpu,
            vram_used_gib=vram_used_gib, vram_total_gib=vram_total_gib,
            temp_c=self._temp_max_from(gpu), power_w=self._power_from(gpu),
            max_age_s=self.absent_hold_s,
        ))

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
        # L5/t2875: a mesma leitura vira gauge de placa (VRAM livre/total, temperatura,
        # potencia, engine na GPU). Vale tambem para a amostra com `on_gpu=false`: ali a
        # leitura da placa e' valida e `engine_on_gpu=0` e' o sinal, nao a ausencia dele.
        self._publish_gpu_gauges(board.backend, unit, on_gpu=on_gpu,
                                 vram_used_gib=vram_used_gib,
                                 vram_total_gib=vram_total_gib, gpu=gpu)
        # t2413: prova positiva derruba/renova na hora; sem prova, histerese em `_no_proof`.
        if on_gpu:
            self._proven(board.backend, sample)
        else:
            self._positive_absent(board.backend, self.last_error or "engine_not_on_gpu")
        return sample



