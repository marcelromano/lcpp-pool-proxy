"""Runtime do escalonador de jobs de teste dentro do pool-proxy (t1762, decisoes D1-D7).

O modulo ``testjobs`` e a politica (pura, testada com engines falsas). Este modulo e a fiacao de
producao: sinais reais do pool, endpoints com auth propria, execucao do comando do job como
subprocesso, preempcao e a escada de fallback da producao.

Regras que valem mais que a feature
-----------------------------------
* o pool **nunca deixa de servir** por causa deste modulo: todo erro aqui e logado e engolido;
* sem ``budget_s`` o job e recusado (D3) e o teto diario por placa vem do config;
* o kill switch em arquivo (D7) desliga admissao **e** aborta o que estiver rodando;
* comando so executa se estiver dentro de ``job_root``, for regular, de root (ou do proprio
  usuario do pool) e **nao gravavel** por grupo/outros — o endpoint executa comando, o allowlist
  e a diferenca entre uma ferramenta e um buraco;
* o job recebe um ambiente minimo (PATH/HOME/TMPDIR): as chaves do pool em ``/etc/pool-proxy.env``
  nunca chegam ao comando;
* job de GPU exige a placa **cedida com a engine de producao parada** (``require_engine_stopped``);
  o pool nao para engine de outro LXC, entao aqui um job de GPU fica na fila com ``engine-up``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import signal
import stat
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

from aiohttp import web

from . import testjobs
from .gpu_executor_client import ExecutorClient
from .testjobs import (Action, BoardSignals, BoardView, Claim, Job, JobSpec, JobState, Kind,
                       LeaseLedger, Policy, Scheduler, TicketLedger, decide_fallback, cpu_validity)

log = logging.getLogger("pool_proxy.testjobs")

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_POLICY_FIELDS = ("min_idle_s", "ttft_p95_ceiling_s", "cpu_min_idle_s", "queue_short_s",
                  "retry_after_s", "retry_after_max_s", "drain_s", "kill_grace_s", "settle_s",
                  "require_engine_stopped", "cpu_requires_healthy")
_JOB_KEYS = {"id", "kind", "claim", "board", "budget_s", "gpu_cmd", "cpu_cmd", "resume_cmd",
             "needs_vram_mb", "preemptible", "min_idle_s", "hold_ttl_s", "priority", "allow_cpu",
             "notes"}


class JobRejected(ValueError):
    """Payload invalido (vira 422; o motivo e do operador, nunca conteudo de prompt)."""


@dataclass
class _Running:
    job_id: str
    mode: str
    cmd: tuple[str, ...]
    proc: asyncio.subprocess.Process | None
    log_path: Path
    started: float
    resumed: bool = False
    watcher: asyncio.Task | None = None
    remote: bool = False              # t1767: rodando no executor do CT da placa (gpu-run)
    board: str = ""
    log_offset: int = 0
    meta: dict = field(default_factory=dict)


@dataclass
class _Budget:
    """Consumo diario por placa (arquivo no state dir do pool; sobrevive a restart)."""
    path: Path
    day: str = ""
    used: dict[str, float] = field(default_factory=dict)

    @staticmethod
    def _today() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def load(self) -> None:
        self.day = self._today()
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.used = {}
            return
        if raw.get("day") == self.day and isinstance(raw.get("used"), dict):
            self.used = {str(k): float(v) for k, v in raw["used"].items()
                         if isinstance(v, (int, float))}
        else:
            self.used = {}

    def add(self, board: str, seconds: float) -> None:
        if self._today() != self.day:
            self.load()
        self.used[board] = self.used.get(board, 0.0) + max(0.0, float(seconds))
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"day": self.day, "used": self.used}, sort_keys=True),
                           encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError:
            pass

    def used_today(self, board: str) -> float:
        if self._today() != self.day:
            self.load()
        return self.used.get(board, 0.0)


# --------------------------------------------------------------------------- sinais
def board_signals(*, board: str, states: list, metrics, contention: bool, prefill35: bool,
                  vram_free_mb: int | None, ttft_window_n: int = 50) -> BoardSignals:
    """Retrato dos sinais reais de uma placa a partir dos ``BackendState`` do pool.

    ``idle_s`` e o menor vao entre os backends da placa (quem esta ocupado manda); ``slots`` e a
    soma de ``np``; ``models`` e o conjunto do **modo ativo** (nunca o catalogo, senao o fallback
    aceitaria placa que nao serve o modelo); ``engine_up`` = algum backend saudavel.
    """
    if not states:
        return BoardSignals(board=board, unhealthy=True, engine_up=False)
    inflight = sum(max(0, int(st.inflight)) for st in states)
    queued = sum(max(0, int(st.queued)) for st in states)
    slots = sum(max(1, int(st.cfg.np)) for st in states)
    healthy = all(bool(st.healthy) for st in states) and not any(
        getattr(st, "operation_blocked", False) for st in states)
    engine_up = any(bool(st.healthy) for st in states)
    now = time.monotonic()
    idles = [0.0 if st.inflight > 0 else max(0.0, now - float(getattr(st, "idle_since", 0.0) or 0.0))
             for st in states]
    models: list[str] = []
    switching = False
    for st in states:
        mgr = getattr(st, "modes", None)
        if mgr is not None:
            switching = switching or bool(mgr.switching)
            mode = getattr(mgr, "mode", None)
            if mode and getattr(mgr, "modes", None):
                models.extend(mgr.modes.get(mode, []) or [])
        else:
            models.extend(st.cfg.models or [])
    p95 = None
    for st in states:
        v = metrics.ttft_p95(st.cfg.name) if metrics is not None else None
        if v is not None:
            p95 = v if p95 is None else max(p95, v)
    return BoardSignals(
        board=board, inflight=inflight, queued=queued, slots=slots,
        ttft_p95_s=p95, idle_s=min(idles) if idles else 0.0, vram_free_mb=vram_free_mb,
        prefill35=bool(prefill35), handoff=any(bool(getattr(st, "handoff_busy", False)) for st in states),
        switching=switching, contention=bool(contention), unhealthy=not healthy,
        engine_up=engine_up, models=tuple(dict.fromkeys(models)),
    )


def validate_command(cmd: tuple[str, ...] | list[str], job_root: str) -> list[str]:
    """Allowlist de comando: tudo dentro de ``job_root``, regular, sem bit de escrita alheio.

    ``cmd[0]`` tem de ser um arquivo executavel dentro de ``job_root``; argumentos de caminho
    absoluto que existam tambem sao conferidos. Interpretadores (``python3 script.py``) entram
    como wrapper dentro de ``job_root`` para que um unico ponto seja auditavel.
    """
    root = Path(job_root).resolve()
    if not cmd:
        raise JobRejected("comando vazio")
    out: list[str] = []
    for i, part in enumerate(cmd):
        if not isinstance(part, str) or not part or "\x00" in part:
            raise JobRejected("comando invalido")
        if not os.path.isabs(part):
            out.append(part)
            continue
        real = Path(part).resolve()
        if root not in real.parents and real != root:
            raise JobRejected(f"comando fora de {root}: {part}")
        try:
            st = real.stat()
        except OSError:
            raise JobRejected(f"comando inexistente: {part}") from None
        if not stat.S_ISREG(st.st_mode):
            raise JobRejected(f"comando nao e arquivo regular: {part}")
        if st.st_mode & 0o022:
            raise JobRejected(f"comando gravavel por grupo/outros: {part}")
        if st.st_uid not in (0, os.geteuid()):
            raise JobRejected(f"comando de dono inesperado: {part}")
        if i == 0 and not st.st_mode & 0o111:
            raise JobRejected(f"comando sem bit de execucao: {part}")
        out.append(str(real))
    return out


def validate_remote_command(cmd: tuple[str, ...] | list[str], job_root: str) -> list[str]:
    """Allowlist de comando para job de GPU: caminho sob o job_root **do CT da placa**.

    O pool nao ve o filesystem do mi50-host/221: aqui se valida o formato (absoluto, normalizado e
    dentro da raiz); existencia, dono e bits sao conferidos pelo proprio executor, no CT, com a
    mesma regra (`validate_command` la). Duas conferencias, uma regra.
    """
    root = Path(job_root).resolve() if job_root else None
    if not cmd:
        raise JobRejected("comando vazio")
    if root is None:
        raise JobRejected("placa com executor sem executor_job_root")
    out: list[str] = []
    for i, part in enumerate(cmd):
        if not isinstance(part, str) or not part or "\x00" in part:
            raise JobRejected("comando invalido")
        if not os.path.isabs(part):
            if i == 0:
                raise JobRejected(f"cmd[0] deve ser caminho absoluto dentro de {root}")
            out.append(part)
            continue
        norm = os.path.normpath(part)
        real = Path(norm)
        if root not in real.parents and real != root:
            raise JobRejected(f"comando fora de {root}: {part}")
        out.append(norm)
    return out


class TestJobsRuntime:
    """Escalonador + runner + endpoints do bloco ``settings.testjobs``."""

    def __init__(self, app, cfg, session_factory=None) -> None:
        self.app = app
        self.cfg = cfg
        self.enabled = bool(cfg.enabled)
        self.policy = Policy(**{f: getattr(cfg.policy, f) for f in _POLICY_FIELDS})
        self.metrics = testjobs.JobMetrics()
        self.ledger = self._make_ledger()
        self.scheduler = Scheduler(policy=self.policy, ledger=self.ledger, metrics=self.metrics)
        self.job_root = Path(cfg.job_root)
        self.running: dict[str, _Running] = {}
        self.budget = _Budget(self.job_root / "budget.json")
        self._task: asyncio.Task | None = None
        self._vram: dict[str, tuple[float, int | None]] = {}
        self._kill_seen = False
        self._started = False
        self._cgroup_ok: bool | None = None   # None = nao sondado
        # t1767: um cliente por placa com executor (mi50-host/rtx3090-host). A chave e a MESMA do testjob.
        self.executors: dict[str, ExecutorClient] = {
            name: ExecutorClient(b.executor_url, self.token, cfg.header, b.executor_timeout_s)
            for name, b in cfg.boards.items() if b.executor_url}
        self._exec_probe: dict[str, tuple[float, dict | None]] = {}

    # -- infraestrutura ----------------------------------------------------
    def _make_ledger(self):
        boards = list(self.cfg.boards.values())
        if boards and all(b.holds == "ticket" for b in boards):
            return TicketLedger(queue_dir=boards[0].holds_dir)
        return LeaseLedger(holds_dir=boards[0].holds_dir if boards
                           else os.path.join(self.cfg.job_root, "holds"))

    def token(self) -> str:
        """Chave do endpoint (D7). Lida a cada request; nunca e logada nem devolvida."""
        if self.cfg.token_credential:
            cred = os.environ.get("CREDENTIALS_DIRECTORY", "")
            if cred:
                try:
                    v = Path(cred, self.cfg.token_credential).read_text(encoding="utf-8").strip()
                    if v:
                        return v
                except OSError:
                    pass
        if self.cfg.token_env:
            v = os.environ.get(self.cfg.token_env, "")
            if v:
                return v
        if self.cfg.token_file:
            try:
                return Path(self.cfg.token_file).read_text(encoding="utf-8").strip()
            except OSError:
                return ""
        return ""

    def auth_ok(self, request: web.Request) -> bool:
        import hmac
        want = self.token()
        got = request.headers.get(self.cfg.header, "")
        if not want or not got:
            return False
        return hmac.compare_digest(got.encode("utf-8"), want.encode("utf-8"))

    def kill_switch(self) -> bool:
        try:
            return bool(self.cfg.disable_file) and Path(self.cfg.disable_file).exists()
        except OSError:
            return False

    def _board_of_backend(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for name, b in self.cfg.boards.items():
            for backend in b.backends:
                out[backend] = name
        return out

    def _backends(self, board: str) -> list:
        b = self.cfg.boards.get(board)
        if b is None:
            return []
        states = getattr(getattr(self.app, "pool", None), "states", {}) or {}
        return [states[n] for n in b.backends if n in states]

    async def _vram_free(self, board: str) -> int | None:
        b = self.cfg.boards[board]
        if not b.vram_cmd:
            return None
        now = time.monotonic()
        cached = self._vram.get(board)
        if cached and now - cached[0] < b.vram_cache_s:
            return cached[1]
        value: int | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *b.vram_cmd, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL, stdin=asyncio.subprocess.DEVNULL)
            out, _ = await asyncio.wait_for(proc.communicate(), b.vram_timeout_s)
            m = re.search(rb"(\d+)", out or b"")
            if proc.returncode == 0 and m:
                value = int(m.group(1))
        except (OSError, asyncio.TimeoutError, ValueError):
            value = None
        self._vram[board] = (now, value)
        return value

    async def signals(self) -> dict[str, BoardSignals]:
        app = self.app
        contention = False
        try:
            contention = bool(app.contention.enabled())
        except Exception:
            contention = False
        prefill35 = bool(getattr(getattr(app, "swap35", None), "active", False))
        out: dict[str, BoardSignals] = {}
        for board in self.cfg.boards:
            out[board] = board_signals(
                board=board, states=self._backends(board), metrics=getattr(app, "metrics", None),
                contention=contention, prefill35=prefill35,
                vram_free_mb=await self._vram_free(board),
                ttft_window_n=self.cfg.policy.ttft_window_n)
        # t1767: com executor, "a placa esta cedivel" e o executor estar de pe — a engine de
        # producao PARADA e exatamente a condicao da janela (require_engine_stopped), nao um
        # defeito da placa. Sem executor, o sinal antigo fica valendo.
        for board in out:
            if board in self.executors:
                ok, _info = await self.executor_health(board)
                out[board] = replace(out[board], unhealthy=not ok)
        return out

    async def executor_health(self, board: str) -> tuple[bool, dict | None]:
        """`/health` do executor com cache curto (o tick nao martela o CT da placa)."""
        client = self.executors.get(board)
        if client is None:
            return False, None
        bcfg = self.cfg.boards[board]
        now = time.monotonic()
        cached = self._exec_probe.get(board)
        if cached is not None and now - cached[0] < bcfg.executor_probe_s:
            return cached[1] is not None, cached[1]
        info = await client.health()
        self._exec_probe[board] = (now, info)
        return info is not None, info

    def views(self, signals: Mapping[str, BoardSignals]) -> dict[str, BoardView]:
        return {b: BoardView(signals=sig, held=self.scheduler.held(b)) for b, sig in signals.items()}

    # -- ciclo de vida -----------------------------------------------------
    async def start(self) -> None:
        if not self.enabled or self._started:
            return
        try:
            self.job_root.mkdir(parents=True, exist_ok=True)
            self.budget.load()
            self._reconcile_leases()
        except OSError as exc:
            log.warning("testjobs: sem job_root (%s); escalonador desligado", exc)
            self.enabled = False
            return
        self._started = True
        await self._probe_cgroup()
        self._task = asyncio.create_task(self._loop(), name="pool-testjobs")
        log.info("testjobs: escalonador ativo (job_root=%s, placas=%s)", self.job_root,
                 sorted(self.cfg.boards))

    async def stop(self) -> None:
        self._started = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None
        for job in self.scheduler.running():
            self.scheduler.cancel(job.id, reason="pool-stop")
        for job_id in list(self.running):
            await self._stop(job_id, "pool-stop")
        for board in self.cfg.boards:
            try:
                self.ledger.release(board)
            except Exception:
                pass
        for client in self.executors.values():
            try:
                await client.close()
            except Exception:
                pass

    async def _probe_cgroup(self) -> None:
        """D6: CPUWeight so vale se o servico puder criar o scope (DynamicUser + NoNewPrivileges).

        Sem permissao, o job de CPU usa `nice 19` e o job.json registra qual caminho foi usado —
        contencao declarada, nunca silenciosa.
        """
        self._cgroup_ok = False
        weight = max((b.cpu_weight for b in self.cfg.boards.values()), default=0)
        if weight <= 0:
            return
        wrapper = _systemd_run(weight)
        if not wrapper:
            return
        try:
            proc = await asyncio.create_subprocess_exec(
                *wrapper, "/bin/true", stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL)
            await asyncio.wait_for(proc.wait(), 5.0)
            self._cgroup_ok = proc.returncode == 0
        except (OSError, asyncio.TimeoutError):
            self._cgroup_ok = False
        log.info("testjobs: cgroup CPUWeight=%s disponivel=%s", weight, self._cgroup_ok)

    def _reconcile_leases(self) -> None:
        """Pool reiniciado: janela orfa nao sobrevive (o pid do ticket/hold e de outro processo)."""
        for board in self.cfg.boards:
            try:
                hold = self.ledger.read(board)
            except Exception:
                hold = None
            if hold is not None:
                log.warning("testjobs: lease orfao de %s (job=%s) liberado no boot", board, hold.name)
                try:
                    self.ledger.release(board)
                except Exception:
                    pass

    def job_detail(self, job: Job) -> dict:
        """Token do job + o que o gate do pipeline precisa (sem segredo, sem prompt).

        ``hold`` traz o lease **vivo** ou, depois da liberacao, o ultimo lease concedido
        (``released: true``): o gate `testjob-lease` roda no fim do job e precisa do registro.
        """
        hold = job.hold or getattr(job, "hold_last", None)
        return {**job.token(), "kind": job.spec.kind.value, "claim": job.spec.claim.value,
                "allow_cpu": bool(job.spec.allow_cpu), "budget_s": job.spec.max_wall_s,
                "attempts": job.attempts, "run_seconds": round(job.running_s(time.time()), 1),
                "hold": None if hold is None else
                {"ttl_s": hold.ttl_s, "expires_at": hold.expires_at, "pid": hold.pid,
                 "released": job.hold is None}}

    def snapshot(self) -> dict:
        return {
            "enabled": self.enabled,
            "kill_switch": self.kill_switch(),
            "running": sorted(self.running),
            "jobs": [self.job_detail(j) for j in self.scheduler.jobs()],
            "budget_used_s": {b: round(self.budget.used_today(b), 1) for b in self.cfg.boards},
        }

    async def _loop(self) -> None:
        # t1762: `tick_s` mora no CFG (Policy e a politica de admissao) e o loop nao pode
        # morrer por um atributo errado: o sleep fica dentro do guard e o erro vira log.
        delay = max(0.2, float(getattr(self.cfg.policy, "tick_s", 2.0)))
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("testjobs: tick falhou")
            try:
                await asyncio.sleep(delay)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("testjobs: sleep falhou")

    async def tick(self, signals: Mapping[str, BoardSignals] | None = None) -> list[Action]:
        if not self.enabled:
            return []
        killed = self.kill_switch()
        if killed:
            if not self._kill_seen:
                self._kill_seen = True
                log.warning("testjobs: kill switch %s presente; abortando jobs", self.cfg.disable_file)
            # marca primeiro (o watcher do processo nao pode fechar como DONE)
            for job in self.scheduler.running():
                self.scheduler.cancel(job.id, reason="kill-switch")
            for job_id in list(self.running):
                await self._stop(job_id, "kill-switch")
            return []
        self._kill_seen = False
        self.metrics.tick()
        sig = signals if signals is not None else await self.signals()
        ticket_busy: dict[str, bool] = {}
        for board in self.executors:
            _ok, info = await self.executor_health(board)
            if info is None:
                continue
            # fila do gpu-run ocupada (ticket de outro worker) = o lease NAO e tomado agora
            ticket_busy[board] = bool(int(info.get("jobs_active") or 0)
                                      or int(info.get("queue") or 0))
        actions = self.scheduler.tick(signals=sig, ticket_busy=ticket_busy)
        for action in actions:
            try:
                await self.execute(action)
            except Exception:
                log.exception("testjobs: acao %s do job %s falhou", action.kind, action.job)
        return actions

    # -- execucao ----------------------------------------------------------
    async def execute(self, action: Action) -> None:
        if action.kind in ("admit_gpu", "run_cpu"):
            await self._spawn(action)
        elif action.kind in ("preempt", "abort"):
            await self._stop(action.job, action.reason or action.kind)
        elif action.kind == "release":
            pass
        else:
            log.info("testjobs: job=%s %s (%s)", action.job, action.kind, action.reason)
            if action.kind == "hold":
                # diagnostico: a fila mostra o motivo da espera, nao um "queued" mudo
                job = self.scheduler.get(action.job)
                if job is not None and job.state is JobState.QUEUED:
                    job.reason = action.reason

    def _job_dir(self, job_id: str) -> Path:
        return self.job_root / job_id

    def _job_json(self, job: Job, extra: dict | None = None) -> dict:
        payload = {
            "id": job.id, "kind": job.spec.kind.value, "claim": job.spec.claim.value,
            "board": job.spec.board, "state": job.state.value, "mode": job.mode,
            "reason": job.reason, "attempts": job.attempts, "preemptions": job.preemptions,
            "resumed": job.resumed, "budget_s": job.spec.max_wall_s,
            "arms_done": job.arms_done, "arms_total": job.arms_total,
            "submitted_at": job.submitted_at, "started_at": job.started_at,
            "finished_at": job.finished_at,
        }
        if job.hold is not None:
            payload["hold"] = {"board": job.hold.board, "ttl_s": job.hold.ttl_s,
                               "acquired_at": job.hold.acquired_at,
                               "expires_at": job.hold.expires_at, "pid": job.hold.pid}
        if extra:
            payload.update(extra)
        return payload

    def _write_job_json(self, job: Job, extra: dict | None = None) -> None:
        try:
            d = self._job_dir(job.id)
            d.mkdir(parents=True, exist_ok=True)
            tmp = d / "job.json.tmp"
            tmp.write_text(json.dumps(self._job_json(job, extra), indent=1, sort_keys=True),
                           encoding="utf-8")
            os.replace(tmp, d / "job.json")
        except OSError:
            pass

    async def _spawn(self, action: Action) -> None:
        job = self.scheduler.get(action.job)
        if job is None or job.state is not JobState.RUNNING:
            return
        board = job.spec.board
        d = self._job_dir(job.id)
        d.mkdir(parents=True, exist_ok=True)
        log_path = d / "job.log"
        cmd = tuple(action.detail.get("cmd") or ())
        if not cmd:
            self.scheduler.finish(job.id, result="failed", reason="sem-comando")
            return
        client = self.executors.get(board)
        if job.mode == "gpu" and client is not None:
            await self._spawn_remote(job, client, action, cmd, log_path)
            return
        env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(d), "TMPDIR": str(d),
               "LANG": "C.UTF-8", "POOL_TESTJOB_ID": job.id, "POOL_TESTJOB_BOARD": board,
               "POOL_TESTJOB_MODE": job.mode, "POOL_TESTJOB_BUDGET_S": str(int(job.spec.max_wall_s)),
               "POOL_TESTJOB_ATTEMPT": str(job.attempts)}
        bcfg = self.cfg.boards.get(board)
        preexec = None
        if bcfg is not None and bcfg.cpu_weight <= 0:
            preexec = _nice
        spawn_cmd = list(cmd)
        weight_wrapper = None
        if job.mode == "cpu" and bcfg is not None and bcfg.cpu_weight > 0:
            # D6: contencao de CPU em cgroup; se o systemd-run nao puder, cai no nice e o
            # job.log/job.json registram qual foi usado (nunca silencioso).
            weight_wrapper = _systemd_run(bcfg.cpu_weight) if self._cgroup_ok else None
            if weight_wrapper:
                spawn_cmd = weight_wrapper + spawn_cmd
            elif self._cgroup_ok is None:
                log.warning("testjobs: cgroup nao sondado; job de CPU usa nice")
        try:
            out = open(log_path, "ab", buffering=0)
        except OSError as exc:
            self.scheduler.finish(job.id, result="failed", reason=f"log:{type(exc).__name__}")
            return
        try:
            proc = await asyncio.create_subprocess_exec(
                *spawn_cmd, stdin=asyncio.subprocess.DEVNULL, stdout=out,
                stderr=asyncio.subprocess.STDOUT, cwd=str(d), env=env,
                start_new_session=True, preexec_fn=preexec)
        except (OSError, ValueError) as exc:
            out.close()
            self.scheduler.finish(job.id, result="failed", reason=f"spawn:{type(exc).__name__}")
            return
        finally:
            try:
                out.close()
            except Exception:
                pass
        if job.state is not JobState.RUNNING:
            # preemptado durante o spawn: o estado ja voltou para a fila, mata o processo agora
            _kill_group(proc.pid, signal.SIGTERM)
            log.info("testjobs: job=%s preemptado durante o spawn; processo %s morto",
                     job.id, proc.pid)
            return
        running = _Running(job_id=job.id, mode=job.mode, cmd=cmd, proc=proc, log_path=log_path,
                           started=time.monotonic(), resumed=bool(action.detail.get("resume")))
        self.running[job.id] = running
        self._write_job_json(job, {"pid": proc.pid, "cmd": list(cmd), "cpu_weight": bcfg.cpu_weight
                                   if bcfg else 0, "cpu_wrapper": bool(weight_wrapper)})
        log.info("testjobs: job=%s board=%s mode=%s pid=%s cmd[0]=%s", job.id, board, job.mode,
                 proc.pid, Path(cmd[0]).name)
        running.watcher = asyncio.create_task(self._wait(job.id, proc))

    async def _spawn_remote(self, job: Job, client: ExecutorClient, action: Action,
                            cmd: tuple[str, ...], log_path: Path) -> None:
        """Job de GPU: quem executa e o executor do CT da placa, pelo `gpu-run` (ticket nativo)."""
        board = job.spec.board
        bcfg = self.cfg.boards[board]
        payload = {"id": job.id, "board": board, "budget_s": float(job.spec.max_wall_s),
                   "cmd": list(cmd), "attempt": job.attempts, "resumed": bool(job.resumed),
                   "preemptible": bool(job.spec.preemptible),
                   "resume_cmd": list(job.spec.resume_cmd) or [],
                   "notes": list(job.spec.notes)}
        code, body = await client.submit(payload)
        if code not in (200, 202):
            try:
                msg = str(body.get("error", {}).get("message", ""))
            except Exception:
                msg = ""
            self.scheduler.finish(job.id, result="failed",
                                  reason=f"executor:{code}:{msg[:80]}")
            self._write_job_json(job, {"executor": bcfg.executor_url, "remote": True,
                                       "submit_rc": code})
            log.warning("testjobs: job=%s recusado pelo executor (%s): %s", job.id, code, msg)
            return
        if job.state is not JobState.RUNNING:
            # preemptado durante o submit: aborta no executor para nao rodar orfao
            await client.abort(job.id, "preempt-during-submit")
            log.info("testjobs: job=%s preemptado durante o submit; abortado no executor", job.id)
            return
        running = _Running(job_id=job.id, mode=job.mode, cmd=cmd, proc=None, log_path=log_path,
                           started=time.monotonic(), resumed=bool(action.detail.get("resume")),
                           remote=True, board=board,
                           meta={"cmd": list(cmd), "executor": bcfg.executor_url,
                                 "executor_job_root": bcfg.executor_job_root, "gpu_run": True})
        self.running[job.id] = running
        self._write_job_json(job, {"cmd": list(cmd), "remote": True,
                                   "executor": bcfg.executor_url,
                                   "executor_job_root": bcfg.executor_job_root,
                                   "gpu_run": True})
        log.info("testjobs: job=%s board=%s mode=gpu executor=%s cmd[0]=%s", job.id, board,
                 bcfg.executor_url, Path(cmd[0]).name)
        running.watcher = asyncio.create_task(self._watch_remote(job.id, client))

    async def _pull_log(self, client: ExecutorClient, job_id: str,
                        running: _Running) -> None:
        code, text, nxt = await client.log(job_id, running.log_offset)
        if code == 200 and text:
            try:
                with open(running.log_path, "ab") as fh:
                    fh.write(text.encode("utf-8", "replace"))
            except OSError:
                pass
        if code == 200:
            running.log_offset = nxt

    async def _watch_remote(self, job_id: str, client: ExecutorClient) -> None:
        """Streaming do executor: status + log; fecha o livro no estado terminal."""
        running = self.running.get(job_id)
        if running is None:
            return
        delay = max(0.5, min(2.0, float(self.cfg.policy.tick_s)))
        while True:
            st = await client.status(job_id)
            if st is None:
                self._finish_remote(job_id, -1, "failed", "executor-unreachable")
                return
            if st.get("state") == "unknown":
                self._finish_remote(job_id, -1, "failed", "executor-unknown-job")
                return
            await self._pull_log(client, job_id, running)
            state = str(st.get("state") or "")
            if state in ("done", "failed", "aborted"):
                await self._pull_log(client, job_id, running)
                self._finish_remote(job_id, st.get("rc"), state, str(st.get("reason") or state),
                                    extra={"executor_gate": st.get("gate"),
                                           "queue_pos": st.get("queue_pos"),
                                           "wall_s": st.get("elapsed_s")})
                return
            try:
                await asyncio.sleep(delay)
            except asyncio.CancelledError:
                raise
            except Exception:
                pass

    def _finish_remote(self, job_id: str, rc: int | None, state: str, reason: str,
                       extra: dict | None = None) -> None:
        running = self.running.pop(job_id, None)
        job = self.scheduler.get(job_id)
        elapsed = (time.monotonic() - running.started) if running else 0.0
        info = dict(running.meta) if running is not None else {}
        info.update({"remote": True, "rc": rc, "exit": state, "reason": reason})
        if extra:
            info.update(extra)
        ok = state == "done" and rc == 0
        if job is not None and job.state is JobState.RUNNING:
            self.scheduler.finish(job_id, result="ok" if ok else "failed",
                                  reason="ok" if ok else f"{state}:{reason}"[:80])
            job.run_accum = job.running_s(time.time())
            self._write_job_json(job, info)
        elif job is not None:
            self._write_job_json(job, info)
        board = job.spec.board if job is not None else ""
        if board:
            self.budget.add(board, elapsed)
        log.info("testjobs: job=%s remoto rc=%s estado=%s em %.1fs", job_id, rc, state, elapsed)

    async def _wait(self, job_id: str, proc: asyncio.subprocess.Process) -> None:
        try:
            rc = await proc.wait()
        except asyncio.CancelledError:
            raise
        except Exception:
            rc = -1
        running = self.running.pop(job_id, None)
        job = self.scheduler.get(job_id)
        elapsed = (time.monotonic() - running.started) if running else 0.0
        if job is not None and job.state is JobState.RUNNING:
            self.scheduler.finish(job_id, result="ok" if rc == 0 else "failed",
                                 reason="ok" if rc == 0 else f"rc={rc}")
            self._write_job_json(job, {"rc": rc, "exit": "ok" if rc == 0 else "failed"})
        elif job is not None:
            self._write_job_json(job, {"rc": rc, "exit": job.reason or "stopped"})
        board = job.spec.board if job is not None else ""
        if board:
            self.budget.add(board, elapsed)
        log.info("testjobs: job=%s rc=%s em %.1fs modo=%s", job_id, rc, elapsed,
                 job.mode if job is not None else "?")

    async def _stop(self, job_id: str, reason: str) -> None:
        running = self.running.get(job_id)
        if running is None:
            return
        if running.remote:
            await self._stop_remote(job_id, running, reason)
            return
        proc = running.proc
        if proc is None:
            return
        if proc.returncode is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                pass
            try:
                await asyncio.wait_for(proc.wait(), self.policy.drain_s)
            except asyncio.TimeoutError:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    pass
                try:
                    await asyncio.wait_for(proc.wait(), self.policy.kill_grace_s)
                except asyncio.TimeoutError:
                    log.warning("testjobs: job=%s nao morreu apos SIGKILL", job_id)
        if running.watcher is not None and not running.watcher.done():
            # deixa o watcher fechar o livro (rc, budget, job.json) antes de seguir
            await asyncio.wait({running.watcher}, timeout=max(1.0, self.policy.kill_grace_s))
        log.info("testjobs: job=%s parado (%s)", job_id, reason)

    async def _stop_remote(self, job_id: str, running: _Running, reason: str) -> None:
        """Preempcao de job de GPU: o executor drena (SIGTERM) e mata (SIGKILL) a arvore toda."""
        client = self.executors.get(running.board)
        if client is not None:
            code, body = await client.abort(job_id, reason)
            if code not in (200, 202):
                try:
                    msg = str(body.get("error", {}).get("message", ""))
                except Exception:
                    msg = ""
                log.warning("testjobs: abort remoto de %s falhou (%s) %s", job_id, code, msg)
        if running.watcher is not None and not running.watcher.done():
            await asyncio.wait({running.watcher},
                               timeout=max(1.0, self.policy.drain_s + self.policy.kill_grace_s))
        log.info("testjobs: job=%s parado no executor (%s)", job_id, reason)

    async def preempt_now(self, board: str, reason: str = "prod-arrival") -> bool:
        """Cede a placa agora (trafego de producao chegou). Devolve True se parou algo."""
        job = self.scheduler.held(board)
        if job is None:
            return False
        actions = self.scheduler.cancel(job.id, reason=reason) if job.state is not JobState.RUNNING \
            else self.scheduler._preempt(job, time.time(), reason)
        for action in actions:
            await self.execute(action)
        return True

    # -- endpoints ---------------------------------------------------------
    def add_routes(self, app: web.Application) -> None:
        app.router.add_post("/pool/gpu-window", self.ep_gpu_window)
        # t2318 (t2298 sug. 6): leitura autenticada pelo MESMO token de executor/testjob,
        # para o `gpu-run status --pool` do CT da placa nao precisar da chave de cliente.
        app.router.add_get("/pool/stats", self.ep_pool_stats)
        app.router.add_get("/pool/testjobs", self.ep_status)
        app.router.add_post("/pool/testjobs", self.ep_submit)
        app.router.add_delete("/pool/testjobs/{job_id}", self.ep_abort)

    async def ep_pool_stats(self, request: web.Request) -> web.Response:
        """Recorte read-only do `/stats` para quem tem o token de executor (t2318).

        Devolve exatamente as chaves que o `gpu-run status --pool` consome
        (`scheduler.gpu_windows`, `units.placements`, `drain`) — nenhuma rota existente
        muda de contrato, e nada aqui executa acao: e' a mesma leitura agregada do
        `/stats` sem o caminho que exige a chave de cliente do pool.
        """
        if not self.auth_ok(request):
            return self._unauthorized()
        scheduler = getattr(self.app, "scheduler", None)
        body: dict = {"readonly": True, "source": "/pool/stats"}
        if scheduler is not None:
            body["scheduler"] = scheduler.snapshot()
        units = getattr(self.app, "units", None)
        if units is not None:
            body["units"] = units.snapshot()
        pool = getattr(self.app, "pool", None)
        if pool is not None:
            from .http.drain import status as drain_status
            body["drain"] = {name: drain_status(st)
                             for name, st in pool.states.items()}
        return web.json_response(body)

    async def ep_gpu_window(self, request: web.Request) -> web.Response:
        """Synchronous pre-command fence for a native running gpu-run ticket.

        Never admits a testjob or moves an LLM. Fences the optional STT sidecar
        before acknowledging the ticket. Authentication remains mandatory.
        """
        if not self.auth_ok(request):
            return self._unauthorized()
        try:
            body = await request.json()
        except ValueError:
            body = None
        scheduler = getattr(self.app, "scheduler", None)
        windows = getattr(scheduler, "gpu_windows", None)
        if (not isinstance(body, dict) or windows is None
                or body.get("unit") not in windows.rows):
            return web.json_response({"error": "unidade/fila nao configurada"}, status=409)
        # ACK gates the window command (and its stop): always a forced read, never
        # the coalesced snapshot used by the periodic tick (t2275).
        await windows.refresh(force=True)
        rows = windows.rows[body["unit"]]
        if rows is None:
            return web.json_response({"error": "fila gpu-run desconhecida"}, status=503)
        ticket = next((r for r in rows if r.get("id") == body.get("ticket")
                       and r.get("state") in ("running", "reserved")), None)
        if ticket is None:
            return web.json_response({"error": "ticket nao possui a placa"}, status=409)
        stt = getattr(self.app, "stt", None)
        if stt is not None and not await stt.fence(None if ticket.get("kind") == "fine" else body["unit"]):
            return web.json_response({"error": "STT CUDA ainda não cercado"}, status=503)
        return web.json_response({"fenced": True, "unit": body["unit"],
                                  "ticket": body["ticket"]})

    def _unauthorized(self) -> web.Response:
        return web.json_response({"error": {"message": "unauthorized"}}, status=401)

    async def ep_status(self, request: web.Request) -> web.Response:
        if not self.auth_ok(request):
            return self._unauthorized()
        signals = await self.signals() if self.enabled else {}
        views = self.views(signals)
        execs: dict[str, dict] = {}
        for board, client in self.executors.items():
            ok, info = await self.executor_health(board)
            execs[board] = {"url": client.base_url, "ok": ok,
                            "kill_switch": bool((info or {}).get("kill_switch")),
                            "queue": int((info or {}).get("queue") or 0),
                            "running": (info or {}).get("running")}
        body = {
            "enabled": self.enabled,
            "kill_switch": self.kill_switch(),
            "policy": {f: getattr(self.cfg.policy, f) for f in _POLICY_FIELDS},
            "boards": {
                b: {
                    "backends": list(self.cfg.boards[b].backends),
                    "signals": {
                        "inflight": v.signals.inflight, "queued": v.signals.queued,
                        "slots": v.signals.slots, "idle_s": round(v.signals.idle_s, 1),
                        "ttft_p95_s": v.signals.ttft_p95_s,
                        "vram_free_mb": v.signals.vram_free_mb,
                        "prefill35": v.signals.prefill35, "handoff": v.signals.handoff,
                        "switching": v.signals.switching, "contention": v.signals.contention,
                        "unhealthy": v.signals.unhealthy, "engine_up": v.signals.engine_up,
                        "models": list(v.signals.models),
                    },
                    "held": v.held.id if v.held is not None else None,
                    "budget_used_s": round(self.budget.used_today(b), 1),
                    "max_daily_s": self.cfg.boards[b].max_daily_s,
                    "allow_gpu_jobs": bool(self.cfg.boards[b].allow_gpu_jobs),
                    "executor": execs.get(b),
                } for b, v in views.items()
            },
            "jobs": [self.job_detail(j) for j in self.scheduler.jobs()],
            "running": sorted(self.running),
        }
        return web.json_response(body)

    async def ep_submit(self, request: web.Request) -> web.Response:
        if not self.auth_ok(request):
            return self._unauthorized()
        if not self.enabled:
            return web.json_response({"error": {"message": "testjobs disabled"}}, status=503)
        if self.kill_switch():
            return web.json_response({"error": {"message": "testjobs kill switch"}}, status=503)
        if len(self.scheduler.jobs()) >= self.cfg.max_jobs:
            return web.json_response({"error": {"message": "testjobs queue full"}}, status=429)
        try:
            payload = await request.json()
        except (ValueError, json.JSONDecodeError):
            return web.json_response({"error": {"message": "JSON invalido"}}, status=400)
        if not isinstance(payload, dict):
            return web.json_response({"error": {"message": "job deve ser um objeto"}}, status=400)
        try:
            spec = self.parse_job(payload)
        except JobRejected as exc:
            return web.json_response({"error": {"message": str(exc)}}, status=422)
        action = self.scheduler.submit(spec)
        if action.kind == "reject":
            status = 409 if action.reason == "duplicate" else 422
            return web.json_response({"error": {"message": action.reason}}, status=status)
        job = self.scheduler.get(spec.id)
        if job is not None:
            self._write_job_json(job)
        return web.json_response({"id": spec.id, "state": "queued", "board": spec.board,
                                  "budget_s": spec.max_wall_s}, status=202)

    async def ep_abort(self, request: web.Request) -> web.Response:
        if not self.auth_ok(request):
            return self._unauthorized()
        job_id = request.match_info.get("job_id", "")
        job = self.scheduler.get(job_id)
        if job is None:
            return web.json_response({"error": {"message": "job desconhecido"}}, status=404)
        actions = self.scheduler.cancel(job_id, reason="operator-abort")
        for action in actions:
            await self.execute(action)
        return web.json_response({"id": job_id, "state": job.state.value})

    # -- admissao de payload ----------------------------------------------
    def parse_job(self, payload: dict) -> JobSpec:
        unknown = set(payload) - _JOB_KEYS
        if unknown:
            raise JobRejected(f"chaves desconhecidas: {sorted(unknown)}")
        job_id = payload.get("id")
        if not isinstance(job_id, str) or not _ID_RE.match(job_id):
            raise JobRejected("id invalido (use [A-Za-z0-9._-], ate 64)")
        board = payload.get("board")
        if board not in self.cfg.boards:
            raise JobRejected(f"placa desconhecida: {board!r}")
        try:
            kind = Kind(payload.get("kind"))
        except ValueError:
            raise JobRejected(f"kind invalido: {payload.get('kind')!r}") from None
        try:
            claim = Claim(payload.get("claim", "gpu-kernel"))
        except ValueError:
            raise JobRejected(f"claim invalido: {payload.get('claim')!r}") from None
        budget = payload.get("budget_s")
        # D3: sem orcamento o job e recusado. budget_s vira o teto de wall do job.
        if not isinstance(budget, (int, float)) or isinstance(budget, bool) or budget <= 0:
            raise JobRejected("budget_s obrigatorio e > 0 (D3)")
        bcfg = self.cfg.boards[board]
        if bcfg.max_daily_s and budget > bcfg.max_daily_s:
            raise JobRejected(f"budget_s {budget} > teto diario da placa {bcfg.max_daily_s}")
        if bcfg.max_daily_s and self.budget.used_today(board) + budget > bcfg.max_daily_s:
            raise JobRejected("orcamento diario da placa esgotado")
        remote_root = bcfg.executor_job_root if bcfg.executor_url else ""

        def _cmd(key: str, remote: bool = False) -> tuple[str, ...]:
            raw = payload.get(key) or []
            if raw and not isinstance(raw, list):
                raise JobRejected(f"{key} deve ser lista de argv")
            if not raw:
                return ()
            if remote and remote_root:
                # job de GPU: os caminhos vivem no CT da placa, nao no job_root do pool
                return tuple(validate_remote_command(raw, remote_root))
            return tuple(validate_command(raw, str(self.job_root)))
        gpu_cmd = _cmd("gpu_cmd", remote=True)
        cpu_cmd = _cmd("cpu_cmd")
        resume_cmd = _cmd("resume_cmd", remote=bool(gpu_cmd))
        allow_cpu = bool(payload.get("allow_cpu", False))
        if gpu_cmd and not bcfg.allow_gpu_jobs:
            # D1 sem executor: o pool no control-host nao para/inicia engine de outro LXC. Admitir a
            # janela seria mentira (o job morreria com a placa em producao).
            raise JobRejected("job de GPU desabilitado nesta placa (sem executor remoto)")
        if not gpu_cmd and not (cpu_cmd and testjobs.cpu_allowed(kind, claim, allow_cpu)):
            raise JobRejected("sem caminho executavel (gpu_cmd ausente e CPU invalido para "
                              f"{kind.value}/{claim.value})")
        ttl = payload.get("hold_ttl_s")
        ttl = float(ttl) if isinstance(ttl, (int, float)) and ttl > 0 else float(budget) + 120.0
        needs = payload.get("needs_vram_mb", 0)
        if not isinstance(needs, int) or needs < 0:
            raise JobRejected("needs_vram_mb deve ser inteiro >= 0")
        min_idle = payload.get("min_idle_s")
        if min_idle is not None and (not isinstance(min_idle, (int, float)) or min_idle < 0):
            raise JobRejected("min_idle_s deve ser numero >= 0")
        priority = payload.get("priority", 0)
        if not isinstance(priority, int):
            raise JobRejected("priority deve ser inteiro")
        notes = payload.get("notes") or []
        if not isinstance(notes, list) or any(not isinstance(n, str) for n in notes):
            raise JobRejected("notes deve ser lista de strings")
        return JobSpec(
            id=job_id, kind=kind, board=board, claim=claim, gpu_cmd=gpu_cmd, cpu_cmd=cpu_cmd,
            resume_cmd=resume_cmd, needs_vram_mb=needs,
            preemptible=bool(payload.get("preemptible", True)),
            min_idle_s=float(min_idle) if min_idle is not None else None,
            hold_ttl_s=ttl, max_wall_s=float(budget), priority=priority, allow_cpu=allow_cpu,
            notes=tuple(notes))

    # -- fallback da producao ---------------------------------------------
    async def prod_gate(self, info, candidates: set[str]) -> tuple[set[str], web.Response | None]:
        """Chamado no caminho quente do chat ANTES do roteamento.

        Devolve (backends a excluir, resposta pronta). Nunca levanta: falha aqui = servir normal.
        """
        if not self.enabled or not self._started:
            return set(), None
        try:
            return await self._prod_gate(info, candidates)
        except Exception:
            log.exception("testjobs: prod_gate falhou; seguindo o caminho normal")
            return set(), None

    async def _prod_gate(self, info, candidates: set[str]) -> tuple[set[str], web.Response | None]:
        board_of = self._board_of_backend()
        held_boards = {board_of[n] for n in candidates if n in board_of
                       and self.scheduler.held(board_of[n]) is not None}
        if not held_boards:
            return set(), None
        if self.kill_switch():
            return set(), None
        signals = await self.signals()
        views = self.views(signals)
        exclude: set[str] = set()
        deadline = time.monotonic() + self.policy.queue_short_s
        for board in held_boards:
            while True:
                held = self.scheduler.held(board)
                if held is None:
                    break
                dec = decide_fallback(model=info.model, board=board, views=views,
                                      waited_s=0.0, policy=self.policy)
                self.metrics.fallback_event(info.model, dec.kind)
                if dec.kind == "serve_local":
                    break
                if dec.kind == "preempt":
                    await self.preempt_now(board, "prod-arrival")
                    break
                if dec.kind == "route_alternate":
                    # nunca escolhe placa sem o modelo; so tira a placa cedida do caminho
                    exclude.update(self.cfg.boards[board].backends)
                    break
                if dec.kind == "queue":
                    left = deadline - time.monotonic()
                    if left <= 0.02:
                        # fim da fila curta: o pedido nao espera mais sem resposta explicita
                        return set(), self._retry_response(dec, board)
                    await asyncio.sleep(min(max(0.02, dec.wait_s), left))
                    continue
                return set(), self._retry_response(dec, board)
        return exclude, None

    def _retry_response(self, dec, board: str) -> web.Response:
        retry = max(1.0, min(self.policy.retry_after_max_s, dec.retry_after_s or self.policy.retry_after_s))
        return web.json_response(
            {"error": {"message": f"pool: placa {board} em janela de teste; tente em {int(retry)}s",
                       "type": "testjob_window"}},
            status=503, headers={"Retry-After": str(int(retry))})


def _kill_group(pid: int, sig: int) -> None:
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            os.kill(pid, sig)
        except (ProcessLookupError, PermissionError, OSError):
            pass


def _nice() -> None:
    try:
        os.nice(19)
    except OSError:
        pass


def _systemd_run(cpu_weight: int) -> list[str]:
    """Wrapper opcional de cgroup (D6). Ausente/sem DBus => None (cai no nice)."""
    exe = "/usr/bin/systemd-run"
    if not os.path.exists(exe):
        return None
    return [exe, "--scope", "--quiet", "--collect", "-p", f"CPUWeight={int(cpu_weight)}", "--"]
