"""Escalonador de jobs de teste do pipeline (F1 ops, F2 A/B, F3 KLD) dentro do pool-proxy.

Desenho completo em ``ai_docs/reports/data-diag/t1761-escalonador-testes.md``. Este modulo e o
prototipo executavel: logica pura (sem I/O de rede, sem GPU) + um ledger de lease em arquivo, para
que a politica possa ser testada com engines falsas.

Contrato em tres frases
-----------------------
* o pool **decide** onde cada job de teste roda (GPU da placa, se a placa for cedida, ou CPU), e o
  job nunca roda em GPU sem ``hold`` visivel na fila do ``gpu-run`` (exclusividade preservada);
* com trafego de producao na placa, o job de GPU **cede**: drena, aborta o braco corrente e volta
  para a fila com ``--resume``; o pedido de producao nunca espera mais que ``queue_short_s`` sem
  uma resposta explicita;
* o que roda em CPU e uma decisao declarada por (tipo de fase, tipo de claim), nao um fallback
  silencioso: perf de GPU e KLD de kernel de GPU **nao** sao validos em CPU.

O que e valido em CPU (tabela ``VALIDITY``, com o porque)
---------------------------------------------------------
ALWAYS (CPU da a mesma resposta que o gate pede):
  * ``kind=ops`` qualquer claim: ``test-backend-ops`` compara cada op contra a referencia CPU; a
    parte de GPU fica para a janela, mas a cobertura de ops e a conformidade de serving (``/health``,
    ``/props``, ``/slots``, ``/tokenize``, logprobs, ``n>1``, tools, JSON-Schema, cancel) sao host-side.
  * ``kind=harness``/claim ``harness-smoke``: exercitar o harness/pipeline (matematica de razoes
    pareadas, KLD sintetico, hash de corpus, portoes) nao toca kernel.
  * claim ``host-path`` com ``allow_partial``: tokenizer, template, sampler, request-log, privacidade.

NEVER (CPU mede outra coisa e o numero nao transfere):
  * ``kind=ab`` com claim ``gpu-kernel``: TG/PP medem kernel CUDA/HIP; o binario de CPU nao tem
    repack Q4_K, GDN colthread, FA por tipo de KV nem MMA — o efeito medido no braco CPU seria do
    codigo host, nao do kernel, e o drift das duas placas (3-6%) nao se aplica a CPU (t1758 §3.3).
  * ``kind=kld`` com claim ``gpu-kernel``: a fidelidade que o gate F3 cobra e a do caminho quantizado
    que roda na placa; logits de CPU nao provam nada sobre Q4_K/GDN/FA (t1759 §4.3).
  * ``kind=canary``: canario e deploy com trafego real, nao janela de teste.

PARTIAL (so com ``allow_cpu=True`` explicito no job): KLD/host-path e ab/host-path — validos apenas
quando **os dois bracos** rodam em CPU e a afirmacao e sobre o caminho host.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Callable, Iterable, Mapping

__all__ = [
    "Kind", "Claim", "CpuClass", "cpu_validity", "cpu_allowed", "NEVER_REASONS",
    "JobSpec", "JobState", "Job", "Action",
    "BoardSignals", "BoardView", "Policy", "prod_demand", "admission_blockers",
    "Hold", "LeaseLedger", "TicketLedger", "Scheduler", "FallbackDecision", "decide_fallback",
    "JobMetrics",
]


# --------------------------------------------------------------------------- tipos
class Kind(str, Enum):
    OPS = "ops"          # F1 test-backend-ops + conformidade
    AB = "ab"            # F2 A/B frio intercalado
    KLD = "kld"          # F3 gate de fidelidade
    CANARY = "canary"    # F5 (deploy com trafego real: nunca e job de teste)
    HARNESS = "harness"  # selftest do proprio pipeline


class Claim(str, Enum):
    GPU_KERNEL = "gpu-kernel"    # o numero medido depende do kernel da placa
    HOST_PATH = "host-path"      # tokenizer/template/sampler/privacidade
    SERVING_API = "serving-api"  # contrato HTTP da engine
    HARNESS = "harness-smoke"    # nao toca engine
    TRAFFIC = "traffic"          # precisa de trafego real


class CpuClass(str, Enum):
    ALWAYS = "always"
    PARTIAL = "partial"   # so com allow_cpu explicito (os dois bracos em CPU)
    NEVER = "never"


#: porque cada par (kind, claim) e/ou nao e valido em CPU — vira justificativa no relatorio/gate.
NEVER_REASONS = {
    (Kind.AB, Claim.GPU_KERNEL): "TG/PP medem kernel HIP/CUDA (repack Q4_K, GDN, FA por tipo de KV, MMA) "
                                 "que nao existe no binario de CPU; o numero nao transfere.",
    (Kind.KLD, Claim.GPU_KERNEL): "a fidelidade do F3 e a do caminho quantizado da placa; logits de CPU nao "
                                  "dizem nada sobre Q4_K/GDN/FA (t1759 §4.3).",
    (Kind.CANARY, Claim.TRAFFIC): "canario e deploy com trafego real (F5), nao janela de teste.",
    (Kind.CANARY, Claim.GPU_KERNEL): "idem: canario segura a placa de forma continua e mede producao.",
}

_VALIDITY: dict[tuple[Kind, Claim], CpuClass] = {
    (Kind.OPS, Claim.GPU_KERNEL): CpuClass.ALWAYS,
    (Kind.OPS, Claim.SERVING_API): CpuClass.ALWAYS,
    (Kind.OPS, Claim.HOST_PATH): CpuClass.ALWAYS,
    (Kind.OPS, Claim.HARNESS): CpuClass.ALWAYS,
    (Kind.HARNESS, Claim.HARNESS): CpuClass.ALWAYS,
    (Kind.HARNESS, Claim.HOST_PATH): CpuClass.ALWAYS,
    (Kind.AB, Claim.HARNESS): CpuClass.ALWAYS,
    (Kind.AB, Claim.HOST_PATH): CpuClass.PARTIAL,
    (Kind.AB, Claim.GPU_KERNEL): CpuClass.NEVER,
    (Kind.AB, Claim.SERVING_API): CpuClass.PARTIAL,
    (Kind.KLD, Claim.GPU_KERNEL): CpuClass.NEVER,
    (Kind.KLD, Claim.HOST_PATH): CpuClass.PARTIAL,
    (Kind.KLD, Claim.SERVING_API): CpuClass.PARTIAL,
    (Kind.KLD, Claim.HARNESS): CpuClass.ALWAYS,
    (Kind.CANARY, Claim.TRAFFIC): CpuClass.NEVER,
    (Kind.CANARY, Claim.GPU_KERNEL): CpuClass.NEVER,
}


def cpu_validity(kind: Kind, claim: Claim) -> CpuClass:
    """Classe de validade em CPU. Desconhecido = NEVER (conservador: nunca inventa validez)."""
    return _VALIDITY.get((Kind(kind), Claim(claim)), CpuClass.NEVER)


def cpu_allowed(kind: Kind, claim: Claim, allow_partial: bool = False) -> bool:
    cls = cpu_validity(kind, claim)
    return cls is CpuClass.ALWAYS or (cls is CpuClass.PARTIAL and allow_partial)


# --------------------------------------------------------------------------- job
@dataclass(frozen=True)
class JobSpec:
    """Pedido de job de teste. ``gpu_cmd``/``cpu_cmd`` sao argv; ``resume_cmd`` e o argv com ``--resume``."""
    id: str
    kind: Kind
    board: str
    claim: Claim = Claim.GPU_KERNEL
    gpu_cmd: tuple[str, ...] = ()
    cpu_cmd: tuple[str, ...] = ()
    resume_cmd: tuple[str, ...] = ()
    needs_vram_mb: int = 0
    exclusive: bool = True          # a placa e cedida: engine de producao parada durante o job
    preemptible: bool = True        # cede para trafego de producao (drena + aborta braco + --resume)
    min_idle_s: float | None = None  # None = policy.min_idle_s
    hold_ttl_s: float = 1800.0
    max_wall_s: float = 5400.0
    priority: int = 0
    allow_cpu: bool = False         # aceita PARTIAL em CPU (os dois bracos em CPU, dito no relatorio)
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", Kind(self.kind))
        object.__setattr__(self, "claim", Claim(self.claim))
        object.__setattr__(self, "gpu_cmd", tuple(self.gpu_cmd))
        object.__setattr__(self, "cpu_cmd", tuple(self.cpu_cmd))
        object.__setattr__(self, "resume_cmd", tuple(self.resume_cmd))


class JobState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    ABORTED = "aborted"
    REJECTED = "rejected"


@dataclass
class Job:
    spec: JobSpec
    state: JobState = JobState.QUEUED
    mode: str = ""                 # "gpu" | "cpu" | ""
    submitted_at: float = 0.0
    started_at: float | None = None
    finished_at: float | None = None
    reason: str = ""
    attempts: int = 0
    preemptions: int = 0
    resumed: int = 0
    hold: "Hold | None" = None
    # t1767: ultimo lease concedido, preservado depois da liberacao — o portao `testjob-lease`
    # audita o fim do job e, sem isto, um job de GPU sempre aparecia com `hold: null`.
    hold_last: "Hold | None" = None
    arms_total: int = 0
    arms_done: int = 0
    run_accum: float = 0.0        # segundos de execucao ja consumidos antes de uma preempcao

    def __post_init__(self) -> None:
        self.state = JobState(self.state)

    @property
    def id(self) -> str:
        return self.spec.id

    @property
    def waiting(self) -> bool:
        return self.state is JobState.QUEUED

    def queued_s(self, now: float) -> float:
        return max(0.0, (self.started_at or now) - self.submitted_at)

    def running_s(self, now: float) -> float:
        t = self.finished_at or now
        if self.started_at is None:
            return self.run_accum
        return self.run_accum + max(0.0, t - self.started_at)

    def token(self) -> dict:
        return {
            "id": self.id, "kind": self.spec.kind.value, "board": self.spec.board,
            "state": self.state.value, "mode": self.mode, "reason": self.reason,
            "arms": f"{self.arms_done}/{self.arms_total}" if self.arms_total else "",
            "preemptions": self.preemptions, "resumed": self.resumed,
        }


@dataclass(frozen=True)
class Action:
    """O que o chamador (app.py) tem de executar. O escalonador ja mudou o estado interno."""
    kind: str            # admit_gpu | run_cpu | preempt | abort | release | hold | reject
    job: str
    reason: str = ""
    detail: Mapping[str, object] = field(default_factory=dict)


# --------------------------------------------------------------------------- sinais
@dataclass(frozen=True)
class BoardSignals:
    """Retrato dos sinais de admissao de uma placa (o que o pool ja tem + o que a engine expoe)."""
    board: str
    inflight: int = 0
    queued: int = 0
    slots: int = 1
    ttft_p95_s: float | None = None
    idle_s: float = 0.0
    vram_free_mb: int | None = None
    prefill35: bool = False      # janela do swap35/prefill35-ctl aberta
    handoff: bool = False        # handoff/handoff_busy em curso
    switching: bool = False      # ModeManager trocando modo
    contention: bool = False     # ContentionHandoff ativo (kill switch)
    unhealthy: bool = False
    engine_up: bool = True       # engine de producao da placa esta de pe agora
    models: tuple[str, ...] = ()  # modelos do MODO ATIVO desta placa (catalogo inteiro nao conta)

    def __post_init__(self) -> None:
        object.__setattr__(self, "models", tuple(self.models))


@dataclass(frozen=True)
class BoardView:
    signals: BoardSignals
    held: Job | None = None


def prod_demand(sig: BoardSignals) -> bool:
    """Trafego/atividade de producao que proibe (ou preempta) um job de GPU."""
    return bool(sig.inflight or sig.queued or sig.prefill35 or sig.handoff or sig.switching)


# --------------------------------------------------------------------------- politica
@dataclass(frozen=True)
class Policy:
    min_idle_s: float = 300.0          # placa ociosa (sem primeiro plano) por N min ⇒ janela
    ttft_p95_ceiling_s: float = 30.0   # TTFT p95 acima disto = placa sob carga mesmo "ociosa"
    cpu_min_idle_s: float = 15.0       # CPU rouba prefill: basta nao haver pedido em voo + este vao
    queue_short_s: float = 20.0        # fila curta de producao antes do 503
    retry_after_s: float = 15.0        # Retry-After default
    retry_after_max_s: float = 60.0
    drain_s: float = 20.0              # drenagem do job antes de matar (SIGTERM)
    kill_grace_s: float = 10.0         # SIGTERM -> SIGKILL
    settle_s: float = 10.0             # espera a engine de producao voltar antes de servir de novo
    # D1: a placa so e cedida com a engine de producao PARADA. False mantem o prototipo original
    # (testes de admissao passam `engine_up` default); producao liga em True.
    require_engine_stopped: bool = False
    # CPU nao precisa da engine de pe: o job roda no host do pool. Producao com janelas de GPU
    # de outros workers tinha o job de CPU preso em "unhealthy"; o que protege e nao haver
    # pedido em voo + o vao de cpu_min_idle_s.
    cpu_requires_healthy: bool = True


# --------------------------------------------------------------------------- lease
@dataclass(frozen=True)
class Hold:
    """Lease de janela de teste, visivel para a fila do ``gpu-run`` (arquivo JSON em ``holds_dir``)."""
    name: str
    board: str
    owner: str
    ttl_s: float
    acquired_at: float
    expires_at: float
    heartbeat_at: float
    pid: int = 0

    def to_json(self) -> str:
        return json.dumps({
            "name": self.name, "board": self.board, "owner": self.owner, "ttl_s": self.ttl_s,
            "acquired_at": self.acquired_at, "expires_at": self.expires_at,
            "heartbeat_at": self.heartbeat_at, "pid": self.pid,
        }, sort_keys=True)

    @classmethod
    def from_json(cls, raw: str | bytes) -> "Hold":
        d = json.loads(raw)
        return cls(name=d["name"], board=d["board"], owner=d.get("owner", ""),
                   ttl_s=float(d["ttl_s"]), acquired_at=float(d["acquired_at"]),
                   expires_at=float(d["expires_at"]), heartbeat_at=float(d["heartbeat_at"]),
                   pid=int(d.get("pid", 0)))


class LeaseLedger:
    """Ledger de leases em arquivo, um por placa: ``<holds_dir>/hold-<board>.json``.

    Modo portavel/offline (outras placas, testes, hosts sem ``/run/gpu-queue``): um JSON por placa
    com TTL e heartbeat, no mesmo contrato do ``prefill35-ctl``. Para valer em producao do jeito que
    o ``gpu-run`` esta hoje, ou o ``gpu-run`` passa a ignorar/obedecer ``hold-*.json`` (hoje ele
    trataria o JSON como ticket quebrado e o ``alive`` removeria o arquivo), ou se usa
    ``TicketLedger``, que escreve o formato nativo — recomendado, porque nao muda o ``gpu-run``.
    """

    def __init__(self, holds_dir: str | os.PathLike[str] = "/run/gpu-queue",
                 clock: Callable[[], float] = time.time) -> None:
        self.dir = Path(holds_dir)
        self.clock = clock

    def path(self, board: str) -> Path:
        return self.dir / f"hold-{board}.json"

    def read(self, board: str) -> Hold | None:
        try:
            raw = self.path(board).read_text(encoding="utf-8")
        except (OSError, ValueError):
            return None
        try:
            return Hold.from_json(raw)
        except (KeyError, TypeError, ValueError):
            return None

    def active(self, board: str, now: float | None = None) -> Hold | None:
        now = self.clock() if now is None else now
        hold = self.read(board)
        if hold is None or hold.expires_at <= now:
            return None
        return hold

    def acquire(self, name: str, board: str, owner: str, ttl_s: float,
                now: float | None = None, ticket_busy: bool = False,
                pid: int | None = None) -> Hold | None:
        """Pega a janela. ``ticket_busy=True`` (ticket alheio na frente na fila do gpu-run) recusa:
        a fila e do gpu-run, o pool nunca fura a ordem."""
        now = self.clock() if now is None else now
        if ticket_busy:
            return None
        cur = self.active(board, now)
        if cur is not None and cur.name != name:
            return None
        hold = Hold(name=name, board=board, owner=owner, ttl_s=float(ttl_s), acquired_at=now,
                    expires_at=now + float(ttl_s), heartbeat_at=now,
                    pid=os.getpid() if pid is None else pid)
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path(board).with_name(f".hold-{board}.{os.getpid()}.tmp")
        tmp.write_text(hold.to_json(), encoding="utf-8")
        os.replace(tmp, self.path(board))
        return hold

    def renew(self, name: str, board: str, now: float | None = None, ttl_s: float | None = None) -> Hold | None:
        now = self.clock() if now is None else now
        cur = self.active(board, now)
        if cur is None or cur.name != name:
            return None
        ttl = float(cur.ttl_s if ttl_s is None else ttl_s)
        hold = replace(cur, ttl_s=ttl, heartbeat_at=now, expires_at=now + ttl)
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path(board).with_name(f".hold-{board}.{os.getpid()}.tmp")
        tmp.write_text(hold.to_json(), encoding="utf-8")
        os.replace(tmp, self.path(board))
        return hold

    def release(self, board: str, name: str | None = None) -> bool:
        cur = self.read(board)
        if cur is None:
            return False
        if name is not None and cur.name != name:
            return False
        try:
            self.path(board).unlink()
        except OSError:
            return False
        return True

    def sweep(self, now: float | None = None) -> list[str]:
        """Remove holds expirados e devolve as placas liberadas (chamado no tick)."""
        now = self.clock() if now is None else now
        out: list[str] = []
        if not self.dir.is_dir():
            return out
        for p in sorted(self.dir.glob("hold-*.json")):
            board = p.stem[len("hold-"):]
            hold = self.read(board)
            if hold is None or hold.expires_at <= now:
                try:
                    p.unlink()
                except OSError:
                    continue
                out.append(board)
        return out


class TicketLedger:
    """Lease no formato **nativo** do ``gpu-run``: um ticket em ``<queue_dir>/<ms>-<nome>``.

    Nao inventa formato novo: ``gpu-run`` ja lista o diretorio, respeita a ordem FIFO e descarta
    ticket de pid morto (``alive "$pid"``). Entao um ticket vivo do pool e, por construcao, uma
    janela que a fila enxerga — sem mudar uma linha do ``gpu-run`` — e o TTL nao fica orfao: se o
    pool morre, o pid morre com ele e a fila libera a placa no proximo ciclo. O ``expires_at`` do
    ``Hold`` continua sendo a verdade do pool (heartbeat/``max_wall``), nao do arquivo.
    """

    def __init__(self, queue_dir: str | os.PathLike[str] = "/run/gpu-queue",
                 clock: Callable[[], float] = time.time,
                 alive: Callable[[int], bool] | None = None,
                 pid: int | None = None) -> None:
        self.dir = Path(queue_dir)
        self.clock = clock
        self._alive = alive or self._pid_alive
        self.pid = os.getpid() if pid is None else int(pid)
        self._state: dict[str, Hold] = {}

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False
        return True

    def tickets(self) -> list[dict]:
        out: list[dict] = []
        if not self.dir.is_dir():
            return out
        for p in sorted(self.dir.iterdir()):
            if not p.is_file():
                continue
            try:
                line = p.read_text(encoding="utf-8", errors="replace").split("\n", 1)[0]
                pid_s, since_s, state, *cmd = line.split("|")
                pid = int(pid_s)
            except (OSError, ValueError):
                continue          # nao e ticket (hold-*.json, lixo): o gpu-run tambem ignora
            out.append({"id": p.name, "pid": pid, "since": int(since_s),
                        "state": state, "cmd": "|".join(cmd), "path": p})
        return out

    def path(self, board: str) -> Path | None:
        for t in self.tickets():
            if f"board={board}" in t["cmd"] and t["pid"] == self.pid:
                return t["path"]
        return None

    def read(self, board: str) -> Hold | None:
        return self._state.get(board)

    def active(self, board: str, now: float | None = None) -> Hold | None:
        now = self.clock() if now is None else now
        hold = self._state.get(board)
        if hold is None or hold.expires_at <= now or not self.path(board):
            return None
        return hold

    def acquire(self, name: str, board: str, owner: str, ttl_s: float,
                now: float | None = None, ticket_busy: bool = False,
                pid: int | None = None) -> Hold | None:
        now = self.clock() if now is None else now
        if ticket_busy:
            return None
        for t in self.tickets():
            if t["pid"] == self.pid and f"board={board}" in t["cmd"]:
                continue               # minha propria janela nesta placa
            if self._alive(t["pid"]):
                return None            # ticket (ou janela) alheia viva na frente: fila do gpu-run manda
        cur = self.active(board, now)
        if cur is not None and cur.name != name:
            return None
        self.dir.mkdir(parents=True, exist_ok=True)
        hold = Hold(name=name, board=board, owner=owner, ttl_s=float(ttl_s), acquired_at=now,
                    expires_at=now + float(ttl_s), heartbeat_at=now,
                    pid=self.pid if pid is None else int(pid))
        fname = f"{int(now * 1000)}-{name}"
        tmp = self.dir / f".{fname}.tmp"
        tmp.write_text(f"{hold.pid}|{int(now)}|hold|pool-proxy testjob board={board} job={name}\n",
                       encoding="utf-8")
        os.replace(tmp, self.dir / fname)
        self._state[board] = hold
        return hold

    def renew(self, name: str, board: str, now: float | None = None,
              ttl_s: float | None = None) -> Hold | None:
        now = self.clock() if now is None else now
        cur = self._state.get(board)
        if cur is None or cur.name != name or not self.path(board):
            return None
        ttl = float(cur.ttl_s if ttl_s is None else ttl_s)
        hold = replace(cur, ttl_s=ttl, heartbeat_at=now, expires_at=now + ttl)
        self._state[board] = hold
        return hold

    def release(self, board: str, name: str | None = None) -> bool:
        cur = self._state.get(board)
        if cur is None or (name is not None and cur.name != name):
            return False
        p = self.path(board)
        self._state.pop(board, None)
        if p is None:
            return False
        try:
            p.unlink()
        except OSError:
            return False
        return True

    def sweep(self, now: float | None = None) -> list[str]:
        """Remove ticket de pid morto (o que o proprio gpu-run faz) e holds vencidos do pool."""
        now = self.clock() if now is None else now
        out: list[str] = []
        for t in self.tickets():
            if t["pid"] == self.pid:
                continue          # minha janela: quem manda nela e o TTL do pool, nao o pid
            if not self._alive(t["pid"]):
                try:
                    t["path"].unlink()
                except OSError:
                    continue
                out.append(t["cmd"] or t["id"])
        for board, hold in list(self._state.items()):
            if hold.expires_at <= now or not self.path(board):
                self.release(board)
                out.append(board)
        return out


# --------------------------------------------------------------------------- metricas
class JobMetrics:
    """Contadores Prometheus do escalonador; ``render()`` e anexado ao ``/metrics`` do pool."""

    def __init__(self) -> None:
        self.jobs: dict[tuple[str, str, str, str], int] = {}
        self.queue_sum: dict[str, float] = {}
        self.queue_n: dict[str, int] = {}
        self.run_sum: dict[str, float] = {}
        self.run_n: dict[str, int] = {}
        self.preempt: dict[tuple[str, str], int] = {}
        self.fallback: dict[tuple[str, str], int] = {}
        self.lease: dict[tuple[str, str], int] = {}
        self.holds: dict[str, int] = {}
        self.ticks: int = 0

    @staticmethod
    def _inc(d: dict, key, n: int = 1) -> None:
        d[key] = d.get(key, 0) + n

    def job(self, board: str, kind: str, mode: str, result: str,
            queued_s: float | None = None, run_s: float | None = None) -> None:
        self._inc(self.jobs, (board, kind, mode or "-", result))
        if queued_s is not None:
            self._inc(self.queue_sum, board, queued_s)
            self._inc(self.queue_n, board)
        if run_s is not None:
            self._inc(self.run_sum, board, run_s)
            self._inc(self.run_n, board)

    def preemption(self, board: str, reason: str, n: int = 1) -> None:
        self._inc(self.preempt, (board, reason), n)

    def fallback_event(self, model: str, decision: str, n: int = 1) -> None:
        self._inc(self.fallback, (model, decision), n)

    def lease_event(self, board: str, result: str, n: int = 1) -> None:
        self._inc(self.lease, (board, result), n)

    def set_holds(self, board: str, value: int) -> None:
        self.holds[board] = int(value)

    def tick(self) -> None:
        self.ticks += 1

    def render(self) -> str:
        o: list[str] = ["# TYPE pool_testjob_total counter"]
        for (b, k, m, r), v in sorted(self.jobs.items()):
            o.append(f'pool_testjob_total{{board="{b}",kind="{k}",mode="{m}",result="{r}"}} {v}')
        o.append("# TYPE pool_testjob_queue_seconds summary")
        for b in sorted(self.queue_n):
            o.append(f'pool_testjob_queue_seconds_sum{{board="{b}"}} {self.queue_sum.get(b, 0.0):.3f}')
            o.append(f'pool_testjob_queue_seconds_count{{board="{b}"}} {self.queue_n[b]}')
        o.append("# TYPE pool_testjob_run_seconds summary")
        for b in sorted(self.run_n):
            o.append(f'pool_testjob_run_seconds_sum{{board="{b}"}} {self.run_sum.get(b, 0.0):.3f}')
            o.append(f'pool_testjob_run_seconds_count{{board="{b}"}} {self.run_n[b]}')
        o.append("# TYPE pool_testjob_preemptions_total counter")
        for (b, r), v in sorted(self.preempt.items()):
            o.append(f'pool_testjob_preemptions_total{{board="{b}",reason="{r}"}} {v}')
        o.append("# TYPE pool_testjob_fallback_total counter")
        for (m, d), v in sorted(self.fallback.items()):
            o.append(f'pool_testjob_fallback_total{{model="{m}",decision="{d}"}} {v}')
        o.append("# TYPE pool_testjob_lease_total counter")
        for (b, r), v in sorted(self.lease.items()):
            o.append(f'pool_testjob_lease_total{{board="{b}",result="{r}"}} {v}')
        o.append("# TYPE pool_testjob_holds gauge")
        for b, v in sorted(self.holds.items()):
            o.append(f'pool_testjob_holds{{board="{b}"}} {v}')
        o.append("# TYPE pool_testjob_ticks_total counter")
        o.append(f"pool_testjob_ticks_total {self.ticks}")
        return "\n".join(o) + "\n"


# --------------------------------------------------------------------------- admissao
def admission_blockers(spec: JobSpec, sig: BoardSignals, policy: Policy) -> list[str]:
    """Motivos que proibem abrir a janela de GPU agora (vazio = pode)."""
    why: list[str] = []
    if sig.unhealthy:
        why.append("unhealthy")
    if policy.require_engine_stopped and sig.engine_up:
        why.append("engine-up")
    if sig.inflight > 0:
        why.append("prod-inflight")
    if sig.queued > 0:
        why.append("prod-queue")
    if sig.prefill35:
        why.append("prefill35-window")
    if sig.handoff:
        why.append("handoff")
    if sig.switching:
        why.append("mode-switch")
    if sig.contention:
        why.append("contention")
    need_idle = policy.min_idle_s if spec.min_idle_s is None else spec.min_idle_s
    if sig.idle_s < need_idle:
        why.append("idle-too-short")
    if sig.ttft_p95_s is not None and sig.ttft_p95_s > policy.ttft_p95_ceiling_s:
        why.append("ttft-p95")
    if spec.needs_vram_mb and sig.vram_free_mb is not None and sig.vram_free_mb < spec.needs_vram_mb:
        why.append("vram")
    return why


def cpu_blockers(sig: BoardSignals, policy: Policy) -> list[str]:
    """CPU e muito menos intrusivo: basta nao haver pedido em voo e um vao curto."""
    why: list[str] = []
    if policy.cpu_requires_healthy and sig.unhealthy:
        why.append("unhealthy")
    if sig.inflight > 0 or sig.queued > 0:
        why.append("prod-inflight")
    elif sig.idle_s < policy.cpu_min_idle_s:
        why.append("cpu-idle-too-short")
    return why


# --------------------------------------------------------------------------- escalonador
class Scheduler:
    """Fila de jobs de teste + admissao por placa + preempcao. Nao executa nada: devolve ``Action``."""

    def __init__(self, policy: Policy | None = None, ledger: LeaseLedger | None = None,
                 metrics: JobMetrics | None = None,
                 clock: Callable[[], float] = time.time) -> None:
        self.policy = policy or Policy()
        self.ledger = ledger or LeaseLedger(clock=clock)
        self.metrics = metrics or JobMetrics()
        self.clock = clock
        self._jobs: dict[str, Job] = {}

    # -- consulta ----------------------------------------------------------
    def jobs(self) -> list[Job]:
        return sorted(self._jobs.values(), key=lambda j: (j.submitted_at, j.id))

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def running(self, board: str | None = None) -> list[Job]:
        out = [j for j in self._jobs.values() if j.state is JobState.RUNNING]
        return [j for j in out if board is None or j.spec.board == board]

    def held(self, board: str) -> Job | None:
        run = self.running(board)
        return run[0] if run else None

    def snapshot(self) -> dict:
        return {"jobs": [j.token() for j in self.jobs()],
                "running": {b: j.id for b in {j.spec.board for j in self._jobs.values()}
                            for j in self.running(b)}}

    # -- entrada -----------------------------------------------------------
    def submit(self, spec: JobSpec, now: float | None = None) -> Action:
        now = self._now(now)
        if spec.id in self._jobs:
            return Action("reject", spec.id, "duplicate")
        if not spec.gpu_cmd and not (spec.cpu_cmd and cpu_allowed(spec.kind, spec.claim, spec.allow_cpu)):
            job = Job(spec=spec, state=JobState.REJECTED, submitted_at=now, finished_at=now,
                      reason="sem-caminho-executavel")
            self._jobs[spec.id] = job
            self.metrics.job(spec.board, spec.kind.value, "", "rejected")
            return Action("reject", spec.id, "sem-caminho-executavel")
        self._jobs[spec.id] = Job(spec=spec, state=JobState.QUEUED, submitted_at=now)
        return Action("hold", spec.id, "queued")

    # -- ciclo -------------------------------------------------------------
    def tick(self, now: float | None = None, signals: Mapping[str, BoardSignals] | None = None,
             ticket_busy: Mapping[str, bool] | None = None) -> list[Action]:
        now = self._now(now)
        signals = dict(signals or {})
        ticket_busy = dict(ticket_busy or {})
        acts: list[Action] = []
        acts += self._supervise(now, signals)
        acts += self._admit(now, signals, ticket_busy)
        acts += self._heartbeat(now)
        for board in self.ledger.sweep(now):
            self.metrics.lease_event(board, "expired")
        for board in signals:
            self.metrics.set_holds(board, 1 if self.ledger.active(board, now) else 0)
        return acts

    def _now(self, now: float | None) -> float:
        return self.clock() if now is None else now

    def _supervise(self, now: float, signals: Mapping[str, BoardSignals]) -> list[Action]:
        acts: list[Action] = []
        for job in list(self._jobs.values()):
            if job.state is not JobState.RUNNING:
                continue
            if job.spec.max_wall_s and job.started_at is not None \
                    and now - job.started_at >= job.spec.max_wall_s:
                acts += self._abort(job, now, "max-wall")
                continue
            if job.mode == "cpu":
                sig = signals.get(job.spec.board)
                if sig is not None and prod_demand(sig) and job.spec.preemptible:
                    acts += self._preempt(job, now, "prod-arrival", sig)
                continue
            if job.mode == "gpu":
                if job.hold is None or job.hold.expires_at <= now:
                    acts += self._abort(job, now, "lease-expired")
                    continue
                sig = signals.get(job.spec.board)
                if sig is not None and prod_demand(sig):
                    if job.spec.preemptible:
                        acts += self._preempt(job, now, "prod-arrival", sig)
                    else:
                        # nao cede: a producao vai pela escada de fallback (decide_fallback)
                        self.metrics.fallback_event(job.spec.board, "held-non-preemptible")
        return acts

    def _admit(self, now: float, signals: Mapping[str, BoardSignals],
               ticket_busy: Mapping[str, bool]) -> list[Action]:
        acts: list[Action] = []
        busy = {j.spec.board for j in self.running()}
        queue = sorted((j for j in self._jobs.values() if j.state is JobState.QUEUED),
                       key=lambda j: (-j.spec.priority, j.submitted_at, j.id))
        for job in queue:
            spec = job.spec
            sig = signals.get(spec.board)
            if sig is None:
                continue
            if spec.board in busy:
                continue
            gpu_why = admission_blockers(spec, sig, self.policy)
            waited = now - job.submitted_at
            if not gpu_why and spec.gpu_cmd:
                hold = self.ledger.acquire(spec.id, spec.board, owner=f"pool-proxy:{job.id}",
                                          ttl_s=spec.hold_ttl_s, now=now,
                                          ticket_busy=bool(ticket_busy.get(spec.board)))
                if hold is None:
                    why = "gpu-queue-busy" if ticket_busy.get(spec.board) else "lease-refused"
                    self.metrics.lease_event(spec.board, why)
                    gpu_why = [why]
                else:
                    self.metrics.lease_event(spec.board, "acquired")
                    job.state = JobState.RUNNING
                    job.mode = "gpu"
                    job.started_at = now
                    job.attempts += 1
                    job.hold = hold
                    busy.add(spec.board)
                    cmd = spec.resume_cmd if (job.resumed and spec.resume_cmd) else spec.gpu_cmd
                    acts.append(Action("admit_gpu", job.id,
                                       "resume" if job.resumed else "idle-window",
                                       {"cmd": cmd, "hold": hold, "resume": bool(job.resumed),
                                        "drain_s": self.policy.drain_s,
                                        "verify_arm_again": bool(job.resumed)}))
                    continue
            # CPU: so vale (kind, claim) declarado valido em CPU; perf de GPU e KLD de kernel nao valem
            if not cpu_allowed(spec.kind, spec.claim, spec.allow_cpu) or not spec.cpu_cmd:
                if gpu_why:
                    acts.append(Action("hold", job.id, gpu_why[0], {"gpu_blockers": gpu_why,
                                                                    "cpu": "invalid"}))
                continue
            cpu_why = cpu_blockers(sig, self.policy)
            if cpu_why:
                acts.append(Action("hold", job.id, cpu_why[0], {"gpu_blockers": gpu_why}))
                continue
            job.state = JobState.RUNNING
            job.mode = "cpu"
            job.started_at = now
            job.attempts += 1
            # preempcao de CPU volta para a fila: o resume tambem vale no braco de CPU
            cmd = spec.resume_cmd if (job.resumed and spec.resume_cmd) else spec.cpu_cmd
            acts.append(Action("run_cpu", job.id, "resume" if job.resumed else "cpu-valid",
                               {"cmd": cmd, "gpu_blockers": gpu_why,
                                "waited_s": waited, "resume": bool(job.resumed),
                                "verify_arm_again": bool(job.resumed)}))
        return acts

    def _heartbeat(self, now: float) -> list[Action]:
        acts: list[Action] = []
        for job in self.running():
            hold = job.hold
            if job.mode != "gpu" or hold is None:
                continue
            if hold.expires_at - now <= hold.ttl_s / 3.0:
                renewed = self.ledger.renew(job.id, job.spec.board, now=now, ttl_s=hold.ttl_s)
                if renewed is None:
                    acts += self._abort(job, now, "lease-lost")
                    continue
                job.hold = renewed
                self.metrics.lease_event(job.spec.board, "renewed")
        return acts

    # -- transicoes --------------------------------------------------------
    def _release_hold(self, job: Job) -> None:
        if job.hold is not None:
            job.hold_last = job.hold
            self.ledger.release(job.spec.board, job.id)
            job.hold = None

    def _preempt(self, job: Job, now: float, reason: str, sig: BoardSignals | None = None) -> list[Action]:
        prev_mode = job.mode
        job.run_accum = job.running_s(now)
        self._release_hold(job)
        job.preemptions += 1
        self.metrics.preemption(job.spec.board, reason)
        resumable = bool(job.spec.resume_cmd)
        requeue = resumable or prev_mode == "cpu"
        detail = {
            "drain_s": self.policy.drain_s, "kill_grace_s": self.policy.kill_grace_s,
            "resume_cmd": job.spec.resume_cmd, "resumable": resumable,
            "abort_arm": True, "verify_arm_again": True, "arm_partial": True,
            "mode": prev_mode, "prod_inflight": (sig.inflight if sig else 0),
        }
        if requeue:
            job.state = JobState.QUEUED
            job.resumed += 1
            job.reason = reason
            job.started_at = None
            job.mode = ""
            return [Action("preempt", job.id, reason, detail)]
        job.state = JobState.ABORTED
        job.reason = reason
        job.finished_at = now
        self.metrics.job(job.spec.board, job.spec.kind.value, "gpu", reason,
                         queued_s=job.queued_s(now), run_s=job.running_s(now))
        return [Action("preempt", job.id, reason, {**detail, "resumable": False})]

    def _abort(self, job: Job, now: float, reason: str) -> list[Action]:
        self._release_hold(job)
        job.state = JobState.ABORTED
        job.reason = reason
        job.finished_at = now
        self.metrics.job(job.spec.board, job.spec.kind.value, job.mode or "-", reason,
                         queued_s=job.queued_s(now), run_s=job.running_s(now))
        self.metrics.lease_event(job.spec.board, reason)
        return [Action("abort", job.id, reason,
                       {"drain_s": 0.0 if reason != "max-wall" else self.policy.drain_s,
                        "kill_grace_s": self.policy.kill_grace_s, "resume_cmd": job.spec.resume_cmd})]

    def finish(self, job_id: str, now: float | None = None, result: str = "ok",
               reason: str = "") -> list[Action]:
        """O runner avisa o fim do job. ``result='interrupted'`` devolve o job a fila (resumivel)."""
        now = self._now(now)
        job = self._jobs.get(job_id)
        if job is None or job.state is not JobState.RUNNING:
            return []
        if result == "interrupted":
            return self._preempt(job, now, reason or "interrupted")
        self._release_hold(job)
        job.state = JobState.DONE if result == "ok" else JobState.FAILED
        job.reason = reason
        job.finished_at = now
        self.metrics.job(job.spec.board, job.spec.kind.value, job.mode or "-",
                         job.state.value if result == "ok" else (reason or "failed"),
                         queued_s=job.queued_s(now), run_s=job.running_s(now))
        return [Action("release", job.id, job.state.value)]

    def cancel(self, job_id: str, now: float | None = None, reason: str = "operator-abort") -> list[Action]:
        """Cancelamento explicito (operador/kill switch): running -> ABORTED, queued -> REJECTED."""
        job = self._jobs.get(job_id)
        if job is None:
            return []
        now = self._now(now)
        if job.state is JobState.RUNNING:
            self._release_hold(job)
            job.state = JobState.ABORTED
            job.reason = reason
            job.finished_at = now
            self.metrics.job(job.spec.board, job.spec.kind.value, job.mode or "-", reason,
                             queued_s=job.queued_s(now), run_s=job.running_s(now))
            return [Action("abort", job.id, reason,
                           {"drain_s": self.policy.drain_s, "kill_grace_s": self.policy.kill_grace_s,
                            "resume_cmd": job.spec.resume_cmd})]
        if job.state is JobState.QUEUED:
            job.state = JobState.REJECTED
            job.reason = reason
            job.finished_at = now
            self.metrics.job(job.spec.board, job.spec.kind.value, "", reason)
            return [Action("release", job.id, reason)]
        return []

    def progress(self, job_id: str, arms_done: int | None = None,
                 arms_total: int | None = None) -> None:
        """O runner reporta progresso de bracos (F2) para o resume saber onde parou."""
        job = self._jobs.get(job_id)
        if job is None:
            return
        if arms_done is not None:
            job.arms_done = int(arms_done)
        if arms_total is not None:
            job.arms_total = int(arms_total)


# --------------------------------------------------------------------------- fallback
@dataclass(frozen=True)
class FallbackDecision:
    kind: str                     # serve_local | preempt | route_alternate | queue | retry_after
    detail: Mapping[str, object] = field(default_factory=dict)

    @property
    def retry_after_s(self) -> float:
        return float(self.detail.get("retry_after_s", 0.0))

    @property
    def wait_s(self) -> float:
        return float(self.detail.get("wait_s", self.detail.get("retry_after_s", 0.0)))


def decide_fallback(*, model: str, board: str, views: Mapping[str, BoardView],
                    waited_s: float = 0.0, now: float | None = None,
                    policy: Policy | None = None) -> FallbackDecision:
    """Escada de fallback de um pedido de producao que chega na placa cedida a um job de teste.

    Ordem: (1) sem job na placa, serve local; (2) job preemptivel, cede (drena e aborta o braco);
    (3) outra placa serve o mesmo modelo, roteia para ela; (4) fila curta (``queue_short_s``);
    (5) 503 com ``Retry-After`` limitado.

    Duas regras que nao se negociam: nunca escolhe placa que nao serve o modelo **no modo ativo**
    (``sig.models``), porque o fallback nao pode forcar troca de modo — a mesma regra que a janela do
    35B impoe ao ``ModeManager`` (``block_switch``); e nunca deixa o pedido esperar mais que
    ``queue_short_s`` sem uma resposta explicita (fila declarada ou 503 com ``Retry-After``).
    """
    policy = policy or Policy()
    now = time.time() if now is None else now
    view = views.get(board)
    held = view.held if view is not None else None
    if held is None:
        return FallbackDecision("serve_local", {"board": board})
    if held.spec.preemptible:
        return FallbackDecision("preempt", {"board": board, "job": held.id,
                                            "drain_s": policy.drain_s,
                                            "settle_s": policy.settle_s})
    for name, alt in views.items():
        if name == board or alt.held is not None:
            continue
        sig = alt.signals
        if sig.unhealthy or model not in sig.models:
            continue
        if sig.prefill35 or sig.switching:
            continue
        return FallbackDecision("route_alternate", {"from": board, "to": name, "model": model})
    if waited_s < policy.queue_short_s:
        return FallbackDecision("queue", {"board": board, "job": held.id,
                                          "wait_s": policy.queue_short_s - waited_s})
    retry_after = policy.retry_after_s
    if held.hold is not None:
        retry_after = min(policy.retry_after_max_s, max(policy.retry_after_s, held.hold.expires_at - now))
    return FallbackDecision("retry_after", {"board": board, "job": held.id,
                                            "retry_after_s": min(policy.retry_after_max_s, retry_after)})
