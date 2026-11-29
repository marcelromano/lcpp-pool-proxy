"""Fiacao do executor de GPU co-localizado no pool (t1767).

O executor de verdade fica no mi50-host/221; aqui ele e um servico aiohttp em processo que reproduz o
contrato (`/health`, `/v1/jobs`, log, abort). Nada toca rede externa nem `/opt`: o que se prova e
que o pool (a) so admite job de GPU com executor de pe e fila do `gpu-run` livre, (b) manda o
comando/budget/resume certos, (c) streama o log, (d) preempta pelo executor e retoma com
`--resume`, (e) nunca deixa job pendurado quando o executor some.
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp import web
from conftest import Fake

from pool_proxy import config as cfgmod
from pool_proxy import testjobs as tj
from pool_proxy.metrics import Metrics
from pool_proxy.testjobs_runtime import (JobRejected, TestJobsRuntime, validate_remote_command)

TOKEN = "chave-de-testjob-do-pool"
REMOTE_ROOT = "/var/lib/gpu-executor/jobs"


# --------------------------------------------------------------------------- executor falso
class FakeExecutor:
    """Executor de mentira: mesmos endpoints/estados do servico real (sem gpu-run)."""

    def __init__(self, board="mi50", *, finish_after=0.0, reject=None, queue=0,
                 job_root=REMOTE_ROOT):
        self.board, self.finish_after, self.reject = board, finish_after, reject
        self.queue = queue
        self.job_root = job_root
        self.jobs: dict[str, dict] = {}
        self.submits: list[dict] = []
        self.aborts: list[tuple[str, str]] = []
        self.health_calls = 0
        self.runner = None
        self.url = ""

    async def start(self):
        app = web.Application()
        app.router.add_get("/health", self._health)
        app.router.add_get("/v1/jobs/{job_id}", self._status)
        app.router.add_get("/v1/jobs/{job_id}/log", self._log)
        app.router.add_post("/v1/jobs", self._submit)
        app.router.add_post("/v1/jobs/{job_id}/abort", self._abort)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        return self

    async def stop(self):
        await self.runner.cleanup()

    def _auth(self, request):
        return request.headers.get("x-pool-test-token") == TOKEN

    async def _health(self, request):
        self.health_calls += 1
        return web.json_response({"ok": True, "service": "gpu-executor", "version": "t1767",
                                  "board": self.board, "kill_switch": False,
                                  "queue": self.queue, "jobs_active": 0, "running": None})

    async def _submit(self, request):
        if not self._auth(request):
            return web.json_response({"error": {"message": "unauthorized"}}, status=401)
        payload = await request.json()
        self.submits.append(payload)
        if self.reject:
            return web.json_response({"error": {"message": self.reject}}, status=422)
        if payload["id"] in self.jobs and self.jobs[payload["id"]]["state"] not in (
                "done", "failed", "aborted"):
            return web.json_response({"error": {"message": "duplicate"}}, status=409)
        self.jobs[payload["id"]] = {"id": payload["id"], "state": "running", "rc": None,
                                    "reason": "", "phase": "running",
                                    "started": time.monotonic(),
                                    "budget_s": payload["budget_s"],
                                    "cmd": payload["cmd"], "log": "linha 1\nlinha 2\n"}
        return web.json_response({"id": payload["id"], "state": "queued"}, status=202)

    async def _status(self, request):
        if not self._auth(request):
            return web.json_response({"error": {"message": "unauthorized"}}, status=401)
        job = self.jobs.get(request.match_info["job_id"])
        if job is None:
            return web.json_response({"error": {"message": "job desconhecido"}}, status=404)
        if job["state"] == "running" and self.finish_after >= 0 and \
                time.monotonic() - job["started"] >= self.finish_after:
            job["state"], job["rc"], job["reason"] = "done", 0, "ok"
        return web.json_response({
            "id": job["id"], "state": job["state"], "phase": job["phase"], "rc": job["rc"],
            "reason": job["reason"], "budget_s": job["budget_s"], "queue_pos": 1,
            "elapsed_s": round(time.monotonic() - job["started"], 1),
            "gate": {"exit_ok": job["state"] == "done", "via": "gpu-run",
                     "budget_s": job["budget_s"], "resumed": False},
        })

    async def _log(self, request):
        if not self._auth(request):
            return web.json_response({"error": {"message": "unauthorized"}}, status=401)
        job = self.jobs.get(request.match_info["job_id"])
        if job is None:
            return web.json_response({"error": {"message": "job desconhecido"}}, status=404)
        off = int(request.query.get("offset", 0))
        data = job["log"][off:]
        resp = web.Response(text=data, content_type="text/plain")
        resp.headers["X-Log-Next-Offset"] = str(off + len(data))
        return resp

    async def _abort(self, request):
        if not self._auth(request):
            return web.json_response({"error": {"message": "unauthorized"}}, status=401)
        job = self.jobs.get(request.match_info["job_id"])
        if job is None:
            return web.json_response({"error": {"message": "job desconhecido"}}, status=404)
        body = await request.json()
        job["state"], job["rc"], job["reason"] = "aborted", -15, body.get("reason", "")
        self.aborts.append((job["id"], body.get("reason", "")))
        return web.json_response({"id": job["id"], "state": "aborted"}, status=202)


# --------------------------------------------------------------------------- harness
def _state(name: str, *, healthy: bool = True, inflight: int = 0, idle_since: float = 0.0,
           np: int = 1, models=()):
    return SimpleNamespace(
        cfg=SimpleNamespace(name=name, np=np, models=list(models)), healthy=healthy,
        inflight=inflight, queued=0, idle_since=idle_since,
        modes=SimpleNamespace(mode="m", modes={"m": ["qwen3.6-35b"]}, switching=None),
        handoff_busy=False, operation_blocked=False)


class FakeApp:
    def __init__(self, states, **kw):
        self.pool = SimpleNamespace(states={s.cfg.name: s for s in states})
        self.metrics = kw.get("metrics") or Metrics()
        self.contention = SimpleNamespace(enabled=lambda: kw.get("contention", False))
        self.swap35 = SimpleNamespace(active=kw.get("prefill35", False))


def _cfg(tmp_path: Path, *, boards=None, policy=None, **extra) -> cfgmod.TestJobsCfg:
    raw = {
        "enabled": True, "token_env": "TJ_TOKEN", "header": "x-pool-test-token",
        "disable_file": str(tmp_path / "testjobs.disable"),
        "job_root": str(tmp_path / "jobs"),
        "policy": {"min_idle_s": 300, "cpu_min_idle_s": 0, "tick_s": 0.05,
                   "queue_short_s": 0.2, "drain_s": 2, "kill_grace_s": 2,
                   "require_engine_stopped": True, **(policy or {})},
        "boards": boards or {
            "mi50": {"backends": ["mi50-router"], "holds": "file",
                     "holds_dir": str(tmp_path / "holds"), "max_daily_s": 3600},
        },
    }
    raw.update(extra)
    return cfgmod._testjobs(raw, {"mi50-router", "rtx3090-27b"})


def _remote_board(tmp_path: Path, url: str, **extra) -> dict:
    board = {"backends": ["mi50-router"], "holds": "file",
             "holds_dir": str(tmp_path / "holds"), "max_daily_s": 3600,
             "allow_gpu_jobs": True, "executor_url": url,
             "executor_job_root": REMOTE_ROOT, "executor_probe_s": 0.0}
    board.update(extra)
    return board


@pytest.fixture
def token(monkeypatch):
    monkeypatch.setenv("TJ_TOKEN", TOKEN)
    return TOKEN


@pytest.fixture
async def executor():
    ex = await FakeExecutor().start()
    yield ex
    await ex.stop()


def _rt(tmp_path: Path, url: str, monkeypatch, *, states=None, board_extra=None,
        policy=None) -> TestJobsRuntime:
    monkeypatch.setenv("TJ_TOKEN", TOKEN)
    cfg = _cfg(tmp_path, boards={"mi50": _remote_board(tmp_path, url, **(board_extra or {}))},
               policy=policy)
    return TestJobsRuntime(FakeApp(states or [_state("mi50-router", healthy=False)]), cfg)


def _prepare(rt: TestJobsRuntime) -> None:
    rt.job_root.mkdir(parents=True, exist_ok=True)
    rt.budget.load()
    rt._started = True


async def _until(pred, timeout=15.0, step=0.02):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        await asyncio.sleep(step)
    return False


GPU_CMD = [f"{REMOTE_ROOT}/f2/run.sh", "--arms", "2"]
RESUME_CMD = [f"{REMOTE_ROOT}/f2/run.sh", "--resume"]


# --------------------------------------------------------------------------- config
def test_config_allow_gpu_jobs_sem_executor_fica_no_caminho_local(tmp_path):
    """Sem `executor_url` o pool executa localmente (prototipo t1762); em producao, executor."""
    cfg = _cfg(tmp_path, boards={"mi50": {"backends": ["mi50-router"], "allow_gpu_jobs": True}})
    assert cfg.boards["mi50"].allow_gpu_jobs is True and cfg.boards["mi50"].executor_url == ""


def test_config_executor_url_so_rede_interna(tmp_path):
    for bad in ("http://8.8.8.8:8110", "http://0.0.0.0:8110", "http://user:senha@mi50-host:8110",
                "ftp://mi50-host:8110", "http://mi50-host:8110/v1"):
        with pytest.raises(ValueError, match="executor_url"):
            _cfg(tmp_path, boards={"mi50": _remote_board(tmp_path, bad)})
    cfg = _cfg(tmp_path, boards={"mi50": _remote_board(tmp_path, "http://mi50-host:8110")})
    assert cfg.boards["mi50"].executor_url == "http://mi50-host:8110"


def test_config_executor_sem_job_root_reprova(tmp_path):
    board = _remote_board(tmp_path, "http://mi50-host:8110")
    board["executor_job_root"] = ""
    with pytest.raises(ValueError, match="executor_job_root"):
        _cfg(tmp_path, boards={"mi50": board})


# --------------------------------------------------------------------------- allowlist remota
def test_validate_remote_command_formato():
    ok = validate_remote_command([f"{REMOTE_ROOT}/run.sh", "--resume"], REMOTE_ROOT)
    assert ok[0] == f"{REMOTE_ROOT}/run.sh"
    with pytest.raises(JobRejected, match="fora de"):
        validate_remote_command(["/root/fora.sh"], REMOTE_ROOT)
    with pytest.raises(JobRejected, match="absoluto"):
        validate_remote_command(["run.sh"], REMOTE_ROOT)
    with pytest.raises(JobRejected, match="fora de"):
        validate_remote_command([f"{REMOTE_ROOT}/../escape.sh"], REMOTE_ROOT)


def test_parse_job_gpu_usa_root_do_executor(tmp_path, executor, monkeypatch):
    rt = _rt(tmp_path, executor.url, monkeypatch)
    spec = rt.parse_job({"id": "g1", "board": "mi50", "kind": "ab", "claim": "gpu-kernel",
                         "gpu_cmd": GPU_CMD, "resume_cmd": RESUME_CMD, "budget_s": 30})
    assert spec.gpu_cmd[0] == GPU_CMD[0] and spec.resume_cmd == tuple(RESUME_CMD)
    with pytest.raises(JobRejected, match="fora de"):
        rt.parse_job({"id": "g2", "board": "mi50", "kind": "ab", "claim": "gpu-kernel",
                      "gpu_cmd": [str(tmp_path / "jobs" / "run.sh")], "budget_s": 30})


# --------------------------------------------------------------------------- admissao
async def test_gpu_admitido_com_executor_de_pe_e_engine_parada(tmp_path, executor, monkeypatch):
    rt = _rt(tmp_path, executor.url, monkeypatch, states=[_state("mi50-router", healthy=False)])
    rt.scheduler.submit(rt.parse_job({"id": "g10", "board": "mi50", "kind": "ab",
                                      "claim": "gpu-kernel", "gpu_cmd": GPU_CMD,
                                      "budget_s": 30}))
    _prepare(rt)
    try:
        sig = await rt.signals()          # engine parada + executor de pe: cedivel
        assert sig["mi50"].engine_up is False and sig["mi50"].unhealthy is False
        await rt.tick(sig)
        assert await _until(lambda: "g10" in rt.running, 5.0)
        assert executor.submits and executor.submits[0]["budget_s"] == 30.0
        assert executor.submits[0]["cmd"] == GPU_CMD
        assert await _until(lambda: rt.scheduler.get("g10").state is tj.JobState.DONE, 15.0)
        doc = json.loads((rt.job_root / "g10" / "job.json").read_text())
        assert doc["remote"] is True and doc["executor"] == executor.url and doc["rc"] == 0
        assert "linha 1" in (rt.job_root / "g10" / "job.log").read_text()
        assert rt.budget.used_today("mi50") > 0
    finally:
        await rt.stop()


async def test_executor_fora_do_ar_nao_abre_janela(tmp_path, monkeypatch):
    rt = _rt(tmp_path, "http://127.0.0.1:1", monkeypatch,
             states=[_state("mi50-router", healthy=False)])
    rt.scheduler.submit(rt.parse_job({"id": "g11", "board": "mi50", "kind": "ab",
                                      "claim": "gpu-kernel", "gpu_cmd": GPU_CMD,
                                      "budget_s": 30}))
    _prepare(rt)
    try:
        sig = await rt.signals()
        assert sig["mi50"].unhealthy is True          # executor mudo = placa nao cedivel
        acts = await rt.tick(sig)
        assert any(a.kind == "hold" and "unhealthy" in a.detail.get("gpu_blockers", [])
                   for a in acts)
        assert rt.scheduler.get("g11").state is tj.JobState.QUEUED
        assert not list(Path(rt.cfg.boards["mi50"].holds_dir).glob("hold-*.json"))
    finally:
        await rt.stop()


async def test_fila_do_gpu_run_ocupada_nao_toma_lease(tmp_path, executor, monkeypatch):
    executor.queue = 2                                # ticket de outro worker na frente
    rt = _rt(tmp_path, executor.url, monkeypatch, states=[_state("mi50-router", healthy=False)])
    rt.scheduler.submit(rt.parse_job({"id": "g12", "board": "mi50", "kind": "ab",
                                      "claim": "gpu-kernel", "gpu_cmd": GPU_CMD,
                                      "budget_s": 30}))
    _prepare(rt)
    try:
        acts = await rt.tick()
        assert any(a.kind == "hold" and "gpu-queue-busy" in a.detail.get("gpu_blockers", [])
                   for a in acts)
        assert not list(Path(rt.cfg.boards["mi50"].holds_dir).glob("hold-*.json"))
        assert executor.submits == []
    finally:
        await rt.stop()


# --------------------------------------------------------------------------- preempcao
async def test_preempta_no_executor_e_retoma_com_resume(tmp_path, monkeypatch):
    ex = await FakeExecutor(finish_after=-1).start()    # so termina se for abortado
    monkeypatch.setenv("TJ_TOKEN", TOKEN)
    rt = _rt(tmp_path, ex.url, monkeypatch, states=[_state("mi50-router", healthy=False)])
    rt.scheduler.submit(rt.parse_job({"id": "g20", "board": "mi50", "kind": "ab",
                                      "claim": "gpu-kernel", "gpu_cmd": GPU_CMD,
                                      "resume_cmd": RESUME_CMD, "budget_s": 60}))
    _prepare(rt)
    try:
        await rt.tick(await rt.signals())
        assert await _until(lambda: rt.scheduler.get("g20").state is tj.JobState.RUNNING, 5.0)
        # trafego de producao chega: o pool cede a placa
        await rt.tick({"mi50": tj.BoardSignals(board="mi50", inflight=1, idle_s=0.0,
                                               engine_up=False)})
        job = rt.scheduler.get("g20")
        assert job.preemptions == 1 and job.resumed == 1 and job.state is tj.JobState.QUEUED
        assert ex.aborts and ex.aborts[0][0] == "g20"
        await _until(lambda: "g20" not in rt.running, 5.0)
        # reabre a janela: o segundo braco roda com o resume_cmd e fecha sozinho
        ex.finish_after = 0.0
        await rt.tick(await rt.signals())
        assert await _until(lambda: len(ex.submits) >= 2, 5.0)
        assert ex.submits[1]["cmd"] == RESUME_CMD
        assert ex.submits[1]["resumed"] is True and ex.submits[1]["attempt"] == 2
        assert await _until(lambda: rt.scheduler.get("g20").state is tj.JobState.DONE, 15.0)
    finally:
        await rt.stop()
        await ex.stop()


async def test_kill_switch_do_pool_aborta_no_executor(tmp_path, monkeypatch):
    ex = await FakeExecutor(finish_after=-1).start()
    monkeypatch.setenv("TJ_TOKEN", TOKEN)
    rt = _rt(tmp_path, ex.url, monkeypatch, states=[_state("mi50-router", healthy=False)])
    rt.scheduler.submit(rt.parse_job({"id": "g21", "board": "mi50", "kind": "ab",
                                      "claim": "gpu-kernel", "gpu_cmd": GPU_CMD,
                                      "budget_s": 60}))
    _prepare(rt)
    try:
        await rt.tick(await rt.signals())
        assert await _until(lambda: "g21" in rt.running, 5.0)
        Path(rt.cfg.disable_file).write_text("")
        await rt.tick(await rt.signals())
        assert ex.aborts and ex.aborts[0][1] == "kill-switch"
        assert await _until(lambda: "g21" not in rt.running, 5.0)
    finally:
        await rt.stop()
        await ex.stop()


# --------------------------------------------------------------------------- falhas
async def test_executor_recusa_submit_vira_failed(tmp_path, monkeypatch):
    ex = await FakeExecutor(reject="comando fora de /var/lib/gpu-executor/jobs").start()
    monkeypatch.setenv("TJ_TOKEN", TOKEN)
    rt = _rt(tmp_path, ex.url, monkeypatch, states=[_state("mi50-router", healthy=False)])
    rt.scheduler.submit(rt.parse_job({"id": "g30", "board": "mi50", "kind": "ab",
                                      "claim": "gpu-kernel", "gpu_cmd": GPU_CMD,
                                      "budget_s": 30}))
    _prepare(rt)
    try:
        await rt.tick(await rt.signals())
        assert await _until(lambda: rt.scheduler.get("g30").state is tj.JobState.FAILED, 5.0)
        assert "executor:422" in rt.scheduler.get("g30").reason
        doc = json.loads((rt.job_root / "g30" / "job.json").read_text())
        assert doc["submit_rc"] == 422
        assert "g30" not in rt.running
    finally:
        await rt.stop()


async def test_executor_some_no_meio_nao_deixa_job_pendurado(tmp_path, monkeypatch):
    ex = await FakeExecutor(finish_after=-1).start()
    monkeypatch.setenv("TJ_TOKEN", TOKEN)
    rt = _rt(tmp_path, ex.url, monkeypatch, states=[_state("mi50-router", healthy=False)])
    rt.scheduler.submit(rt.parse_job({"id": "g31", "board": "mi50", "kind": "ab",
                                      "claim": "gpu-kernel", "gpu_cmd": GPU_CMD,
                                      "budget_s": 60}))
    _prepare(rt)
    try:
        await rt.tick(await rt.signals())
        assert await _until(lambda: "g31" in rt.running, 5.0)
        await ex.stop()                                  # executor morre
        assert await _until(lambda: rt.scheduler.get("g31").state is tj.JobState.FAILED, 15.0)
        assert rt.scheduler.get("g31").reason.startswith("failed:executor-unreachable") \
            or "executor-unreachable" in rt.scheduler.get("g31").reason
        ex = await FakeExecutor().start()
    finally:
        await rt.stop()
        await ex.stop()


async def test_status_expoe_executor_por_placa(tmp_path, executor, monkeypatch):
    rt = _rt(tmp_path, executor.url, monkeypatch, states=[_state("mi50-router", healthy=False)])
    _prepare(rt)
    try:
        ok, info = await rt.executor_health("mi50")
        assert ok and info["board"] == "mi50"
        assert executor.health_calls >= 1
    finally:
        await rt.stop()


# --------------------------------------------------------------------------- gate/lease
async def test_gate_testjob_lease_ve_o_lease_depois_do_fim(tmp_path, executor, monkeypatch):
    """O gate `testjob-lease` audita o fim do job: o ultimo lease tem de sobreviver ao release."""
    rt = _rt(tmp_path, executor.url, monkeypatch, states=[_state("mi50-router", healthy=False)])
    rt.scheduler.submit(rt.parse_job({"id": "g40", "board": "mi50", "kind": "ab",
                                      "claim": "gpu-kernel", "gpu_cmd": GPU_CMD,
                                      "budget_s": 30}))
    _prepare(rt)
    try:
        await rt.tick(await rt.signals())
        assert await _until(lambda: rt.scheduler.get("g40").state is tj.JobState.DONE, 15.0)
        detail = rt.job_detail(rt.scheduler.get("g40"))
        assert detail["hold"]["pid"] > 0 and detail["hold"]["expires_at"]
        assert detail["hold"]["released"] is True
    finally:
        await rt.stop()
