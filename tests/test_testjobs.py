"""Testes do escalonador de jobs de teste (t1760/t1761) com engines falsas.

A engine falsa registra o que rodou, exige a janela (producao parada) para job de GPU e recusa
coexistencia — as mesmas invariantes que o ``gpu-run`` + ``/opt`` de producao impoem de verdade.
"""
from __future__ import annotations

import json

import pytest

from pool_proxy import testjobs as tj


# --------------------------------------------------------------------------- harness
class FakeEngine:
    """Engine de producao falsa de uma placa (mi50 / rtx3090)."""

    def __init__(self, board: str, models=(), *, prod_up: bool = True) -> None:
        self.board = board
        self.models = tuple(models)
        self.prod_up = prod_up
        self.inflight = 0
        self.queued = 0
        self.idle_s = 0.0
        self.ttft_p95_s = None
        self.vram_free_mb = None
        self.proc: tuple[str, tuple] | None = None   # (mode, cmd) do job de teste corrente
        self.proc_job: str | None = None
        self.started: list[tuple[str, str, tuple]] = []
        self.stopped: list[tuple[str, str]] = []
        self.prod_served = 0
        self.window_opens = 0

    # -- ciclo de vida da janela de teste ---------------------------------
    def open_window(self) -> None:
        self.window_opens += 1
        self.prod_up = False          # exclusividade: engine de producao para antes do job

    def start_test(self, job: str, cmd, mode: str) -> None:
        assert self.proc is None, f"{self.board}: dois jobs de teste ao mesmo tempo"
        assert self.inflight == 0, f"{self.board}: job com pedido de producao em voo"
        if mode == "gpu":
            assert not self.prod_up, f"{self.board}: job de GPU com a engine de producao de pe"
        self.proc = (mode, tuple(cmd))
        self.proc_job = job
        self.started.append((job, mode, tuple(cmd)))

    def kill(self, job: str, reason: str) -> None:
        assert self.proc is not None, f"{self.board}: preempcao sem job rodando"
        self.proc = None
        self.proc_job = None
        self.stopped.append((job, reason))
        if not self.prod_up:
            self.prod_up = True       # a placa volta para producao

    def finish(self, job: str) -> None:
        assert self.proc is not None and self.proc_job == job
        self.proc = None
        self.proc_job = None
        if not self.prod_up:
            self.prod_up = True
        self.started.append((job, "done", ()))

    def prod_arrives(self, n: int = 1) -> None:
        """Pedido de producao chega e espera a placa (nao e servido durante a janela de teste)."""
        self.queued += n
        self.prod_served += n

    def drain_prod(self) -> None:
        self.inflight = 0
        self.queued = 0

    def signals(self, **kw) -> tj.BoardSignals:
        base = dict(board=self.board, inflight=self.inflight, queued=self.queued,
                    slots=2, ttft_p95_s=self.ttft_p95_s, idle_s=self.idle_s,
                    vram_free_mb=self.vram_free_mb, models=self.models,
                    engine_up=self.prod_up)
        base.update(kw)
        return tj.BoardSignals(**base)

    def check(self) -> None:
        if self.proc and self.proc[0] == "gpu":
            assert not self.prod_up, f"{self.board}: coexistencia producao+teste de GPU"
            assert self.inflight == 0, f"{self.board}: coexistencia pedido+teste de GPU"


class FakeRunner:
    """Aplica as ``Action`` do escalonador nas engines falsas (o que o app.py real faria)."""

    def __init__(self, sched: tj.Scheduler, engines: dict[str, FakeEngine]) -> None:
        self.sched = sched
        self.engines = engines
        self.timeline: list[tuple[float, str, str, str]] = []

    def apply(self, now: float, actions: list[tj.Action]) -> list[tj.Action]:
        for a in actions:
            job = self.sched.get(a.job)
            eng = self.engines[job.spec.board] if job is not None else None
            if a.kind == "admit_gpu":
                eng.open_window()
                eng.start_test(a.job, a.detail["cmd"], "gpu")
            elif a.kind == "run_cpu":
                eng.start_test(a.job, a.detail["cmd"], "cpu")
            elif a.kind in ("preempt", "abort"):
                eng.kill(a.job, a.reason)
            elif a.kind == "release":
                eng.finish(a.job)
            self.timeline.append((now, a.kind, a.job, a.reason))
        for e in self.engines.values():
            e.check()
        return actions

    def tick(self, now: float, signals: dict, tickets: dict | None = None) -> list[tj.Action]:
        return self.apply(now, self.sched.tick(now=now, signals=signals, ticket_busy=tickets))


class Clock:
    def __init__(self, t: float = 1_700_000_000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> float:
        self.t += dt
        return self.t


@pytest.fixture
def world(tmp_path):
    clock = Clock()
    metrics = tj.JobMetrics()
    ledger = tj.LeaseLedger(tmp_path / "gpu-queue", clock=clock)
    policy = tj.Policy(min_idle_s=300.0, cpu_min_idle_s=15.0, queue_short_s=20.0,
                       retry_after_s=15.0, retry_after_max_s=60.0)
    sched = tj.Scheduler(policy=policy, ledger=ledger, metrics=metrics, clock=clock)
    engines = {"mi50": FakeEngine("mi50", models=("mi50-35b", "mi50-27b")),
               "rtx3090": FakeEngine("rtx3090", models=("qwen3.8-27b",))}
    runner = FakeRunner(sched, engines)
    return {"clock": clock, "sched": sched, "runner": runner, "engines": engines,
            "ledger": ledger, "metrics": metrics, "policy": policy, "tmp": tmp_path}


def gpu_job(job_id="t1-ab", board="mi50", kind=tj.Kind.AB, claim=tj.Claim.GPU_KERNEL, **kw):
    base = dict(id=job_id, kind=kind, board=board, claim=claim,
                gpu_cmd=("pipeline.py", "f2", "--run-id", job_id),
                cpu_cmd=("pipeline.py", "f2", "--run-id", job_id, "--cpu"),
                resume_cmd=("pipeline.py", "f2", "--run-id", job_id, "--resume"),
                hold_ttl_s=1800.0, max_wall_s=5400.0)
    base.update(kw)
    return tj.JobSpec(**base)


def idle_signals(w, board="mi50", **kw):
    eng = w["engines"][board]
    eng.idle_s = 400.0
    return eng.signals(**kw)


# --------------------------------------------------------------------------- CPU: o que vale
def test_cpu_validade_declara_o_que_nao_vale():
    assert tj.cpu_validity(tj.Kind.OPS, tj.Claim.GPU_KERNEL) is tj.CpuClass.ALWAYS
    assert tj.cpu_validity(tj.Kind.OPS, tj.Claim.SERVING_API) is tj.CpuClass.ALWAYS
    assert tj.cpu_validity(tj.Kind.HARNESS, tj.Claim.HARNESS) is tj.CpuClass.ALWAYS
    assert tj.cpu_validity(tj.Kind.AB, tj.Claim.GPU_KERNEL) is tj.CpuClass.NEVER
    assert tj.cpu_validity(tj.Kind.KLD, tj.Claim.GPU_KERNEL) is tj.CpuClass.NEVER
    assert tj.cpu_validity(tj.Kind.CANARY, tj.Claim.TRAFFIC) is tj.CpuClass.NEVER
    # par desconhecido nunca ganha validez por acidente
    assert tj.cpu_validity(tj.Kind.CANARY, tj.Claim.HOST_PATH) is tj.CpuClass.NEVER


def test_cpu_partial_exige_flag_explicita():
    assert tj.cpu_validity(tj.Kind.KLD, tj.Claim.HOST_PATH) is tj.CpuClass.PARTIAL
    assert tj.cpu_allowed(tj.Kind.KLD, tj.Claim.HOST_PATH) is False
    assert tj.cpu_allowed(tj.Kind.KLD, tj.Claim.HOST_PATH, allow_partial=True) is True
    assert tj.cpu_allowed(tj.Kind.AB, tj.Claim.GPU_KERNEL, allow_partial=True) is False


def test_todo_never_tem_justificativa_escrita():
    never = {(k, c) for (k, c), cls in tj._VALIDITY.items() if cls is tj.CpuClass.NEVER}
    faltando = never - set(tj.NEVER_REASONS)
    assert not faltando, f"NEVER sem justificativa: {faltando}"
    for reason in tj.NEVER_REASONS.values():
        assert len(reason) > 40      # a justificativa tem de ser util, nao "nao"


# --------------------------------------------------------------------------- admissao GPU
def test_gpu_espera_placa_ociosa_e_abre_janela(world):
    s, r = world["sched"], world["runner"]
    eng = world["engines"]["mi50"]
    eng.idle_s = 10.0
    s.submit(gpu_job(), now=world["clock"].t)
    acts = r.tick(world["clock"].t, {"mi50": eng.signals()})
    assert [a.kind for a in acts] == ["hold"]
    assert acts[0].reason == "idle-too-short"
    assert world["ledger"].active("mi50") is None

    eng.idle_s = 400.0
    acts = r.tick(world["clock"].t, {"mi50": eng.signals()})
    assert [a.kind for a in acts] == ["admit_gpu"]
    assert s.get("t1-ab").mode == "gpu"
    assert world["ledger"].active("mi50").name == "t1-ab"
    assert eng.window_opens == 1


@pytest.mark.parametrize("kw,reason", [
    (dict(inflight=1), "prod-inflight"),
    (dict(queued=1), "prod-queue"),
    (dict(prefill35=True), "prefill35-window"),
    (dict(handoff=True), "handoff"),
    (dict(switching=True), "mode-switch"),
    (dict(contention=True), "contention"),
    (dict(unhealthy=True), "unhealthy"),
])
def test_sinais_de_producao_bloqueiam_a_janela(world, kw, reason):
    s, r = world["sched"], world["runner"]
    sig = idle_signals(world, **kw)
    s.submit(gpu_job(), now=world["clock"].t)
    acts = r.tick(world["clock"].t, {"mi50": sig})
    assert acts[0].kind == "hold"
    assert acts[0].reason == reason
    assert world["ledger"].active("mi50") is None


def test_ttft_p95_e_vram_bloqueiam(world):
    s, r = world["sched"], world["runner"]
    s.submit(gpu_job(needs_vram_mb=20000), now=world["clock"].t)
    acts = r.tick(world["clock"].t, {"mi50": idle_signals(world, ttft_p95_s=45.0)})
    assert "ttft-p95" in acts[0].detail["gpu_blockers"]
    acts = r.tick(world["clock"].t, {"mi50": idle_signals(world, vram_free_mb=8000)})
    assert "vram" in acts[0].detail["gpu_blockers"]


def test_min_idle_por_job_sobrepoe_politica(world):
    s, r = world["sched"], world["runner"]
    s.submit(gpu_job(min_idle_s=60.0), now=world["clock"].t)
    acts = r.tick(world["clock"].t, {"mi50": idle_signals(world, idle_s=90.0)})
    assert acts[0].kind == "admit_gpu"


def test_um_job_por_placa_e_fifo(world):
    s, r = world["sched"], world["runner"]
    c = world["clock"]
    s.submit(gpu_job("t1-ab"), now=c.t)
    s.submit(gpu_job("t1-kld", kind=tj.Kind.KLD), now=c.t + 1)
    acts = r.tick(c.t, {"mi50": idle_signals(world)})
    assert [a.job for a in acts] == ["t1-ab"]
    acts = r.tick(c.t + 2, {"mi50": idle_signals(world)})
    assert s.running("mi50")[0].id == "t1-ab"
    assert s.get("t1-kld").state is tj.JobState.QUEUED
    r.apply(c.t + 3, s.finish("t1-ab", now=c.t + 3))
    acts = r.tick(c.t + 4, {"mi50": idle_signals(world)})
    assert [a.job for a in acts] == ["t1-kld"]


def test_placas_diferentes_rodam_juntos(world):
    s, r = world["sched"], world["runner"]
    c = world["clock"]
    s.submit(gpu_job("t1-ab", board="mi50"), now=c.t)
    s.submit(gpu_job("t2-ab", board="rtx3090"), now=c.t)
    acts = r.tick(c.t, {"mi50": idle_signals(world, "mi50"),
                        "rtx3090": idle_signals(world, "rtx3090")})
    assert sorted(a.job for a in acts) == ["t1-ab", "t2-ab"]
    assert world["ledger"].active("mi50") and world["ledger"].active("rtx3090")


# --------------------------------------------------------------------------- gpu-run / lease
def test_ticket_alheio_na_fila_recusa_a_janela(world):
    s, r = world["sched"], world["runner"]
    c = world["clock"]
    s.submit(gpu_job(), now=c.t)
    acts = r.tick(c.t, {"mi50": idle_signals(world)}, tickets={"mi50": True})
    assert acts[0].kind == "hold" and acts[0].reason == "gpu-queue-busy"
    assert world["ledger"].active("mi50") is None
    assert s.get("t1-ab").state is tj.JobState.QUEUED
    acts = r.tick(c.t + 5, {"mi50": idle_signals(world)}, tickets={"mi50": False})
    assert acts[0].kind == "admit_gpu"


def test_lease_grava_hold_visivel_com_ttl(world):
    s, r = world["sched"], world["runner"]
    c = world["clock"]
    spec = gpu_job(hold_ttl_s=1800.0)
    s.submit(spec, now=c.t)
    r.tick(c.t, {"mi50": idle_signals(world)})
    path = world["ledger"].path("mi50")
    assert path.exists()
    held = json.loads(path.read_text())
    assert held["name"] == "t1-ab" and held["ttl_s"] == 1800.0
    assert held["expires_at"] == pytest.approx(c.t + 1800.0)
    assert held["owner"].startswith("pool-proxy:")
    # heartbeat: em 2/3 do TTL o tick renova
    c.advance(1250.0)
    r.tick(c.t, {"mi50": idle_signals(world)})
    held2 = json.loads(path.read_text())
    assert held2["heartbeat_at"] == pytest.approx(c.t)
    assert held2["expires_at"] == pytest.approx(c.t + 1800.0)


def test_lease_expirado_aborta_e_devolve_a_placa(world):
    s, r = world["sched"], world["runner"]
    c = world["clock"]
    s.submit(gpu_job(hold_ttl_s=60.0), now=c.t)
    r.tick(c.t, {"mi50": idle_signals(world)})
    # pool morreu (nenhum tick) e o TTL venceu; a placa tem de voltar sozinha
    c.advance(120.0)
    acts = r.tick(c.t, {"mi50": idle_signals(world)})
    assert acts[0].kind == "abort" and acts[0].reason == "lease-expired"
    assert s.get("t1-ab").state is tj.JobState.ABORTED
    assert world["ledger"].active("mi50") is None
    assert not world["ledger"].path("mi50").exists()


def test_hold_existente_de_outro_job_nao_e_roubado(world):
    s = world["sched"]
    c = world["clock"]
    hold = world["ledger"].acquire("outro", "mi50", owner="prefill35-ctl", ttl_s=600.0, now=c.t)
    assert hold is not None
    s.submit(gpu_job(), now=c.t)
    acts = world["runner"].tick(c.t, {"mi50": idle_signals(world)})
    assert acts[0].kind == "hold" and acts[0].reason == "lease-refused"


# --------------------------------------------------------------------------- preempcao
def test_preempcao_drena_aborta_braco_e_volta_com_resume(world):
    s, r = world["sched"], world["runner"]
    c, eng = world["clock"], world["engines"]["mi50"]
    s.submit(gpu_job(), now=c.t)
    r.tick(c.t, {"mi50": idle_signals(world)})
    s.progress("t1-ab", arms_done=2, arms_total=4)

    eng.prod_arrives()                       # trafego de producao chega durante o job
    acts = r.tick(c.t + 30, {"mi50": eng.signals()})
    pre = [a for a in acts if a.kind == "preempt"][0]
    assert pre.reason == "prod-arrival"
    assert pre.detail["abort_arm"] is True and pre.detail["verify_arm_again"] is True
    assert pre.detail["resume_cmd"] == ("pipeline.py", "f2", "--run-id", "t1-ab", "--resume")
    assert pre.detail["drain_s"] == 20.0
    job = s.get("t1-ab")
    assert job.state is tj.JobState.QUEUED and job.preemptions == 1
    assert job.arms_done == 2 and job.arms_total == 4      # resume sabe onde parou
    assert world["ledger"].active("mi50") is None
    assert eng.prod_up is True                              # placa devolvida para producao

    eng.drain_prod()
    eng.idle_s = 400.0
    acts = r.tick(c.t + 60, {"mi50": eng.signals()})
    adm = [a for a in acts if a.kind == "admit_gpu"][0]
    assert adm.reason == "resume" and adm.detail["resume"] is True
    assert adm.detail["cmd"][-1] == "--resume"
    assert adm.detail["verify_arm_again"] is True


def test_job_sem_resume_aborta_na_preempcao(world):
    s, r = world["sched"], world["runner"]
    c, eng = world["clock"], world["engines"]["mi50"]
    spec = tj.JobSpec(id="t9", kind=tj.Kind.AB, board="mi50", gpu_cmd=("x",))
    s.submit(spec, now=c.t)
    r.tick(c.t, {"mi50": idle_signals(world)})
    eng.prod_arrives()
    acts = r.tick(c.t + 5, {"mi50": eng.signals()})
    pre = [a for a in acts if a.kind == "preempt"][0]
    assert pre.detail["resumable"] is False
    assert s.get("t9").state is tj.JobState.ABORTED
    assert s.get("t9").reason == "prod-arrival"


def test_job_nao_preemptivel_segura_a_placa(world):
    s, r = world["sched"], world["runner"]
    c, eng = world["clock"], world["engines"]["mi50"]
    s.submit(gpu_job(preemptible=False), now=c.t)
    r.tick(c.t, {"mi50": idle_signals(world)})
    eng.prod_arrives()                        # pedido esperando na fila de producao
    acts = r.tick(c.t + 5, {"mi50": eng.signals()})
    assert [a for a in acts if a.kind == "preempt"] == []
    assert s.get("t1-ab").state is tj.JobState.RUNNING
    assert world["ledger"].active("mi50") is not None


def test_max_wall_aborta_e_libera(world):
    s, r = world["sched"], world["runner"]
    c = world["clock"]
    s.submit(gpu_job(max_wall_s=100.0), now=c.t)
    r.tick(c.t, {"mi50": idle_signals(world)})
    acts = r.tick(c.t + 101, {"mi50": idle_signals(world)})
    assert acts[0].kind == "abort" and acts[0].reason == "max-wall"
    assert world["ledger"].active("mi50") is None
    assert s.get("t1-ab").state is tj.JobState.ABORTED


# --------------------------------------------------------------------------- fallback
def _views(world, held_board="mi50", job=None, **alt_kw):
    views = {}
    for name, eng in world["engines"].items():
        held = job if name == held_board else None
        for k, v in alt_kw.get(name, {}).items():
            setattr(eng, k, v)
        views[name] = tj.BoardView(eng.signals(), held)
    return views


def test_fallback_serve_local_sem_job(world):
    d = tj.decide_fallback(model="mi50-35b", board="mi50", views=_views(world, held_board=None))
    assert d.kind == "serve_local"


def test_fallback_preemptivel_manda_preemptar(world):
    s, c = world["sched"], world["clock"]
    s.submit(gpu_job(), now=c.t)
    world["runner"].tick(c.t, {"mi50": idle_signals(world)})
    d = tj.decide_fallback(model="mi50-35b", board="mi50",
                           views=_views(world, job=s.get("t1-ab")))
    assert d.kind == "preempt"
    assert d.detail["job"] == "t1-ab" and d.detail["drain_s"] == 20.0


def test_fallback_roteia_para_a_outra_placa_do_mesmo_modelo(world):
    s, c = world["sched"], world["clock"]
    s.submit(gpu_job(preemptible=False), now=c.t)
    world["runner"].tick(c.t, {"mi50": idle_signals(world)})
    views = _views(world, job=s.get("t1-ab"))
    views["rtx3090"] = tj.BoardView(world["engines"]["rtx3090"].signals(
        models=("qwen3.8-27b",)), None)
    d = tj.decide_fallback(model="qwen3.8-27b", board="mi50", views=views)
    assert d.kind == "route_alternate" and d.detail["to"] == "rtx3090"


def test_fallback_nunca_roteia_para_placa_sem_o_modelo(world):
    s, c = world["sched"], world["clock"]
    s.submit(gpu_job(id="t35", preemptible=False), now=c.t)
    world["runner"].tick(c.t, {"mi50": idle_signals(world)})
    views = _views(world, job=s.get("t35"))
    # a 3090 nao serve o 35B
    d = tj.decide_fallback(model="mi50-35b", board="mi50", views=views, waited_s=0.0)
    assert d.kind == "queue"
    d2 = tj.decide_fallback(model="mi50-35b", board="mi50", views=views, waited_s=25.0)
    assert d2.kind == "retry_after"
    assert 15.0 <= d2.retry_after_s <= 60.0


def test_fallback_fila_curta_e_retry_after_limitado(world):
    s, c = world["sched"], world["clock"]
    s.submit(gpu_job(id="tlong", preemptible=False, hold_ttl_s=10_000.0), now=c.t)
    world["runner"].tick(c.t, {"mi50": idle_signals(world)})
    views = _views(world, job=s.get("tlong"))
    d = tj.decide_fallback(model="mi50-35b", board="mi50", views=views, waited_s=5.0,
                           policy=world["policy"], now=c.t)
    assert d.kind == "queue" and d.wait_s == pytest.approx(15.0)
    d = tj.decide_fallback(model="mi50-35b", board="mi50", views=views, waited_s=25.0,
                           policy=world["policy"], now=c.t)
    assert d.kind == "retry_after"
    assert d.retry_after_s == world["policy"].retry_after_max_s   # TTL de 10k s, teto de 60


# --------------------------------------------------------------------------- CPU: execucao
def test_ab_de_kernel_nao_cai_para_cpu(world):
    s, r = world["sched"], world["runner"]
    c = world["clock"]
    s.submit(gpu_job(), now=c.t)
    acts = r.tick(c.t, {"mi50": idle_signals(world, idle_s=20.0)})
    assert acts[0].kind == "hold" and acts[0].detail.get("cpu") == "invalid"
    assert s.get("t1-ab").state is tj.JobState.QUEUED


def test_kld_de_kernel_nao_cai_para_cpu(world):
    s, r = world["sched"], world["runner"]
    c = world["clock"]
    s.submit(gpu_job("t1-kld", kind=tj.Kind.KLD), now=c.t)
    acts = r.tick(c.t, {"mi50": idle_signals(world, idle_s=20.0)})
    assert acts[0].kind == "hold" and acts[0].detail.get("cpu") == "invalid"


def test_ops_roda_em_cpu_no_vao_curto(world):
    s, r = world["sched"], world["runner"]
    c = world["clock"]
    spec = tj.JobSpec(id="t1-ops", kind=tj.Kind.OPS, board="mi50", claim=tj.Claim.GPU_KERNEL,
                      gpu_cmd=("test-backend-ops",), cpu_cmd=("test-backend-ops", "--cpu"))
    s.submit(spec, now=c.t)
    acts = r.tick(c.t, {"mi50": idle_signals(world, idle_s=20.0)})   # 20 s: GPU nao, CPU sim
    assert acts[0].kind == "run_cpu" and acts[0].reason == "cpu-valid"
    assert acts[0].detail["gpu_blockers"] == ["idle-too-short"]
    job = s.get("t1-ops")
    assert job.mode == "cpu" and job.state is tj.JobState.RUNNING
    assert world["ledger"].active("mi50") is None       # CPU nao abre janela nem segura a placa


def test_partial_so_em_cpu_com_allow_cpu(world):
    s, r = world["sched"], world["runner"]
    c = world["clock"]
    base = dict(kind=tj.Kind.KLD, board="mi50", claim=tj.Claim.HOST_PATH,
                gpu_cmd=("pipeline.py", "f3"), cpu_cmd=("pipeline.py", "f3", "--cpu"))
    s.submit(tj.JobSpec(id="kld-a", **base), now=c.t)
    acts = r.tick(c.t, {"mi50": idle_signals(world, idle_s=20.0)})
    assert acts[0].kind == "hold" and acts[0].detail.get("cpu") == "invalid"
    s.submit(tj.JobSpec(id="kld-b", allow_cpu=True, **base), now=c.t)
    acts = r.tick(c.t, {"mi50": idle_signals(world, idle_s=20.0)})
    assert [a.job for a in acts if a.kind == "run_cpu"] == ["kld-b"]


def test_cpu_espera_nao_haver_pedido_em_voo(world):
    s, r = world["sched"], world["runner"]
    c = world["clock"]
    spec = tj.JobSpec(id="t1-ops", kind=tj.Kind.OPS, board="mi50",
                      gpu_cmd=("x",), cpu_cmd=("x", "--cpu"))
    s.submit(spec, now=c.t)
    acts = r.tick(c.t, {"mi50": idle_signals(world, idle_s=20.0, inflight=1)})
    assert acts[0].kind == "hold" and acts[0].reason == "prod-inflight"
    acts = r.tick(c.t + 1, {"mi50": idle_signals(world, idle_s=20.0, inflight=1)})
    assert s.get("t1-ops").state is tj.JobState.QUEUED


def test_cpu_preemptado_volta_para_a_fila(world):
    s, r = world["sched"], world["runner"]
    c = world["clock"]
    spec = tj.JobSpec(id="t1-ops", kind=tj.Kind.OPS, board="mi50",
                      gpu_cmd=("x",), cpu_cmd=("x", "--cpu"))
    s.submit(spec, now=c.t)
    r.tick(c.t, {"mi50": idle_signals(world, idle_s=20.0)})
    acts = r.tick(c.t + 2, {"mi50": idle_signals(world, idle_s=0.0, queued=1)})
    pre = [a for a in acts if a.kind == "preempt"]
    assert pre and pre[0].detail["mode"] == "cpu"
    job = s.get("t1-ops")
    assert job.state is tj.JobState.QUEUED and job.mode == ""


# --------------------------------------------------------------------------- contabilidade
def test_submit_rejeita_duplicado_e_sem_caminho(world):
    s, c = world["sched"], world["clock"]
    assert s.submit(gpu_job(), now=c.t).kind == "hold"
    assert s.submit(gpu_job(), now=c.t).reason == "duplicate"
    bad = tj.JobSpec(id="x", kind=tj.Kind.AB, board="mi50")   # sem comando algum
    assert s.submit(bad, now=c.t).reason == "sem-caminho-executavel"
    assert s.get("x").state is tj.JobState.REJECTED


def test_finish_libera_hold_e_conta_metricas(world):
    s, r = world["sched"], world["runner"]
    c = world["clock"]
    s.submit(gpu_job(), now=c.t)
    r.tick(c.t, {"mi50": idle_signals(world)})
    c.advance(120.0)
    acts = r.apply(c.t, s.finish("t1-ab", now=c.t))
    assert acts[0].kind == "release"
    assert s.get("t1-ab").state is tj.JobState.DONE
    assert world["ledger"].active("mi50") is None
    out = world["metrics"].render()
    assert 'pool_testjob_total{board="mi50",kind="ab",mode="gpu",result="done"} 1' in out
    assert 'pool_testjob_run_seconds_count{board="mi50"} 1' in out


def test_metricas_de_preempcao_e_fallback_no_render(world):
    s, r = world["sched"], world["runner"]
    c, eng = world["clock"], world["engines"]["mi50"]
    s.submit(gpu_job(), now=c.t)
    r.tick(c.t, {"mi50": idle_signals(world)})
    eng.prod_arrives()
    r.tick(c.t + 5, {"mi50": eng.signals()})
    world["metrics"].fallback_event("mi50-35b", "queue")
    out = world["metrics"].render()
    assert 'pool_testjob_preemptions_total{board="mi50",reason="prod-arrival"} 1' in out
    assert 'pool_testjob_fallback_total{model="mi50-35b",decision="queue"} 1' in out
    assert 'pool_testjob_lease_total{board="mi50",result="acquired"} 1' in out
    assert 'pool_testjob_lease_total{board="mi50",result="released"}' not in out


def test_snapshot_mostra_jobs_e_placa_cedida(world):
    s, r = world["sched"], world["runner"]
    c = world["clock"]
    s.submit(gpu_job(), now=c.t)
    s.submit(gpu_job("t2", board="rtx3090"), now=c.t)
    r.tick(c.t, {"mi50": idle_signals(world), "rtx3090": idle_signals(world, "rtx3090")})
    snap = s.snapshot()
    assert snap["running"] == {"mi50": "t1-ab", "rtx3090": "t2"}
    assert {j["id"] for j in snap["jobs"]} == {"t1-ab", "t2"}


# --------------------------------------------------------------------------- linha do tempo
def test_linha_do_tempo_nunca_coexiste_producao_e_teste_de_gpu(world):
    """Uma tarde de producao + 3 jobs: a invariante tem de valer em todo passo."""
    s, r = world["sched"], world["runner"]
    c, eng = world["clock"], world["engines"]["mi50"]
    s.submit(gpu_job("ab-1"), now=c.t)
    s.submit(gpu_job("kld-1", kind=tj.Kind.KLD), now=c.t)

    steps = [
        (0, dict(inflight=1, idle_s=0.0)),        # producao ativa
        (30, dict(inflight=0, idle_s=10.0)),      # acabou de ficar ociosa
        (120, dict(inflight=0, idle_s=400.0)),    # janela abre
        (200, dict(inflight=0, idle_s=400.0)),
        (260, dict(inflight=1, idle_s=0.0)),      # producao volta: preempta
        (320, dict(inflight=0, idle_s=400.0)),    # janela volta: resume do ab-1
        (400, dict(inflight=0, idle_s=400.0)),
    ]
    for dt, kw in steps:
        c.advance(dt)
        eng.idle_s = kw["idle_s"]
        eng.inflight = kw["inflight"]
        r.tick(c.t, {"mi50": eng.signals()}, tickets={"mi50": False})
        for e in world["engines"].values():
            e.check()
        if eng.inflight:
            assert eng.prod_up is True        # com trafego, a placa e da producao
    assert [k for _, k, _, _ in r.timeline].count("preempt") == 1
    assert [k for _, k, _, _ in r.timeline].count("admit_gpu") == 2
    adm = [a for a in s.jobs() if a.id == "ab-1"][0]
    assert adm.attempts == 2


# --------------------------------------------------------------------------- ticket nativo do gpu-run
def test_ticket_ledger_escreve_o_formato_nativo_do_gpu_run(tmp_path):
    clock = Clock()
    led = tj.TicketLedger(tmp_path / "gpu-queue", clock=clock, pid=4321)
    hold = led.acquire("t1-ab", "mi50", owner="pool-proxy:t1-ab", ttl_s=600.0, now=clock.t)
    assert hold is not None
    files = [p for p in (tmp_path / "gpu-queue").iterdir() if p.is_file()]
    assert len(files) == 1
    line = files[0].read_text().strip()
    pid, since, state, cmd = line.split("|", 3)
    assert pid == "4321" and state == "hold" and int(since) == int(clock.t)
    assert "board=mi50" in cmd and "job=t1-ab" in cmd
    assert led.active("mi50") is not None
    assert led.release("mi50", "t1-ab") is True
    assert not files[0].exists()


def test_ticket_ledger_recusa_com_ticket_alheio_vivo(tmp_path):
    clock = Clock()
    q = tmp_path / "gpu-queue"
    q.mkdir()
    (q / "1700000000000-1900-24h").write_text("999|1700000000|waiting|bash -c 'janela alheia'\n")
    led = tj.TicketLedger(q, clock=clock, alive=lambda pid: pid == 999, pid=4321)
    assert led.acquire("t1-ab", "mi50", owner="pool-proxy", ttl_s=600.0, now=clock.t) is None
    assert led.sweep(clock.t) == []          # pid 999 esta vivo: o ticket fica


def test_ticket_ledger_remove_ticket_de_pid_morto_como_o_gpu_run(tmp_path):
    clock = Clock()
    q = tmp_path / "gpu-queue"
    q.mkdir()
    morto = q / "1700000000000-1900-24h"
    morto.write_text("999|1700000000|running|bash -c 'morreu'\n")
    led = tj.TicketLedger(q, clock=clock, alive=lambda pid: False, pid=4321)
    assert led.acquire("t1-ab", "mi50", owner="pool-proxy", ttl_s=600.0, now=clock.t) is not None
    assert led.sweep(clock.t) == ["bash -c 'morreu'"]   # o ticket morto sai
    assert led.active("mi50") is not None                # a minha janela fica


def test_escalonador_com_ticket_nativo(tmp_path):
    clock = Clock()
    sched = tj.Scheduler(policy=tj.Policy(min_idle_s=300.0),
                         ledger=tj.TicketLedger(tmp_path / "q", clock=clock, pid=4321),
                         clock=clock)
    eng = FakeEngine("mi50", models=("mi50-35b",))
    eng.idle_s = 400.0
    sched.submit(gpu_job(), now=clock.t)
    acts = sched.tick(now=clock.t, signals={"mi50": eng.signals()})
    assert [a.kind for a in acts] == ["admit_gpu"]
    assert len(list((tmp_path / "q").iterdir())) == 1          # janela visivel na fila
    sched.finish("t1-ab", now=clock.t + 10)
    assert list((tmp_path / "q").iterdir()) == []              # janela fechada
