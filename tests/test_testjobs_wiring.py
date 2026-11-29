"""Fiacao de producao do escalonador de testes (t1762): config, sinais reais, allowlist de
comando, orcamento (D3), auth/kill switch (D7), execucao como subprocesso, preempcao/`--resume`
e a escada de fallback da producao.

Os testes usam `tmp_path` para o job_root e, quando precisam do caminho quente, o proxy real da
suite (`env`), com engines falsas. Nada aqui toca `/opt` nem rede externa: os "jobs" sao scripts
`/bin/sh` de 3 linhas.
"""
from __future__ import annotations

import asyncio
import json
import os
import stat
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import Fake

from pool_proxy import config as cfgmod
from pool_proxy import testjobs as tj
from pool_proxy.metrics import Metrics
from pool_proxy.testjobs_runtime import (JobRejected, TestJobsRuntime, board_signals,
                                        validate_command)

# --------------------------------------------------------------------------- harness
def _state(name: str, *, np: int = 1, healthy: bool = True, inflight: int = 0, queued: int = 0,
           idle_since: float = 0.0, modes=None, models=(), handoff_busy: bool = False,
           operation_blocked: bool = False):
    return SimpleNamespace(
        cfg=SimpleNamespace(name=name, np=np, models=list(models)), healthy=healthy,
        inflight=inflight, queued=queued, idle_since=idle_since, modes=modes,
        handoff_busy=handoff_busy, operation_blocked=operation_blocked)


class FakeApp:
    """O minimo que o runtime le do App: estados, metrics, contention, swap35."""

    def __init__(self, states, **kw):
        self.pool = SimpleNamespace(states={s.cfg.name: s for s in states})
        self.metrics = kw.get("metrics") or Metrics()
        self.contention = SimpleNamespace(enabled=lambda: kw.get("contention", False))
        self.swap35 = SimpleNamespace(active=kw.get("prefill35", False))


def _cfg(tmp_path: Path, *, boards=None, enabled=True, token_env="TJ_TOKEN", policy=None,
         **extra) -> cfgmod.TestJobsCfg:
    raw = {
        "enabled": enabled,
        "token_env": token_env,
        "disable_file": str(tmp_path / "testjobs.disable"),
        "job_root": str(tmp_path / "jobs"),
        "header": "x-pool-test-token",
        "policy": {"min_idle_s": 300, "cpu_min_idle_s": 0, "tick_s": 0.05,
                   "queue_short_s": 0.2, "drain_s": 2, "kill_grace_s": 2,
                   "require_engine_stopped": True, **(policy or {})},
        "boards": boards or {
            # t1767: job de GPU e opt-in por placa (`allow_gpu_jobs`). Aqui se testa o caminho
            # LOCAL do protótipo (pool co-localizado); o caminho de produção vai pelo executor.
            "mi50": {"backends": ["mi50-router"], "holds": "file",
                     "holds_dir": str(tmp_path / "holds"), "max_daily_s": 3600,
                     "allow_gpu_jobs": True},
        },
    }
    raw.update(extra)
    return cfgmod._testjobs(raw, {"mi50-router", "rtx3090-27b"})


def _script(root: Path, name: str, body: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    p = root / name
    p.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
    p.chmod(0o755)
    return p


def _signals(**kw):
    base = dict(board="mi50", inflight=0, queued=0, slots=1, idle_s=10_000.0, engine_up=False,
                unhealthy=False)
    base.update(kw)
    return tj.BoardSignals(**base)


# --------------------------------------------------------------------------- config
def test_config_parse_testjobs_bloco_minimo(tmp_path):
    cfg = _cfg(tmp_path)
    assert cfg.enabled and cfg.header == "x-pool-test-token"
    assert cfg.policy.require_engine_stopped is True
    assert cfg.boards["mi50"].max_daily_s == 3600


def test_config_enabled_sem_chave_reprova(tmp_path):
    raw = {"enabled": True, "job_root": str(tmp_path), "disable_file": str(tmp_path / "x"),
           "boards": {"mi50": {"backends": ["mi50-router"]}}}
    with pytest.raises(ValueError, match="token_env, token_file ou token_credential"):
        cfgmod._testjobs(raw, {"mi50-router"})


def test_token_via_credential_do_systemd(tmp_path, monkeypatch):
    cred = tmp_path / "cred"
    cred.mkdir()
    (cred / "testjob").write_text("chave-cred" + chr(10), encoding="utf-8")
    monkeypatch.setenv("CREDENTIALS_DIRECTORY", str(cred))
    cfg = _cfg(tmp_path, token_env="", token_credential="testjob")
    rt = TestJobsRuntime(FakeApp([_state("mi50-router")]), cfg)
    assert rt.token() == "chave-cred"


def test_config_chave_desconhecida_reprova(tmp_path):
    with pytest.raises(ValueError, match="desconhecidas"):
        cfgmod._testjobs({"enabled": False, "inexistente": 1}, set())


def test_config_placa_com_backend_inexistente_reprova(tmp_path):
    with pytest.raises(ValueError, match="backend inexistente"):
        cfgmod._testjobs({"enabled": False,
                          "boards": {"mi50": {"backends": ["nao-existe"]}}}, {"mi50-router"})


def test_config_holds_diferentes_reprovam(tmp_path):
    with pytest.raises(ValueError, match="mesmo holds"):
        cfgmod._testjobs({"enabled": False, "boards": {
            "mi50": {"backends": ["mi50-router"], "holds": "file", "holds_dir": "/tmp/a"},
            "rtx3090": {"backends": ["rtx3090-27b"], "holds": "ticket", "holds_dir": "/run/q"}}},
            {"mi50-router", "rtx3090-27b"})


def test_config_policy_negativa_reprova():
    with pytest.raises(ValueError, match="negativo"):
        cfgmod._testjobs({"enabled": False, "policy": {"drain_s": -1}}, set())


def test_config_retry_after_acima_do_teto_reprova():
    with pytest.raises(ValueError, match="retry_after_s"):
        cfgmod._testjobs({"enabled": False,
                          "policy": {"retry_after_s": 90, "retry_after_max_s": 60}}, set())


# --------------------------------------------------------------------------- allowlist
def test_validate_command_aceita_script_do_job_root(tmp_path):
    root = tmp_path / "jobs"
    s = _script(root, "ok.sh", "exit 0")
    assert validate_command([str(s)], str(root)) == [str(s)]


def test_validate_command_recusa_fora_do_job_root(tmp_path):
    root = tmp_path / "jobs"
    root.mkdir()
    outside = _script(tmp_path / "out", "x.sh", "exit 0")
    with pytest.raises(JobRejected, match="fora de"):
        validate_command([str(outside)], str(root))


def test_validate_command_recusa_gravavel_por_outros(tmp_path):
    root = tmp_path / "jobs"
    s = _script(root, "w.sh", "exit 0")
    s.chmod(0o777)
    with pytest.raises(JobRejected, match="gravavel"):
        validate_command([str(s)], str(root))


def test_validate_command_recusa_sem_bit_de_execucao(tmp_path):
    root = tmp_path / "jobs"
    s = _script(root, "n.sh", "exit 0")
    s.chmod(0o644)
    with pytest.raises(JobRejected, match="execucao"):
        validate_command([str(s)], str(root))


def test_validate_command_recusa_nao_regular(tmp_path):
    root = tmp_path / "jobs"
    (root / "dir").mkdir(parents=True)
    with pytest.raises(JobRejected, match="regular"):
        validate_command([str(root / "dir")], str(root))


# --------------------------------------------------------------------------- payload / D3
@pytest.fixture
def rt(tmp_path):
    app = FakeApp([_state("mi50-router")])
    return TestJobsRuntime(app, _cfg(tmp_path))


def _job(root: Path, name="a.sh", body="exit 0"):
    return str(_script(root, name, body))


def test_parse_job_sem_budget_e_recusado_d3(rt, tmp_path):
    with pytest.raises(JobRejected, match="budget_s obrigatorio"):
        rt.parse_job({"id": "j1", "board": "mi50", "kind": "ops", "claim": "serving-api",
                      "cpu_cmd": [_job(rt.job_root)]})


def test_parse_job_budget_zero_e_recusado(rt):
    with pytest.raises(JobRejected, match="budget_s obrigatorio"):
        rt.parse_job({"id": "j1", "board": "mi50", "kind": "ops", "claim": "serving-api",
                      "cpu_cmd": [_job(rt.job_root)], "budget_s": 0})


def test_parse_job_budget_acima_do_diario_e_recusado(rt):
    with pytest.raises(JobRejected, match="teto diario"):
        rt.parse_job({"id": "j1", "board": "mi50", "kind": "ops", "claim": "serving-api",
                      "cpu_cmd": [_job(rt.job_root)], "budget_s": 3601})


def test_parse_job_chave_extra_recusa(rt):
    with pytest.raises(JobRejected, match="desconhecidas"):
        rt.parse_job({"id": "j1", "board": "mi50", "kind": "ops", "claim": "serving-api",
                      "cpu_cmd": [_job(rt.job_root)], "budget_s": 10, "prompt": "x"})


def test_parse_job_id_invalido_recusa(rt):
    with pytest.raises(JobRejected, match="id invalido"):
        rt.parse_job({"id": "../etc", "board": "mi50", "kind": "ops", "claim": "serving-api",
                      "cpu_cmd": [_job(rt.job_root)], "budget_s": 10})


def test_parse_job_placa_desconhecida_recusa(rt):
    with pytest.raises(JobRejected, match="placa desconhecida"):
        rt.parse_job({"id": "j1", "board": "h100", "kind": "ops", "claim": "serving-api",
                      "cpu_cmd": [_job(rt.job_root)], "budget_s": 10})


def test_parse_job_comando_fora_do_root_recusa(rt, tmp_path):
    outside = _script(tmp_path / "fora", "x.sh", "exit 0")
    with pytest.raises(JobRejected, match="fora de"):
        rt.parse_job({"id": "j1", "board": "mi50", "kind": "ops", "claim": "serving-api",
                      "cpu_cmd": [str(outside)], "budget_s": 10})


def test_parse_job_cpu_partial_exige_allow_cpu(rt):
    body = {"id": "j1", "board": "mi50", "kind": "ab", "claim": "host-path",
            "cpu_cmd": [_job(rt.job_root)], "budget_s": 10}
    with pytest.raises(JobRejected, match="sem caminho executavel"):
        rt.parse_job(body)
    spec = rt.parse_job({**body, "allow_cpu": True})
    assert spec.allow_cpu and spec.max_wall_s == 10.0


def test_parse_job_valido_vira_spec_com_budget_de_wall(rt):
    spec = rt.parse_job({"id": "j1", "board": "mi50", "kind": "ops", "claim": "serving-api",
                         "cpu_cmd": [_job(rt.job_root)], "budget_s": 30, "preemptible": False,
                         "notes": ["janela curta"]})
    assert (spec.id, spec.max_wall_s, spec.preemptible) == ("j1", 30.0, False)
    assert spec.hold_ttl_s == 150.0


# --------------------------------------------------------------------------- sinais reais
def test_board_signals_agrega_inflight_slots_idle_e_ttft():
    m = Metrics()
    for v in (1.0, 2.0, 40.0):
        m.ttft("b1", v)
    states = [_state("b1", np=2, inflight=1, idle_since=time.monotonic() - 5),
              _state("b2", np=1, queued=2, idle_since=time.monotonic() - 900)]
    sig = board_signals(board="mi50", states=states, metrics=m, contention=True,
                        prefill35=False, vram_free_mb=1234)
    assert (sig.inflight, sig.queued, sig.slots) == (1, 2, 3)
    assert sig.idle_s <= 5.1             # o backend ocupado manda
    assert sig.ttft_p95_s == 40.0
    assert sig.vram_free_mb == 1234 and sig.contention is True
    assert sig.engine_up is True


def test_board_signals_usa_modelos_do_modo_ativo():
    modes = SimpleNamespace(mode="m35", modes={"m35": ["mi50-35b"], "m27": ["mi50-27b"]},
                            switching=None)
    sig = board_signals(board="mi50", states=[_state("mi50-router", modes=modes)],
                        metrics=None, contention=False, prefill35=False, vram_free_mb=None)
    assert sig.models == ("mi50-35b",)
    assert sig.switching is False
    modes.switching = "m27"
    assert board_signals(board="mi50", states=[_state("mi50-router", modes=modes)], metrics=None,
                         contention=False, prefill35=False, vram_free_mb=None).switching is True


def test_board_signals_engine_parada_e_placa_cedivel():
    states = [_state("mi50-router", healthy=False)]
    sig = board_signals(board="mi50", states=states, metrics=None, contention=False,
                        prefill35=True, vram_free_mb=None)
    assert sig.engine_up is False and sig.unhealthy is True and sig.prefill35 is True


def test_board_signals_sem_backend_e_indisponivel():
    sig = board_signals(board="mi50", states=[], metrics=None, contention=False,
                        prefill35=False, vram_free_mb=None)
    assert sig.unhealthy and not sig.engine_up


# --------------------------------------------------------------------------- execucao
def _prepare(rt):
    rt.job_root.mkdir(parents=True, exist_ok=True)
    rt.budget.load()
    rt._started = True


async def _wait_state(rt, job_id, want, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        job = rt.scheduler.get(job_id)
        if job is not None and job.state is want:
            return job
        await asyncio.sleep(0.02)
    raise AssertionError(f"job {job_id} nao chegou a {want}: {rt.scheduler.get(job_id)}")


async def test_runtime_executa_job_de_cpu_e_grava_artefatos(rt):
    marker = rt.job_root / "marcador"
    rt.scheduler.submit(rt.parse_job({
        "id": "cpu1", "board": "mi50", "kind": "ops", "claim": "serving-api",
        "cpu_cmd": [_job(rt.job_root, "cpu.sh", f"echo feito > {marker}")], "budget_s": 30}))
    _prepare(rt)
    try:
        await rt.tick({b: _signals(board=b) for b in rt.cfg.boards})
        job = await _wait_state(rt, "cpu1", tj.JobState.DONE)
        assert job.mode == "cpu" and job.reason == "ok"
        assert marker.exists()
        doc = json.loads((rt.job_root / "cpu1" / "job.json").read_text())
        assert doc["state"] == "done" and doc["rc"] == 0 and doc["mode"] == "cpu"
        assert (rt.job_root / "cpu1" / "job.log").exists()
        assert rt.budget.used_today("mi50") > 0
    finally:
        await rt.stop()


async def test_runtime_job_de_gpu_espera_engine_parada(rt):
    rt.scheduler.submit(rt.parse_job({
        "id": "gpu1", "board": "mi50", "kind": "ab", "claim": "gpu-kernel",
        "gpu_cmd": [_job(rt.job_root)], "budget_s": 30}))
    assert rt.policy.require_engine_stopped is True
    acts = await rt.tick({"mi50": _signals(engine_up=True)})
    hold = [a for a in acts if a.kind == "hold"]
    assert hold and "engine-up" in hold[0].detail.get("gpu_blockers", [])
    assert rt.scheduler.get("gpu1").state is tj.JobState.QUEUED


async def test_runtime_job_de_gpu_admitido_com_engine_parada_e_hold(rt):
    started = rt.job_root / "gpu-rodou"
    _prepare(rt)
    rt.scheduler.submit(rt.parse_job({
        "id": "gpu2", "board": "mi50", "kind": "ab", "claim": "gpu-kernel",
        "gpu_cmd": [_job(rt.job_root, "gpu.sh", f"echo ok > {started}")], "budget_s": 30}))
    acts = await rt.tick({"mi50": _signals(engine_up=False, idle_s=10_000)})
    kinds = [a.kind for a in acts]
    assert "admit_gpu" in kinds
    job = rt.scheduler.get("gpu2")
    assert job.mode == "gpu" and job.hold is not None
    assert (Path(rt.cfg.boards["mi50"].holds_dir) / "hold-mi50.json").exists()
    await _wait_state(rt, "gpu2", tj.JobState.DONE)
    assert started.exists()
    assert not (Path(rt.cfg.boards["mi50"].holds_dir) / "hold-mi50.json").exists()
    await rt.stop()


async def test_runtime_preempta_cpu_por_trafego_e_retoma_com_resume(rt):
    root = rt.job_root
    cpu_marker, resume_marker = root / "cpu", root / "resume"
    script = ("trap 'exit 0' TERM\n"
              f"echo $$ > {cpu_marker}\n"
              "while :; do sleep 0.05; done")
    rt.scheduler.submit(rt.parse_job({
        "id": "cpu2", "board": "mi50", "kind": "ops", "claim": "serving-api",
        "cpu_cmd": [_job(root, "cpu.sh", script)],
        "resume_cmd": [_job(root, "resume.sh", f"echo ok > {resume_marker}")],
        "budget_s": 60}))
    _prepare(rt)
    try:
        await rt.tick({"mi50": _signals()})
        await _wait_state(rt, "cpu2", tj.JobState.RUNNING)
        end = time.monotonic() + 5
        while not cpu_marker.exists() and time.monotonic() < end:
            await asyncio.sleep(0.02)
        acts = await rt.tick({"mi50": _signals(inflight=1)})
        assert acts[0].kind == "preempt"   # o resto do ciclo so registra a espera
        job = rt.scheduler.get("cpu2")
        assert job.state is tj.JobState.QUEUED and job.preemptions == 1 and job.resumed == 1
        assert not rt.running                 # processo parado no mesmo tick
        # proximo vao: o resume roda e nao o cpu_cmd
        acts = await rt.tick({"mi50": _signals()})
        run = [a for a in acts if a.kind == "run_cpu"]
        assert run and run[0].detail["resume"] is True
        await _wait_state(rt, "cpu2", tj.JobState.DONE)
        assert resume_marker.exists()
        doc = json.loads((root / "cpu2" / "job.json").read_text())
        assert doc["preemptions"] == 1 and doc["resumed"] == 1
    finally:
        await rt.stop()


async def test_runtime_kill_switch_aborta_e_nao_admite(rt):
    rt.scheduler.submit(rt.parse_job({
        "id": "cpu3", "board": "mi50", "kind": "ops", "claim": "serving-api",
        "cpu_cmd": [_job(rt.job_root, "long.sh", "trap 'exit 0' TERM\nwhile :; do sleep 0.05; done")],
        "budget_s": 60}))
    _prepare(rt)
    try:
        await rt.tick({"mi50": _signals()})
        await _wait_state(rt, "cpu3", tj.JobState.RUNNING)
        Path(rt.cfg.disable_file).write_text("1", encoding="utf-8")
        acts = await rt.tick({"mi50": _signals()})
        assert acts == []
        assert rt.scheduler.get("cpu3").state is tj.JobState.ABORTED
        assert not rt.running
    finally:
        await rt.stop()


# --------------------------------------------------------------------------- auth / endpoints
async def test_endpoint_sem_token_401_e_status_nao_vaza_chave(env, monkeypatch, tmp_path):
    monkeypatch.setenv("TJ_E2E", "segredo-123")
    fake = Fake("b1")
    p = await env([fake], [{}], testjobs={
        "enabled": True, "token_env": "TJ_E2E", "header": "x-pool-test-token",
        "job_root": str(tmp_path / "jobs"), "disable_file": str(tmp_path / "tj.disable"),
        "policy": {"tick_s": 0.05}, "boards": {"mi50": {"backends": ["b1"]}}})
    async with p.http.get(p.url + "/pool/testjobs") as r:
        assert r.status == 401
    async with p.http.get(p.url + "/pool/testjobs", headers={"x-pool-test-token": "errado"}) as r:
        assert r.status == 401
    async with p.http.get(p.url + "/pool/testjobs", headers={"x-pool-test-token": "segredo-123"}) as r:
        assert r.status == 200
        body = await r.text()
        assert "segredo-123" not in body
        doc = json.loads(body)
        assert doc["enabled"] is True and doc["boards"]["mi50"]["signals"]["slots"] == 1


async def test_endpoint_submit_sem_budget_422_e_valido_202(env, monkeypatch, tmp_path):
    monkeypatch.setenv("TJ_E2E", "k")
    fake = Fake("b1")
    root = tmp_path / "jobs"
    p = await env([fake], [{}], testjobs={
        "enabled": True, "token_env": "TJ_E2E", "job_root": str(root),
        "disable_file": str(tmp_path / "tj.disable"), "policy": {"tick_s": 0.05},
        "boards": {"mi50": {"backends": ["b1"]}}})
    h = {"x-pool-test-token": "k"}
    script = _script(root, "ok.sh", "exit 0")
    async with p.http.post(p.url + "/pool/testjobs", headers=h,
                           json={"id": "x1", "board": "mi50", "kind": "ops",
                                 "claim": "serving-api", "cpu_cmd": [str(script)]}) as r:
        assert r.status == 422
    async with p.http.post(p.url + "/pool/testjobs", headers=h,
                           json={"id": "x1", "board": "mi50", "kind": "ops",
                                 "claim": "serving-api", "cpu_cmd": [str(script)],
                                 "budget_s": 60}) as r:
        assert r.status == 202
        doc = await r.json()
        assert doc["id"] == "x1" and doc["budget_s"] == 60
    async with p.http.post(p.url + "/pool/testjobs", headers=h,
                           json={"id": "x1", "board": "mi50", "kind": "ops",
                                 "claim": "serving-api", "cpu_cmd": [str(script)],
                                 "budget_s": 60}) as r:
        assert r.status == 409          # duplicado
    async with p.http.delete(p.url + "/pool/testjobs/x1", headers=h) as r:
        assert r.status == 200 and (await r.json())["state"] in ("rejected", "aborted", "done")


async def test_endpoint_503_com_kill_switch(env, monkeypatch, tmp_path):
    monkeypatch.setenv("TJ_E2E", "k")
    fake = Fake("b1")
    root = tmp_path / "jobs"
    kill = tmp_path / "tj.disable"
    p = await env([fake], [{}], testjobs={
        "enabled": True, "token_env": "TJ_E2E", "job_root": str(root),
        "disable_file": str(kill), "policy": {"tick_s": 0.05},
        "boards": {"mi50": {"backends": ["b1"]}}})
    kill.write_text("1", encoding="utf-8")
    h = {"x-pool-test-token": "k"}
    script = _script(root, "ok.sh", "exit 0")
    async with p.http.post(p.url + "/pool/testjobs", headers=h,
                           json={"id": "x1", "board": "mi50", "kind": "ops",
                                 "claim": "serving-api", "cpu_cmd": [str(script)],
                                 "budget_s": 60}) as r:
        assert r.status == 503
    async with p.http.get(p.url + "/pool/testjobs", headers=h) as r:
        assert (await r.json())["kill_switch"] is True


async def test_endpoint_nao_aceita_a_chave_do_pool(env, monkeypatch, tmp_path):
    monkeypatch.setenv("POOL_CLIENT_KEY", "chave-do-pool")
    monkeypatch.setenv("TJ_E2E", "k")
    fake = Fake("b1")
    p = await env([fake], [{}], client_key_env="POOL_CLIENT_KEY", testjobs={
        "enabled": True, "token_env": "TJ_E2E", "job_root": str(tmp_path / "jobs"),
        "disable_file": str(tmp_path / "tj.disable"), "policy": {"tick_s": 0.05},
        "boards": {"mi50": {"backends": ["b1"]}}})
    async with p.http.get(p.url + "/pool/testjobs",
                          headers={"Authorization": "Bearer chave-do-pool"}) as r:
        assert r.status == 401          # D7: chave separada, nunca a do pool


# --------------------------------------------------------------------------- fallback
def _gpu_rt(tmp_path, *, preemptible: bool):
    states = [_state("mi50-router", models=["mi50-35b"]),
              _state("rtx3090-27b", models=["qwen3.8-27b"])]
    cfg = _cfg(tmp_path, boards={
        "mi50": {"backends": ["mi50-router"], "holds_dir": str(tmp_path / "holds"),
                 "allow_gpu_jobs": True},
        "rtx3090": {"backends": ["rtx3090-27b"], "holds_dir": str(tmp_path / "holds"),
                    "allow_gpu_jobs": True},
    })
    rt = TestJobsRuntime(FakeApp(states), cfg)
    gpu = _script(rt.job_root, "gpu.sh", "sleep 30")
    payload = {
        "id": "g1", "board": "mi50", "kind": "ab", "claim": "gpu-kernel",
        "gpu_cmd": [str(gpu)], "budget_s": 60, "preemptible": preemptible}
    if preemptible:
        payload["resume_cmd"] = [str(_script(rt.job_root, "gpu-resume.sh", "sleep 30"))]
    rt.scheduler.submit(rt.parse_job(payload))
    rt.scheduler._admit(time.time(), {"mi50": _signals(engine_up=False, idle_s=10_000)},
                        {})
    assert rt.scheduler.get("g1").state is tj.JobState.RUNNING
    return rt


def _Info(model="mi50-35b"):
    return SimpleNamespace(model=model)


async def test_prod_gate_rota_para_placa_alternativa_com_o_modelo(tmp_path):
    rt = _gpu_rt(tmp_path, preemptible=False)
    async def fake_signals():
        return {"mi50": _signals(engine_up=True, models=("qwen3.8-27b",)),
                "rtx3090": _signals(board="rtx3090", engine_up=True, models=("qwen3.8-27b",))}
    rt._started = True
    rt.signals = fake_signals
    exclude, resp = await rt.prod_gate(_Info(model="qwen3.8-27b"), {"mi50-router", "rtx3090-27b"})
    assert resp is None and exclude == {"mi50-router"}
    assert rt.metrics.fallback[("qwen3.8-27b", "route_alternate")] == 1


async def test_prod_gate_sem_alternativa_espera_e_da_503_com_retry_after(tmp_path):
    rt = _gpu_rt(tmp_path, preemptible=False)
    async def fake_signals():
        return {"mi50": _signals(engine_up=True, models=("mi50-35b",)),
                "rtx3090": _signals(board="rtx3090", engine_up=False, models=("qwen3.8-27b",))}
    rt._started = True
    rt.signals = fake_signals
    started = time.monotonic()
    exclude, resp = await rt.prod_gate(_Info(), {"mi50-router", "rtx3090-27b"})
    assert resp is not None and resp.status == 503
    assert int(resp.headers["Retry-After"]) >= 1
    assert time.monotonic() - started >= rt.policy.queue_short_s * 0.5


async def test_prod_gate_preempta_job_preemptivel_e_serve_local(tmp_path):
    rt = _gpu_rt(tmp_path, preemptible=True)
    async def fake_signals():
        return {"mi50": _signals(engine_up=False, models=("mi50-35b",)),
                "rtx3090": _signals(board="rtx3090", engine_up=True, models=("qwen3.8-27b",))}
    rt._started = True
    rt.signals = fake_signals
    exclude, resp = await rt.prod_gate(_Info(), {"mi50-router", "rtx3090-27b"})
    assert resp is None and exclude == set()
    assert rt.scheduler.get("g1").state is tj.JobState.QUEUED
    assert rt.scheduler.get("g1").preemptions == 1


async def test_prod_gate_falha_interna_nunca_derruba_a_producao(tmp_path):
    rt = _gpu_rt(tmp_path, preemptible=True)
    rt._started = True
    async def boom():
        raise RuntimeError("boom")
    rt.signals = boom
    assert await rt.prod_gate(_Info(), {"mi50-router"}) == (set(), None)


# --------------------------------------------------------------------------- metricas
def test_metrics_ttft_p95_e_render():
    m = Metrics()
    for v in (0.5, 1.0, 2.0, 100.0):
        m.ttft("b1", v)
    assert m.ttft_p95("b1") == 100.0
    m.ttft("b1", 0.1, window=2)
    assert len(m.ttft_ms["b1"]) == 2
    jm = tj.JobMetrics()
    jm.job("mi50", "ops", "cpu", "ok", queued_s=1.0, run_s=2.0)
    jm.preemption("mi50", "prod-arrival")
    jm.fallback_event("mi50-35b", "retry_after")
    text = jm.render()
    assert 'pool_testjob_total{board="mi50",kind="ops",mode="cpu",result="ok"} 1' in text
    assert 'pool_testjob_preemptions_total{board="mi50",reason="prod-arrival"} 1' in text
    assert 'pool_testjob_fallback_total{model="mi50-35b",decision="retry_after"} 1' in text
