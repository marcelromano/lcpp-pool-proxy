"""F-1003: capacidade KV admitível por simulação — ctx preservado, miss frio, rótulo (CPU)."""
from __future__ import annotations

import json

import pytest

pytest.importorskip("parkpipe", reason="parkpipe vive em scripts/build-registry, fora do pacote publico")

from bench import capacity_sim as sim
from bench import capacity_sim_lib as lib

BASE = {
    "total_mib": 24576.0, "used_mib": 1024.0, "streams_max": 4, "np": 4,
    "model_mib": 19000.0, "kv_per_stream_mib": 1300.0, "margin_mib": 1024.0,
    "seed": 998,
}


def test_ctx_contract_preserved_and_reduction_marked():
    ctx, marked = lib.check_ctx_contract(BASE, declared_ctx=262144 * 4, np=4)
    assert ctx == 262144 * 4 and marked is False
    # ctx reduzido sem permissão: recusado explicitamente.
    with pytest.raises(lib.CtxReductionError):
        lib.check_ctx_contract({**BASE, "ctx_slot": 65536}, declared_ctx=262144 * 4, np=4)
    # ctx reduzido com permissão declarada: marcado, não silencioso.
    ctx, marked = lib.check_ctx_contract({**BASE, "ctx_slot": 65536, "allow_ctx_reduction": True},
                                         declared_ctx=262144 * 4, np=4)
    assert ctx == 65536 * 4 and marked is True


def test_max_streams_and_shortfall_published():
    art = sim.build(dict(BASE))
    assert art["schema"] == sim.SCHEMA
    assert art["kind"] == "simulacao"
    assert art["evidence_parity"] is False
    assert art["measured"] is False
    assert art["ctx_declared"] == 262144 * 4
    assert art["np"] == 4
    assert art["admitted_streams"] >= 1
    assert art["shortfall_mib"] is not None
    assert art["capacity_streams"]["schema"] == "llama-coordinator/vram-capacity/1"


def test_cold_miss_counts_simulated_oom():
    art = sim.build({**BASE, "force_cold": True, "kv_bytes_per_token": 1536, "cold": True,
                     "kv_per_stream_mib": 9000.0})
    cold = art["cold_miss"]
    assert cold["kind"] == "simulacao"
    assert cold["force_cold"] is True
    # KV por stream = teto do ctx sob np=4: refuse_unless_fits recusa => OOM simulado contado.
    assert cold["refused"] is True
    assert cold["simulated_oom"] >= 1
    assert art["zero_oom_claim"] is None
    assert cold["zero_oom_claim"] is None


def test_no_evidence_parity_and_limits_declared():
    art = sim.build(dict(BASE))
    assert art["evidence_parity"] is False
    assert any("paridade" in lim for lim in art["limits"])
    assert art["gpu_hours"] == 0


def test_cli_writes_artifact(tmp_path):
    spec = dict(BASE)
    spec_path = tmp_path / "spec.json"
    out_path = tmp_path / "capacity.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    rc = sim.main(["--spec", str(spec_path), "--out", str(out_path)])
    assert rc == 0
    art = json.loads(out_path.read_text(encoding="utf-8"))
    assert art["kind"] == "simulacao" and art["np"] == 4


def test_cli_documented_ctx_slot_preserves_setup(tmp_path):
    """O exemplo da doc (ctx_slot por slot, np=4) roda sem allow_ctx_reduction."""
    spec_path = tmp_path / "spec.json"
    out_path = tmp_path / "capacity.json"
    spec_path.write_text(json.dumps({**BASE, "ctx_slot": 262144, "np": 4}), encoding="utf-8")
    assert sim.main(["--spec", str(spec_path), "--out", str(out_path)]) == 0
    art = json.loads(out_path.read_text(encoding="utf-8"))
    assert art["ctx_slot"] == 262144
    assert art["ctx_declared"] == 262144 * 4
    assert art["ctx_reducao_marcada"] is False


def test_cli_reduced_ctx_sem_permissao_e_recusado(tmp_path):
    spec_path = tmp_path / "spec.json"
    out_path = tmp_path / "capacity.json"
    spec_path.write_text(json.dumps({**BASE, "ctx_slot": 65536, "np": 4}), encoding="utf-8")
    with pytest.raises(lib.CtxReductionError):
        sim.main(["--spec", str(spec_path), "--out", str(out_path)])
    assert not out_path.exists()


def test_replay_np4_ctx_preserved(tmp_path):
    """np=4 no replay: ctx por placa = np * ctx_slot, nunca cortado; ctx_impossible contado."""
    trace = tmp_path / "primary.jsonl"
    rows = [{"session": f"s{i}", "turn_order": 0, "arrival_s": float(i), "prompt_tokens": 4096,
             "generation_tokens": 64, "model_group": "task/moe"} for i in range(6)]
    trace.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    art = sim.build({**BASE, "trace": str(trace), "model_group": "task/moe", "max_sessions": 4})
    rp = art["replay"]
    assert rp["np"] == 4
    assert rp["ctx_max_per_board"] == 4 * 262144
    assert rp["turns_completed"] >= 1
    assert art["ctx_reducao_marcada"] is False