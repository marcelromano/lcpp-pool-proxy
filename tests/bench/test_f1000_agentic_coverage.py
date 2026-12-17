"""F-1000: cobertura real por campo do export e baseline A/A registrado (CPU)."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from bench import agentic_export as export
from bench import agentic_scorecard as scorecard

WINDOWS = (
    "2026-12-09T16:00:00+00:00/2026-12-09T17:00:00+00:00",
    "2026-12-07T12:00:00+00:00/2026-12-07T13:00:00+00:00",
)


def source_row(*, stamp: str, sid: str, f999: bool = False, failed: str | None = None) -> dict:
    row = {
        "timestamp": stamp, "status": 200, "sid": sid, "backend": "amd-block-q4",
        "prompt_tokens": 1024, "generation_tokens": 64,
        "timings": {"prompt_n": 512, "cache_n": 512, "prompt_ms": 100.0},
        # Campos antigos NÃO podem virar measurement dos campos F-999.
        "reason": "scheduler_affinity", "refusal": "window:gpu_run", "slot": 3,
        "prefix_reusable_tokens": {"backend": 512, "best_other": 256},
        # Conteúdo proibido: não pode atravessar o export.
        "prompt": "SEGREDO DO PROMPT", "api_key": "sk-nunca", "messages": [{"content": "token bruto"}],
    }
    if f999:
        row.update({
            "request_id": "req-f1000-01", "attempt": 1,
            "reserve_tokens_requested": 128, "slot_epoch": "7:+1700000000.5",
            "board_epoch": "123:1700000100.5", "failed_reason": failed,
            "prefix_share_tokens": 0, "cache_reuse_tokens": 512,
        })
    return row


def export_rows(tmp_path: Path, rows: list[dict]) -> dict:
    source = tmp_path / "request-log.jsonl"
    source.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = tmp_path / "traces"
    assert export.main(["--source", str(source), "--out", str(out),
                        "--primary", WINDOWS[0], "--validation", WINDOWS[1]]) == 0
    return json.loads((out / "primary.manifest.json").read_text(encoding="utf-8"))


def test_traco_antigo_mantem_cobertura_zero_em_todos_os_campos_f999(tmp_path):
    manifest = export_rows(tmp_path, [
        source_row(stamp="2026-12-09T16:00:00+00:00", sid="s1"),
        source_row(stamp="2026-12-09T16:00:05+00:00", sid="s1"),
    ])
    cov = manifest["coverage"]
    for field in ("request_id", "attempt", "epoch", "slot", "slot_epoch", "board_epoch",
                  "failed_reason", "prefix_share_tokens", "cache_reuse_tokens"):
        assert cov[field] == 0.0, field
    assert all(manifest["measured_counts"][f] == 0 for f in (
        "request_id", "attempt", "epoch", "slot", "slot_epoch", "board_epoch",
        "failed_reason", "prefix_share_tokens", "cache_reuse_tokens"))
    assert cov["prefix_probe"] == 1.0  # probe antigo continua medido
    event = json.loads((tmp_path / "traces/primary.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert event["request_id"].startswith("unavailable:")
    assert event["attempt"] is None
    assert event["slot"] is None and event["engine_epoch"] is None
    assert event["failed_reason"] is None  # reason/refusal antigos não são classificação


def test_traco_com_f999_publica_cobertura_real_e_redacao(tmp_path):
    manifest = export_rows(tmp_path, [
        source_row(stamp="2026-12-09T16:00:00+00:00", sid="s1", f999=True,
                   failed="window:gpu_run"),
        source_row(stamp="2026-12-09T16:00:05+00:00", sid="s1", f999=True),
    ])
    cov = manifest["coverage"]
    for field in ("request_id", "attempt", "epoch", "slot", "slot_epoch", "board_epoch",
                  "failed_reason", "prefix_share_tokens", "cache_reuse_tokens"):
        assert cov[field] > 0, (field, cov)
    assert cov["failed_reason"] == 0.5
    assert cov["cache_reuse_tokens"] == 1.0
    assert cov["prefix_share_tokens"] == 1.0  # zero medido conta como cobertura
    text = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "traces").glob("*.json*"))
    for forbidden in ("SEGREDO", "sk-nunca", "token bruto", "messages", "api_key",
                      "scheduler_affinity"):
        assert forbidden not in text, forbidden
    # O rótulo classificado é permitido; a frase/nível antigo de reason não é copiado.
    event = json.loads((tmp_path / "traces/primary.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert event["failed_reason"] == "window:gpu_run"


def test_scorecard_publica_baseline_aa_e_none_sem_medicao(tmp_path):
    rows = [
        {"session": "s1", "turn_order": 0, "arrival_s": 0.0, "prompt_tokens": 100,
         "generation_tokens": 10, "model_group": "task/moe", "backend_observed": "par",
         "prefix_interval": {"max": 0, "measured": False}, "overlap_interval": {"max": 100},
         "cache_n": 0, "ttft_ms": 10.0, "status": 200},
        {"session": "s2", "turn_order": 0, "arrival_s": 0.0, "prompt_tokens": 200,
         "generation_tokens": 10, "model_group": "task/moe", "backend_observed": "par",
         "prefix_interval": {"max": 0, "measured": False}, "overlap_interval": {"max": 200},
         "cache_n": 0, "ttft_ms": 10.0, "status": 200},
    ]
    trace = tmp_path / "trace.jsonl"
    trace.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = asyncio.run(scorecard.scorecard(trace, group="task/moe", sessions=2))
    base = out["baseline_registrada"]
    assert out["aa_reproducible"] is True
    assert base["%turnos_frios"] == 100.0
    assert base["tokens_reutilizados/tokens_entrada"] == 0.0
    assert base["tokens_entrada"] == 300
    assert base["meta_de_desempenho"] is None
    assert base["cobertura_export"] is None
    assert out["arms"]["aa"]["baseline"] == {k: v for k, v in base.items()
                                             if k not in ("origem", "cobertura_export")}


def test_baseline_sem_turnos_e_none_explicito():
    assert scorecard.baseline({})["%turnos_frios"] is None
    assert scorecard.baseline({})["tokens_reutilizados/tokens_entrada"] is None
