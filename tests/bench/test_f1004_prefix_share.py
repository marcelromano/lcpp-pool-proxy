"""Testes do braço prefix/share_off (F-1004): determinismo, epoch, cobertura 0, A/A."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

pytest.importorskip("test_agentic_replay_f998", reason="harness de trace privado, fora do pacote publico")

from bench import agentic_replay as replay
from bench.agentic_scorecard import baseline
from test_agentic_replay_f998 import row, save_rows


def test_prefix_and_share_off_are_aa_twins_in_config():
    a = replay.config_for("prefix", 998)
    b = replay.config_for("share_off", 998)
    c = replay.config_for("aa", 998)
    assert a.settings.units.scheduler.qwen4_pressure_balance == c.settings.units.scheduler.qwen4_pressure_balance
    assert a.settings.units.scheduler.qwen4_observed_decode == c.settings.units.scheduler.qwen4_observed_decode
    assert [(b.name, b.url, b.np) for b in a.backends] == [(b.name, b.url, b.np) for b in b.backends]


def test_prefix_reuses_across_slots_and_counts_cross_owner(tmp_path):
    # Duas sessões com prompt idêntico: o bloco compartilhado guarda a célula da
    # última sessão; quando o scheduler coloca a outra sessão em outro slot, o hit
    # é cross-slot e o contador de doador != dono precisa capturar.
    rows = [row("s1", 0, prompt=4096, gen=32, gap=0.0, cache=2048, probe=2048),
            row("s2", 0, prompt=4096, gen=32, gap=0.0, cache=2048, probe=2048),
            row("s1", 1, prompt=4096, gen=32, gap=4.0, cache=2048, probe=2048),
            row("s2", 1, prompt=4096, gen=32, gap=4.0, cache=2048, probe=2048)]
    path = save_rows(tmp_path / "p.jsonl", rows)
    r = asyncio.run(replay.run_arm("prefix", path, closed=True, max_events=40))
    assert r["kv_arm"] == "prefix_share_hypothesis"
    base = baseline(r)
    assert base["meta_de_desempenho"] is None
    prop = base["proporcao_doador_diferente_dono"]
    assert prop is None or 0.0 <= prop <= 1.0
    assert r["cross_owner_hits"] <= r["kv_hits"]
    if r["cross_owner_hits"]:
        assert prop == round(r["cross_owner_hits"] / r["kv_hits"], 4)


def test_share_off_has_no_shared_kv(tmp_path):
    rows = [row("s1", 0, prompt=4096, gen=32, gap=0.0, cache=2048, probe=2048),
            row("s1", 1, prompt=4096, gen=32, gap=4.0, cache=2048, probe=2048)]
    path = save_rows(tmp_path / "so.jsonl", rows)
    r = asyncio.run(replay.run_arm("share_off", path, closed=True, max_events=20))
    assert r["kv_arm"] == "slot_local"
    assert r["cross_owner_hits"] == 0
    base = baseline(r)
    assert "proporcao_doador_diferente_dono" not in base
    assert base["meta_de_desempenho"] is None


def test_epoch_restart_invalidates_shared_cell(tmp_path):
    rows = [row("s1", 0, prompt=4096, gen=32, gap=0.0, cache=2048, probe=2048),
            row("s1", 1, prompt=4096, gen=32, gap=900.0, cache=2048, probe=2048)]
    path = save_rows(tmp_path / "e.jsonl", rows)
    r = asyncio.run(replay.run_arm("prefix", path, closed=True,
                                   inject=(0.0, "epoch_restart", replay.PAR),
                                   max_events=20))
    assert r["restarts"] == 1
    assert r["kv_invalidations"] >= 1
    # Após restart, o turno seguinte da sessão é frio no bloco compartilhado.
    assert r["kv_reused_tokens"] == 0 or r["kv_hits"] == 0


def test_zero_coverage_traces_give_zero_reuse(tmp_path):
    rows = [row("s1", 0, prompt=4096, gen=32, gap=0.0, cache=0, probe=None),
            row("s1", 1, prompt=4096, gen=32, gap=4.0, cache=0, probe=None)]
    path = save_rows(tmp_path / "z.jsonl", rows)
    for arm in ("prefix", "share_off", "aa"):
        r = asyncio.run(replay.run_arm(arm, path, closed=True, max_events=20))
        assert r["kv_reused_tokens"] == 0, arm
        assert r["cold_turns"] == r["turns_completed"], arm


def test_prefix_is_deterministic(tmp_path):
    rows = [row(f"s{i}", 0, prompt=4096, gen=32, gap=0.0, cache=2048, probe=2048) for i in range(3)]
    path = save_rows(tmp_path / "d.jsonl", rows)
    a = asyncio.run(replay.run_arm("prefix", path, closed=True, max_events=20))
    b = asyncio.run(replay.run_arm("prefix", path, closed=True, max_events=20))
    for key in ("decisions", "kv_reused_tokens", "cold_turns", "clock_s", "cross_owner_hits"):
        assert a[key] == b[key], key


def test_aa_unchanged_by_new_fields(tmp_path):
    rows = [row("s1", 0, prompt=4096, gen=32, gap=0.0, cache=2048, probe=2048),
            row("s1", 1, prompt=4096, gen=32, gap=4.0, cache=2048, probe=2048)]
    path = save_rows(tmp_path / "aa.jsonl", rows)
    r = asyncio.run(replay.run_arm("aa", path, closed=True, max_events=20))
    assert r["kv_arm"] == "slot_local"
    assert r["cross_owner_hits"] == 0
    assert r["kv_invalidations"] == 0
    assert r["kv_hits"] + r["kv_cold"] == r["turns_completed"]