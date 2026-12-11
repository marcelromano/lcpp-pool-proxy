"""t2728 — portao de **nao-regressao do valor** no deploy (sugestao #3 da t2724).

O `tools/value_gate.py` roda o replay deterministico (`--sintetico kvq`) e compara o liquido
de cada politica com a baseline versionada (`tools/value-baseline.json`). Esta suite cobra:

1. o portao passa com a baseline versionada (rc 0) e nao toca em nada;
2. uma perda de liquido acima da tolerancia reprova (rc 10, com a politica na lista);
3. baseline ilegivel = rc 12 (o portao nao mente "ok" sem baseline);
4. `--write-baseline` sem `--motivo` = rc 2 (baseline que muda e' dado, com motivo).

CPU pura e sem rede: o cenario e' sintetico e deterministico (t2724).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(__file__))

TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import value_gate  # noqa: E402


def test_gate_passa_com_a_baseline_versionada(capsys):
    assert value_gate.BASELINE.exists(), "a baseline do valor tem de estar versionada"
    assert value_gate.main(["--json"]) == 0
    saida = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert saida["ok"] is True and saida["problemas"] == []


def test_gate_reprova_quando_o_liquido_cai_alem_da_tolerancia(capsys, tmp_path):
    baseline = json.loads(value_gate.BASELINE.read_text(encoding="utf-8"))
    atual = json.loads(json.dumps(baseline["metricas"]))
    atual["valor"][value_gate.GANHO] = baseline["metricas"]["valor"][value_gate.GANHO] * 0.5
    problemas = value_gate.comparar(baseline, atual, tolerancia=0.02)
    assert [p["politica"] for p in problemas] == ["valor"]
    assert problemas[0]["perda_rel"] == pytest.approx(0.5, abs=0.01)
    # e o `main` devolve 10 quando a baseline pinada esta' ACIMA do replay atual
    caminho = tmp_path / "baseline.json"
    caminho.write_text(json.dumps(baseline), encoding="utf-8")
    assert value_gate.main(["--json", "--baseline", str(caminho)]) == 0
    alvo = tmp_path / "regredida.json"
    regredida = json.loads(json.dumps(baseline))
    regredida["metricas"]["valor"][value_gate.GANHO] = (
        baseline["metricas"]["valor"][value_gate.GANHO] * 1.5)
    alvo.write_text(json.dumps(regredida), encoding="utf-8")
    assert value_gate.main(["--json", "--baseline", str(alvo)]) == 10


def test_gate_sem_baseline_nao_diz_ok(tmp_path):
    assert value_gate.main(["--baseline", str(tmp_path / "nao-existe.json")]) == 12


def test_write_baseline_exige_motivo():
    assert value_gate.main(["--write-baseline"]) == 2
