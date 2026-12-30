"""F-1018: trocas de epoch observadas no scorecard agêntico (só CPU).

Toda contagem aqui é descrição do traço redigido usada pelo replay/hipótese:
nenhum número é medição de GPU, paridade ou `EVIDENCE tipo=real`.
"""
from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("test_agentic_replay_f998", reason="harness de trace privado, fora do pacote publico")

from bench import agentic_replay as replay
from bench.agentic_scorecard import baseline, scorecard, trocas_de_epoch_observadas
from test_agentic_replay_f998 import row, save_rows


def _row(sid: str, turn: int, *, board: str | None, slot_ep: str | None,
         slot: int | None = 0, gap: float = 2.0) -> dict:
    return row(sid, turn, prompt=4096, gen=32, gap=gap, cache=0, reuse=0,
               slot=slot, slot_epoch=slot_ep, board_epoch=board)


def test_zero_uma_e_multiplas_trocas_sao_contadas(tmp_path):
    zero = trocas_de_epoch_observadas([
        _row("s1", 0, board="e1", slot_ep="e1"),
        _row("s1", 1, board="e1", slot_ep="e1"),
    ])
    assert zero["trocas_de_epoch_observadas"] == 0  # zero observado, não "não medido"
    assert zero["pares_consecutivos_observados"] == 1
    assert zero["por_sessao"] == {"s1": 0}

    uma = trocas_de_epoch_observadas([
        _row("s1", 0, board="e1", slot_ep="e1"),
        _row("s1", 1, board="e1", slot_ep="e1"),
        _row("s1", 2, board="e2", slot_ep="e2"),
        _row("s1", 3, board="e2", slot_ep="e2"),
    ])
    assert uma["trocas_de_epoch_observadas"] == 1
    assert uma["pares_consecutivos_observados"] == 3

    multiplas = trocas_de_epoch_observadas([
        _row("s1", 0, board="e1", slot_ep="e1"),
        _row("s1", 1, board="e2", slot_ep="e2"),
        _row("s1", 2, board="e3", slot_ep="e3"),
    ])
    assert multiplas["trocas_de_epoch_observadas"] == 2
    assert multiplas["turnos_com_epoch"] == 3
    assert multiplas["meta_de_desempenho"] is None


def test_ausencia_total_de_epoch_e_none_nunca_zero_inventado():
    vazio = trocas_de_epoch_observadas([])
    assert vazio["trocas_de_epoch_observadas"] is None
    assert vazio["por_sessao"] == {}

    sem_epoch = trocas_de_epoch_observadas([
        row("s1", 0, prompt=4096, gen=32),
        row("s1", 1, prompt=4096, gen=32),
    ])
    assert sem_epoch["trocas_de_epoch_observadas"] is None
    assert sem_epoch["turnos_sem_epoch"] == 2
    assert sem_epoch["sessoes_sem_epoch"] == 1
    assert sem_epoch["por_sessao"] == {"s1": None}
    assert sem_epoch["meta_de_desempenho"] is None


def test_turno_sem_epoch_nao_cria_troca_artificial():
    info = trocas_de_epoch_observadas([
        _row("s1", 0, board="e1", slot_ep="e1"),
        row("s1", 1, prompt=4096, gen=32),  # sem instrumentação neste turno
        _row("s1", 2, board="e2", slot_ep="e2"),
        _row("s1", 3, board="e2", slot_ep="e2"),
    ])
    # Compara os dois últimos epochs observados; o turno ausente não vira epoch novo.
    assert info["trocas_de_epoch_observadas"] == 1
    assert info["turnos_com_epoch"] == 3
    assert info["turnos_sem_epoch"] == 1
    assert info["pares_consecutivos_observados"] == 2


def test_muda_somente_board_ou_slot_epoch_conta_slot_sozinho_nao():
    board = trocas_de_epoch_observadas([
        _row("s1", 0, board="b1", slot_ep="s1", slot=0),
        _row("s1", 1, board="b2", slot_ep="s1", slot=0),
    ])
    assert board["trocas_de_epoch_observadas"] == 1

    slot_epoch = trocas_de_epoch_observadas([
        _row("s1", 0, board="b1", slot_ep="s1", slot=0),
        _row("s1", 1, board="b1", slot_ep="s2", slot=0),
    ])
    assert slot_epoch["trocas_de_epoch_observadas"] == 1

    dono = trocas_de_epoch_observadas([
        _row("s1", 0, board="b1", slot_ep="s1", slot=0),
        _row("s1", 1, board="b1", slot_ep="s1", slot=1),
    ])
    assert dono["trocas_de_epoch_observadas"] == 0


def test_contagem_por_sessao_nao_mistura_sessoes_e_respeita_turn_order():
    rows = [
        _row("s2", 1, board="e2", slot_ep="e2"),
        _row("s1", 1, board="e9", slot_ep="e9"),
        _row("s2", 0, board="e1", slot_ep="e1"),
        _row("s1", 0, board="e9", slot_ep="e9"),
    ]
    info = trocas_de_epoch_observadas(rows)
    assert info["por_sessao"] == {"s2": 1, "s1": 0}
    assert info["trocas_de_epoch_observadas"] == 1


def test_scorecard_publica_contagem_nos_braços_e_aa_reproducivel(tmp_path):
    rows = [
        _row("s1", 0, board="e1", slot_ep="e1"),
        _row("s1", 1, board="e2", slot_ep="e2"),
        _row("s2", 0, board="e7", slot_ep="e7"),
        _row("s2", 1, board="e7", slot_ep="e7"),
    ]
    trace = save_rows(tmp_path / "epoch.jsonl", rows)
    out = asyncio.run(scorecard(trace, group="task/moe", sessions=2))

    assert out["aa_reproducible"] is True
    assert out["epoch_observado"]["trocas_de_epoch_observadas"] == 1
    assert out["epoch_observado"]["por_sessao"] == {"s1": 1, "s2": 0}
    assert out["baseline_registrada"]["trocas_de_epoch_observadas"] == 1
    assert out["baseline_registrada"]["meta_de_desempenho"] is None
    for arm in out["arms"].values():
        assert arm["baseline"]["trocas_de_epoch_observadas"] == 1
        assert arm["baseline"]["meta_de_desempenho"] is None
        assert arm["evidence_type"] == "simulador"
    assert any("F-1018" in line and "None" in line for line in out["limits"])

    repeat = asyncio.run(scorecard(trace, group="task/moe", sessions=2))
    assert repeat["epoch_observado"] == out["epoch_observado"]
    assert repeat["aa_reproducible"] is True


def test_scorecard_sem_epoch_observado_nao_inventa_zero(tmp_path):
    trace = save_rows(tmp_path / "sem-epoch.jsonl", [
        row("s1", 0, prompt=4096, gen=32),
        row("s1", 1, prompt=4096, gen=32),
    ])
    out = asyncio.run(scorecard(trace, group="task/moe", sessions=2))
    assert out["epoch_observado"]["trocas_de_epoch_observadas"] is None
    assert out["baseline_registrada"]["trocas_de_epoch_observadas"] is None
    assert out["arms"]["aa"]["baseline"]["trocas_de_epoch_observadas"] is None
    assert out["baseline_registrada"]["meta_de_desempenho"] is None
    assert all(a["evidence_type"] == "simulador" for a in out["arms"].values())


def test_contagem_antecipa_restart_do_traço_no_replay(tmp_path):
    """Mesma semântica de `observed_epoch`: uma troca observada => um restart frio."""
    rows = [
        _row("s1", 0, board="e1", slot_ep="e1", gap=0.0),
        _row("s1", 1, board="e2", slot_ep="e2", gap=4.0),
        _row("s1", 2, board="e2", slot_ep="e2", gap=8.0),
    ]
    trace = save_rows(tmp_path / "restart.jsonl", rows)
    r = asyncio.run(replay.run_arm("aa", trace, closed=True, max_events=20))
    assert r["turns_completed"] == 3
    assert r["restart_sources"] == {"trace": 1}
    assert trocas_de_epoch_observadas(rows)["trocas_de_epoch_observadas"] == 1
    assert baseline(r, trocas_de_epoch_observadas(rows))["trocas_de_epoch_observadas"] == 1
