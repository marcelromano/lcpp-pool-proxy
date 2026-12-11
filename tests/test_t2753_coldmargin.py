"""t2753 — testes da sonda de logprobs do cofre (`tools/coldmargin.py`).

O ponto que esta suite tranca: o cliente da t2738 lia `completion_probabilities[i]["probs"]`
— chave que este fork **nunca** emite — e concluiu que o endpoint "voltava vazio", o que
deixou o gate numerico do codec (KLD/margem) sem instrumento. A fixture abaixo e' uma
resposta REAL do engine de producao do 35B (`/completion` com `n_probs`, temperatura 0).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

import coldmargin  # noqa: E402  (import depois do sys.path: a pasta tools nao e' pacote)


# ---------------------------------------------------------------- fixture real
def _entrada(tok, texto, lp):
    return {"id": tok, "token": texto, "bytes": list(texto.encode()), "logprob": lp}


RESPOSTA_REAL = {
    "content": " .",
    "completion_probabilities": [
        {"id": 256, "token": " ", "bytes": [32], "logprob": -3.4893805980682373,
         "top_logprobs": [_entrada(256, " ", -3.4893805980682373),
                          _entrada(13, ".", -3.6731114387512207),
                          _entrada(25, ":", -3.940831184387207),
                          _entrada(1202, " person", -4.301458358764648)]},
        {"id": 13, "token": ".", "bytes": [46], "logprob": -1.25,
         "top_logprobs": [_entrada(13, ".", -1.25),
                          _entrada(256, " ", -2.75)]},
    ],
}


def test_parse_le_top_logprobs_e_nao_a_chave_inexistente_probs():
    pos = coldmargin.parse_positions(RESPOSTA_REAL)
    assert len(pos) == 2
    assert [p["id"] for p in pos[0]] == [256, 13, 25, 1202]
    assert pos[0][0]["token"] == " "
    assert pos[0][0]["logprob"] == pytest.approx(-3.4893806, abs=1e-6)


def test_forma_da_t2738_devolve_vazio_e_por_isso_o_instrumento_mentia():
    # o doc do erro: a lista esta em `top_logprobs`, `probs` nao existe neste fork
    doc = {"completion_probabilities": [{"id": 1, "token": "x", "probs": []}]}
    assert coldmargin.parse_positions(doc) == [[]]
    assert coldmargin.margin([]) is None


def test_post_sampling_probs_usa_prob_e_o_log_vem_do_prob():
    doc = {"completion_probabilities": [
        {"id": 7, "token": "x", "prob": 0.75,
         "top_probs": [{"id": 7, "token": "x", "prob": 0.75},
                       {"id": 8, "token": "y", "prob": 0.25}]}]}
    pos = coldmargin.parse_positions(doc)
    assert pos[0][0]["logprob"] == pytest.approx(math.log(0.75))
    assert coldmargin.margin(pos[0]) == pytest.approx(math.log(0.75) - math.log(0.25))


def test_margem_e_lp1():
    pos = coldmargin.parse_positions(RESPOSTA_REAL)[0]
    assert coldmargin.lp1(pos) == pytest.approx(-3.4893806, abs=1e-6)
    assert coldmargin.margin(pos) == pytest.approx(-3.4893806 + 3.6731114, abs=1e-6)


def test_kld_truncada_zero_em_igual_e_positiva_em_deslocamento():
    a = coldmargin.parse_positions(RESPOSTA_REAL)[0]
    b = coldmargin.parse_positions(RESPOSTA_REAL)[1]
    assert coldmargin.kld_trunc(a, a) == pytest.approx(0.0, abs=1e-12)
    assert coldmargin.kld_trunc(a, b) > 0.0


def test_compare_aprova_braco_identico_e_reprova_token_diferente():
    ref = coldmargin.parse_positions(RESPOSTA_REAL)
    igual = coldmargin.compare(ref, ref)
    assert igual["aprovado"] and igual["primeiro_token_identico"]
    assert igual["d_lp1"] == pytest.approx(0.0, abs=1e-12)
    # troca do argmax na 1a posicao: reprova mesmo com logprobs proximos
    outro = [[dict(p) for p in pos] for pos in ref]
    outro[0][0], outro[0][1] = outro[0][1], outro[0][0]
    res = coldmargin.compare(ref, outro)
    assert res["primeiro_token_identico"] is False
    assert res["aprovado"] is False


def test_compare_reprova_margem_de_lp1_acima_do_gate():
    ref = coldmargin.parse_positions(RESPOSTA_REAL)
    longe = [[dict(p) for p in pos] for pos in ref]
    longe[0][0]["logprob"] += coldmargin.MARGIN_NAT + 0.01
    res = coldmargin.compare(ref, longe)
    assert res["top1_igual"] is True          # mesmo argmax...
    assert res["aprovado"] is False           # ...mas a margem andou demais
    assert res["d_lp1"] > coldmargin.MARGIN_NAT


def test_compare_nao_quebra_quando_um_lado_nao_tem_probabilidades():
    ref = coldmargin.parse_positions(RESPOSTA_REAL)
    res = coldmargin.compare(ref, [[] for _ in ref])
    assert res["aprovado"] is False
    assert res["n_posicoes"] == len(ref)
    assert res["posicoes_cobertas"] is True
