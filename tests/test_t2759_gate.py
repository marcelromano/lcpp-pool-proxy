"""t2759 — gate do codec no harness (`tools/coldmargin.py`).

O brief da t2759 fixa o gate que a t2753 pediu (relatorio §3.1) e que substitui o criterio
de identidade "128/128 tokens" do t2738:

    **1o token igual** + **top-1 igual em TODAS as N posicoes** +
    **|d lp(top-1)| < 0,2 nat** + **KLD truncada do 1o passo <= 0,02**

E o brief tambem e' explicito: **`tq3` continua recusado**. O numero que o reprova ja' na
1a volta e' a KLD p1 (0,0294 medido) contra 0,0121 do `bf16`; a partir da 4a volta a
continuacao gulosa diverge (top-1 3/8) — e o gate ANTIGO (so' 1o token + margem) aprovava
esse caso. Estes testes usam a **resposta real do 35B** arquivada na t2753
(`fixtures/coldmargin/ref-t2753.json`, 8 posicoes x top-40, prompt "1. O valor de hotel e")
e bracos derivados dela com deslocamento conhecido: nenhum numero inventado.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

import coldmargin  # noqa: E402  (a pasta tools nao e' pacote)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "coldmargin" / "ref-t2753.json"


# ---------------------------------------------------------------- fixture real
def _ref() -> list:
    with open(FIXTURE, encoding="utf-8") as fh:
        return json.load(fh)["posicoes"]


def _pos(lista) -> list:
    """Normaliza para o formato do `parse_positions` (id/token/logprob)."""
    return [{"id": p["id"], "token": p.get("token"), "logprob": float(p["logprob"])}
            for p in lista]


def _braco_desloca(ref: list, delta: float) -> list:
    """Braco com o argmax intacto e as alternativas `delta` nat menos provaveis.

    E' o efeito que um codec lossy produz na distribuicao: a escolha gulosa fica, a massa
    em volta se desloca. `delta` controla a KLD truncada — e' o botao que separa o `bf16`
    (0,0121 medido) do `tq3` (0,0294/0,0591/0,0880).
    """
    out = []
    for lista in ref:
        novo = []
        for i, p in enumerate(lista):
            lp = p["logprob"] if i == 0 else p["logprob"] - delta
            novo.append({"id": p["id"], "token": p.get("token"), "logprob": lp})
        out.append(novo)
    return out


def test_fixture_e_a_resposta_real_da_t2753():
    ref = _ref()
    assert len(ref) == 8 and all(len(p) == 40 for p in ref)
    assert ref[0][0]["logprob"] == pytest.approx(-0.7182536125183105, abs=1e-12)
    assert coldmargin.margin(ref[0]) == pytest.approx(1.1516790390014648, abs=1e-9)


# ---------------------------------------------------------------- gate
def test_gate_aprova_peca_identica():
    ref = _ref()
    res = coldmargin.compare(ref, ref)
    assert res["aprovado"] is True
    assert res["motivos"] == []
    assert res["d_lp1"] == pytest.approx(0.0, abs=1e-12)
    assert res["kld_p1"] == pytest.approx(0.0, abs=1e-12)
    assert res["top1_todas"] is True and res["top1_igual_em"] == 8


def test_gate_aprova_deslocamento_compativel_com_o_bf16():
    """KLD p1 ~0,0196 com top-1 8/8 e |d lp| = 0: passa (o teto e' 0,02)."""
    ref = _ref()
    res = coldmargin.compare(ref, _braco_desloca(ref, 0.4))
    assert res["aprovado"] is True, res["motivos"]
    assert 0.01 < res["kld_p1"] < coldmargin.KLD_P1_MAX
    assert res["top1_igual_em"] == 8
    # a identidade da continuacao continua como INFORMACAO, nao como faca
    assert res["d_lp1_max"] == pytest.approx(0.0, abs=1e-12)


def test_gate_reprova_kld_p1_acima_do_teto_mesmo_com_top1_e_margem_intactos():
    """O caso `tq3` de 1 volta: 1o token igual, margem igual, KLD p1 0,0248 -> reprova."""
    ref = _ref()
    res = coldmargin.compare(ref, _braco_desloca(ref, 0.45))
    assert res["aprovado"] is False
    assert res["primeiro_token_identico"] is True
    assert res["top1_todas"] is True
    assert res["kld_p1"] > coldmargin.KLD_P1_MAX
    assert any("KLD p1" in m for m in res["motivos"])


def test_gate_reprova_top1_divergente_em_qualquer_posicao():
    """O caso `tq3` de 4/16 voltas: a divergencia na 4a posicao reprova (top-1 7/8)."""
    ref = _ref()
    arm = [[dict(p) for p in lista] for lista in ref]
    p0, p1 = arm[3][0], arm[3][1]
    arm[3][0] = dict(p1, logprob=p0["logprob"])
    arm[3][1] = dict(p0, logprob=p1["logprob"])
    res = coldmargin.compare(ref, arm)
    assert res["aprovado"] is False
    assert res["top1_igual_em"] == 7 and res["top1_todas"] is False
    assert any("posicoes 3" in m for m in res["motivos"])


def test_gate_reprova_margem_acima_de_0_2_nat():
    ref = _ref()
    arm = [[dict(p) for p in lista] for lista in ref]
    arm[0][0]["logprob"] += coldmargin.MARGIN_NAT + 0.01
    res = coldmargin.compare(ref, arm)
    assert res["aprovado"] is False
    assert abs(res["d_lp1"]) > coldmargin.MARGIN_NAT
    assert any("d lp(top-1)" in m for m in res["motivos"])


def test_tq3_continua_recusado_por_decisao_independente_do_numero():
    """O `tq3` compoe erro a partir da 4a volta: recusa e' de decisao, nao de prompt.

    Mesmo com a sonda identica (o melhor caso possivel) o gate recusa a tag de linha.
    """
    ref = _ref()
    for codec in coldmargin.ROW_CODECS_REFUSED:
        res = coldmargin.compare(ref, ref, codec=codec)
        assert res["aprovado"] is False, codec
        assert any("recusado por decisao" in m for m in res["motivos"])
    # o aprovado (envelope cru + recorrente bf16) NAO e' recusado pela politica
    ok = coldmargin.compare(ref, _braco_desloca(ref, 0.2), codec="none+bf16")
    assert ok["aprovado"] is True, ok["motivos"]


def test_constantes_do_gate_bracketam_a_medida_da_t2753():
    """Guardiao dos numeros: o teto tem de ficar ENTRE o bf16 e o tq3 de 1 volta."""
    assert coldmargin.MARGIN_NAT == 0.2
    assert coldmargin.KLD_P1_MAX == 0.02
    bf16_p1, tq3_p1 = 0.0121, 0.0294        # t2753 §2.2 (8 posicoes, n_probs=40)
    assert bf16_p1 < coldmargin.KLD_P1_MAX < tq3_p1
    # folga para o lado aprovado (o bf16 fica com ~40 % do teto) e piso de ruido zero
    assert coldmargin.KLD_P1_MAX / bf16_p1 > 1.5
    assert coldmargin.KLD_P1_MAX < tq3_p1


def test_cli_do_compare_passa_a_tag_do_codec(tmp_path):
    ref = _ref()
    a = tmp_path / "ref.json"
    b = tmp_path / "arm.json"
    a.write_text(json.dumps({"posicoes": ref}))
    b.write_text(json.dumps({"posicoes": ref, "codec": "tq3"}))
    # tag lida do proprio arquivo do braco -> recusa (exit 3)
    assert coldmargin.main(["compare", str(a), str(b)]) == 3
    # a mesma comparacao sem a tag (sonda identica) e' aprovada
    b.write_text(json.dumps({"posicoes": ref}))
    assert coldmargin.main(["compare", str(a), str(b)]) == 0


def test_compare_nao_quebra_sem_probabilidades():
    ref = _ref()
    res = coldmargin.compare(ref, [[] for _ in ref])
    assert res["aprovado"] is False
    assert res["top1_igual_em"] == 0
    assert res["kld_p1"] is None and res["d_lp1"] is None
    assert any("1o token diverge" in m for m in res["motivos"])
    # sem nenhuma posicao o gate tambem nao aprova (instrumento quebrado, nao veredito)
    vazio = coldmargin.compare([], [])
    assert vazio["aprovado"] is False
    assert any("sem posicoes" in m for m in vazio["motivos"])
