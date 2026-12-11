"""t2724 #2 — retencao do cofre por **valor** (`scheduler/vaultvalue.py`).

O brief pede a formula do dono:

    score = P(volta) x (prefill_s evitado - custo de trazer de volta) / bytes

e quatro consequencias que este arquivo cobra:

1. **P(volta)** com decaimento ajustado ao ritmo da PROPRIA sessao (nao uma meia-vida
   global) e prior por banda;
2. **prefill_s** pela taxa medida do produto (27B 654 tok/s, 35B 2 106 tok/s — t2637);
3. **custo de volta**: promote do frio quando a copia ja' esta' `ready` (write-through) e
   prefill completo quando nao esta' — a sessao com copia pronta **perde prioridade** no
   quente porque sair e' barato;
4. **abaixo do score minimo**: `unlink` em vez de frio (substitui o limiar fixo de
   prioridade), com o teto de 2-3 sessoes longas do dono ordenado por score.

Flag OFF (default) = o cofre no LRU da t2155: os testes de regressao abaixo provam que a
chave de despejo nao muda e que o objeto nem e' construido.
"""
from __future__ import annotations

import os
import sys

from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from test_t2503_vault_cold import (  # noqa: E402  (harness da t2503)
    _hotdir,
    _make,
    _put_snapshot,
)

from pool_proxy import config as cfgmod  # noqa: E402
from pool_proxy.scheduler import vaultvalue as vv  # noqa: E402

GIB = 1024 ** 3
MIB = 1024 ** 2


class Rec:
    """Sessao minima (duck-typed como `SessionRecord`): nada de cofre aqui."""

    def __init__(self, sid="s", *, tokens=32768, nbytes=1024 * MIB, idle_s=0.0,
                 board=None, slot=None, dispatch=0, product="35b", cold=None):
        self.session_id = sid
        self.product = product
        self.tokens = tokens
        self.v4_bytes = nbytes
        self.last_active_at = 1000.0 - float(idle_s)
        self.board = board
        self.slot = slot
        self.dispatch_count = dispatch
        self.v4_cold = cold


def _cfg(**over):
    base = dict(enabled=True, min_score=0.0, rhythm_factor=2.0, half_slow_s=6 * 3600.0,
                restore_mbps=950.0, prefill_tps={})
    base.update(over)
    return cfgmod.VaultValueCfg(**base)


def _policy(**over):
    return vv.ValuePolicy(_cfg(**over), clock=lambda: 1000.0)


# ---------------------------------------------------------------------------
# 1) A formula
# ---------------------------------------------------------------------------


def test_score_e_prefill_evitado_menos_custo_por_byte():
    """`score = P(volta) x (prefill_s - volta_s) / bytes`, com a taxa MEDIDA do produto."""
    pol = _policy()
    rec = Rec(tokens=65536, nbytes=1 * GIB, idle_s=0.0)
    score = pol.score(rec, 1000.0)
    assert score.prefill_s == pytest.approx(65536 / 2106.0, rel=1e-6)   # 35B medido (t2637)
    # sem copia fria nao ha' "custo de trazer de volta": a volta custa o prefill inteiro, que
    # e' justamente o que a retencao evita — o beneficio e' o prefill cheio.
    assert score.return_s == 0.0
    assert score.benefit_s == pytest.approx(score.prefill_s)
    assert score.p_return == pytest.approx(1.0)                         # ociosa agora
    assert score.score == pytest.approx(score.prefill_s / GIB)
    # o 27B custa mais caro por token e por isso vale mais por byte, com o mesmo tamanho
    rec27 = Rec(tokens=65536, nbytes=1 * GIB, product="27b")
    assert pol.score(rec27, 1000.0).score == pytest.approx(
        (65536 / 654.0) / GIB, rel=1e-6)
    assert pol.score(rec27, 1000.0).score > score.score


def test_copia_fria_ready_derruba_a_prioridade_no_quente():
    """Sair e' barato quando o frio ja' tem a geracao: o beneficio e' so' o prefill evitado
    menos o promote — a sessao perde prioridade para quem nao tem copia."""
    pol = _policy()
    quente = Rec(sid="quente", tokens=65536, nbytes=1 * GIB, idle_s=60.0)
    com_frio = Rec(sid="frio", tokens=65536, nbytes=1 * GIB, idle_s=60.0,
                   cold={"state": "ready", "size": 1 * GIB})
    s_quente = pol.score(quente, 1000.0)
    s_frio = pol.score(com_frio, 1000.0)
    assert s_frio.return_s == pytest.approx(GIB / (950.0 * MIB), rel=1e-3)
    assert s_quente.return_s == 0.0
    assert s_frio.benefit_s == pytest.approx(s_quente.prefill_s - s_frio.return_s)
    assert s_frio.cold_ready is True and s_quente.cold_ready is False
    assert s_frio.score < s_quente.score
    # e a chave de despejo ordena: o de copia pronta sai antes
    assert pol.order_key(com_frio, 1000.0) < pol.order_key(quente, 1000.0)


def test_cold_copiada_em_voo_nao_conta_como_pronta():
    """`state: copying` nao da desconto: sem copia pronta, voltar custa o prefill inteiro."""
    pol = _policy()
    rec = Rec(tokens=65536, nbytes=1 * GIB, idle_s=60.0, cold={"state": "copying",
                                                               "size": 1 * GIB})
    score = pol.score(rec, 1000.0)
    assert score.cold_ready is False
    assert score.return_s == 0.0                      # sem copia pronta: sem desconto
    assert score.benefit_s == pytest.approx(score.prefill_s)


# ---------------------------------------------------------------------------
# 2) P(volta): decaimento duplo + ritmo da sessao + prior por banda
# ---------------------------------------------------------------------------


def test_meia_vida_acompanha_o_ritmo_da_propria_sessao():
    """Sessao que chama a cada 2 s decai rapido; a de hora em hora, devagar (com clamps)."""
    pol = _policy()
    for _ in range(6):                      # agente rapido: ~2 s entre turnos
        pol.observe("rapida", 0.0)
        pol.observe("rapida", 2.0)
    for i in range(4):                      # lote: ~1 h entre turnos
        pol.observe("lenta", 0.0)
        pol.observe("lenta", 3600.0)
        pol.observe("lenta", 7200.0 + 0.001 * i)
    assert pol.half_fast_s("rapida") == pytest.approx(vv.HALF_FAST_MIN_S)
    assert pol.half_fast_s("lenta") == pytest.approx(vv.HALF_FAST_MAX_S)
    assert pol.half_fast_s("sem-ritmo") == pytest.approx(vv.DEFAULT_HALF_FAST_S)
    # a meia-vida e' `rhythm_factor x` a mediana dos intervalos DA sessao
    pol.factor = None                       # (sem efeito: a propriedade le do cfg)
    devagar = vv.ValuePolicy(_cfg(rhythm_factor=3.0), clock=lambda: 0.0)
    devagar.observe("s", 0.0)
    devagar.observe("s", 100.0)
    assert devagar.half_fast_s("s") == pytest.approx(300.0)


def test_p_volta_decai_e_a_banda_do_slot_vivo_tem_prior():
    """A mistura (rapido + cauda lenta) decai com a ociosidade e a banda ordena."""
    assert vv.p_return(0.0, 0.5, 20.0) == pytest.approx(1.0)
    assert vv.p_return(20.0, 0.5, 20.0) == pytest.approx(0.5 * 0.5 + 0.5 * 0.5 ** (20 / 21600))
    assert vv.p_return(3600.0, 0.5, 20.0) < vv.p_return(60.0, 0.5, 20.0)
    assert vv.p_return(0.0, 0.9, 10.0) > vv.p_return(120.0, 0.9, 10.0)
    pol = _policy()
    vivo = Rec(sid="vivo", board="amd-block-35b", slot=0, idle_s=120.0, tokens=32768)
    lote = Rec(sid="lote", idle_s=120.0, tokens=32768)
    recente = Rec(sid="recente", board=None, slot=None, dispatch=2, idle_s=120.0)
    assert vv.band_of(vivo, 1000.0) == 1
    assert vv.band_of(recente, 1000.0) == 2      # o `dispatch_count` que a t2724 incrementa
    assert vv.band_of(lote, 1000.0) == 3
    # o discriminante que o replay sustenta: slot vivo > cauda do lote > loop em segundos
    assert pol.score(vivo, 1000.0).p_return > pol.score(lote, 1000.0).p_return
    assert pol.score(lote, 1000.0).p_return > pol.score(recente, 1000.0).p_return


# ---------------------------------------------------------------------------
# 3) min_score -> unlink (nao paga a copia fria)
# ---------------------------------------------------------------------------


def test_abaixo_do_score_minimo_a_decisao_e_unlink():
    """Sessao minuscula e velha nao paga a copia: `unlink`. A cara e recente fica."""
    pol = _policy(min_score=1e-9)      # 1 s de prefill por GiB ocupado
    pequena = Rec(sid="one-shot", tokens=560, nbytes=200 * MIB, idle_s=4 * 3600.0)
    grande = Rec(sid="longa", tokens=131072, nbytes=2 * GIB, idle_s=60.0)
    assert pol.score(pequena, 1000.0).decision == "unlink"
    assert pol.score(grande, 1000.0).decision == "keep"
    # sem piso (0) nada e' descartado so' por valor: o `unlink` volta a ser o da t2503
    zero = _policy(min_score=0.0)
    assert zero.score(pequena, 1000.0).decision == "keep"


def test_despejo_por_valor_manda_a_sessao_para_unlink_sem_copia_fria(tmp_path):
    """No cofre de verdade: com o piso de valor, a vitima sai por `unlink` (nada no frio)."""
    sched, _park, clock, _cfg = _make(
        _hotdir(Path(tmp_path) / "hot"),
        vault={"max_bytes": 2 * MIB, "cold": {"enabled": True},
               "value": {"enabled": True, "min_score": 1e-6}})
    try:
        # duas sessoes minusculas e MUITO ociosas: valor abaixo do piso -> unlink
        for n, sid in enumerate(("velha-1", "velha-2")):
            rec, _path = _put_snapshot(sched.snapshot_dir, sched, sid, size=2 * MIB,
                                       tokens=560, age_s=4 * 3600.0)
            rec.v4_bytes = 2 * MIB
        clock.advance(10)
        out = sched.sweep_vault()
        assert out["evicted_lru"] >= 1
        assert out["value_unlinked"] >= 1
        frios = [rec for rec in sched.vault.records.values() if isinstance(rec.v4_cold, dict)]
        assert frios == []
    finally:
        cold = getattr(sched, "vault_cold", None)
        if cold is not None:
            cold.close(2.0)


def test_acima_do_piso_o_valor_preserva_o_blob_caro(tmp_path):
    """Com valor, a sessao CARA e recente fica no quente e a barata grande sai primeiro."""
    pol = _policy()
    cara = Rec(sid="cara", tokens=131072, nbytes=2 * GIB, idle_s=30.0)
    barata = Rec(sid="barata", tokens=8192, nbytes=2 * GIB, idle_s=30.0)
    ordem = sorted([barata, cara], key=lambda r: pol.order_key(r, 1000.0))
    assert [r.session_id for r in ordem] == ["barata", "cara"]


# ---------------------------------------------------------------------------
# 4) Teto de sessoes longas ordenado por score (o criterio do dono)
# ---------------------------------------------------------------------------


def test_teto_de_longas_sai_pela_ordem_de_score(tmp_path):
    """`retention.max_long_sessions` + politica por valor: sai a longa de MENOR valor.

    Tres sessoes longas ociosas, teto de 2 (o dono: "2-3"). O criterio de saida do excedente
    deixa de ser a idade/`hit_probability` da t2716 e passa a ser o score: com o mesmo blob
    a sessao de 131k tokens vale 1/4 da de 524k (o prefill evitado escala com os tokens).
    """
    sched, _park, clock, _cfg = _make(
        _hotdir(Path(tmp_path) / "hot"),
        vault={"max_bytes": 64 * MIB, "cold": {"enabled": True},
               "retention": {"enabled": True, "max_long_sessions": 2,
                             "long_session_tokens": 131072},
               "value": {"enabled": True}})
    # 4 h ociosas: o teto das longas so' olha sessao OCIOSA (a ativa fica — t2716).
    for sid, tokens in (("longa-barata", 131072), ("longa-media", 262144),
                        ("longa-cara", 524288)):
        rec, _path = _put_snapshot(sched.snapshot_dir, sched, sid, size=1 * MIB,
                                   tokens=tokens, age_s=4 * 3600.0)
        rec.board = None
        rec.slot = None
        rec.dispatch_count = 3
    clock.advance(10)
    primeiro = sched.sweep_vault()
    # a copia fria e' assincrona (t2503): o quente so' sai depois que ela termina
    assert primeiro["retention_evicted"] + primeiro["deferred"] == 1
    assert sched.vault_cold.wait_idle(15.0)
    sched.sweep_vault()
    vivos = {sid for sid, rec in sched.vault.records.items() if rec.v4_snapshot is not None}
    assert "longa-barata" not in vivos
    assert {"longa-media", "longa-cara"} <= vivos
    cold = getattr(sched, "vault_cold", None)
    if cold is not None:
        cold.close(2.0)


# ---------------------------------------------------------------------------
# 5) Flag OFF: o cofre continua no LRU/prioridade de antes
# ---------------------------------------------------------------------------


def test_flag_desligada_o_cofre_fica_no_lru_e_nada_e_medido(tmp_path):
    sched, _park, clock, _cfg = _make(
        _hotdir(Path(tmp_path) / "hot"), vault={"max_bytes": 8 * GIB})
    assert sched.vault_value is None
    rec, _path = _put_snapshot(sched.snapshot_dir, sched, "s", size=1024, tokens=16384,
                               age_s=10.0)
    assert sched._vault_lru_key(rec) == (float(rec.last_active_at), rec.session_id)
    assert sched.vault_value_decision(rec) == "cold"
    snap = sched._vault_value_snapshot()
    assert snap["enabled"] is False and snap["tracked"] == 0


def test_flag_ligada_publica_o_bloco_de_valor(tmp_path):
    sched, _park, clock, _cfg = _make(
        _hotdir(Path(tmp_path) / "hot"),
        vault={"max_bytes": 8 * GIB, "value": {"enabled": True, "min_score": 0.001}})
    assert sched.vault_value is not None
    snap = sched._vault_value_snapshot()
    assert snap["enabled"] is True and snap["min_score"] == 0.001
    assert snap["configured"] is True
    assert set(snap["prefill_tps"]) >= {"27b", "35b"}
    assert set(snap["band_w_slow"]) == {"1", "2", "3"}
    # turno observado alimenta o ritmo (o `complete_turn` e' o chamador)
    sched.vault_value_observe("s", 100.0)
    sched.vault_value_observe("s", 130.0)
    assert sched.vault_value.half_fast_s("s") == pytest.approx(60.0)


# ---------------------------------------------------------------------------
# 6) Despejo entre classes pelo MESMO criterio (faixa low)
# ---------------------------------------------------------------------------


def test_faixa_low_despeja_pela_mesma_politica_de_valor():
    """O `_gc` da faixa low usa o mesmo `ValuePolicy` do cofre (t2724 #1: entre classes).

    Sem a politica a vitima e' a primeira da ordem de insercao (t2154); com ela e' a de menor
    valor por byte — o criterio e' o mesmo, nao um limiar proprio da faixa low.
    """
    import types

    from pool_proxy.sessions import LowSessions

    def _entrada(sid, tokens, size, idade):
        return {"sid": sid, "file": f"sess-{sid}.bin", "tokens": tokens, "size": size,
                "last_used": 1000.0 - idade, "model": "qwen3.6-35b"}

    caros = [("cara", _entrada("cara", 131072, 1 * GIB, 60.0)),
             ("barata", _entrada("barata", 8192, 1 * GIB, 60.0))]

    sessoes = LowSessions.__new__(LowSessions)
    sessoes.app = types.SimpleNamespace(scheduler=None)          # flag OFF: sem politica
    assert sessoes._pick_victim(caros)[0] == "cara"              # ordem de insercao

    sessoes.app = types.SimpleNamespace(
        scheduler=types.SimpleNamespace(vault_value=_policy()))
    assert sessoes._pick_victim(caros)[0] == "barata"           # menor valor por byte
    # a entrada real do `_gc` tem os campos que a politica le
    from pool_proxy.sessions import _LowRecord
    rec = _LowRecord(caros[1][1])
    assert rec.session_id == "barata" and rec.tokens == 8192 and rec.v4_bytes == 1 * GIB


# ---------------------------------------------------------------------------
# 7) Config: forma da politica
# ---------------------------------------------------------------------------


def _raw_config_value(value: dict) -> dict:
    return {
        "models": ["local/pool"],
        "backends": [{"name": "rtx3090-27b", "url": "http://127.0.0.1:8001", "np": 1,
                      "ctx_max": 131072}],
        "settings": {"units": {"scheduler": {"vault": {"value": value}}}},
    }


def test_validacao_da_politica_por_valor():
    for ruim in ({"min_score": -1}, {"rhythm_factor": 0}, {"half_slow_s": 0},
                 {"restore_mbps": -5}, {"prefill_tps": {"35b": 0}},
                 {"prefill_tps": {"": 100}}):
        with pytest.raises(ValueError):
            cfgmod.from_dict(_raw_config_value(ruim))
    cfg = cfgmod.from_dict(_raw_config_value({"enabled": True, "min_score": 0.002,
                                             "prefill_tps": {"35b": 2106.0}}))
    value = cfg.settings.units.scheduler.vault.value
    assert value.enabled is True and value.min_score == 0.002
    assert value.prefill_tps == {"35b": 2106.0}
