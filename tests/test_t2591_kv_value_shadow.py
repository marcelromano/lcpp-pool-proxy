"""t2591 — politica de retencao de KV por valor esperado em modo SHADOW.

O que esta suite prova (CPU puro, sem GPU, sem rede, sem engine):

1. **Flag OFF e' o caminho de producao**: `kvvalue.build()` devolve `None`, nada e' construido,
   o `/stats` publica o bloco com forma estavel (`enabled: false`) e o cofre se comporta
   exatamente como antes.
2. **A formula do dono**: `score = P(continuar|turnos,ociosidade,padrao) x E[turnos restantes]
   x custo_frio(s) / bytes` — ordem dos candidatos, efeito de tamanho, de turnos e de ociosidade.
3. **Classificacao calibrada no log real** (`oneshot` x `burst` x `iterative` x `growing`),
   incluindo os dois achados que corrigem a intuicao inicial: prompt grande de 1–2 turnos
   continua (93%) e a sessao de prompt pequeno nao (3%).
4. **SHADOW nao muda comportamento**: com a flag ON, a varredura do cofre produz o MESMO
   conjunto de arquivos e o MESMO contador de despejo da flag OFF — a decisao da politica nova
   aparece so' no log e no `/stats`.
5. **Falha do experimento nunca derruba a varredura**: se o shadow levanta, `sweep_vault`
   segue e despeja normalmente.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from test_t2155_vault import _files, _make, _put_snapshot  # noqa: E402  (harness do cofre)

from pool_proxy import kvvalue  # noqa: E402
from pool_proxy.kvvalue import (  # noqa: E402
    Config,
    RetainValueShadow,
    classify,
    disabled_snapshot,
    p_return,
    turns_bucket,
)

GIB = 1024 ** 3


def _settings(**over):
    base = dict(kv_value_shadow=True, kv_value_horizon_s=21600, kv_value_admit_floor=0.25,
                kv_value_prefill_tps=0.0, kv_value_log_every_s=0.0,
                kv_value_max_candidates=64)
    base.update(over)
    return SimpleNamespace(**base)


def _cand(sid, *, tokens=40000, nbytes=512 * 1024 ** 2, turns=5, age_s=0.0, now=1000.0):
    """Candidato duck-typed igual ao `SessionRecord` que o cofre entrega."""
    return SimpleNamespace(session_id=sid, prefix_tokens=tokens, v4_bytes=nbytes,
                           dispatch_count=turns, last_active_at=now - age_s)


# ---------------------------------------------------------------------------
# 1. flag OFF = caminho de producao
# ---------------------------------------------------------------------------


def test_flag_off_nao_constroi_nada_e_stats_tem_forma_estavel():
    assert kvvalue.build(None) is None
    assert kvvalue.build(SimpleNamespace(kv_value_shadow=False)) is None
    # t2638: a forma OFF ganhou `configured`/`calls`/`evaluations`/`kinds`/`probe_bytes`/
    # `quiet_s` — "flag desligada" e "ligada mas nunca executada" deixaram de ser a mesma
    # leitura no painel (o defeito de observabilidade do F-516, t2637 §3.1).
    # t2824: `decisions`/`would_refuse_total`/`selection`/`blocked_by` entram na forma OFF
    # pelo mesmo motivo (o gate le `decisions` para achar "sinal sem exposicao").
    assert disabled_snapshot() == {
        "enabled": False, "mode": "off", "configured": False, "probe_bytes": 0,
        "evaluations": 0, "calls": 0, "kinds": {}, "quiet_s": None,
        "decisions": 0, "would_refuse_total": 0, "selection": {},
        "blocked_by": {}, "blocked_by_modal": ""}
    assert disabled_snapshot(True)["configured"] is True

    cfg = Config(None)
    assert cfg.enabled is False
    # os defaults do schema tambem deixam a politica desligada
    from pool_proxy.config import schema
    s = schema.Settings()
    assert s.kv_value_shadow is False
    assert Config(s).enabled is False


def test_stats_do_scheduler_publica_o_bloco_com_a_flag_off(tmp_path):
    sched, _park, _clock, _cfg = _make(tmp_path)
    bloco = sched.kv_value_snapshot()
    assert bloco["enabled"] is False and bloco["mode"] == "off"
    # t2638: sem `settings` no scheduler nao ha' flag para reportar; ver o teste de
    # `configured` em `test_t2638_shadow_coverage.py` (com `settings` de verdade).
    assert bloco["configured"] is False
    assert sched.snapshot()["vault"]["value_shadow"] == bloco


# ---------------------------------------------------------------------------
# 2. a formula do dono
# ---------------------------------------------------------------------------


def test_score_cresce_com_turnos_e_custo_e_cai_com_tamanho_e_ociosidade():
    shadow = RetainValueShadow(Config(_settings()))
    now = 1000.0
    base = dict(tokens=40000, nbytes=512 * 1024 ** 2, turns=8, age_s=0.0, now=now)
    s_base = shadow.score_one(_cand("base", **base), now)
    # mais turnos -> maior P(continuar) e maior E[restantes]
    s_turns = shadow.score_one(_cand("t", **{**base, "turns": 30}), now)
    assert s_turns.score > s_base.score
    # mais bytes para o MESMO prefixo -> pior score por byte
    s_big = shadow.score_one(_cand("b", **{**base, "nbytes": 4 * 512 * 1024 ** 2}), now)
    assert s_big.score < s_base.score / 3
    # ociosidade -> cai (P(volta) decrescente)
    s_idle = shadow.score_one(_cand("i", **{**base, "age_s": 20000}), now)
    assert s_idle.score < s_base.score
    # custo frio proporcional ao prefixo (mesmos bytes): o dobro de tokens = o dobro de score
    s_tok = shadow.score_one(_cand("k", **{**base, "tokens": 80000}), now)
    assert s_tok.score > s_base.score
    # o score e' segundos-por-byte: guardar 1 GiB de uma sessao iterativa vale mais que
    # 1 GiB de uma sessao de pergunta unica (o caso que o dono quer despejar primeiro).
    one = shadow.score_one(_cand("one", tokens=1200, turns=1), now)
    assert one.score < s_base.score / 100


def test_p_return_decresce_e_interpola():
    vals = [p_return(t) for t in (0, 30, 60, 300, 600, 3600, 21600, 90000)]
    assert vals == sorted(vals, reverse=True)
    assert vals[0] == pytest.approx(0.998)
    assert p_return(-5) == pytest.approx(p_return(0))
    meio = p_return(120)
    assert p_return(60) > meio > p_return(300)


def test_evaluate_escolhe_vitima_diferente_do_lru_e_reporta_o_ganho():
    shadow = RetainValueShadow(Config(_settings()))
    now = 1000.0
    # `velha_cara`: antiga (LRU despeja primeiro) mas sessao iterativa quente, 1 GiB.
    # `nova_barata`: recente mas pergunta unica de 1 200 tokens — o que a politica nova
    # quer despejar primeiro (vale ~0 s de prefill por byte).
    cands = [
        _cand("velha_cara", tokens=90000, nbytes=GIB, turns=40, age_s=900, now=now),
        _cand("nova_barata", tokens=1200, nbytes=240 * 1024 ** 2, turns=1, age_s=5, now=now),
    ]
    # Pressao de 240 MiB: uma vitima basta. O LRU tira a antiga (1 GiB); a politica nova tira
    # a barata (240 MiB) e preserva a iterativa, que vale ~1 500 s de prefill futuro.
    rep = shadow.evaluate("vault_lru_bytes", cands, now, budget_bytes=GIB)
    assert rep is not None
    assert rep["agree"] is False
    assert rep["victims_lru"][0] == "velha_cara"
    assert rep["victims_value"][0] == "nova_barata"
    assert rep["protect_s"] > 1000          # o custo de prefill que o LRU jogaria fora
    assert rep["sacrifice_s"] < 1.0          # o que a politica nova aceita pagar (pergunta unica)
    assert rep["net_s"] > 0
    # contadores do /stats refletem a avaliacao
    snap = shadow.snapshot()
    assert snap["evaluations"] == 1 and snap["differ"] == 1
    assert snap["last"]["kind"] == "vault_lru_bytes"


def test_evaluate_sem_pressao_de_espaco_nao_escolhe_vitima():
    shadow = RetainValueShadow(Config(_settings()))
    now = 1000.0
    cands = [_cand("a", now=now), _cand("b", now=now)]
    rep = shadow.evaluate("vault_lru_bytes", cands, now, budget_bytes=16 * GIB)
    assert rep["need_bytes"] == 0
    assert rep["victims_lru"] == [] and rep["victims_value"] == []
    assert shadow.snapshot()["agree"] == 1


def test_admit_floor_lista_quem_nao_seria_promovido():
    shadow = RetainValueShadow(Config(_settings(kv_value_admit_floor=0.25)))
    now = 1000.0
    cands = [_cand("pergunta", tokens=900, turns=1, now=now),
             _cand("worker", tokens=30000, turns=4, now=now)]
    rep = shadow.evaluate("vault_lru_bytes", cands, now, budget_bytes=GIB)
    assert "pergunta" in rep["would_refuse"]
    assert "worker" not in rep["would_refuse"]


# ---------------------------------------------------------------------------
# 3. classificacao calibrada
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("turns,prefix,delta,esperado", [
    (1, 1200, None, "oneshot"),          # pergunta unica: 3% continuam (log real)
    (1, 20000, None, "burst"),           # 1o turno de worker: 93% continuam
    (2, 1000, 0, "oneshot"),
    (5, 30000, 800, "iterative"),        # delta mediano real: 858 tok/turno
    (5, 30000, 9000, "growing"),
    (5, 1000, 10, "oneshot"),
    (12, 40000, None, "iterative"),      # sem delta observado: default conservador
])
def test_classificacao(turns, prefix, delta, esperado):
    assert classify(turns, prefix, delta) == esperado


def test_faixas_de_turnos():
    assert [turns_bucket(n) for n in (1, 2, 3, 5, 6, 9, 10, 19, 20, 135)] == [
        "1", "2", "3-5", "3-5", "6-9", "6-9", "10-19", "10-19", "20+", "20+"]


def test_delta_observado_entre_varreduras_troca_o_padrao():
    """O cofre nao guarda o delta por turno: o shadow aprende vendo o mesmo sid de novo."""
    shadow = RetainValueShadow(Config(_settings()))
    now = 1000.0
    shadow.observe([_cand("s", tokens=30000, turns=5, now=now)], now)
    assert shadow._seen["s"][0] == 30000
    # proxima varredura: cresceu 12k tokens -> `growing` (reescreve o prompt)
    scored = shadow.observe([_cand("s", tokens=42000, turns=6, now=now + 60)], now + 60)
    assert scored[0].pattern == "growing"


# ---------------------------------------------------------------------------
# 4. SHADOW nao muda o comportamento do cofre
# ---------------------------------------------------------------------------


def _cenario(tmp_path, *, flag: bool):
    """Tres sessoes ociosas, teto apertado: o LRU tem de despejar duas."""
    sched, _park, clock, _cfg = _make(tmp_path, vault={"max_bytes": 3 * 1024, "ttl_s": 0})
    if flag:
        sched.settings = _settings()
    for sid, age in (("s-antiga", 900.0), ("s-media", 500.0), ("s-nova", 10.0)):
        _put_snapshot(tmp_path, sched, sid, size=2048, age_s=age)
    out = sched.sweep_vault()
    return sched, clock, out


def test_shadow_nao_altera_despejo_nem_arquivos(tmp_path):
    off_dir = tmp_path / "off"
    on_dir = tmp_path / "on"
    off_dir.mkdir()
    on_dir.mkdir()
    sched_off, _c1, out_off = _cenario(off_dir, flag=False)
    sched_on, _c2, out_on = _cenario(on_dir, flag=True)

    # mesmo despejo, mesmos arquivos, mesma contabilidade
    assert out_on["evicted_lru"] == out_off["evicted_lru"] > 0
    assert out_on["bytes"] == out_off["bytes"]
    assert _files(on_dir) == _files(off_dir)
    assert sorted(sched_on.vault.records) == sorted(sched_off.vault.records)

    # ...e so' a flag ON produziu decisao registrada
    assert sched_on.kv_value_snapshot()["evaluations"] >= 1
    assert sched_on.kv_value_snapshot()["last"]["kind"] == "vault_lru_bytes"
    assert sched_off.kv_value_snapshot()["enabled"] is False


def test_log_estruturado_traz_vitima_e_ganho(tmp_path, caplog):
    sched, _park, _clock, _cfg = _make(tmp_path, vault={"max_bytes": 3 * 1024, "ttl_s": 0})
    sched.settings = _settings()
    for sid, age in (("s-antiga", 900.0), ("s-media", 500.0), ("s-nova", 10.0)):
        _put_snapshot(tmp_path, sched, sid, size=2048, age_s=age)
    with caplog.at_level(logging.INFO, logger="pool_proxy.kvvalue"):
        sched.sweep_vault()
    linhas = [r.getMessage() for r in caplog.records if "kv_value_shadow" in r.getMessage()]
    assert linhas, "o shadow precisa deixar a decisao no log"
    payload = json.loads(linhas[-1].split("kv_value_shadow ", 1)[1])
    for chave in ("victims_lru", "victims_value", "net_s", "candidates", "counters"):
        assert chave in payload
    assert payload["candidates"] >= 1


def test_falha_do_shadow_nao_derruba_a_varredura(tmp_path, monkeypatch):
    sched, _park, _clock, _cfg = _make(tmp_path, vault={"max_bytes": 3 * 1024, "ttl_s": 0})

    class _Boom:
        def evaluate(self, *_a, **_k):
            raise RuntimeError("boom")

        def snapshot(self):
            raise RuntimeError("boom")

    sched._kv_value = _Boom()
    for sid, age in (("s-antiga", 900.0), ("s-media", 500.0), ("s-nova", 10.0)):
        _put_snapshot(tmp_path, sched, sid, size=2048, age_s=age)
    out = sched.sweep_vault()
    assert out["evicted_lru"] > 0
    assert sched.kv_value_snapshot()["enabled"] is False


def test_privado_e_protegido_ficam_fora_do_shadow(tmp_path):
    """O shadow recebe a lista JA' filtrada: nao inventa candidato nem reabilita protegido."""
    sched, _park, clock, _cfg = _make(tmp_path, vault={"max_bytes": 3 * 1024, "ttl_s": 0})
    sched.settings = _settings()
    for sid, age in (("s-antiga", 900.0), ("s-media", 500.0), ("s-nova", 10.0)):
        _put_snapshot(tmp_path, sched, sid, size=2048, age_s=age)
    sched._inflight_sessions["s-antiga"] = 1        # em uso: nunca e' candidato
    sched.sweep_vault()
    rep = sched.kv_value_snapshot()["last"]
    assert "s-antiga" not in (rep["victims_lru"] + rep["victims_value"])
