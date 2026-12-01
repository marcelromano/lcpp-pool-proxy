"""t2426/F-099 — `draft/rodada` como metrica oficial de profundidade efetiva do draft.

Formula: `draft_n / (predicted_n - draft_n_accepted)`. O denominador e' o numero de rodadas de
verificacao (cada rodada gera `1 + aceitos` tokens), entao a metrica sai dos `timings` que a
PROPRIA resposta ja devolve — sem `-lv 5`, sem journal, sem `draft_mean_len` inventado.

O que este arquivo prova:

* o derivador (`request_log.draft_depth`) acerta a formula do §3 da t2423 (590/107/256 -> 3,9597
  tokens por rodada em 149 rodadas) e **nao inventa** metrica quando a engine nao especula ou o
  `timings` e' do llama.cpp mainline (sem `draft_n_accepted`);
* o registro do request-log passa a guardar `draft_n`/`draft_n_accepted` (antes os dois eram
  descartados) e o bloco `draft` derivado;
* o observador do registro final e' chamado UMA vez por request (stream com `timings` repetido
  nao conta o draft duas vezes);
* o expositor publica `pool_draft_per_round` (gauge) e os tres contadores por modelo/backend, e
  nao publica nada quando nenhum request tem draft.
"""
from __future__ import annotations

import json
import queue

import pytest

from pool_proxy.obs import request_log as rl
from pool_proxy.obs.metrics import Metrics


# --- formula -----------------------------------------------------------------
def test_formula_oficial_da_profundidade_efetiva():
    # numeros da t2423 §3 (documento longo, 8192 prompt, 256 tokens, draft-dspark n_max=4)
    got = rl.draft_depth({"draft_n": 590, "draft_n_accepted": 107, "predicted_n": 256})
    assert got == {"n": 590, "accepted": 107, "rounds": 149, "per_round": 3.9597}
    # draft desligado: nada de metrica (0 nao e' profundidade)
    assert rl.draft_depth({"draft_n": 0, "draft_n_accepted": 0, "predicted_n": 256}) is None
    # llama.cpp mainline: so draft_n? sem `draft_n_accepted` nao ha denominador
    assert rl.draft_depth({"draft_n": 12, "predicted_n": 256}) is None
    # incoerente (o aceito nao cabe no gerado): metrica ausente, nunca negativa
    assert rl.draft_depth({"draft_n": 12, "draft_n_accepted": 256, "predicted_n": 256}) is None
    # nao-numeros / bool nao viram serie
    assert rl.draft_depth({"draft_n": True, "draft_n_accepted": 1,
                           "predicted_n": 9}) is None
    assert rl.draft_depth(None) is None


def test_per_round_de_um_pedido_sem_aceite_e_a_profundidade_proposta():
    # nenhuma aceitacao: cada rodada gerou 1 token -> draft/rodada == draft_n == rodadas
    got = rl.draft_depth({"draft_n": 8, "draft_n_accepted": 0, "predicted_n": 9})
    assert got["rounds"] == 9 and got["per_round"] == round(8 / 9, 4)


# --- request-log -------------------------------------------------------------
def test_response_guarda_draft_n_e_deriva_draft_round():
    request = {}
    rl.begin(request)
    rl.body(request, {"model": "inkling-2-mini"}, ["inkling-2-mini"])
    rl.backend(request, "rtx3090-inkling")
    rl.response(request, json.dumps({
        "usage": {"prompt_tokens": 8192, "completion_tokens": 256},
        "timings": {"prompt_n": 8192, "predicted_n": 256,
                    "draft_n": 590, "draft_n_accepted": 107}}).encode())
    rec = request[rl.REQLOG_KEY]
    assert rec["timings"]["draft_n"] == 590
    assert rec["timings"]["draft_n_accepted"] == 107
    assert rec["draft"] == {"n": 590, "accepted": 107, "rounds": 149, "per_round": 3.9597}


def test_resposta_sem_spec_dec_nao_ganha_bloco_draft():
    request = {}
    rl.begin(request)
    rl.response(request, b'{"timings":{"prompt_n":4,"predicted_n":8}}')
    assert "draft" not in request[rl.REQLOG_KEY]


def test_stream_nao_conta_o_draft_duas_vezes_no_observador(monkeypatch):
    seen = []
    monkeypatch.setattr(rl, "_response_observer", lambda rec: seen.append(json.loads(json.dumps(rec))))
    monkeypatch.setattr(rl, "_queue", queue.Queue(maxsize=8))
    request = {}
    rl.begin(request)
    s = rl.SSE(request)
    parcial = b'data: {"timings":{"predicted_n":3,"draft_n":2,"draft_n_accepted":0}}\n'
    final = b'data: {"timings":{"predicted_n":256,"draft_n":590,"draft_n_accepted":107}}\n\n'
    s.feed(parcial)
    s.feed(final)
    rl.finish(request, 200)
    assert len(seen) == 1                      # um request, uma observacao
    assert seen[0]["draft"]["per_round"] == 3.9597


# --- expositor ---------------------------------------------------------------
def test_metrics_publica_draft_por_round_e_contadores_por_modelo():
    m = Metrics()
    m.draft_observe({"model": "inkling-2-mini-doc", "backend": "rtx3090-inkling",
                     "draft": {"n": 590, "accepted": 107, "rounds": 149}})
    m.draft_observe({"model": "inkling-2-mini-doc", "backend": "rtx3090-inkling",
                     "draft": {"n": 200, "accepted": 50, "rounds": 100}})
    text = m.render([])
    labels = 'model="inkling-2-mini-doc",backend="rtx3090-inkling"'
    assert f"pool_draft_per_round{{{labels}}} 3.1727" in text     # 790 / 249 = 3,1727
    assert f"pool_draft_tokens_total{{{labels}}} 790" in text
    assert f"pool_draft_accepted_total{{{labels}}} 157" in text
    assert f"pool_draft_rounds_total{{{labels}}} 249" in text


def test_metrics_nao_publica_serie_sem_draft():
    m = Metrics()
    m.draft_observe({"model": "local/pool", "backend": "rtx3090-27b"})   # sem spec-dec
    m.draft_observe({"model": None, "backend": "x", "draft": None})
    assert "pool_draft" not in m.render([])


def test_metrics_nao_aceita_draft_incoerente_na_entrada():
    m = Metrics()
    m.draft_observe({"model": "m", "backend": "b",
                     "draft": {"n": -1, "accepted": 0, "rounds": 4}})
    m.draft_observe({"model": "m", "backend": "b",
                     "draft": {"n": 4, "accepted": 0, "rounds": 0}})
    m.draft_observe({"model": "m", "backend": "b", "draft": {"n": "4", "accepted": 0,
                                                            "rounds": 4}})
    assert "pool_draft" not in m.render([])


@pytest.mark.parametrize("record", [None, [], "x", {"draft": []}])
def test_metrics_ignora_registro_degenerado(record):
    m = Metrics()
    m.draft_observe(record)
    assert "pool_draft" not in m.render([])


# --- fiacao e robustez -------------------------------------------------------
def test_observador_que_explode_nao_derruba_o_registro(monkeypatch):
    def boom(rec):
        raise RuntimeError("expositor quebrado")

    q = queue.Queue(maxsize=8)
    monkeypatch.setattr(rl, "_response_observer", boom)
    monkeypatch.setattr(rl, "_queue", q)
    request = {}
    rl.begin(request)
    rl.finish(request, 200)
    assert q.qsize() == 1                       # o registro chegou na fila mesmo assim


def test_app_registra_o_observador_do_expositor():
    """Sem esta fiacao a metrica existiria como codigo morto (o app e' o unico chamador)."""
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "pool_proxy" / "app.py").read_text()
    assert "set_response_observer" in src     # via `from . import request_log as _rlog`
    assert "draft_observe" in src
