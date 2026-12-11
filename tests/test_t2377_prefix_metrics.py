"""t2377 item 6 (t2369 sug. 2): `prefix_reusable_tokens` no expositor Prometheus.

O request-log já grava o prefixo reaproveitável medido pelo probe exp24 (t2369:
`backend` = casamento no slot escolhido, `best_other` = teto do parque). O gate
(`request_log_gate`) só roda offline sobre o JSONL; aqui o **mesmo número** vira série
Prometheus, com o rótulo de origem que a t2369 introduziu:

    pool_prefix_reusable_tokens_total{origin="real|campaign",product=...,slot="backend|best_other"}
    pool_prefix_reusable_requests_total{origin,product}

O que se prova:

* o contador publica os dois slots (`backend`, `best_other`) e a cobertura de requests;
* "não medido" (`None`) não vira zero — distinção que o gate também faz;
* `origin` classifica igual ao gate: `campaign` só quando o registro declara campanha;
* `App._record_prefix` alimenta o expositor (com `metrics` presente) e continua sem quebrar
  o objeto mínimo de teste (sem `metrics`), que é como a t2369 testa o registro;
* no caminho real (probe exp24 + engine falsa) o `/metrics` mostra a série da campanha.
"""
from __future__ import annotations

import asyncio
import types

from pool_proxy.obs import request_log as rl
from pool_proxy.app import App
from pool_proxy.config import Settings
from pool_proxy.obs.metrics import Metrics, _label_value
from pool_proxy.routing import RequestInfo


def _lines(text: str, needle: str) -> list[str]:
    return [line for line in text.splitlines() if needle in line and not line.startswith("#")]


# ------------------------------------------------------------------ contadores
def test_expositor_publica_total_e_por_origin():
    metrics = Metrics()
    metrics.prefix_reusable_observe("real", "35b", 1200, 5000)
    metrics.prefix_reusable_observe("campaign", "35b", 300, 0)
    metrics.prefix_reusable_observe("campaign", "35b", 100, 200)
    text = metrics.render([])
    tokens = _lines(text, "pool_prefix_reusable_tokens_total")
    assert ('pool_prefix_reusable_tokens_total'
            '{origin="real",product="35b",slot="backend"} 1200') in tokens
    assert ('pool_prefix_reusable_tokens_total'
            '{origin="real",product="35b",slot="best_other"} 5000') in tokens
    assert ('pool_prefix_reusable_tokens_total'
            '{origin="campaign",product="35b",slot="backend"} 400') in tokens
    assert ('pool_prefix_reusable_tokens_total'
            '{origin="campaign",product="35b",slot="best_other"} 200') in tokens
    requests = _lines(text, "pool_prefix_reusable_requests_total")
    assert 'pool_prefix_reusable_requests_total{origin="real",product="35b"} 1' in requests
    assert 'pool_prefix_reusable_requests_total{origin="campaign",product="35b"} 2' in requests
    # sem nenhuma amostra a família não aparece (nada de zero inventado na subida)
    assert _lines(Metrics().render([]), "pool_prefix_reusable") == []


def test_nao_medido_nao_vira_zero():
    metrics = Metrics()
    metrics.prefix_reusable_observe("real", "35b", None, None)
    assert metrics.prefix_reusable == {}
    assert metrics.prefix_reusable_requests == {}
    metrics.prefix_reusable_observe("real", "35b", 0, None)   # medido e zero conta
    text = metrics.render([])
    assert ('pool_prefix_reusable_tokens_total'
            '{origin="real",product="35b",slot="backend"} 0') in text
    assert "slot=\"best_other\"" not in text


def test_valores_invalidos_sao_ignorados():
    metrics = Metrics()
    for backend, best_other in ((True, None), (-5, None), (1.5, None), ("10", None)):
        metrics.prefix_reusable_observe("real", "35b", backend, best_other)
    assert metrics.prefix_reusable == {}


def test_labels_sanitizados():
    assert _label_value(None) == "unknown"
    assert _label_value("") == "unknown"
    assert _label_value('35b"}' + "\n" + "x") == "35b___x"
    metrics = Metrics()
    metrics.prefix_reusable_observe("real", None, 10, None)
    assert ('pool_prefix_reusable_tokens_total'
            '{origin="real",product="unknown",slot="backend"} 10') in metrics.render([])


def test_origin_segue_a_classificacao_do_gate():
    """`real` = tráfego sem campanha (inclusive antigo, sem `origin`), como no gate."""
    request = {}
    rl.begin(request)
    assert rl.get_origin(request) == {}
    request2 = {}
    rl.begin(request2)
    rl.origin(request2, {"x-park-campaign": "t2377"})
    assert rl.get_origin(request2) == {"campaign": "t2377"}


# ------------------------------------------------------- _record_prefix + metrics
def _info(reuse, model="local/pool", prompt_tokens=1000):
    info = RequestInfo.from_body({"model": model, "messages": [{"role": "user", "content": "oi"}]},
                                Settings())
    info.est_prompt_tokens, info.exact_tokens = prompt_tokens, True
    info.reuse = dict(reuse)
    return info


def _app(boards=None, states=None, metrics=None):
    app = object.__new__(App)
    app.scheduler = types.SimpleNamespace(boards=boards or {})
    app.pool = types.SimpleNamespace(states=states or {})
    if metrics is not None:
        app.metrics = metrics
    return app


def _state(name, models=()):
    return types.SimpleNamespace(cfg=types.SimpleNamespace(name=name, models=list(models)))


def _board(product):
    return types.SimpleNamespace(product=product)


def test_record_prefix_alimenta_o_expositor_com_origem_e_produto():
    metrics = Metrics()
    app = _app(boards={"a": _board("35b"), "b": _board("35b")}, metrics=metrics)
    request = {}
    rl.begin(request)
    rl.origin(request, {"x-park-campaign": "t2377", "x-pool-model-group": "local/pool"})
    app._record_prefix(request, _info({"a": 1200, "b": 5000}), _state("a"))
    assert metrics.prefix_reusable[("campaign", "35b", "backend")] == 1200
    assert metrics.prefix_reusable[("campaign", "35b", "best_other")] == 5000
    assert metrics.prefix_reusable_requests[("campaign", "35b")] == 1
    # mesmo braço sem campanha cai em `real` e o produto do board continua no rótulo
    request2 = {}
    rl.begin(request2)
    app._record_prefix(request2, _info({"a": 7, "b": 9}), _state("a"))
    assert metrics.prefix_reusable[("real", "35b", "backend")] == 7
    assert metrics.prefix_reusable_requests[("real", "35b")] == 1


def test_record_prefix_sem_metrics_nao_quebra():
    """Objeto mínimo da t2369 (sem `metrics`) continua registrando só no request-log."""
    app = _app()
    request = {}
    rl.begin(request)
    app._record_prefix(request, _info({"a": 10, "b": 20}), _state("a"))
    assert request[rl.REQLOG_KEY]["prefix_reusable_tokens"]["backend"] == 10


# ------------------------------------------------------------------ caminho real
async def test_metrics_do_caminho_real_publica_a_campanha(tmp_path, monkeypatch):
    from bench.harness import make_rig

    monkeypatch.setenv("POOL_REQUEST_LOG", str(tmp_path / "request-log.jsonl"))
    monkeypatch.setenv("POOL_PROXY_STATE_DIR", str(tmp_path / "state"))
    rig = await make_rig(tmp_path, [{"name": "a", "exp24": True}, {"name": "b", "exp24": True}],
                         settings={"probe_enabled": True, "probe_slots_ttl_s": 0.0,
                                  # t2761: o modo exato (afinidade por `prefix_hash`) é
                                  # flag desligada por default; este caso o exercita de propósito
                                  "probe_prefix_hash_exact": True})
    try:
        msgs = [{"role": "user", "content": "primeiro turno " + "x" * 3000}]
        await rig.chat(msgs, max_tokens=4)
        await rig.request("/v1/chat/completions", {
            "model": "pool", "max_tokens": 4,
            "messages": msgs + [{"role": "assistant", "content": "ok"},
                                {"role": "user", "content": "segundo"}]},
            headers={"x-park-campaign": "t2377"})
        text = await rig.metrics()
    finally:
        await rig.stop()
    tokens = _lines(text, "pool_prefix_reusable_tokens_total")
    requests = _lines(text, "pool_prefix_reusable_requests_total")
    assert any(line.startswith('pool_prefix_reusable_tokens_total{origin="campaign"')
               and 'slot="backend"' in line for line in tokens), text
    assert any(line.startswith('pool_prefix_reusable_tokens_total{origin="campaign"')
               and 'slot="best_other"' in line for line in tokens), text
    assert 'pool_prefix_reusable_requests_total{origin="campaign",product="unknown"} 1' in requests
