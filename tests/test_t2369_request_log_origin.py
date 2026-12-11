"""t2369: origem (alias/campanha) e prefixo reaproveitável no request-log do pool-proxy.

O que se prova aqui:

* `request_log.origin` só grava rótulo curto e opaco (`origin.model_group` / `origin.campaign`);
  qualquer outra coisa — texto livre, prompt, hash — é descartada, então o log segue content-free;
* `request_log.prefix` grava CONTAGENS (`backend`, `best_other`, `product`, `prompt_tokens`) e
  distingue "não medido" (ausente) de "medido e zero";
* `App._record_prefix` escolhe o escopo certo: o melhor OUTRO slot do MESMO produto (board do
  scheduler) e, sem scheduler, o conjunto que anuncia o mesmo modelo — 27B nunca soma com 35B;
* no caminho real (probe exp24 + engines falsas), o registro do request carrega o prefixo do
  backend que atendeu e a origem dos cabeçalhos, e os cabeçalhos NÃO são repassados à engine.
"""
from __future__ import annotations

import asyncio
import json
import types

import pytest

from pool_proxy.obs import request_log as rl
from pool_proxy.app import DROP_REQ, INFO_KEY, App
from pool_proxy.config import Settings
from pool_proxy.routing import RequestInfo


def _info(model="local/pool", prompt_tokens=1000, exact=True):
    info = RequestInfo.from_body({"model": model, "messages": [{"role": "user", "content": "oi"}]},
                                 Settings())
    info.est_prompt_tokens, info.exact_tokens = prompt_tokens, exact
    return info


def _app(boards=None, states=None):
    """App mínimo: `_record_prefix` só usa `scheduler.boards` e `pool.states`."""
    app = object.__new__(App)
    app.scheduler = types.SimpleNamespace(boards=boards or {})
    app.pool = types.SimpleNamespace(states=states or {})
    return app


def _state(name, models=()):
    return types.SimpleNamespace(cfg=types.SimpleNamespace(name=name, models=list(models)))


# ------------------------------------------------------------------ request_log
def test_origin_grava_alias_e_campanha_sem_conteudo():
    request = {}
    rl.begin(request)
    rl.origin(request, {"x-pool-model-group": "batch/27b", "x-park-campaign": "t2369"})
    rec = request[rl.REQLOG_KEY]
    assert rec["origin"] == {"model_group": "batch/27b", "campaign": "t2369"}
    assert "SEGREDO" not in json.dumps(rec)


def test_origin_descarta_valor_que_nao_e_rotulo():
    """Sem regex não passam: prompt, frase com espaço, hash comprido, valor vazio."""
    request = {}
    rl.begin(request)
    rl.origin(request, {"x-pool-model-group": "prompt do usuario com espacos",
                        "x-park-campaign": "x" * 200})
    assert "origin" not in request[rl.REQLOG_KEY]
    rl.origin(request, {"x-park-campaign": "   "})
    assert "origin" not in request[rl.REQLOG_KEY]


def test_origin_aceita_um_dos_dois_e_campanha_com_sufixo():
    request = {}
    rl.begin(request)
    rl.origin(request, {"x-park-campaign": "t2181-sweep"})
    assert request[rl.REQLOG_KEY]["origin"] == {"campaign": "t2181-sweep"}


def test_prefix_grava_contagens_e_distingue_zero_de_nao_medido():
    request = {}
    rl.begin(request)
    rl.prefix(request, backend=0, best_other=12050, product="27b", prompt_tokens=19686)
    entry = request[rl.REQLOG_KEY]["prefix_reusable_tokens"]
    assert entry == {"backend": 0, "best_other": 12050, "product": "27b", "prompt_tokens": 19686}

    request2 = {}
    rl.begin(request2)
    rl.prefix(request2, backend=None, best_other=None)
    assert "prefix_reusable_tokens" not in request2[rl.REQLOG_KEY]


def test_prefix_ignora_valor_invalido():
    request = {}
    rl.begin(request)
    rl.prefix(request, backend=-1, best_other="12050", product="texto livre", prompt_tokens=True)
    assert "prefix_reusable_tokens" not in request[rl.REQLOG_KEY]


def test_cabecalhos_de_origem_nao_vazam_para_a_engine():
    assert {"x-park-campaign", "x-pool-model-group"} <= DROP_REQ


# ------------------------------------------------------------------ App._record_prefix
def test_record_prefix_usa_board_do_produto_e_ignora_outro_produto():
    boards = {"a": types.SimpleNamespace(product="27b"),
              "b": types.SimpleNamespace(product="27b"),
              "c": types.SimpleNamespace(product="35b")}
    app = _app(boards=boards)
    info = _info()
    info.reuse = {"a": 100, "b": 300, "c": 900}
    request = {}
    rl.begin(request)
    app._record_prefix(request, info, _state("a"))
    entry = request[rl.REQLOG_KEY]["prefix_reusable_tokens"]
    assert entry["backend"] == 100
    assert entry["best_other"] == 300          # o 900 do 35B não conta
    assert entry["product"] == "27b"
    assert entry["prompt_tokens"] == 1000


def test_record_prefix_sem_board_cai_no_conjunto_do_mesmo_modelo():
    app = _app(states={"a": _state("a", ["local/pool"]), "b": _state("b", ["local/pool"]),
                       "c": _state("c", ["qwen3.6-35b"])})
    info = _info()
    info.reuse = {"a": 0, "b": 512, "c": 4096}
    request = {}
    rl.begin(request)
    app._record_prefix(request, info, _state("a"))
    entry = request[rl.REQLOG_KEY]["prefix_reusable_tokens"]
    assert entry["backend"] == 0
    assert entry["best_other"] == 512
    assert "product" not in entry


def test_record_prefix_backend_sem_exp24_fica_sem_backend_mas_com_o_teto():
    app = _app(boards={"a": types.SimpleNamespace(product="27b"),
                       "b": types.SimpleNamespace(product="27b")})
    info = _info()
    info.reuse = {"b": 12050}                   # "a" (escolhido) não foi sondado
    request = {}
    rl.begin(request)
    app._record_prefix(request, info, _state("a"))
    entry = request[rl.REQLOG_KEY]["prefix_reusable_tokens"]
    assert "backend" not in entry and entry["best_other"] == 12050


def test_record_prefix_sem_probe_nao_cria_campo():
    app = _app()
    request = {}
    rl.begin(request)
    app._record_prefix(request, _info(), _state("a"))
    assert "prefix_reusable_tokens" not in request[rl.REQLOG_KEY]


# ------------------------------------------------------------------ caminho real
async def _wait_record(path, timeout=5.0, pronto=None):
    """Espera o request-log ter a linha que o teste precisa.

    `pronto(rows)` decide se já dá para seguir. Sem ele, espera a PRIMEIRA linha — o que é
    uma corrida quando o teste faz duas requisições e olha a última: o escritor do pool
    (thread singleton, ver `pool_proxy/request_log.py`) pode já ter gravado só a 1ª linha
    quando o laço olha. Era assim que este módulo falhava de forma intermitente quando
    rodava depois de outros arquivos (`KeyError: 'origin'`, t2493).
    """
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while loop.time() < end:
        if path.exists():
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
            if rows and (pronto is None or pronto(rows)):
                return rows
        await asyncio.sleep(0.02)
    raise AssertionError(f"request-log não foi escrito em {path}")


async def test_caminho_real_grava_prefixo_backend_escolhido_e_origem(tmp_path, monkeypatch):
    from bench.harness import make_rig

    log = tmp_path / "request-log.jsonl"
    monkeypatch.setenv("POOL_REQUEST_LOG", str(log))
    monkeypatch.setenv("POOL_PROXY_STATE_DIR", str(tmp_path / "state"))
    rig = await make_rig(tmp_path, [{"name": "a", "exp24": True}, {"name": "b", "exp24": True}],
                         settings={"probe_enabled": True, "probe_slots_ttl_s": 0.0,
                                  # t2761: o modo exato (afinidade por `prefix_hash`) é
                                  # flag desligada por default; este caso o exercita de propósito
                                  "probe_prefix_hash_exact": True})
    try:
        msgs = [{"role": "user", "content": "primeiro turno " + "x" * 3000}]
        await rig.chat(msgs, max_tokens=4)
        # mesmo prefixo + uma mensagem: o probe vê o prefixo residente no backend que atendeu
        rig.calls.clear()
        await rig.request("/v1/chat/completions", {
            "model": "pool", "max_tokens": 4,
            "messages": msgs + [{"role": "assistant", "content": "ok"},
                                {"role": "user", "content": "segundo"}]},
            headers={"x-park-campaign": "t2369", "x-pool-model-group": "local/pool"})
    finally:
        await rig.stop()
    rows = await _wait_record(log, pronto=lambda rs: rs[-1].get("origin") is not None)
    last = rows[-1]
    assert last["origin"] == {"model_group": "local/pool", "campaign": "t2369"}
    entry = last["prefix_reusable_tokens"]
    assert entry["backend"] >= 256          # bloco de 256 tokens do probe exp24
    assert entry["best_other"] is not None
    assert last["backend"] in rig.engines
    assert "messages" not in json.dumps(entry)
    # cabeçalho de origem é consumido pelo pool: não chega à engine
    envios = [r["headers"] for e in rig.engines.values() for r in e.requests]
    assert envios and all("x-park-campaign" not in h for h in envios)
    assert all("x-pool-model-group" not in h for h in envios)
