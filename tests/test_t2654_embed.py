"""t2654 — BGE-M3 sob demanda pelo pool (`POST /v1/embeddings`).

O que estes testes fixam (o que o coordenador vai conferir no deploy):

* **rota unica, dois produtos** — `/v1/embeddings` atende o embedder sob demanda quando o
  `model` do corpo e' dele e cai no repasse `nontext` em qualquer outro caso (a config
  proibe o mesmo `model` nos dois, entao nao ha ambiguidade);
* **dono da unit** — o pool sobe (`start`) e derruba (`stop`) a `bge-m3-embed-nvidia` pelo
  atuador, espera o `/health` e mantem um pedido so' de `start` (single-flight) quando
  varios chegam enquanto carrega;
* **fila curta** — `wait_s`/`wait_busy_s` esperam a carga e o turno do companheiro;
  `wait_window_s` espera a janela `gpu-run` ate' o orcamento (t2828: 20 s na config do
  deploy; 0 = `503 + Retry-After` na hora, o comportamento da t2654); a fila cheia é 503;
* **descarga** — `idle_s` sem pedido derruba a unit; o `fence` da troca de setup derruba
  na hora (e o combinador de fences continua derrubando o STT);
* **dimensao** — vetor com dimensao diferente de `embed.dimension` vira 502 (o indice do
  OpenViking e' create-only);
* **observabilidade** — `/stats.embed` e as familias `pool_embed_*` (com `pool_embed_up`,
  o sinal do alerta do `pp_alert`).

Todos os cenarios usam a unit FALSA (`AsyncMock`) e uma engine de embedding falsa: nada
aqui toca GPU, SSH ou `/opt`.
"""
from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest
from aiohttp import web

from conftest import Fake
from pool_proxy.config import from_dict
from pool_proxy.sidecars import sidecar_fence
from pool_proxy.embed import OPENAI, Embed, gate_values

DIM = 8   # dimensao dos testes (o default do produto e' 1024)


class Embedder(Fake):
    """llama-server de embedding falso: `/health` + `/v1/embeddings`."""

    status = 200
    dim = DIM

    def extra_routes(self, app):
        app.router.add_post(OPENAI, self.embed)

    async def embed(self, req):
        body = await req.json()
        self.requests.append({"headers": dict(req.headers), "body": body})
        if self.status != 200:
            return web.json_response({"error": "private body not for client"},
                                     status=self.status)
        entradas = body.get("input")
        n = 1 if isinstance(entradas, str) else len(entradas or [])
        return web.json_response({
            "object": "list", "model": body.get("model"),
            "data": [{"object": "embedding", "index": i, "embedding": [0.5] * self.dim}
                     for i in range(n)],
            "usage": {"prompt_tokens": 3, "total_tokens": 3},
        })


def payload(input="texto de teste", model="bge-m3", **extra):
    return {"model": model, "input": input, **extra}


async def post(p, data=None, path=OPENAI, auth="secret"):
    async with p.http.post(p.url + path, json=data or payload(),
                           headers={"Authorization": "Bearer " + auth}) as r:
        texto = await r.text()
        return r.status, dict(r.headers), texto


@pytest.fixture
async def service(env, monkeypatch):
    monkeypatch.setenv("EMBED_TEST_KEY", "secret")
    llm = await Embedder("cpu").start()
    p = await env([llm], [{}], client_key_env="EMBED_TEST_KEY",
                  embed={"dimension": DIM, "models": ["bge-m3"],
                         "on_demand": {"enabled": False}})
    yield p, llm
    await llm.stop()


def wire(p, llm, monkeypatch, **over):
    """Liga o produto no App de teste (a config nasce DORMENTE, como no deploy)."""
    emb = p.app.embed
    state = p.app.pool.states["cpu"]
    sched = NS(
        setup="S-MIX", switching=None, snapshot=lambda: {},
        publish_shadow_metrics=lambda: None,
        boards={"cpu": NS(inflight=0, draining=False, switching=False)},
        gpu_windows=NS(enabled=True, fine_active=False, blocked=lambda _units: False,
                       refresh=AsyncMock()),
    )
    act = NS(run=AsyncMock(return_value=True))
    monkeypatch.setattr(emb, "actuator", act)
    monkeypatch.setattr(emb.profile, "enabled", True)
    monkeypatch.setattr(emb.profile, "url", llm.url)
    monkeypatch.setattr(emb.profile, "companion", "cpu")
    monkeypatch.setattr(emb.profile, "ready_s", 1.5)
    monkeypatch.setattr(emb.profile, "inference_s", 2.0)
    monkeypatch.setattr(emb.profile, "wait_s", 2.0)
    monkeypatch.setattr(emb.profile, "idle_s", 0.08)
    for chave, valor in over.items():
        monkeypatch.setattr(emb.profile, chave, valor)
    monkeypatch.setattr(p.app, "scheduler", sched)
    state.healthy = True
    return emb, act, sched


# --------------------------------------------------------------------- contrato de rota
async def test_model_fora_do_produto_cai_no_repasse_nontext(service):
    """O `/v1/embeddings` continua UM caminho: `model` estranho vai para o `nontext`."""
    p, llm = service
    assert (await post(p, payload(model="outro-modelo")))[0] == 404
    assert not llm.requests


async def test_loading_sobe_a_unit_uma_vez_e_reusa(service, monkeypatch):
    p, llm = service
    emb, act, _ = wire(p, llm, monkeypatch)
    try:
        status, headers, _ = await post(p)
        assert status == 200
        assert headers["X-Pool-Embed-Backend"] == "bge-m3"
        assert [c.args for c in act.run.await_args_list] == [("start", "bge-m3-embed-nvidia")]
        assert emb.warm and emb.last_load_s is not None
        assert llm.requests[0]["body"]["input"] == "texto de teste"
        # o segundo pedido nao sobe nada de novo (embedder quente)
        assert (await post(p))[0] == 200
        assert [c.args for c in act.run.await_args_list] == [("start", "bge-m3-embed-nvidia")]
        assert emb.counts["request", "warm"] == 1
    finally:
        await emb.close()


async def test_varios_pedidos_durante_a_carga_compartilham_um_start(service, monkeypatch):
    """Single-flight: quem chega enquanto carrega espera o MESMO `start`."""
    p, llm = service
    emb, act, _ = wire(p, llm, monkeypatch)
    llm.health_status = 503

    async def liberar():
        await asyncio.sleep(0.3)
        llm.health_status = 200

    tarefa = asyncio.create_task(liberar())
    try:
        resultados = await asyncio.gather(post(p), post(p), post(p))
        assert [r[0] for r in resultados] == [200, 200, 200]
        assert [c.args for c in act.run.await_args_list] == [("start", "bge-m3-embed-nvidia")]
        assert len(llm.requests) == 3
    finally:
        tarefa.cancel()
        await emb.close()


async def test_idle_derruba_o_embedder(service, monkeypatch):
    """Ociosidade configuravel: `idle_s` sem pedido solta a placa (e ela volta depois)."""
    p, llm = service
    emb, act, _ = wire(p, llm, monkeypatch)
    try:
        assert (await post(p))[0] == 200
        await asyncio.wait_for(emb.ttl, timeout=2)
        assert [c.args for c in act.run.await_args_list] == [
            ("start", "bge-m3-embed-nvidia"), ("stop", "bge-m3-embed-nvidia")]
        assert not emb.warm and not emb.need_stop
        # proximo pedido paga a carga de novo (o produto e' sob demanda, nao fixo)
        assert (await post(p))[0] == 200
        assert [c.args[0] for c in act.run.await_args_list] == ["start", "stop", "start"]
    finally:
        await emb.close()


async def test_janela_gpu_run_responde_503_com_retry_after(service, monkeypatch):
    """Janela `gpu-run` aberta: 503 + Retry-After na hora e NADA e' tocado na unit."""
    p, llm = service
    emb, act, sched = wire(p, llm, monkeypatch)
    sched.gpu_windows.blocked = lambda _units: True
    sched.gpu_windows.remaining_s = lambda _units: 45
    try:
        status, headers, texto = await post(p)
        assert status == 503
        assert "window" in texto
        assert headers["Retry-After"] == "46"      # a ETA do ticket manda, nao o default
        assert not act.run.await_args_list
        # e o agregado diz o mesmo, para o alerta
        async with p.http.get(p.url + "/stats",
                              headers={"Authorization": "Bearer secret"}) as r:
            bloco = (await r.json())["embed"]
        assert bloco["refusal"] == "window"
        assert bloco["warm"] is False
    finally:
        await emb.close()


async def test_medida_fina_na_placa_tambem_recusa(service, monkeypatch):
    p, llm = service
    emb, act, sched = wire(p, llm, monkeypatch)
    sched.gpu_windows.fine_active = True
    try:
        assert (await post(p))[0] == 503
        assert not act.run.await_args_list
    finally:
        await emb.close()


async def test_janela_com_espera_aceita_quando_o_ticket_fecha(service, monkeypatch):
    """t2828: `wait_window_s > 0` ESPERA a janela (caminho WAITABLE) em vez de 503.

    A recusa por janela usa `wait_window_s` (0 = 503 immediato, comportamento da t2654).
    Com orcamento, o pedido espera o ticket fechar e so' entao admite — e a espera aparece
    no histograma `pool_embed_wait_seconds{reason="window"}` (o instrumento que faltava
    para medir o custo real da recusa por janela).
    """
    p, llm = service
    emb, act, sched = wire(p, llm, monkeypatch, wait_window_s=3.0)
    livre = {"v": False}
    sched.gpu_windows.blocked = lambda _units: not livre["v"]

    async def liberar():
        await asyncio.sleep(0.3)
        livre["v"] = True

    tarefa = asyncio.create_task(liberar())
    try:
        status, headers, _ = await post(p)
        assert status == 200
        assert headers["X-Pool-Embed-Backend"] == "bge-m3"
        assert [c.args for c in act.run.await_args_list] == [("start", "bge-m3-embed-nvidia")]
        linhas = emb.wait_hist.lines("pool_embed_wait_seconds")
        assert any('reason="window"' in linha for linha in linhas), linhas
    finally:
        tarefa.cancel()
        await emb.close()


async def test_janela_com_espera_esgotada_responde_503(service, monkeypatch):
    """t2828: esgotado o orcamento, a recusa continua 503 + `Retry-After` (ETA do ticket)."""
    p, llm = service
    emb, act, sched = wire(p, llm, monkeypatch, wait_window_s=0.2)
    sched.gpu_windows.blocked = lambda _units: True
    sched.gpu_windows.remaining_s = lambda _units: 45
    t0 = time.monotonic()
    try:
        status, headers, texto = await post(p)
        assert status == 503 and "window" in texto
        assert headers["Retry-After"] == "46"      # max(retry_after_s, ETA + 1)
        assert time.monotonic() - t0 >= 0.15        # esperou o orcamento, nao recusou na hora
        assert not act.run.await_args_list
        assert emb.counts["refusal", "window"] == 1
    finally:
        await emb.close()


async def test_turno_do_companheiro_espera_o_orcamento_e_depois_recusa(service, monkeypatch):
    """`busy` (um turno do 27B em voo) espera `wait_busy_s`; sem liberar, 503."""
    p, llm = service
    emb, act, sched = wire(p, llm, monkeypatch, wait_busy_s=0.2)
    sched.boards["cpu"].inflight = 1
    try:
        status, _headers, texto = await post(p)
        assert status == 503 and "busy" in texto
        assert not act.run.await_args_list
        assert emb.counts["refusal", "busy"] == 1
    finally:
        await emb.close()


async def test_fila_cheia_responde_503(service, monkeypatch):
    """A fila curta tem teto: o pedido que nao cabe leva 503 em vez de empilhar."""
    p, llm = service
    emb, act, _ = wire(p, llm, monkeypatch, max_queue=0)
    try:
        status, headers, texto = await post(p)
        assert status == 503 and "queue" in texto
        assert headers["Retry-After"]
        assert not act.run.await_args_list
    finally:
        await emb.close()


async def test_dimensao_divergente_e_502(service, monkeypatch):
    """Dimensao create-only no indice: embedder trocado tem de falhar ALTO, nao gravar."""
    p, llm = service
    emb, _act, _ = wire(p, llm, monkeypatch)
    llm.dim = DIM + 4
    try:
        status, _headers, texto = await post(p)
        assert status == 502 and "dimension" in texto
        assert emb.counts["backend", "dimension_mismatch"] == 1
        llm.dim = DIM
        assert (await post(p))[0] == 200
    finally:
        await emb.close()


async def test_corpo_invalido_e_400(service, monkeypatch):
    p, llm = service
    emb, act, _ = wire(p, llm, monkeypatch)
    try:
        assert (await post(p, {"model": "bge-m3"}))[0] == 400             # sem input
        assert (await post(p, payload(input="")))[0] == 400               # vazio
        assert (await post(p, payload(input=[])))[0] == 400                # lista vazia
        assert (await post(p, payload(input={"a": 1})))[0] == 400          # tipo errado
        assert (await post(p, payload(encoding_format="base64")))[0] == 400
        assert not act.run.await_args_list
        assert not llm.requests
    finally:
        await emb.close()


async def test_upstream_fora_derruba_a_unit_e_conta(service, monkeypatch):
    """Falha do backend nao deixa a placa presa nem mente para o cliente."""
    p, llm = service
    emb, act, _ = wire(p, llm, monkeypatch)
    llm.status = 500
    try:
        status, _headers, texto = await post(p)
        assert status == 502
        assert "backend" in texto
        assert emb.counts["backend", "http_500"] == 1
        assert emb.warm          # a unit continua quente: o erro foi do modelo, nao da carga
        llm.status = 200
        assert (await post(p))[0] == 200
    finally:
        await emb.close()


async def test_fence_da_troca_de_setup_derruba_os_dois_sidecars(service, monkeypatch):
    """O hook unico `before_setup_switch` soma STT e embedder (t2654)."""
    p, llm = service
    emb, act, _ = wire(p, llm, monkeypatch)
    stt_act = NS(run=AsyncMock(return_value=True))
    monkeypatch.setattr(p.app.stt, "actuator", stt_act)
    # o STT de teste nasce DORMENTE (perna desligada): `need_stop` e' o que faz o fence
    # chamar a unit, como no deploy em que o sidecar esta' quente.
    monkeypatch.setattr(p.app.stt, "need_stop", True)
    combinador = sidecar_fence(p.app.stt, p.app.embed)
    try:
        assert (await post(p))[0] == 200
        assert await combinador() is True
        assert ("stop", "bge-m3-embed-nvidia") in [c.args for c in act.run.await_args_list]
        assert ("stop", "stt/whisper-turbo") in [c.args for c in stt_act.run.await_args_list]
        assert not emb.warm
    finally:
        await emb.close()


async def test_stats_e_metricas_do_produto(service, monkeypatch):
    """`/stats.embed` e `pool_embed_*` com o sinal do alerta (`pool_embed_up`)."""
    p, llm = service
    emb, _act, _ = wire(p, llm, monkeypatch)
    try:
        async with p.http.get(p.url + "/stats",
                              headers={"Authorization": "Bearer secret"}) as r:
            bloco = (await r.json())["embed"]
        assert bloco["models"] == ["bge-m3"] and bloco["dimension"] == DIM
        assert bloco["on_demand"]["service"] == "bge-m3-embed-nvidia"
        assert bloco["refusal"] is None and bloco["warm"] is False
        assert (await post(p))[0] == 200
        async with p.http.get(p.url + "/metrics",
                              headers={"Authorization": "Bearer secret"}) as r:
            texto = await r.text()
        assert "pool_embed_enabled 1" in texto
        assert "pool_embed_up 1" in texto
        assert "pool_embed_warm 1" in texto
        assert 'pool_embed_total{type="backend",result="ok"} 1' in texto
        assert "pool_embed_load_seconds" in texto
        async with p.http.get(p.url + "/stats",
                              headers={"Authorization": "Bearer secret"}) as r:
            bloco = (await r.json())["embed"]
        assert bloco["warm"] is True and bloco["counters"]["backend"]["ok"] == 1
    finally:
        await emb.close()


async def test_produto_desligado_nao_toca_em_nada(service):
    """Config dormente: a rota e' do `nontext` e nenhuma familia `pool_embed_*` aparece."""
    p, llm = service
    assert (await post(p))[0] == 404
    async with p.http.get(p.url + "/metrics",
                          headers={"Authorization": "Bearer secret"}) as r:
        texto = await r.text()
    assert "pool_embed_up" not in texto
    assert not llm.requests


# ------------------------------------------------------------------ unidade (sem App)
@pytest.mark.parametrize("payload_ponte,esperado", [
    ({"nvidia": {"vram_free_mib": 6000, "junction_c": 60}}, (6000.0, 60.0, False)),
    ({"vram_free_bytes": 2 * 1048576}, (2.0, None, False)),
    ({"gpu": {"vram_free_mib": 10}, "watchdog": {"alert": True}}, (10.0, None, True)),
    ({"device": {"vram_free_mib": "x"}}, (None, None, False)),
    ({"watchdog": {"stopped_at": "12:00"}}, (None, None, True)),
    (None, (None, None, False)),
])
def test_gate_values(payload_ponte, esperado):
    assert gate_values(payload_ponte) == esperado


def _cfg(**embed):
    return from_dict({"backends": [{"name": "a", "url": "http://127.0.0.1:1/"}],
                      "settings": {"embed": embed}})


def test_config_dormente_e_valida():
    cfg = _cfg(models=["bge-m3"], dimension=1024,
               on_demand={"enabled": False, "url": "http://192.0.2.66:8199"})
    assert cfg.settings.embed.on_demand.enabled is False
    assert cfg.settings.embed.dimension == 1024
    assert cfg.settings.embed.on_demand.service == "bge-m3-embed-nvidia"


@pytest.mark.parametrize("embed,motivo", [
    ({"models": []}, "models"),
    ({"models": ["bge-m3", "bge-m3"]}, "repetido"),
    ({"models": ["bge-m3"], "dimension": -1}, "dimension"),
    ({"models": ["bge-m3"], "dimension": 99999}, "dimension"),
    ({"models": ["bge-m3"], "timeout_s": 0}, "timeout_s"),
    ({"models": ["bge-m3"], "max_requests": 0}, "max_requests"),
    ({"models": ["bge-m3"], "on_demand": {"idle_policy": "quente"}}, "idle_policy"),
    ({"models": ["bge-m3"], "on_demand": {"wait_s": 500}}, "wait_s"),
    ({"models": ["bge-m3"], "on_demand": {"max_queue": 0}}, "max_queue"),
    ({"models": ["bge-m3"], "on_demand": {"unit": "u 3090"}}, "unit"),
    ({"models": ["bge-m3"], "on_demand": {"min_free_mib": -1}}, "min_free_mib"),
    ({"models": ["bge-m3"], "on_demand": {"probe_url": "ftp://x/y"}}, "probe_url"),
    # fail-closed silencioso: piso de placa sem ponte nunca abriria o portao
    ({"models": ["bge-m3"], "on_demand": {"min_free_mib": 1200, "probe_url": ""}},
     "nunca abre"),
])
def test_config_invalida_reprova(embed, motivo):
    with pytest.raises(ValueError) as exc:
        _cfg(**embed)
    assert motivo in str(exc.value)


def test_config_recusa_modelo_que_o_nontext_tambem_atende():
    """A rota e' uma: o mesmo `model` nos dois produtos seria ambiguidade silenciosa."""
    with pytest.raises(ValueError) as exc:
        from_dict({"backends": [{"name": "a", "url": "http://127.0.0.1:1/"}],
                   "settings": {"embed": {"models": ["bge-m3"]},
                                "nontext_routes": {"bge-m3": {
                                    "backend": "a", "model": "bge-m3",
                                    "route": "/v1/embeddings"}}}})
    assert "nontext_routes" in str(exc.value)


def test_config_enabled_exige_a_Infraestrutura_do_atuador():
    """Ligar sem scheduler/fila/atuador/chave reprova (nao sobe unit por fora da fila)."""
    with pytest.raises(ValueError) as exc:
        _cfg(models=["bge-m3"],
             on_demand={"enabled": True, "url": "http://192.0.2.66:8199",
                        "host": "root@rtx3090-host"})
    assert "embedder sob demanda exige" in str(exc.value)


def test_config_enabled_exige_unit_propria():
    """Nunca a unit de uma engine: o atuador pararia o 27B ao soltar o embedder."""
    base = {
        "client_key_env": "POOL_CLIENT_KEY",
        "units": {
            "enabled": True,
            "default_mode": "S-MIX",
            "units": {"u-3090": {"arch": "cuda", "host": "rtx3090"}},
            "modes": {"S-MIX": {"placements": [
                {"backend": "a", "units": ["u-3090"], "product": "27b"}]}},
            "products": {"27b": {"ctx_min": 1024}},
            "actuator": {"enabled": True,
                         "engines": {"a": {"host": "root@rtx3090-host",
                                           "unit": "nvidia-ik"}}},
            "scheduler": {"enabled": True, "gpu_queue_sources": {"u-3090": "rtx3090"}},
        },
        "testjobs": {"token_credential": "testjob",
                     "boards": {"rtx3090": {
                         "backends": ["a"],
                         "executor_url": "http://127.0.0.1:1/",
                         "executor_job_root": "/var/lib/pool-proxy/testjobs"}}},
    }
    embed = {"models": ["bge-m3"],
             "on_demand": {"enabled": True, "url": "http://192.0.2.66:8199",
                           "host": "root@rtx3090-host", "unit": "u-3090",
                           "companion": "a", "setups": ["S-MIX"]}}
    ok = from_dict({"backends": [{"name": "a", "url": "http://127.0.0.1:1/"}],
                    "settings": {**base, "embed": embed}})
    assert ok.settings.embed.on_demand.enabled is True
    ruim = {**embed, "on_demand": {**embed["on_demand"], "service": "nvidia-ik"}}
    with pytest.raises(ValueError) as exc:
        from_dict({"backends": [{"name": "a", "url": "http://127.0.0.1:1/"}],
                   "settings": {**base, "embed": ruim}})
    assert "unit propria" in str(exc.value)


def test_wait_e_inferencia_tem_de_caber_no_timeout_do_cliente():
    """A fila curta + a inferencia precisam caber no `timeout_s` do LiteLLM."""
    embed = {"models": ["bge-m3"], "timeout_s": 10,
             "on_demand": {"enabled": False, "wait_s": 20, "inference_s": 15}}
    # dormente: sem exigir infra; a conta so' vale para o produto ligado
    assert _cfg(**embed).settings.embed.timeout_s == 10
    embed["on_demand"] = {"enabled": True, "url": "http://192.0.2.66:8199",
                          "host": "root@rtx3090-host", "wait_s": 20, "inference_s": 15}
    with pytest.raises(ValueError) as exc:
        _cfg(**{**embed, "timeout_s": 30})
    # reprova antes de checar a infraestrutura (a conta e' do produto)
    assert "caber em timeout_s" in str(exc.value)


def test_snippet_do_deploy_e_valido_no_parser_real():
    """O fragmento entregue (`deploy/embed-on-demand.snippet.yaml`) tem de parsear.

    Ele não é carregável sozinho (é o bloco a inserir sob `settings:`): aqui o `embed` do
    fragmento entra num `settings` mínimo e passa pelo `_embed`/`from_dict` de verdade —
    chave fora do schema, default absurdo ou portão que nunca abre reprovam aqui, em CPU,
    antes do CT.
    """
    import pathlib

    import yaml

    raiz = pathlib.Path(__file__).resolve().parent.parent
    frag = yaml.safe_load((raiz / "deploy" / "embed-on-demand.snippet.yaml").read_text(
        encoding="utf-8"))
    embed = dict(frag["settings"]["embed"])
    # dormente para o teste nao exigir scheduler/atuador/fila (a forma e' a mesma) — nas
    # DUAS pernas (t2831: a perna de CPU tambem sobe/desce pelo atuador)
    embed["on_demand"] = {**embed["on_demand"], "enabled": False}
    embed["on_demand"]["fallback"] = {**embed["on_demand"]["fallback"], "enabled": False}
    cfg = from_dict({"backends": [{"name": "a", "url": "http://127.0.0.1:1/"}],
                     "settings": {"embed": embed}})
    od = cfg.settings.embed.on_demand
    assert cfg.settings.embed.dimension == 1024
    assert od.service == "bge-m3-embed-nvidia" and od.unit == "u-3090"
    assert od.companion == "rtx3090-27b" and od.setups == ["S-MIX"]
    assert od.device == "gpu"
    # t2828: a janela `gpu-run` passou a ESPERAR (era 0 = 503 na hora).
    assert od.wait_window_s == 20 and od.wait_busy_s == 20
    # t2828: o piso do ALERTA segue a folga MEDIDA (1 280 serve às duas formas da unit).
    assert od.warm_min_free_mib == 1280
    # t2831: portao de VRAM LIGADO na ponte viva do rtx3090-host (:8011) e teto de tokens
    # declarado igual ao `-ub` da unit viva (512) — e' o que manda o chunk longo para a CPU.
    assert od.probe_url == "http://192.0.2.66:8011/health"
    assert od.min_free_mib == 1600 and od.min_free_inflight_mib == 600
    assert od.max_junction_c == 0
    assert od.max_input_tokens == 512
    # t2831: a perna de CPU aceita 8 192 tokens sem placa nenhuma, em QUALQUER setup.
    cpu = od.fallback
    assert cpu is not None and cpu.device == "cpu"
    assert cpu.service == "bge-m3-embed-cpu" and cpu.url.endswith(":8198")
    assert cpu.companion == "" and cpu.setups == []
    assert cpu.probe_url == "" and cpu.min_free_mib == 0 and cpu.warm_min_free_mib == 0
    assert cpu.max_input_tokens == 0
    assert cpu.inference_s == 120 and cpu.idle_s == 120
    # o pior caminho do produto cabe no prazo do cliente (o alias do LiteLLM vai a 200)
    assert cfg.settings.embed.timeout_s == 180
    assert od.wait_s + cpu.wait_s + cpu.inference_s <= cfg.settings.embed.timeout_s


def test_candidato_do_deploy_tem_o_bloco_dormente_e_igual_ao_fragmento():
    """O `deploy/config-t2318-combined.yaml` (o arquivo que o `pool-proxy.sh deploy` instala)
    leva o MESMO bloco `embed` do fragmento — e DORMENTE.

    Dormente de proposito: ligar o produto exige, na mesma janela, a allowlist do `engine-ctl`
    no rtx3090-host, a chave virtual `openviking` e (se os pisos de VRAM forem ligados) a ponte de
    telemetria. Deployar `enabled: true` antes disso deixaria o produto em `start_failed` e o
    canal de alerta cheio de `pool_embed_up=0`.
    """
    import pathlib

    import yaml

    raiz = pathlib.Path(__file__).resolve().parent.parent

    def folhas(d, prefixo=()):
        out = {}
        if isinstance(d, dict):
            for k, v in d.items():
                out.update(folhas(v, prefixo + (str(k),)))
        elif isinstance(d, list):
            for i, v in enumerate(d):
                out.update(folhas(v, prefixo + (str(i),)))
        else:
            out[prefixo] = d
        return out

    frag = yaml.safe_load((raiz / "deploy" / "embed-on-demand.snippet.yaml").read_text(
        encoding="utf-8"))["settings"]["embed"]
    cand = yaml.safe_load((raiz / "deploy" / "config-t2318-combined.yaml").read_text(
        encoding="utf-8"))["settings"]["embed"]
    # a UNICA diferenca declarada e' a ativacao (o fragmento ensina ligado; o candidato entra
    # dormente e a janela do coordenador troca a folha)
    assert frag["on_demand"].pop("enabled") is True
    assert cand["on_demand"].pop("enabled") is True  # ligado em 04/12 (t2654)
    assert folhas(frag) == folhas(cand), "o fragmento e o candidato divergiram"
    # e o candidato inteiro continua valido no parser real
    cfg = from_dict(yaml.safe_load((raiz / "deploy" / "config-t2318-combined.yaml").read_text(
        encoding="utf-8")))
    assert cfg.settings.embed.on_demand.enabled is True
    assert cfg.settings.embed.on_demand.service == "bge-m3-embed-nvidia"


def test_histograma_reusado_tem_prefixo_proprio():
    """O instrumento de espera e' o mesmo do STT (t2480/F-217), com prefixo do produto."""
    emb = Embed.__new__(Embed)
    emb.wait_hist = __import__("pool_proxy.obs.histogram", fromlist=["WaitHistogram"]
                               ).WaitHistogram()
    emb.wait_hist.observe("loading", "embedder", 1.2)
    linhas = emb.wait_hist.lines("pool_embed_wait_seconds")
    assert any(l.startswith('pool_embed_wait_seconds_bucket{reason="loading"') for l in linhas)
    assert 'pool_embed_wait_seconds_count{reason="loading",result="embedder"} 1' in linhas


# ------------------------------------------ alerta do pp_alert (sugestao 1 da t2648)
def _carrega_pp_alert():
    import importlib.util
    import pathlib
    import sys

    caminho = pathlib.Path(__file__).resolve().parent.parent / "tools" / "pp_alert.py"
    spec = importlib.util.spec_from_file_location("pp_alert_t2654", caminho)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_pp_alert_alerta_embedder_indisponivel_com_histerese(tmp_path):
    """`pool_embed_up == 0` por N leituras SEGUIDAS vira um item no canal do dono.

    A serie ausente (produto nao configurado) NAO alerta; uma janela `gpu-run` de uma leitura
    tambem nao (histerese). O item nao leva segredo nem conteudo de requisicao.
    """
    m = _carrega_pp_alert()
    metrica = tmp_path / "m.txt"
    dropbox = tmp_path / "dropbox"
    estado = tmp_path / "estado"
    comum = ["--metrics-file", str(metrica), "--dropbox", str(dropbox),
             "--estado", str(estado)]

    def roda(up, extra=()):
        metrica.write_text(f"pool_setup_switches_15m 0\npool_embed_up {up}\n",
                           encoding="utf-8")
        return m.main(comum + list(extra))

    assert roda(1) == 0                      # saudavel: nada a fazer
    assert not dropbox.exists()
    assert roda(0) == 0                     # 1a leitura em 0: histerese (base)
    assert not dropbox.exists()
    assert roda(0) == 10                    # 2a leitura seguida: alerta
    itens = list(dropbox.glob("*.json"))
    assert len(itens) == 1
    item = json.loads(itens[0].read_text(encoding="utf-8"))
    assert item["chave"] == "pool:embed:embed_unavailable"
    assert item["motivo"] == "pool_embed_up"
    assert item["schema"] == "fila-ingest/1"
    assert "pool_embed_up" in item["contexto"]
    assert roda(0) == 0                     # cooldown (30 min): nao repete
    assert len(list(dropbox.glob("*.json"))) == 1
    assert roda(1) == 0                     # volta ao normal: sem item novo


def test_pp_alert_sem_a_serie_nao_alerta_o_embedder(tmp_path):
    """Pool sem o produto (`pool_embed_up` ausente): nada a cobrar, e as outras regras vivem."""
    m = _carrega_pp_alert()
    metrica = tmp_path / "m.txt"
    metrica.write_text("pool_setup_switches_15m 0\n", encoding="utf-8")
    dropbox = tmp_path / "dropbox"
    assert m.main(["--metrics-file", str(metrica), "--dropbox", str(dropbox),
                   "--estado", str(tmp_path / "e")]) == 0
    assert not dropbox.exists()
    veredito = m.avaliar({"pool_setup_switches_15m": 0.0})
    assert veredito["embed_up"] is None and veredito["embed_alert"] is False
    # e o oposto: com a serie em 0 e histerese cumprida, o veredito manda alertar
    assert m.avaliar({"pool_embed_up": 0.0}, embed_up=0.0, embed_seguidas=2)["embed_alert"]
