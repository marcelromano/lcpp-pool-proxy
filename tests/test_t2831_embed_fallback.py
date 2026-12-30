"""t2831 — perna de CPU do embedder (`embed.on_demand.fallback`, `device: cpu`).

O defeito que estes testes fecham (t2827/t2828, 07/12): o embedder de GPU do produto
`bge-m3` nao aceita chunk > `--ubatch-size` (512 na unit viva; 645 de 788 POSTs deram 500
`input is too large`) e, com o 35B na 3090 (`S-35N`, 22,8 GB, ~0,7 GiB livres), nem sobe
(`cudaMalloc` de 4 480 MiB falhou — a unit da t2828 foi revertida). A perna de CPU
(`bge-m3-embed-cpu`, `-ngl 0`, `-ub 8192`) aceita 8 192 tokens em QUALQUER setup sem tirar
VRAM do LLM residente.

O que fica fixado aqui:

* **roteamento por tamanho** — pedido acima do `max_input_tokens` da primaria vai DIRETO
  para a perna de CPU (sem gastar recusa nem esperar a janela `gpu-run`);
* **fallback por recusa** — janela/`busy`/portao/setup/start da primaria nao viram 503 do
  produto: a perna de CPU atende (e o motivo fica contado);
* **fallback por 5xx do backend** — `input is too large` (500) do llama.cpp cai na perna;
* **`device: cpu` nao tem trava de placa** — janela em qualquer CT, turno do companheiro e
  portao de VRAM nao recusam a perna (e ela nao le' ponte nenhuma);
* **observabilidade** — `pool_embed_up` (produto) x `pool_embed_primary_up` (placa),
  familias `pool_embed_cpu_*`, `/stats.embed.fallback` e `counters.fallback`;
* **config** — `device: cpu` exige companion vazio/pisos zerados/`setups: []`; uma perna so'
  (sem fallback-de-fallback); `max_input_tokens` inteiro; e o pior caminho do produto tem de
  caber no `timeout_s` do cliente.
"""
from __future__ import annotations

import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from conftest import Fake
from pool_proxy.config import from_dict
from pool_proxy.config.schema import EmbedOnDemandCfg
from pool_proxy.embed import OPENAI, Embed, estimate_tokens, gate_values

DIM = 8


class Embedder(Fake):
    """llama-server de embedding falso: `/health` + `/v1/embeddings`."""

    status = 200
    dim = DIM
    #: Acima deste numero de CARACTERES o backend responde 500 `input is too large`
    #: (e' o que o llama.cpp faz quando `n_tokens > n_ubatch`).
    max_chars = None

    def extra_routes(self, app):
        app.router.add_post(OPENAI, self.embed)

    async def embed(self, req):
        body = await req.json()
        self.requests.append({"headers": dict(req.headers), "body": body})
        if self.status != 200:
            return web_error(self.status)
        entradas = body.get("input")
        maior = max((len(i) for i in ([entradas] if isinstance(entradas, str) else entradas)),
                    default=0)
        if self.max_chars is not None and maior > self.max_chars:
            return web_error(500)
        n = 1 if isinstance(entradas, str) else len(entradas or [])
        return _json({
            "object": "list", "model": body.get("model"),
            "data": [{"object": "embedding", "index": i, "embedding": [0.5] * self.dim}
                     for i in range(n)],
            "usage": {"prompt_tokens": 3, "total_tokens": 3},
        })


def web_error(status):       # import tardio: o teste nao precisa do aiohttp no topo
    from aiohttp import web
    return web.json_response({"error": "private body not for client"}, status=status)


def _json(payload):
    from aiohttp import web
    return web.json_response(payload)


def payload(input="texto de teste", model="bge-m3", **extra):
    return {"model": model, "input": input, **extra}


async def post(p, data=None, auth="secret"):
    async with p.http.post(p.url + OPENAI, json=data or payload(),
                           headers={"Authorization": "Bearer " + auth}) as r:
        return r.status, dict(r.headers), await r.text()


@pytest.fixture
async def service(env, monkeypatch):
    monkeypatch.setenv("EMBED_TEST_KEY", "secret")
    llm = await Embedder("cpu").start()
    cpu = await Embedder("cpu-leg").start()
    p = await env([llm], [{}], client_key_env="EMBED_TEST_KEY",
                  embed={"dimension": DIM, "models": ["bge-m3"],
                         "on_demand": {"enabled": False}})
    yield p, llm, cpu
    for fake in (llm, cpu):
        await fake.stop()


def cpu_profile(url, **over):
    """Perfil da perna de CPU (o que a config do deploy declara em `on_demand.fallback`)."""
    p = EmbedOnDemandCfg(
        enabled=True, name="bge-m3-cpu", url=url, host="root@127.0.0.1",
        unit="cpu-backend-at", service="bge-m3-embed-cpu", device="cpu",
        companion="", setups=[], ready_s=1.5, inference_s=5.0, wait_s=1.0,
        wait_window_s=0.0, wait_busy_s=0.0, idle_s=0.6, idle_policy="idle",
        probe_url="", min_free_mib=0, min_free_inflight_mib=0, max_junction_c=0.0,
        warm_min_free_mib=0, max_input_tokens=0)
    for chave, valor in over.items():
        setattr(p, chave, valor)
    return p


def wire(p, llm, cpu, monkeypatch, *, fallback=True, **over):
    """Liga o produto no App de teste com a perna de CPU (a config nasce DORMENTE)."""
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
    monkeypatch.setattr(emb.profile, "wait_s", 0.4)
    monkeypatch.setattr(emb.profile, "idle_s", 0.6)
    for chave, valor in over.items():
        monkeypatch.setattr(emb.profile, chave, valor)
    monkeypatch.setattr(p.app, "scheduler", sched)
    state.healthy = True
    act_cpu = NS(run=AsyncMock(return_value=True))
    if fallback:
        emb.fallback = Embed(p.app, cpu_profile(cpu.url), nested=True)
        emb.fallback.actuator = act_cpu
    return emb, act, act_cpu, sched


# --------------------------------------------------------------- roteamento por tamanho
async def test_pedido_longo_vai_direto_para_a_perna_de_cpu(service, monkeypatch):
    """Chunk acima do `-ub` da primaria: quem atende e' a CPU — a placa nem e' tentada."""
    p, llm, cpu = service
    emb, act, act_cpu, _ = wire(p, llm, cpu, monkeypatch, max_input_tokens=5)
    try:
        status, headers, _ = await post(p, payload(input="x" * 400))   # ~100 tokens
        assert status == 200
        assert headers["X-Pool-Embed-Backend"] == "bge-m3-cpu"
        assert not llm.requests                     # a primaria nao recebeu o pedido
        assert not act.run.await_args_list          # nem subiu a unit da placa
        # a perna reconcilia a unit (`stop` idempotente) e sobe: o que importa e' o start
        assert ("start", "bge-m3-embed-cpu") in [c.args for c in act_cpu.run.await_args_list]
        assert emb.counts["fallback", "input"] == 1
        assert cpu.requests[0]["body"]["input"].startswith("xxx")
    finally:
        await emb.close()


async def test_pedido_curto_continua_na_placa(service, monkeypatch):
    """Abaixo do teto a perna primaria (placa) serve: a CPU nao e' acordada à toa."""
    p, llm, cpu = service
    emb, act, act_cpu, _ = wire(p, llm, cpu, monkeypatch, max_input_tokens=512)
    try:
        status, headers, _ = await post(p, payload(input="curto"))
        assert status == 200
        assert headers["X-Pool-Embed-Backend"] == "bge-m3"
        assert llm.requests and not cpu.requests
        assert not act_cpu.run.await_args_list
    finally:
        await emb.close()


# --------------------------------------------------------------- fallback por recusa
async def test_recusa_de_placa_cai_na_perna_de_cpu(service, monkeypatch):
    """Janela `gpu-run` na placa: o PRODUTO responde 200 pela CPU (nao 503)."""
    p, llm, cpu = service
    emb, act, act_cpu, sched = wire(p, llm, cpu, monkeypatch, max_input_tokens=0)
    sched.gpu_windows.blocked = lambda _units: True
    sched.gpu_windows.remaining_s = lambda _units: 45
    try:
        status, headers, _ = await post(p)
        assert status == 200
        assert headers["X-Pool-Embed-Backend"] == "bge-m3-cpu"
        assert not act.run.await_args_list           # a unit da placa nao foi tocada
        assert emb.counts["fallback", "window"] == 1
        assert emb.counts["refusal", "window"] == 1
        assert ("start", "bge-m3-embed-cpu") in [c.args for c in act_cpu.run.await_args_list]
    finally:
        await emb.close()


async def test_portao_de_vram_fechado_cai_na_perna_de_cpu(service, monkeypatch):
    """`S-35N`: com o 35B na placa o portao fecha — e' a CPU que atende."""
    p, llm, cpu = service
    emb, act, act_cpu, _ = wire(p, llm, cpu, monkeypatch, max_input_tokens=0)
    emb.warm, emb.free_mib, emb.gate = True, 700.0, "vram"   # portao fechou EM VOO
    try:
        status, headers, _ = await post(p)
        assert status == 200
        assert headers["X-Pool-Embed-Backend"] == "bge-m3-cpu"
        assert emb.counts["fallback", "vram"] == 1
        assert not act.run.await_args_list
    finally:
        await emb.close()


async def test_backend_500_cai_na_perna_de_cpu(service, monkeypatch):
    """500 do llama.cpp (`input is too large`, medido na t2827) nao vira 502 do produto."""
    p, llm, cpu = service
    emb, act, act_cpu, _ = wire(p, llm, cpu, monkeypatch, max_input_tokens=0)
    llm.status = 500
    try:
        status, headers, _ = await post(p)
        assert status == 200
        assert headers["X-Pool-Embed-Backend"] == "bge-m3-cpu"
        assert emb.counts["fallback", "backend_500"] == 1
        assert emb.counts["backend", "http_500"] == 1
        assert llm.requests and cpu.requests
    finally:
        await emb.close()


async def test_sem_fallback_a_recusa_continua_503(service, monkeypatch):
    """Sem perna alternativa o comportamento e' o da t2654/t2828 (503 + Retry-After)."""
    p, llm, cpu = service
    emb, act, act_cpu, sched = wire(p, llm, cpu, monkeypatch, fallback=False)
    sched.gpu_windows.blocked = lambda _units: True
    sched.gpu_windows.remaining_s = lambda _units: 45
    try:
        status, headers, texto = await post(p)
        assert status == 503
        assert "window" in texto
        assert headers["Retry-After"] == "46"
        assert not act.run.await_args_list
    finally:
        await emb.close()


# ------------------------------------------------------- `device: cpu` sem trava de placa
async def test_perna_de_cpu_ignora_janela_companheiro_e_portao(service, monkeypatch):
    """A perna de CPU nao e' recusada por NENHUMA trava de placa (nem le' ponte)."""
    p, llm, cpu = service
    emb, act, act_cpu, sched = wire(p, llm, cpu, monkeypatch, fallback=False)
    sub = Embed(p.app, cpu_profile(cpu.url), nested=True)
    sub.actuator = act_cpu
    # placa "do jeito pior": janela fine viva, unidade bloqueada, companheiro unhealthy
    sched.gpu_windows.fine_active = True
    sched.gpu_windows.blocked = lambda _units: True
    p.app.pool.states["cpu"].healthy = False
    # e piso de VRAM configurado com ponte ausente (na primaria isso seria gate_unknown)
    sub.profile.probe_url = ""
    sub.profile.min_free_mib = 0
    assert sub.device == "cpu" and sub.on_gpu is False
    assert sub._refusal() is None            # recusa ZERO
    assert sub._window_blocking() is False   # a janela nunca solta a perna
    assert sub.gate_enabled is False         # nenhuma ponte e' lida
    # e o produto aceita mesmo com `s.switching` (troca de setup em andamento)
    sched.switching = "S-35N"
    assert sub._refusal() is None
    try:
        emb.fallback = sub
        status, headers, _ = await post(p)
        assert status == 200 and headers["X-Pool-Embed-Backend"] == "bge-m3-cpu"
    finally:
        await emb.close()


async def test_troca_de_setup_derruba_as_duas_pernas(service, monkeypatch):
    """O `fence` da troca solta a perna de CPU tambem (ela segura ~6 GiB de RAM)."""
    p, llm, cpu = service
    emb, act, act_cpu, _ = wire(p, llm, cpu, monkeypatch)
    await post(p, payload(input="x" * 400))     # sobe a CPU (max_input_tokens default 0)
    emb.counts.clear()
    assert await post(p) is not None
    emb.warm = True
    emb.fallback.warm = True
    emb.need_stop = True
    emb.fallback.need_stop = True
    assert await emb.fence() is True
    acoes = [c.args for c in act.run.await_args_list] + \
            [c.args for c in act_cpu.run.await_args_list]
    assert ("stop", "bge-m3-embed-cpu") in acoes
    assert ("stop", "bge-m3-embed-nvidia") in acoes
    await emb.close()


# ------------------------------------------------------------------- observabilidade
async def test_produto_up_com_a_perna_de_cpu_e_primaria_em_baixo(service, monkeypatch):
    """`pool_embed_up` = "o cliente e' atendido"; a saude da placa vive em `primary_up`."""
    p, llm, cpu = service
    emb, act, act_cpu, sched = wire(p, llm, cpu, monkeypatch)
    sched.gpu_windows.blocked = lambda _units: True
    try:
        texto = emb.metrics()
        assert "pool_embed_up 1" in texto            # o produto atende (pela CPU)
        assert "pool_embed_primary_up 0" in texto     # a placa nao
        assert "pool_embed_cpu_up 1" in texto         # a perna de CPU sim
        assert 'pool_embed_cpu_device_info{device="cpu"} 1' in texto
        assert 'pool_embed_device_info{device="gpu"} 1' in texto
        assert "pool_embed_cpu_total" in texto
    finally:
        await emb.close()


async def test_stats_mostra_as_duas_pernas(service, monkeypatch):
    p, llm, cpu = service
    emb, act, act_cpu, _ = wire(p, llm, cpu, monkeypatch, max_input_tokens=5)
    try:
        assert (await post(p, payload(input="x" * 400)))[0] == 200
        async with p.http.get(p.url + "/stats",
                              headers={"Authorization": "Bearer secret"}) as r:
            bloco = (await r.json())["embed"]
        assert bloco["on_demand"]["device"] == "gpu"
        assert bloco["on_demand"]["max_input_tokens"] == 5
        sub = bloco["fallback"]
        assert sub["on_demand"]["device"] == "cpu"
        assert sub["on_demand"]["service"] == "bge-m3-embed-cpu"
        assert sub["counters"]["backend"]["ok"] == 1
        assert bloco["counters"]["fallback"]["input"] == 1
    finally:
        await emb.close()


# ------------------------------------------------------------------------- utilitarios
def test_estimativa_de_tokens():
    """~4 caracteres por token (26 802 caracteres -> 6 002 tokens reais na t2828)."""
    assert estimate_tokens({"input": "a" * 400}) == 100
    assert estimate_tokens({"input": ["a" * 400, "b" * 8000]}) == 2000   # o MAIOR item
    assert estimate_tokens({"input": ""}) == 0
    assert estimate_tokens({}) == 0
    entrada = {"input": ["x" * 401]}
    assert estimate_tokens(entrada) == 101


def test_portao_deriva_vram_livre_do_par_gib_da_ponte_do_rtx3090():
    """A ponte viva do backend-bz publica `vram_total_gib`/`vram_used_gib` (nao `vram_free_mib`)."""
    livre, junction, bad = gate_values(
        {"gpu": {"vram_total_gib": 24.0, "vram_used_gib": 17.9, "temp_max_c": 48.0}})
    assert round(livre) == round((24.0 - 17.9) * 1024)
    assert junction is None and bad is False
    # o formato antigo continua valendo (as duas pontes)
    assert gate_values({"nvidia": {"vram_free_mib": 6715}})[0] == 6715
    # sem leitura de VRAM o portao segue fail-closed (quem decide e' o `gate_reason`)
    assert gate_values({"gpu": {"temp_max_c": 50}})[0] is None


# -------------------------------------------------------------------------- config
def _cfg(**embed):
    return from_dict({"backends": [{"name": "a", "url": "http://127.0.0.1:1/"}],
                      "settings": {"embed": embed}})


CPU = {"enabled": False, "url": "http://192.0.2.1:8198", "host": "root@backend-bz",
       "unit": "cpu-backend-at", "service": "bge-m3-embed-cpu", "device": "cpu",
       "companion": "", "setups": []}


def test_config_aceita_a_perna_de_cpu_dormente():
    cfg = _cfg(models=["bge-m3"], dimension=1024,
               on_demand={"enabled": False, "url": "http://192.0.2.1:8199",
                          "max_input_tokens": 512, "fallback": dict(CPU)})
    od = cfg.settings.embed.on_demand
    assert od.max_input_tokens == 512
    assert od.fallback.device == "cpu" and od.fallback.service == "bge-m3-embed-cpu"
    assert od.fallback.setups == [] and od.fallback.companion == ""


@pytest.mark.parametrize("on_demand,motivo", [
    ({"fallback": {**CPU, "companion": "backend-au"}}, "companheiro"),
    ({"fallback": {**CPU, "setups": ["S-MIX"]}}, "QUALQUER setup"),
    ({"fallback": {**CPU, "probe_url": "http://127.0.0.1:8011/health"}}, "portao"),
    ({"fallback": {**CPU, "device": "tpu"}}, "device"),
    ({"fallback": {**CPU, "max_input_tokens": -1}}, "max_input_tokens"),
    ({"fallback": {**CPU, "fallback": dict(CPU)}}, "fallback-de-fallback"),
    ({"max_input_tokens": "512"}, "max_input_tokens"),
])
def test_config_da_perna_de_cpu_invalida_reprova(on_demand, motivo):
    with pytest.raises(ValueError) as exc:
        _cfg(models=["bge-m3"], on_demand={"enabled": False,
                                           "url": "http://192.0.2.1:8199", **on_demand})
    assert motivo in str(exc.value)


def test_config_recusa_cpu_com_fallback():
    """Perna de CPU nao tem fallback (ela ja' atende qualquer setup)."""
    with pytest.raises(ValueError) as exc:
        _cfg(models=["bge-m3"], on_demand={"enabled": False, "url": "http://192.0.2.1:8199",
                                           "device": "cpu", "companion": "", "setups": [],
                                           "fallback": dict(CPU)})
    assert "fallback" in str(exc.value)


def test_config_exige_o_pior_caminho_dentro_do_timeout_do_cliente():
    """primaria espera + CPU carrega e infere tem de caber no `timeout_s` do cliente.

    Conta do deploy: 20 (janela/carga da primaria) + 20 (carga da CPU) + 100 (8 161 tokens
    na CPU, medidos) = 140 s. O caso que PASSA e' o proprio candidato do deploy
    (`test_candidato_do_deploy_tem_o_bloco_dormente_e_igual_ao_fragmento`, timeout_s 150);
    aqui garante-se que a conta REPROVA um prazo curto em vez de deixar o pool responder
    200 para um socket que o cliente ja' abandonou.
    """
    with pytest.raises(ValueError) as exc:
        _cfg(models=["bge-m3"], timeout_s=100,
             on_demand={"enabled": False, "url": "http://192.0.2.1:8199", "wait_s": 20,
                        "inference_s": 15,
                        "fallback": {**CPU, "enabled": True, "wait_s": 20,
                                     "inference_s": 100}})
    assert "timeout_s" in str(exc.value)
