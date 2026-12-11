"""t2869 — health de engine classificado por CORPO (`ok`/`loading`/`fail`) e prazo que estica.

Fato de origem (estudo t2866 §4 grupo A): `App._check` perguntava `/health` e tratava
**qualquer** nao-200 como falha (`pool.mark_failure`), sem ler o corpo. Enquanto a engine
carrega um modelo ela responde `503 {"error":{"message":"Loading model"}}` — carga legitima —
e cada amostra assim incrementava `st.fails`; fechada a histerese a placa virava `absent` e,
com slot sujo, `dirty_fenced` + `operation_blocked` era armado (o pior estado do parque).
Do outro lado, `units._wait_backend` esperava o `/health` com prazo **cego**: uma engine que
progride e demora mais que o prazo e' abortada no meio; uma que travou consome o prazo todo.

O que esta entrega fixa:

* o vocabulario minimo da amostra (`engine.Health.state`): `ok` | `loading` | `fail`, com
  `loading` = `503` + corpo reconhecido (`Loading model`, sem caixa, por prefixo) e leitura
  do corpo **limitada** (`HEALTH_BODY_MAX`, 64 KiB); qualquer outra coisa continua `fail`;
* `loading` NAO conta falha, NAO zera a prova de saude e NUNCA arma `dirty_fenced`; tem teto
  (`loading_max_s`) — passado ele sem virar `ok`, a amostra volta a contar como falha;
* `/stats.health[backend].loading_s` (idade do episodio) e as metricas
  `pool_engine_loading_total{backend}` / `pool_engine_loading_expired_total{backend}`;
* `units._wait_backend` estica o prazo a cada progresso NOVO da amostra, com teto absoluto
  (`start_timeout_max_s`); sem fonte de progresso (llama-server simples), a propria amostra
  `loading` conta como progresso **uma vez**.

Nada aqui fala com CT/GPU: as engines sao falsas (HTTP local) e os relogios sao injetaveis.
"""
from __future__ import annotations

import os
import sys
import time

import pytest
from aiohttp import web

sys.path.insert(0, os.path.dirname(__file__))

from conftest import Fake, make_cfg                    # noqa: E402  (padrao dos testes)

from pool_proxy import units as unitsmod              # noqa: E402
from pool_proxy import engine as eng                  # noqa: E402
from pool_proxy.app import App                        # noqa: E402
from pool_proxy.routing import Pool                   # noqa: E402

U = [{"role": "user", "content": "oi"}]
LOADING_BODY = {"error": {"message": "Loading model"}}


# ------------------------------------------------------------------ engines falsas
class HealthBody(Fake):
    """llama-server falso com status E corpo do `/health` controlaveis (t2869)."""

    def __init__(self, name, status=200, body=None, **kw):
        super().__init__(name, **kw)
        self.health = (status, body)

    async def _health(self, request):
        status, body = self.health
        if body is None:
            return web.json_response({"status": "ok"}, status=status)
        if isinstance(body, str):
            return web.Response(text=body, status=status, content_type="text/html")
        return web.json_response(body, status=status)

    def serve(self, status, body=None):
        self.health = (status, body)


async def _env(fakes, backends=({},), clock=None, **settings):
    """`(proxy, app)` com as engines ja' no ar (variante local de `conftest.env`).

    `clock` injeta o relogio do `Pool` ANTES da subida: o boot faz a primeira amostra, e
    ela precisa cair no mesmo relogio que o teste controla (t2869 mede `loading_s`).
    """
    from conftest import Proxy, be
    for f in fakes:
        if not f.runner:
            await f.start()
    configured = [be(f, **b) if isinstance(b, dict) else b for f, b in zip(fakes, backends)]
    app = App(make_cfg(configured, **settings))
    if clock is not None:
        app.pool.clock = clock
    return await Proxy(app).start(), app


# ------------------------------------------------------- 1. classificador por corpo (gate)
@pytest.mark.parametrize("status,body,esperado", [
    (200, {"status": "ok"}, "ok"),
    (200, LOADING_BODY, "ok"),        # o status manda: 200 e' `ok` (o corpo nem e' lido)
    (503, LOADING_BODY, "loading"),
    (503, {"error": {"message": "loading model"}}, "loading"),          # sem caixa
    (503, {"error": {"message": "Loading model: 3/4 shards"}}, "loading"),  # prefixo
    (503, {"error": {"message": "boom"}}, "fail"),
    (500, {"error": {"message": "Loading model"}}, "fail"),             # so' 503 classifica
    (200, "<html><body>hi</body></html>", "ok"),
    (503, "<html><body>hi</body></html>", "fail"),
    (503, "", "fail"),                                                 # corpo vazio
])
async def test_classificador_de_corpo(status, body, esperado):
    fake = HealthBody("a", status, body)
    await fake.start()
    try:
        pool = Pool(make_cfg([{"name": "a", "url": fake.url, "np": 1}]))
        client = eng.EngineClient(lambda: None)      # `health` nao usa o getter nas falhas
        import aiohttp
        async with aiohttp.ClientSession() as session:
            client = eng.EngineClient(lambda: session)
            sample = await client.health(client.target(pool.states["a"]))
    finally:
        await fake.stop()
    assert sample.state == esperado, (sample, esperado)
    assert sample.loading is (esperado == "loading")
    assert sample.reason in ("ok", f"http_{status}")


def test_classificador_e_fechado_para_5xx_que_nao_seja_carga():
    """`health_loading` nunca promove um 5xx desconhecido: so' 503 + `Loading model`."""
    assert eng.health_loading(503, data=LOADING_BODY) is True
    assert eng.health_loading(503, text='{"error":{"message":"Loading model"}}') is True
    assert eng.health_loading(503, data={"error": "Loading model"}) is True   # `error` string
    for status in (500, 502, 504, 200, 429):
        assert eng.health_loading(status, data=LOADING_BODY) is False
    for corpo in ({"error": {"message": "boom"}}, {"status": "ok"}, {},
                  {"error": {"message": 3}}, {"error": {"code": "loading"}},
                  "<html>Loading model</html>", "", None):
        assert eng.health_loading(503, data=corpo) is False, corpo


async def test_corpo_do_health_e_lido_com_teto():
    """O corpo e' lido ate' 64 KiB: mensagem reconhecivel passa, 100 KiB de lixo nao."""
    grande = "x" * (100 * 1024)
    fake = HealthBody("a", 503, grande)
    await fake.start()
    try:
        import aiohttp
        async with aiohttp.ClientSession() as session:
            client = eng.EngineClient(lambda: session)
            alvo = eng.Target(url=fake.url)
            amostra = await client.health(alvo)
            reply = await client.request(alvo, "GET", eng.HEALTH, parse="none", max_body=1024)
    finally:
        await fake.stop()
    assert amostra.state == "fail"                        # corpo de 100 KiB nao e' carga
    assert len(reply.text) == 1024                        # leitura limitada (nao o corpo todo)
    assert eng.HEALTH_BODY_MAX == 64 * 1024


# --------------------------------------------- 2. `loading` nao derruba a placa (gate)
async def test_loading_nao_mata_a_placa_nem_arma_fence():
    a = HealthBody("a", 503, LOADING_BODY)
    t = [1000.0]
    p, app = await _env([a], clock=lambda: t[0])
    try:
        st = app.pool.states["a"]
        await app.check_all()                              # prova de saude boa?
        assert st.fails == 0                               # carga nao conta falha (nem no boot)
        st.slot_dirty[0] = object()                        # havia KV sujo: uma falha armaria o fence
        a.serve(503, LOADING_BODY)
        antes = app.metrics.engine_loading["a"]
        for _ in range(5):
            t[0] += 10.0
            await app.check_all()
        assert app.metrics.engine_loading["a"] == antes + 5   # 1 contagem por amostra de carga
        assert st.healthy is True                          # estado anterior mantido
        assert st.fails == 0                               # carga nao conta falha
        assert st.dirty_fenced is False and st.operation_blocked is False
        assert st.slot_dirty                            # o KV sujo continua la'
        async with p.http.get(p.url + "/stats") as r:
            body = await r.json()
        saude = body["health"]["a"]
        assert saude["state"] == "ok"                      # `loading` nao muda o vocabulario
        assert saude["loading_s"] == 50.0                  # 5 amostras x 10 s desde a 1a carga
        assert saude["streak"] == 0
        metricas = app.metrics.render(app.pool.states.values())
        assert f'pool_engine_loading_total{{backend="a"}} {antes + 5}' in metricas
        assert '/v1/chat/completions' not in metricas      # sanidade do render
    finally:
        await p.stop()


async def test_loading_respeita_a_histerese_e_nao_muda_o_estado_held():
    """`held` (1 amostra ruim antes) continua `held` sob carga: carga nao zera nem agrava."""
    a = HealthBody("a", 200, {"status": "ok"})
    t = [2000.0]
    p, app = await _env([a], clock=lambda: t[0])
    try:
        st = app.pool.states["a"]
        await app.check_all()
        a.serve(502, {"error": {"message": "bad gateway"}})
        t[0] += 5.0
        await app.check_all()
        assert st.healthy is True and st.fails == 1        # held
        a.serve(503, LOADING_BODY)
        for _ in range(4):
            t[0] += 5.0
            await app.check_all()
        assert st.healthy is True and st.fails == 1        # nem conta falha nem reseta o streak
        async with p.http.get(p.url + "/stats") as r:
            saude = (await r.json())["health"]["a"]
        assert (saude["state"], saude["streak"]) == ("held", 1)
        assert saude["loading_s"] == 15.0                  # (4a amostra de carga - a 1a)
    finally:
        await p.stop()


# ------------------------------------ 3. 503 que nao e' carga derruba (regressao zero)
async def test_503_boom_derruba_na_mesma_contagem_de_hoje():
    a = HealthBody("a", 200, {"status": "ok"})
    t = [3000.0]
    p, app = await _env([a], clock=lambda: t[0])
    try:
        st = app.pool.states["a"]
        await app.check_all()
        a.serve(503, {"error": {"message": "boom"}})
        t[0] += 1.0
        await app.check_all()
        assert st.healthy is True and st.fails == 1        # 1a falha = held (histerese de hoje)
        t[0] += 1.0
        await app.check_all()
        assert st.healthy is False and st.fails == 2       # 2a = absent, como antes da t2869
        async with p.http.get(p.url + "/stats") as r:
            saude = (await r.json())["health"]["a"]
        assert saude["state"] == "absent" and saude["reason"] == "http_503"
        assert saude["loading_s"] is None
    finally:
        await p.stop()


async def test_loading_expira_e_volta_a_contar_falha():
    """Passado `loading_max_s` sem virar `ok`, a amostra volta a contar falha (risco/kill)."""
    a = HealthBody("a", 503, LOADING_BODY)
    t = [4000.0]
    p, app = await _env([a], clock=lambda: t[0], loading_max_s=60)
    try:
        st = app.pool.states["a"]
        await app.check_all()                              # boot: 1a carga em t=4000
        t[0] += 30.0
        await app.check_all()
        assert st.healthy is True and st.fails == 0        # dentro do teto: carga
        t[0] += 40.0                                       # 70 s > 60 s
        await app.check_all()
        assert st.fails == 1                               # venceu o teto: volta a contar
        for _ in range(3):
            t[0] += 10.0
            await app.check_all()
        assert st.healthy is False                         # e fecha a histerese como hoje
        metricas = app.metrics.render(app.pool.states.values())
        assert 'pool_engine_loading_expired_total{backend="a"} 1' in metricas
        # ... e o teto vencido nao reinicia o relogio a cada amostra: o episodio fica vencido
        # ate a engine responder 200 (senao a carga mascararia uma engine travada).
        assert st.loading_since is not None
        a.serve(200, {"status": "ok"})
        await app.check_all()
        assert st.healthy is True and st.loading_since is None
        assert st.loading_expired is False
    finally:
        await p.stop()


async def test_kill_switch_volta_ao_comportamento_antigo():
    a = HealthBody("a", 503, LOADING_BODY)
    t = [5000.0]
    p, app = await _env([a], clock=lambda: t[0], engine_loading_hold=False)
    try:
        st = app.pool.states["a"]
        t[0] += 1.0
        await app.check_all()
        t[0] += 1.0
        await app.check_all()
        assert st.healthy is False                         # desligado = qualquer nao-200 e' falha
        assert st.fails >= 2                               # contou as amostras do boot tambem
        metricas = app.metrics.render(app.pool.states.values())
        assert "pool_engine_loading_total" not in metricas
    finally:
        await p.stop()


# ------------------------------- 5. fonte de progresso (router mode: `GET /models`)
async def test_progresso_vem_do_models_quando_o_backend_e_router():
    """`st.modes is not None` -> `RouterCtl.list_models()`; sem router, nao ha' fonte."""
    a = HealthBody("a", 503, LOADING_BODY)
    p, app = await _env([a])
    try:
        st = app.pool.states["a"]
        assert await app._sample_progress(st) is None       # llama-server simples: sem fonte

        class Ctl:
            async def list_models(self):
                return {"m": type("MS", (), {"progress": 0.42})()}

        st.modes = type("Mgr", (), {"ctl": Ctl(), "mode": "m"})()
        assert await app._sample_progress(st) == 0.42

        class Quebrado:
            async def list_models(self):
                raise RuntimeError("router fora")

        st.modes = type("Mgr", (), {"ctl": Quebrado(), "mode": "m"})()
        assert await app._sample_progress(st) is None       # erro = ausencia, nunca excecao
    finally:
        await p.stop()


# ------------------------------------------ 4. `_wait_backend`: prazo estica e tem teto
def _espera(app):
    """`PoolParkOps` real (o mesmo da troca de setup) sobre o `App` de teste."""
    return unitsmod.PoolParkOps(app)


async def test_wait_backend_com_progresso_crescente_estica_ate_o_teto():
    a = HealthBody("a", 503, LOADING_BODY)
    p, app = await _env([a], start_timeout_max_s=1.2)
    try:
        st = app.pool.states["a"]
        st.healthy = False
        inicio = time.monotonic()

        async def fake_check(state):
            progresso = time.monotonic() - inicio          # sempre novo: prova de vida
            state.health_progress = progresso
            return eng.Health(False, 503, "http_503", loading=True, progress=progresso)

        app._check = fake_check
        t0 = time.monotonic()
        ok = await _espera(app)._wait_backend("a", up=True, timeout=0.4)
        decorrido = time.monotonic() - t0
    finally:
        await p.stop()
    assert ok is False
    assert decorrido > 0.4                                 # esticou de verdade
    assert decorrido <= 1.2 + 0.6                          # ... mas parou no teto absoluto


async def test_wait_backend_sem_progresso_falha_no_prazo_de_hoje():
    a = HealthBody("a", 200, {"status": "ok"})
    p, app = await _env([a])
    try:
        st = app.pool.states["a"]
        st.healthy = False

        async def fake_check(state):
            state.health_progress = None
            state.loading_since = None
            return eng.Health(False, 0, "timeout")

        app._check = fake_check
        t0 = time.monotonic()
        ok = await _espera(app)._wait_backend("a", up=True, timeout=0.4)
        decorrido = time.monotonic() - t0
    finally:
        await p.stop()
    assert ok is False
    assert decorrido < 0.9                                 # prazo fixo de hoje, sem extensao


async def test_wait_backend_loading_sem_fonte_estica_uma_vez():
    """Sem `progress`, a amostra `loading` conta como progresso UMA vez (llama-swap)."""
    a = HealthBody("a", 503, LOADING_BODY)
    p, app = await _env([a])
    try:
        st = app.pool.states["a"]
        st.healthy = False
        chamadas = [0]

        async def fake_check(state):
            chamadas[0] += 1
            if chamadas[0] == 1:                           # 1a amostra: nada de carga ainda
                state.health_progress = None
                state.loading_since = None
                return eng.Health(False, 0, "timeout")
            state.health_progress = None                   # a engine nao publica progresso
            state.loading_since = time.monotonic()
            return eng.Health(False, 503, "http_503", loading=True)

        app._check = fake_check
        t0 = time.monotonic()
        ok = await _espera(app)._wait_backend("a", up=True, timeout=0.8)
        decorrido = time.monotonic() - t0
    finally:
        await p.stop()
    assert ok is False
    assert decorrido > 0.8                                 # a carga comprou mais um intervalo
    assert decorrido < 2.4 + 0.6                           # ... e so' um (teto automatico 3x)


async def test_wait_backend_sem_teto_nao_para_no_automatico():
    """`start_timeout_max_s: 0` desliga o teto absoluto (kill switch)."""
    a = HealthBody("a", 503, LOADING_BODY)
    p, app = await _env([a], start_timeout_max_s=0.0)
    try:
        ops = _espera(app)
        assert ops._wait_ceiling(1.0, 100.0) is None
        app.cfg.settings.start_timeout_max_s = -1.0
        assert ops._wait_ceiling(1.0, 100.0) == 103.0     # automatico = 3 x o prazo
        app.cfg.settings.start_timeout_max_s = 7.0
        assert ops._wait_ceiling(1.0, 100.0) == 107.0
    finally:
        await p.stop()


# ------------------------------------------------- 6. superficie: so' adicoes
async def test_stats_e_metrics_so_adicionam():
    a = HealthBody("a", 503, LOADING_BODY)
    p, app = await _env([a])
    try:
        await app.check_all()
        async with p.http.get(p.url + "/stats") as r:
            body = await r.json()
        chaves = set(body["health"]["a"])
        assert {"state", "streak", "absent_after", "absent_hold_s",
                "last_ok_s", "healthy"} <= chaves
        assert "loading_s" in chaves                       # o campo novo (t2869)
        async with p.http.get(p.url + "/metrics") as r:
            texto = await r.text()
        assert "# TYPE pool_engine_loading_total counter" in texto
    finally:
        await p.stop()
