"""t2416/F-088 — histerese no caminho DIRETO de saude do pool (`Pool.mark_failure`/`check_all`).

O `HttpHealthCollector` da t2413 ganhou histerese, mas o caminho **sem ponte** (o `/health` da
engine lido direto pelo `App.check_all`, usado com `health_bridges` vazio) continuava com o
comportamento antigo: `fails >= health_failures` cai, e um fail-closed por amostra isolada
dependia so' da contagem — sem teto de tempo da ultima amostra boa e sem o vocabulario
`held|absent` que o journal/metrica ja usam do lado da ponte (sugestao 1 da t2413).

Agora os dois caminhos falam a mesma lingua:

* amostra ruim conta para `st.fails`; com `fails < health_failures` **e** a ultima amostra boa
  dentro de `health_absent_hold_s` => `held` (a placa continua elegivel, 1 amostra atras);
* streak fechado, espera vencida **ou** nenhuma amostra boa ainda => `absent` (fail-closed);
* volta na primeira amostra boa (streak zerado);
* `hard=True` (evidencia: `UpstreamDown`, modem quebrado) derruba na hora e **invalida** a
  ultima amostra boa — senao a proxima falha de leitura ressuscitaria uma prova que ja caiu;
* `/stats` passa a publicar `health[backend]` (`state`/`reason`/`streak`/`absent_after`/
  `absent_hold_s`/`last_ok_s`), aditivo.

Nada aqui fala com CT/GPU: os backends sao `Fake` (HTTP local) e o relogio do `Pool` e' injetavel.
"""
from __future__ import annotations

import asyncio
import json

import pytest

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from conftest import Fake, Proxy, be, make_cfg          # noqa: E402  (padrao dos testes)

from pool_proxy.app import App                          # noqa: E402
from pool_proxy.config.schema import DEFAULT_BRIDGE_ABSENT_HOLD_S  # noqa: E402
from pool_proxy.routing import Pool                      # noqa: E402

U = [{"role": "user", "content": "oi"}]


# --------------------------------------------------------------------------- unidade (sem HTTP)

def make_pool(backends=("a",), **settings):
    cfg = make_cfg([{"name": n, "url": f"http://127.0.0.1:{1 + i}/", "np": 1,
                     "prefill_tps": 500, "decode_tps": 30} for i, n in enumerate(backends)],
                   **settings)
    return Pool(cfg)


def test_defaults_sao_os_da_ponte():
    """Os dois caminhos usam o MESMO default (45 s) e o streak default continua 2."""
    p = make_pool()
    assert p.s.health_failures == 2
    assert p.s.health_absent_hold_s == DEFAULT_BRIDGE_ABSENT_HOLD_S == 45.0


def test_uma_amostra_ruim_fica_held():
    p = make_pool()
    st = p.states["a"]
    p.mark_ok(st)                                   # prova fresca
    assert p.mark_failure(st) == "held"
    assert st.healthy is True and st.fails == 1
    tr = p.health_transition["a"]
    assert (tr["state"], tr["streak"], tr["absent_after"]) == ("held", 1, 2)
    assert tr["absent_hold_s"] == 45.0


def test_duas_seguidas_derrubam_e_voltam_na_primeira_boa():
    p = make_pool()
    st = p.states["a"]
    p.mark_ok(st)
    p.mark_failure(st, reason="http_503")
    assert st.healthy is True
    assert p.mark_failure(st, reason="http_503") == "absent"
    assert st.healthy is False and st.fails == 2
    assert p.health_transition["a"]["reason"] == "http_503"
    p.mark_ok(st)
    assert st.healthy is True and st.fails == 0
    assert p.health_transition["a"]["state"] == "ok"


def test_ultima_amostra_boa_vencida_derruba_com_streak_1():
    """`absent_hold_s` e' o teto: passou de 45 s sem prova, a 1a falha ja' e' fail-closed."""
    p = make_pool()
    st = p.states["a"]
    t = [1000.0]
    p.clock = lambda: t[0]
    p.mark_ok(st)
    t[0] += 10.0
    assert p.mark_failure(st) == "held"             # dentro da janela
    p.mark_ok(st)
    t[0] += 46.0                                   # prova velha
    assert p.mark_failure(st) == "absent"
    assert st.healthy is False


def test_sem_amostra_boa_previa_fail_closed_imediato():
    p = make_pool()
    st = p.states["a"]
    assert p.mark_failure(st, reason="timeout") == "absent"
    assert st.healthy is False
    assert p.health_transition["a"]["last_ok_s"] is None


def test_health_failures_1_e_comportamento_antigo():
    p = make_pool(health_failures=1)
    st = p.states["a"]
    p.mark_ok(st)
    assert p.mark_failure(st) == "absent"


def test_absent_hold_s_0_desliga_a_histerese():
    """`0` = fail-closed na 1a amostra (mesma leitura do `absent_hold_s=0` da t2413)."""
    p = make_pool(health_absent_hold_s=0)
    st = p.states["a"]
    p.mark_ok(st)
    assert p.mark_failure(st) == "absent"
    assert st.healthy is False


def test_prova_positiva_derruba_na_hora_e_invalida_a_prova_antiga():
    p = make_pool()
    st = p.states["a"]
    p.mark_ok(st)
    assert p.mark_failure(st, hard=True, reason="upstream_down") == "absent"
    assert st.healthy is False
    assert "a" not in p.last_ok_at                  # evidencia invalida a amostra boa guardada
    # a proxima falha de LEITURA nao pode ressuscitar a prova que ja caiu
    assert p.mark_failure(st, reason="timeout") == "absent"


def test_fence_de_kv_sujo_so_no_absent():
    """`held` e' duvida, nao prova de reinicio: nada de sujar fence/KV antes de fechar o streak."""
    p = make_pool()
    st = p.states["a"]
    p.mark_ok(st)
    st.slot_dirty[0] = object()
    assert p.mark_failure(st) == "held"
    assert st.dirty_fenced is False and st.operation_blocked is False
    assert p.mark_failure(st) == "absent"
    assert st.dirty_fenced is True and st.operation_blocked is True


def test_streak_e_por_backend():
    p = make_pool(("a", "b"))
    a, b = p.states["a"], p.states["b"]
    p.mark_ok(a)
    p.mark_ok(b)
    p.mark_failure(a)
    assert a.healthy is True
    assert b.healthy is True                        # a duvida de `a` nao contamina `b`
    p.mark_failure(b)
    p.mark_failure(b)
    assert b.healthy is False and a.healthy is True


def test_ok_entre_falhas_zera_o_streak():
    p = make_pool()
    st = p.states["a"]
    p.mark_ok(st)
    for _ in range(3):
        assert p.mark_failure(st) == "held"
        p.mark_ok(st)
    assert st.healthy is True and st.fails == 0


def test_snapshot_publica_estado_e_idade():
    p = make_pool()
    st = p.states["a"]
    t = [500.0]
    p.clock = lambda: t[0]
    p.mark_ok(st)
    t[0] += 7.0
    p.mark_failure(st, reason="http_502")
    snap = p.health_snapshot()["a"]
    assert snap["state"] == "held"
    assert snap["reason"] == "http_502"
    assert (snap["streak"], snap["absent_after"], snap["absent_hold_s"]) == (1, 2, 45.0)
    assert snap["healthy"] is True
    assert snap["last_ok_s"] == 7.0
    assert "prompt" not in json.dumps(snap)         # nenhuma chave de conteudo


def test_validacao_recusa_knobs_invalidos():
    with pytest.raises(ValueError):
        make_cfg([{"name": "a", "url": "http://127.0.0.1:1/"}], health_failures=0)
    with pytest.raises(ValueError):
        make_cfg([{"name": "a", "url": "http://127.0.0.1:1/"}], health_failures=-1)
    with pytest.raises(ValueError):
        make_cfg([{"name": "a", "url": "http://127.0.0.1:1/"}], health_absent_hold_s=-0.5)
    # valor explicito e' aceito (o knob existe para o operador escolher)
    cfg = make_cfg([{"name": "a", "url": "http://127.0.0.1:1/"}],
                   health_failures=3, health_absent_hold_s=90.0)
    assert (cfg.settings.health_failures, cfg.settings.health_absent_hold_s) == (3, 90.0)


# --------------------------------------------------------------------------- ponta a ponta (HTTP)

async def _env(env, fakes, backends, **settings):
    """Variante de `conftest.env` que devolve `(proxy, app)` para mexer no `Pool`."""
    for f in fakes:
        if not f.runner:
            await f.start()
    configured = [be(f, **b) if isinstance(b, dict) else b for f, b in zip(fakes, backends)]
    app = App(make_cfg(configured, **settings))
    return await Proxy(app).start(), app


async def test_check_all_held_e_absent_ponta_a_ponta(env):
    """`App.check_all` -> `Pool`: 1 amostra ruim mantem o backend no ar, 2 derrubam."""
    a, b = Fake("a"), Fake("b")
    p, app = await _env(env, [a, b], [{}, {}])
    try:
        app.pool.clock = lambda: t[0]
        t = [1000.0]
        await app.check_all()
        assert app.pool.states["a"].healthy is True
        a.health_status = 500
        t[0] += 10.0
        await app.check_all()
        st = app.pool.states["a"]
        assert st.healthy is True and st.fails == 1          # held: a placa segue elegivel
        assert app.pool.health_transition["a"]["reason"] == "http_500"
        assert (await p.chat(U))[1] in ("a", "b")            # nao ha 503 por uma amostra
        t[0] += 10.0
        await app.check_all()
        assert st.healthy is False                            # streak fechou
        assert app.pool.health_transition["a"]["state"] == "absent"
        a.health_status = 200
        await app.check_all()
        assert st.healthy is True and st.fails == 0
    finally:
        await p.stop()


async def test_check_all_com_espera_vencida_derruba_na_primeira(env):
    a = Fake("a")
    p, app = await _env(env, [a], [{}])
    try:
        t = [2000.0]
        app.pool.clock = lambda: t[0]
        await app.check_all()
        a.health_status = 503
        t[0] += 120.0                                         # > absent_hold_s (45 s)
        await app.check_all()
        assert app.pool.states["a"].healthy is False
    finally:
        await p.stop()


async def test_stats_publica_o_bloco_de_saude(env):
    a = Fake("a")
    p, app = await _env(env, [a], [{}])
    try:
        await app.check_all()
        async with p.http.get(p.url + "/stats") as r:
            assert r.status == 200
            body = await r.json()
        assert body["health"]["a"]["state"] == "ok"
        assert body["health"]["a"]["absent_after"] == 2
        assert body["health"]["a"]["absent_hold_s"] == 45.0
        assert body["health"]["a"]["healthy"] is True
    finally:
        await p.stop()


async def test_backend_held_continua_recebendo_pedido(env):
    """O ponto da histerese: uma amostra ruim (restart de 1-3 s da engine) nao vira 503."""
    a = Fake("a", delay=0.0)
    p, app = await _env(env, [a], [{}])
    try:
        t = [3000.0]
        app.pool.clock = lambda: t[0]
        await app.check_all()
        a.health_status = 500
        t[0] += 5.0
        await app.check_all()
        assert app.pool.states["a"].healthy is True
        status, backend, reason, _ = await p.chat(U)
        assert (status, backend) == (200, "a")
        async with p.http.get(p.url + "/health") as r:
            assert r.status == 200
            assert (await r.json())["backends_up"] == ["a"]
    finally:
        await p.stop()
