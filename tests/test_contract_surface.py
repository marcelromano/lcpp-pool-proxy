"""N1 (RESTRUCTURE §3) — contrato da superficie externa, em snapshots.

Cinco coisas que **nao** sao a suite e que, ate aqui, podiam mudar sem teste vermelho:
a tabela de rotas, o vocabulario do `X-Pool-Reason`, a arvore de chaves do `/stats`, o
conjunto de nomes do `/metrics` e o conjunto de chaves de config (com tipo e default).
Alem delas, a **config viva** do deploy: os caminhos de chave do YAML e o `/stats` +
`/metrics` que o `App` montado com ela publica.

Os snapshots ficam em `tests/fixtures/contract/`. Coletor, formato e regeneracao:
`tests/contract_surface.py` (topo do arquivo).

Estes testes sao `-m fast` por construcao: nenhum abre engine, nenhum espera relogio.
"""
import json
from types import SimpleNamespace

import pytest

from conftest import Fake, make_cfg
from contract_surface import (
    LIVE_CONFIG,
    check,
    config_snapshot,
    live_config_keys,
    metrics_names,
    reason_vocabulary,
    route_table,
    stats_tree,
)


def _app(**settings):
    fake = Fake("a")
    fake.url = "http://127.0.0.1:1"
    from pool_proxy.app import App
    return App(make_cfg([{"name": "a", "url": fake.url, "engine_id": "e",
                          "engine_owner": "p"}], **settings))


# ------------------------------------------------------------------------------ rotas
def test_route_table_is_pinned():
    """Toda rota montada: `METHOD path`. Rota nova/removida/movida = teste vermelho."""
    assert LIVE_CONFIG.exists(), f"config viva do deploy ausente: {LIVE_CONFIG}"
    check("routes.json", route_table(_app().build()))


# --------------------------------------------------------------------- X-Pool-Reason
def test_x_pool_reason_vocabulary_is_pinned():
    """O painel filtra por `X-Pool-Reason`; o vocabulario (literal + dinamico) e contrato."""
    vocabulary = reason_vocabulary()
    assert vocabulary["literals"], "nenhum motivo literal encontrado — o scanner quebrou"
    check("reasons.json", vocabulary)


# ------------------------------------------------------------------- config (schema)
def test_config_keys_and_defaults_are_pinned():
    """`config/schema.py`: cada chave com tipo e default. Chave renomeada/quebrada = vermelho."""
    snapshot = config_snapshot()
    assert "Settings" in snapshot and "BackendCfg" in snapshot
    assert len(snapshot["Settings"]) > 50, "snapshot do Settings pequeno demais — suspeito"
    check("config-keys.json", snapshot)


# ------------------------------------------------------------------- config viva (.yaml)
def test_live_deploy_config_shape_is_pinned():
    """Caminhos de chave da config VIVA: um leaf novo no YAML aparece aqui de proposito."""
    check("config-live-keys.json", live_config_keys())


# ------------------------------------------------------- /stats e /metrics (ao vivo)
async def test_stats_key_tree_is_pinned(env):
    """Arvore de nomes do `/stats` de um pool real (1 backend falso, sem trafego)."""
    proxy = await env([Fake("a")], [{}])
    async with proxy.http.get(proxy.url + "/stats") as response:
        assert response.status == 200, await response.text()
        body = await response.json()
    assert "health" in body and "a" in body["health"]
    check("stats-tree.json", stats_tree(body))


async def test_metrics_name_set_is_pinned(env):
    """Conjunto de nomes do `/metrics` (`pool_*` incluido): dashboard quebra se sumir."""
    proxy = await env([Fake("a")], [{}])
    async with proxy.http.get(proxy.url + "/metrics") as response:
        assert response.status == 200, await response.text()
        text = await response.text()
    names = metrics_names(text)
    assert any(name.startswith("pool_") for name in names)
    check("metrics-names.json", names)


# ------------------------------------------- config viva + /stats + /metrics (staging)
@pytest.fixture(scope="module")
def live_app():
    """`App` montado com a config viva do deploy: sem rede, sem engine, sem loop de saude."""
    from pool_proxy import config as cfgmod
    from pool_proxy.app import App

    return App(cfgmod.load(str(LIVE_CONFIG)))


def _request():
    """Request minimo para os endpoints de leitura (so `rel_url.query` e' usado)."""
    return SimpleNamespace(rel_url=SimpleNamespace(query={}))


async def test_live_config_stats_tree_is_pinned(live_app):
    """`/stats` com a config viva: os blocos que nao dependem de subsistema iniciado."""
    response = await live_app.stats_ep(_request())
    body = json.loads(response.text)
    assert body["flags"]["handoff_tier"] in (True, False)
    check("stats-tree-live.json", stats_tree(body))


async def test_live_config_metrics_names_are_pinned(live_app):
    """`/metrics` com a config viva: nomes dos contadores/gauges do pool."""
    response = await live_app.metrics_ep(_request())
    names = metrics_names(response.text)
    assert any(name.startswith("pool_") for name in names)
    check("metrics-names-live.json", names)
