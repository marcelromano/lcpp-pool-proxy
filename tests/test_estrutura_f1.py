"""Estrutura da fatia F1/F3/F5 (t1937) — guarda de regressao barata.

Nao testa comportamento (isso e a suite inteira): fixa **onde as coisas moram** depois
da extracao do DESENHO, para que a fatia nao volte a concentrar tudo em `app.py` nem a
reintroduzir o codigo morto removido.

* F1: `hooks.HandoffPlanner`/`NullHandoff` e os 9 metodos sem chamador nao voltam;
* F3: `pool_proxy/config/` = `schema.py` (dataclasses) + `validate.py` (validacao), com
  o `__init__` reexportando o ponto de import historico;
* F5: `build()` e os endpoints/middlewares vem de `pool_proxy/http/`, e a tabela de
  rotas e a mesma (superficie externa do DESENHO §5).

F-412/t2519#2: o arquivo nao e' mais `PLUGIN_POSIX_ONLY` inteiro no Windows. Cada caso
declara o que precisa (`importorskip("fcntl")` so' no caso que importa o `kvtiers`), entao
os outros tres rodam nas duas plataformas — era isso que deixava a contagem do `Settings`
e a tabela de rotas apodrecerem sem ninguem ver.

Os dois numeros magicos que apodreceram (106 campos, 14 rotas escritas a mao) sairam: a
contagem do `Settings` vem do snapshot de contrato (`tests/fixtures/contract/
config-keys.json`, que o `test_contract_surface.py` obriga a regerar) e a tabela de rotas
vem de `routes.json`. Chave ou rota nova passa a doer num lugar so'.
"""
import dataclasses
import json
import os
from pathlib import Path

import pytest

from conftest import Fake, make_cfg
from pool_proxy import config as cfgmod
from pool_proxy.app import App

CONTRATO = Path(os.path.dirname(__file__)) / "fixtures" / "contract"


def _contrato(nome: str):
    return json.loads((CONTRATO / nome).read_text(encoding="utf-8"))


def _app():
    fake = Fake("a")
    fake.url = "http://127.0.0.1:1"
    return App(make_cfg([{"name": "a", "url": fake.url, "engine_id": "e", "engine_owner": "p"}]))


def test_f1_codigo_morto_removido():
    pytest.importorskip("fcntl")      # kvtiers/kvtier_prefetch sao POSIX (Linux/CI)
    from pool_proxy import hooks, kvprivacy, kvtier_prefetch, kvtiers, modes, testjobs
    assert not hasattr(hooks, "HandoffPlanner") and not hasattr(hooks, "NullHandoff")
    assert hasattr(hooks, "NullSlotProbe") and hasattr(hooks, "SlotProbe")
    # 9 metodos sem chamador (MAPA §6); nenhum volta como no-op
    assert not hasattr(kvprivacy.KVPrivacy, "mark_slot")
    assert not hasattr(kvprivacy.KVPrivacy, "get_created_at")
    assert not hasattr(kvtier_prefetch.PrefetchJob, "cancel_now")
    assert not hasattr(kvtiers.TierStore, "pending_reclaim")
    assert not hasattr(kvtiers.TierStore, "release_prefetch")
    assert not hasattr(kvtiers.TierStore, "record_stats")   # record_stats_locked fica
    assert hasattr(kvtiers.TierStore, "record_stats_locked")
    assert not hasattr(kvtiers.TierStore, "mark_private")
    assert not hasattr(modes.ModeManager, "models_now")
    assert not hasattr(testjobs.BoardSignals, "slots_used")
    # o App nao tem mais o gancho `handoff` (era no-op); o handoff real e o ColdHandoff
    app = _app()
    assert not hasattr(app, "handoff") and app.cold_handoff is not None


def test_f3_config_e_pacote_schema_mais_validate():
    import pool_proxy.config as pacote
    from pool_proxy.config import schema, validate

    assert pacote.__file__.endswith("config/__init__.py") or pacote.__file__.endswith(r"config\__init__.py")
    # dados no schema, validacao no validate
    assert dataclasses.is_dataclass(schema.Settings)
    for nome in ("BackendCfg", "Config", "Handoff35", "ModePolicy", "Settings",
                 "TestJobsBoard", "TestJobsCfg", "TestJobsPolicy"):
        assert getattr(pacote, nome) is getattr(schema, nome)
    assert pacote.from_dict is validate.from_dict and pacote.load is validate.load
    # o numero de chaves do Settings. Era um numero magico (100 -> 106 -> ...) que apodrecia
    # a cada lote no schema: agora vem do **snapshot de contrato**, que a suite ja' obriga a
    # regerar quando o schema muda (`tests/test_contract_surface.py`) e que carrega tipo e
    # default de cada chave. Assim o arame farpado continua existindo (chave nova obriga a
    # regerar o snapshot, que e' onde o doc e o deploy tambem se apoiam) sem um segundo
    # numero para alguem lembrar de atualizar.
    assert len(dataclasses.fields(pacote.Settings)) == len(_contrato("config-keys.json")["Settings"])
    # o `__init__` nao define regra propria: so reexporta
    with open(pacote.__file__, encoding="utf-8") as f:
        corpo = f.read()
    for proibido in ("def _build", "def _backend(", "def from_dict", "def load("):
        assert proibido not in corpo


def test_f3_config_viva_parseia_e_chave_desconhecida_reprova():
    import os
    yaml = os.path.join(os.path.dirname(__file__), "..", "deploy", "config-handoff-router.yaml")
    cfg = cfgmod.load(yaml)
    assert [b.name for b in cfg.backends] == ["rtx3090-27b", "mi50-router"]
    with pytest.raises(ValueError):
        cfgmod.from_dict({"backends": [{"name": "a", "url": "http://x", "inexistente": 1}]})
    with pytest.raises(ValueError):
        cfgmod.from_dict({"backends": [{"name": "a", "url": "http://x"}],
                          "settings": {"inexistente": 1}})


def test_f5_rotas_e_endpoints_vem_do_pacote_http():
    from pool_proxy.http import endpoints as ep, routes as rt

    app = _app()
    assert isinstance(app, rt.RoutesMixin) and isinstance(app, ep.EndpointsMixin)
    # os metodos nao existem mais em app.py: sao dos mixins
    for nome in ("build", "_request_metrics", "_client_auth", "health", "models",
                 "stats_ep", "metrics_ep"):
        assert getattr(App, nome) is getattr(rt.RoutesMixin if nome == "build" else ep.EndpointsMixin, nome)
    rotas = {(r.method, r.resource.canonical) for r in app.build().router.routes()}
    rotas -= {(m, p) for m, p in rotas if m == "HEAD"}      # aiohttp adiciona HEAD nas GET
    # F-412/t2519#2: a tabela escrita a mao apodreceu (faltavam as rotas do STT, t2428).
    # O snapshot de contrato e' o mesmo que o painel/deploy leem: rota nova/removida/movida
    # reprova no `test_contract_surface.py` e aqui — as duas guardas leem a MESMA fonte.
    assert rotas == {(linha.split(" ", 1)[0], linha.split(" ", 1)[1])
                     for linha in _contrato("routes.json")}
