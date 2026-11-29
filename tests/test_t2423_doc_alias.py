"""t2423/F-095 — alias `inkling-2-mini-doc`: documento longo no MESMO engine com draft n_max=1.

O que este modulo prova (tudo em CPU: sem GPU, sem ssh, sem deploy):

1. **config**: a config do pool (a viva do control-host, `deploy/config-t2318-combined.yaml`) declara o
   alias nos QUATRO lugares que o roteamento exige — `models` da fachada, `models` do backend
   `rtx3090-inkling`, `model_aliases` do backend (nome do cliente -> modelo real da engine) e
   `settings.units.products.inkling.models` (sem isso o pedido do alias cairia no produto default
   e nunca acordaria o setup sob demanda S-INK) — e o default de corpo em
   `settings.model_body_defaults`.
2. **injeção**: um pedido com `model: inkling-2-mini-doc` chega na engine com
   `speculative.n_max: 1` no corpo (chave LITERAL com ponto, como o schema do fork le) e com o
   MESMO binário/preset do `inkling-2-mini`; um pedido com `model: inkling-2-mini` **não** ganha
   o campo.
3. **o cliente vence** (mesma semantica do `extra_body` do render do :4000, t1524): se o cliente
   já mandou o campo, ele é preservado.
4. **fail-closed na validação**: alias que a fachada não conhece e valor não-escalar reprovam a
   config (um default que nunca chega na engine seria silenciosamente inerte).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from pool_proxy import config as cfgmod

from conftest import Fake

ROOT = Path(__file__).resolve().parents[3]
COMBINED = ROOT / "containers" / "pool-proxy" / "deploy" / "config-t2318-combined.yaml"

ALIAS = "inkling-2-mini-doc"
BASE = "inkling-2-mini"
U = [{"role": "user", "content": "resuma o documento"}]


def test_config_declara_o_alias_em_todos_os_pontos_do_roteamento():
    cfg = cfgmod.load(str(COMBINED))
    assert ALIAS in cfg.models
    backend = next(b for b in cfg.backends if b.name == "rtx3090-inkling")
    assert ALIAS in backend.models
    assert backend.model_aliases[ALIAS] == BASE
    # mesmo engine, mesmo preset: o alias NAO e' um backend novo
    assert backend.url == "http://rtx3090-host:8001"
    assert cfg.settings.units.products["inkling"].models == [BASE, ALIAS]
    assert cfg.settings.model_body_defaults == {ALIAS: {"speculative.n_max": 1}}


def test_alias_e_o_mesmo_produto_do_inkling():
    """O produto decide o setup sob demanda (S-INK): o alias tem de cair no MESMO produto."""
    cfg = cfgmod.load(str(COMBINED))
    from pool_proxy.units import UnitRouter
    from test_t2098_units import FakePark

    units = UnitRouter(cfg.settings.units, FakePark())
    assert units.product_of(ALIAS) == units.product_of(BASE) == "inkling"


def test_validacao_recusa_alias_que_a_fachada_nao_serve():
    raw = {
        "models": ["local/pool"],
        "backends": [{"name": "b", "url": "http://127.0.0.1:9", "models": ["local/pool"]}],
        "settings": {"model_body_defaults": {"fantasma": {"speculative.n_max": 1}}},
    }
    with pytest.raises(ValueError, match="model_body_defaults"):
        cfgmod.from_dict(raw)


def test_validacao_recusa_valor_nao_escalar():
    raw = {
        "models": ["m"],
        "backends": [{"name": "b", "url": "http://127.0.0.1:9", "models": ["m"]}],
        "settings": {"model_body_defaults": {"m": {"speculative": {"n_max": 1}}}},
    }
    with pytest.raises(ValueError, match="valor escalar"):
        cfgmod.from_dict(raw)


def test_validacao_aceita_o_caso_vivo():
    raw = {
        "models": ["m", "m-doc"],
        "backends": [{"name": "b", "url": "http://127.0.0.1:9", "models": ["m", "m-doc"],
                      "model_aliases": {"m-doc": "m"}}],
        "settings": {"model_body_defaults": {"m-doc": {"speculative.n_max": 1}}},
    }
    cfg = cfgmod.from_dict(raw)
    assert cfg.settings.model_body_defaults == {"m-doc": {"speculative.n_max": 1}}


async def test_injecao_do_nmax_no_corpo_do_alias(env):
    fake = Fake("ink")
    p = await env([fake], [{"models": [BASE, ALIAS], "model_aliases": {ALIAS: BASE},
                            "engine_id": "inkling", "engine_owner": "pool-proxy"}],
                  models=[BASE, ALIAS],
                  model_body_defaults={ALIAS: {"speculative.n_max": 1}})
    st, backend, _, _ = await p.chat(U, body={"model": ALIAS})
    assert (st, backend) == (200, "ink")
    body = fake.requests[-1]["body"]
    assert body["speculative.n_max"] == 1, body
    assert "speculative" not in body          # chave LITERAL: o schema do fork le o ponto
    # o MESMO pedido pelo nome de producao nao leva o campo
    await p.chat(U, body={"model": BASE})
    assert "speculative.n_max" not in fake.requests[-1]["body"]


async def test_cliente_vence_o_default_do_alias(env):
    fake = Fake("ink")
    p = await env([fake], [{"models": [BASE, ALIAS], "engine_id": "inkling",
                            "engine_owner": "pool-proxy"}],
                  models=[BASE, ALIAS],
                  model_body_defaults={ALIAS: {"speculative.n_max": 1}})
    await p.chat(U, body={"model": ALIAS, "speculative.n_max": 3})
    assert fake.requests[-1]["body"]["speculative.n_max"] == 3


async def test_alias_nao_atravessa_para_outro_modelo(env):
    """Dois backends: so o do Inkling injeta; o outro recebe o corpo intacto."""
    ink, other = Fake("ink"), Fake("other")
    p = await env([ink, other],
                  [{"models": [BASE, ALIAS], "engine_id": "inkling", "engine_owner": "pool-proxy"},
                   {"models": ["qwen3.8-27b"], "engine_id": "e27", "engine_owner": "pool-proxy"}],
                  models=[BASE, ALIAS, "qwen3.8-27b"],
                  model_body_defaults={ALIAS: {"speculative.n_max": 1}})
    _, backend, _, _ = await p.chat(U, body={"model": "qwen3.8-27b"})
    assert backend == "other"
    assert "speculative.n_max" not in other.requests[-1]["body"]
