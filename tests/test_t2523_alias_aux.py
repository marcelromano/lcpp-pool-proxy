"""F-421/t2523 — alias `local/aux` (35B) com fallback de produto `35b -> 27b`.

O item 4 da t2520 propoz mandar as chamadas AUXILIARES do Hermes (aprovacao "smart", curtas)
para o 35B em vez do 27B: no S-MIX o 35B tem 3 slots (2 livres no incidente) e cada auxiliar
que cai no LRU do 27B custava um park de ~280 MB e deslocava um worker.

O alias em si e' **dado de config** (`units.products.35b.models: [..., local/aux]`) — o
`_build_model_products` ja' resolvia isso desde a t2098. O que faltava era o **fallback**:
fora do S-MIX (S-AG/S-35N, onde o 35B nao esta' montado) o alias respondia 503
`setup_unavailable` e o cliente precisava repetir. F-421 adiciona
`units.products.<p>.fallback_products` e resolve UM passo na admissao, **antes** do 503:

* produto pedido fora do setup + fallback servido -> a chamada vai no fallback (log INFO,
  `pool_scheduler_product_fallbacks_total{product,fallback}`), sem trocar setup, sem mexer
  em `np`/`ctx`/sessao;
* sem fallback declarado (todo produto de hoje) -> o 503 de antes, byte a byte;
* config invalida (fallback para produto inexistente ou para si) reprova na carga.

Este arquivo tambem prova que a **config viva** nao foi ativada: a proposta (diff pronto)
esta' em `docs/proposta-auxiliar-35b.md`; quando o dono ativar, este teste muda junto.
"""
from __future__ import annotations

import pytest

from bench.harness import make_rig
from pool_proxy import config as cfgmod

BACKEND_35B = "amd-block-35b"
BACKEND_27B = "rtx3090-27b"

#: O parque do S-MIX (os dois produtos) com o alias proposto e o fallback ligado.
UNITS_S_MIX = {
    "units": {
        "enabled": True, "default_mode": "S-MIX",
        "units": {"u-hip-35b": {"arch": "hip", "vram_gib": 34.6},
                  "u-3090": {"arch": "cuda", "vram_gib": 24}},
        "products": {
            "27b": {"ctx_min": 32768, "prefer": ["u-3090"],
                    "models": ["local/pool", "qwen3.8-27b"]},
            "35b": {"ctx_min": 262144, "prefer": ["u-hip-35b"],
                    # F-421: o alias do canal auxiliar e o produto que o serve fora do S-MIX.
                    "models": ["qwen3.6-35b", "local/aux"],
                    "fallback_products": ["27b"]},
        },
        "modes": {"S-MIX": {"placements": [
            {"product": "27b", "backend": BACKEND_27B, "units": ["u-3090"],
             "model": "mi50-27b", "ctx": 32768},
            {"product": "35b", "backend": BACKEND_35B, "units": ["u-hip-35b"],
             "model": "qwen3.6-35b-mhip", "ctx": 262144},
        ]}},
        "scheduler": {"enabled": True, "rx_thermal_gate": False,
                      "vault": {"max_bytes": 1024 ** 3}},
    },
}


def _settings_so_27b(fallback: list[str] | None = None) -> dict:
    """S-AG/S-35N: so' o 27B montado (o 35B esta' declarado, nao servido)."""
    base = {**UNITS_S_MIX}
    unidades = {**base["units"], "products": {
        "27b": {**base["units"]["products"]["27b"]},
        "35b": {**base["units"]["products"]["35b"],
                "fallback_products": ["27b"] if fallback is None else fallback},
    }, "modes": {"S-AG": {"placements": [
        {"product": "27b", "backend": BACKEND_27B, "units": ["u-3090"],
         "model": "mi50-27b", "ctx": 32768},
    ]}}}
    return {"units": {**base["units"], **unidades, "default_mode": "S-AG"}}


def _chat(model: str, sid: str) -> dict:
    return {"model": model,
            "messages": [{"role": "user", "content": "aprovacao smart " + "x" * 400}]}


# ---------------------------------------------------------------------- unitario
BACKENDS = [{"name": BACKEND_27B, "url": "http://127.0.0.1:1", "np": 1},
            {"name": BACKEND_35B, "url": "http://127.0.0.1:2", "np": 1}]


def test_route_chain_le_o_fallback_da_config():
    cfg = cfgmod.from_dict({"backends": BACKENDS, "settings": UNITS_S_MIX,
                            "models": ["pool"]})
    router = __import__("pool_proxy.units", fromlist=["UnitRouter"]).UnitRouter(
        cfg.settings.units, ops=None)
    # o alias resolve no 35b e o fallback vem declarado
    assert router.route_chain("local/aux") == ("35b", ("27b",))
    assert router.fallback_products("27b") == ()
    assert router.fallback_products("inexistente") == ()
    assert router.fallback_products(None) == ()


@pytest.mark.parametrize("fallback,erro", [
    (["naoexiste"], "desconhecido"),
    (["35b"], "proprio produto"),
])
def test_config_reprova_fallback_invalido(fallback, erro):
    settings = _settings_so_27b(fallback)
    with pytest.raises(ValueError, match=erro):
        cfgmod.from_dict({"backends": BACKENDS, "settings": settings, "models": ["pool"]})


# ---------------------------------------------------------------------- caminho real
async def test_no_s_mix_o_alias_vai_para_o_35b_e_nao_usa_fallback(tmp_path):
    rig = await make_rig(tmp_path, [{"name": BACKEND_27B, "np": 1},
                                    {"name": BACKEND_35B, "np": 1}],
                         settings=UNITS_S_MIX)
    try:
        status, headers, text = await rig.request(
            "/v1/chat/completions", _chat("local/aux", "s-aux"),
            headers={"x-session-id": "s-aux"})
        assert status == 200, text
        assert headers.get("X-Pool-Backend") == BACKEND_35B
        # setup completo: o fallback nao e' consultado (contador ausente ou zero)
        metrica = await rig.metrics()
        assert ('pool_scheduler_product_fallbacks_total{product="35b",fallback="27b"} 0'
                in metrica) or ("pool_scheduler_product_fallbacks_total{product" not in metrica)
    finally:
        await rig.stop()


async def test_fora_do_s_mix_o_alias_cai_no_27b_e_conta_o_fallback(tmp_path):
    rig = await make_rig(tmp_path, [{"name": BACKEND_27B, "np": 2}],
                         settings=_settings_so_27b())
    try:
        status, headers, text = await rig.request(
            "/v1/chat/completions", _chat("local/aux", "s-aux2"),
            headers={"x-session-id": "s-aux2"})
        assert status == 200, text
        assert headers.get("X-Pool-Backend") == BACKEND_27B
        metrica = await rig.metrics()
        assert ('pool_scheduler_product_fallbacks_total{product="35b",fallback="27b"} 1'
                in metrica), metrica
        # o mesmo alias com o 35B pedido por nome tambem cai no fallback declarado
        status2, headers2, text2 = await rig.request(
            "/v1/chat/completions", _chat("qwen3.6-35b", "s-aux3"),
            headers={"x-session-id": "s-aux3"})
        assert status2 == 200, text2
        assert headers2.get("X-Pool-Backend") == BACKEND_27B
    finally:
        await rig.stop()


async def test_sem_fallback_o_503_de_setup_unavailable_continua(tmp_path):
    """Todo produto de hoje: sem `fallback_products`, a recusa e' a mesma da t2160."""
    rig = await make_rig(tmp_path, [{"name": BACKEND_27B, "np": 1}],
                         settings=_settings_so_27b(fallback=[]))
    try:
        status, headers, text = await rig.request(
            "/v1/chat/completions", _chat("local/aux", "s-aux4"),
            headers={"x-session-id": "s-aux4"})
        assert status == 503, text
        assert headers.get("X-Pool-Reason") == "setup_unavailable"
        assert "nao existe no setup ativo" in text
        assert "pool_scheduler_product_fallbacks_total" not in await rig.metrics()
    finally:
        await rig.stop()


def test_a_config_viva_nao_foi_ativada():
    """A entrega e' o CODIGO + a proposta; a config de producao fica intacta (F-421).

    O diff pronto esta' em `docs/proposta-auxiliar-35b.md`. Quando o dono decidir ativar,
    ele muda a config viva **e** este teste (a ativacao passa a ser o contrato).
    """
    viva = (__import__("pathlib").Path(__file__).resolve().parents[1]
            / "deploy" / "config-t2318-combined.yaml")
    texto = viva.read_text(encoding="utf-8")
    # 01/12: o dono autorizou ativar o ALIAS; o fallback segue desligado (e' por produto:
    # ativa-lo trocaria o modelo de todo pedido qwen3.6-35b fora do S-MIX).
    assert "local/aux" in texto
    assert "fallback_products" not in texto.replace("SEM fallback_products", "")
    cfg = cfgmod.load(str(viva))                  # continua carregando com o parser estrito
    assert not any(p.fallback_products for p in cfg.settings.units.products.values())
    assert "local/aux" in cfg.settings.units.products["35b"].models
