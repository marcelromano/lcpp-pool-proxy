"""t2405/F-055 -- identificador de layout do estado serializado (blob x engine).

O rebase da t2391 mudou os bytes de `llama_state_seq_*` sem mudar `state_version`/`kv_layout`:
o `select()` do pool autorizava uma restore que o engine recusava (`mismatched layer count`) e o
turno caia num cold prefill silencioso. Aqui:

* unidade: `check_layout()`/`select()`/`namespace()` com blob compativel, incompativel e legado;
  veredito do scheduler com motivo `state_layout_mismatch`; `_contract_core` comparando o BASE;
* bancada (engine de slot-ops real da casa): `restore_into()` recusa ANTES do POST ao engine,
  grava o motivo em `X-Pool-Reason` e no contador `pool_state_layout_refusals_total`.
"""
import json
from types import SimpleNamespace

import pytest

from test_contention import MESSAGES, NEXT, prepared, release
from test_handoff import setup_pair, SlotEngine
from test_state_contract import V4  # `FakeEngine.wire_contract` publica o contrato (t2409)
from pool_proxy import state_contract as sc
from pool_proxy.obs.metrics import Metrics
from pool_proxy.scheduler import EndpointFacts, check_v4_compatibility, ProductContract
from pool_proxy.units import UnitRouter

L_A = "ss-aaaaaaaaaaaaaaaa"
L_B = "ss-bbbbbbbbbbbbbbbb"


def contract(layout="", *, base="upstream-v1.0.0-rotation", version=4):
    """Contrato como o engine publica: `state_layout` explicito E sufixo no `kv_layout`."""
    kv = base + ("+" + layout if layout else "")
    out = {"contract": "mainline-v1.0.0+fork-build", "family": "mainline-v1.0.0+fork",
           "state_version": version, "read_versions": [version], "write_versions": [version],
           "kv_layout": kv}
    if layout:
        out["state_layout"] = layout
    return out


# ---------------------------------------------------------------- unidade ----


def test_layout_of_le_explicito_e_o_sufixo_do_kv_layout():
    assert sc.layout_of(contract(L_A)) == L_A
    # engine antigo: sem campo explicito, mas com o sufixo (o pool antigo ja gravava o kv_layout)
    suffix_only = {"kv_layout": "upstream-v1.0.0-rotation+" + L_A}
    assert sc.layout_of(suffix_only) == L_A
    assert sc.layout_of({"kv_layout": "upstream-v1.0.0-rotation"}) == ""
    assert sc.layout_of(None) == "" and sc.layout_of({}) == ""
    assert sc.base_layout("upstream-v1.0.0-rotation+" + L_A) == "upstream-v1.0.0-rotation"


@pytest.mark.parametrize("blob,engine,allow_legacy,ok,reason", [
    (contract(L_A), contract(L_A), False, True, ""),
    (contract(L_A), contract(L_B), False, False, "state_layout_mismatch"),
    # blob legado (sem id) contra engine que publica id: refusa por default, tenta com a flag
    (contract(""), contract(L_A), False, False, "state_layout_unknown"),
    (contract(""), contract(L_A), True, True, ""),
    (V4, contract(L_A), False, False, "state_layout_unknown"),
    # t2597: o sentido espelhado NAO e' "nada a comparar". Blob com tag contra engine que
    # declara o envelope v4 sem discriminante e' cold miss (o endpoint lacrado limpa o slot
    # antes de o leitor nativo recusar). `allow_legacy` so' abre o rollout do sentido
    # "blob sem id x engine com id"; nunca este.
    (contract(L_A), contract(""), False, False, "state_layout_mismatch"),
    (contract(L_A), contract(""), True, False, "state_layout_mismatch"),
    (contract(""), contract(""), False, True, ""),
])
def test_check_layout(blob, engine, allow_legacy, ok, reason):
    assert sc.check_layout(blob, engine, allow_legacy=allow_legacy) == (ok, reason)


def test_select_recusa_layout_diferente_mesmo_com_mesmo_base_e_versao():
    src, dst = contract(L_A), contract(L_B)
    assert sc.select(src, dst) is None
    assert sc.select(contract(L_A), contract(L_A)) == 4
    # blob legado x engine com id: nao da para provar -> nao seleciona
    assert sc.select(contract(""), contract(L_A)) is None
    # os dois legados seguem compativeis (nenhuma regressao para engine antiga)
    assert sc.select(contract(""), contract("")) == 4
    # base diferente continua incompativel (o sufixo nao mascara o layout base)
    assert sc.select(contract(L_A), contract(L_A, base="outro-layout")) is None


def test_normalize_aceita_e_valida_o_campo_novo():
    with pytest.raises(sc.StateContractError):
        sc.normalize({**V4, "state_layout": 3})
    out = sc.normalize({**V4, "state_layout": L_A, "state_layout_descriptor": "container=5"})
    assert out["state_layout"] == L_A and out["state_layout_descriptor"] == "container=5"
    assert sc.normalize(V4)["state_layout"] == ""


def test_namespace_legado_nao_muda_com_o_campo_novo():
    assert sc.namespace(None) == "v2"
    assert sc.namespace(sc.LEGACY) == "v2"
    ns_a, ns_b = sc.namespace(contract(L_A)), sc.namespace(contract(L_B))
    assert ns_a != ns_b          # layouts diferentes nao compartilham cofre


def test_veredito_do_scheduler_tem_motivo_proprio():
    def facts(layout):
        return EndpointFacts(model_path="/models/27b.gguf", gguf_sha256="abc" * 8,
                             state_contract=contract(layout), ctx_slot=131072,
                             cache_type_k="q8_0", cache_type_v="q4_0", engine_epoch="e")

    pc = ProductContract(product="27b")
    assert check_v4_compatibility(pc, facts(L_A), facts(L_A), 1000).reason == "ok"
    verdict = check_v4_compatibility(pc, facts(L_A), facts(L_B), 1000)
    assert verdict.compatible is False
    assert verdict.reason == "state_layout_mismatch"
    assert L_A in verdict.pending_detail and L_B in verdict.pending_detail


def test_contract_core_do_handoff_compara_o_base_nao_o_sufixo():
    core = UnitRouter._contract_core(contract(L_A))
    assert core["kv_layout"] == "upstream-v1.0.0-rotation"
    assert core == UnitRouter._contract_core(contract(L_B))


def test_metrica_de_recusa_de_layout():
    m = Metrics()
    m.state_layout_refusal("3090", "state_layout_mismatch")
    m.state_layout_refusal("3090", "state_layout_mismatch")
    m.state_layout_refusal("backend-e", "state_layout_unknown")
    text = m.render({})
    assert 'pool_state_layout_refusals_total{backend="3090",reason="state_layout_mismatch"} 2' in text
    assert 'pool_state_layout_refusals_total{backend="backend-e",reason="state_layout_unknown"} 1' in text
    payload = m.counters_payload()
    assert ["3090", "state_layout_mismatch", 2] in payload["state_layout_refusals"]
    n = Metrics()
    n.restore_counters(payload)
    assert n.state_layout_refusals[("3090", "state_layout_mismatch")] == 2


# ---------------------------------------------------------------- bancada ----

async def _prepared_with_layouts(request, tmp_path, source, target, *, legacy_refuse=True):
    p, a, b, src = await prepared(request, tmp_path)
    p.app.cfg.settings.state_layout_legacy_refuse = legacy_refuse
    p.app.cfg.settings.contention_handoff = False
    # o contrato anunciado pelos engines e' lido a cada discovery: o blob ja foi salvo
    # com o contrato da origem, entao trocar aqui simula a troca de build do engine
    a.wire_contract = source
    b.wire_contract = target
    return p, a, b, src


async def test_restore_recusa_antes_de_tentar_e_declara_o_motivo(setup_pair, tmp_path):
    p, a, b, src = await _prepared_with_layouts(setup_pair, tmp_path, contract(L_A), contract(L_B))
    try:
        entry = next(iter(p.app.sessions.entries.values()))
        entry["state_contract"] = contract(L_A)      # blob gravado pelo build A
        refusal = {}
        # blob gravado pelo build A, engine do destino no build B
        assert await p.app.sessions.restore_into(p.app.pool.states["backend-e"], entry, 0,
                                                refusal=refusal) is False
        assert refusal["restore_refused"] == "state_layout_mismatch"
        assert not [e for e in b.events if e[0] == "restore"]   # recusou ANTES do POST
        assert p.app.metrics.state_layout_refusals[("backend-e", "state_layout_mismatch")] == 1

        # engine com o MESMO layout: o POST de restore sai (o limiar de tokens do fake e' outro)
        a.wire_contract = contract(L_A)
        before = len([e for e in a.events if e[0] == "restore"])
        await p.app.sessions.restore_into(p.app.pool.states["3090"], entry, 0)
        assert len([e for e in a.events if e[0] == "restore"]) == before + 1
    finally:
        release(p, src)


async def test_blob_legado_politica_declarada(setup_pair, tmp_path):
    # blob legado (sem id) contra engine que publica id: default refusa, flag deixa tentar
    p, a, b, src = await _prepared_with_layouts(setup_pair, tmp_path, contract(L_A), contract(L_B))
    try:
        entry = next(iter(p.app.sessions.entries.values()))
        entry["state_contract"] = V4                 # blob anterior ao identificador
        refusal = {}
        sess = p.app.sessions
        print("DBG discard", sess._discard_missing(entry), entry["file"],
              (a.directory / entry["file"]).exists(), entry.get("fmt"),
              sess._identity(p.app.pool.states["3090"], entry.get("model_alias", "")))
        assert await p.app.sessions.restore_into(p.app.pool.states["3090"], entry, 0,
                                                refusal=refusal) is False
        assert refusal["restore_refused"] == "state_layout_unknown"
        assert p.app.metrics.state_layout_refusals[("3090", "state_layout_unknown")] == 1

        p.app.cfg.settings.state_layout_legacy_refuse = False
        before = len([e for e in a.events if e[0] == "restore"])
        await p.app.sessions.restore_into(p.app.pool.states["3090"], entry, 0)
        assert len([e for e in a.events if e[0] == "restore"]) == before + 1
    finally:
        release(p, src)


async def test_cold_prefill_declarado_no_x_pool_reason(setup_pair, tmp_path):
    """Turno low servido em cold prefill porque a restore foi recusada: o header diz o motivo."""
    p, a, b, src = await _prepared_with_layouts(setup_pair, tmp_path, contract(L_A), contract(L_A))
    try:
        await p.app.contention.postsaves.drain()
        # nada de save depois do ponto de corte: o blob tem de continuar sendo o do build A
        p.app.cfg.settings.low_session_save_from = []
        p.app.cfg.settings.low_session_save_every_tokens = 0
        p.app.pool.states["3090"].slot_dirty.clear()
        entry = next(iter(p.app.sessions.entries.values()))
        entry["state_contract"] = contract(L_A)
        release(p, src)
        # engine "novo": KV vazio (probe sem reuso) + layout de estado diferente do blob
        a.tokens, a.prefilled = [], []
        p.app.pool.states["3090"].slot_sid.clear()
        a.wire_contract = contract(L_B)
        status, backend, reason, _ = await p.chat(NEXT, headers={"x-pool-priority": "low"})
        assert status == 200
        assert backend == "3090"
        assert "state_layout_mismatch" in (reason or ""), reason
        assert p.app.metrics.state_layout_refusals[("3090", "state_layout_mismatch")] >= 1
    finally:
        release(p, src)
