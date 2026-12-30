"""t2415 -- `state_versions_aceitos`: o pool aceita o `state_version 5` do fork do 27B.

O pacote do F-082 publica `state_version 5` (cabecalho do blob com o identificador de layout da
t2405) e o pool exigia, na config, `handoff.state_version: 4` -- toda restore era recusada
("contrato ... fora do v4") e cada turno frio caia em cold prefill. Aqui:

* unidade: `check_version()` (blob x engine, com motivo explicito), `accepted_versions()` (lista
  da config; vazia = a versao nativa) e `contract_accepted()` (familia/layout base/versao);
* config: `state_versions_aceitos` no `units.handoff` e no `per_product`, com validacao;
* router de unidade: v4 x v4 e v5 x v5 aprovam com a mesma config; v5 com a config antiga e
  recusado com motivo que diz o que esta aceito;
* bancada (engine de slot-ops real da casa): **blob v4 x engine v5 recusado ANTES do POST**, com
  o motivo no envelope (`X-Pool-Reason`), e o par de handoff recusado com `HandoffVersionMismatch`;
* scheduler: `check_v4_compatibility` aceitando a lista e recusando fora dela com motivo.
"""
from types import SimpleNamespace

import pytest

from test_contention import release
from test_handoff import setup_pair  # noqa: F401  (fixture do par de handoff)
from test_state_contract import V4  # contrato v4 como o engine publica
from test_t2098_units import (base_backends, config as units_config, handoff_park, park,
                              router, units_block)  # noqa: F401  (fixture `park`)
from pool_proxy import config as cfgmod
from pool_proxy import state_contract as sc
from pool_proxy.handoff import ColdHandoff, HandoffVersionMismatch
from pool_proxy.scheduler import EndpointFacts, ProductContract, check_v4_compatibility
from pool_proxy.units import HandoffRejected, UnitRouter

L_A = "ss-fcdd9ddea1f50f99"


def contract(version=4, layout=L_A, *, base="upstream-v1.0.0-rotation"):
    """Contrato como o engine publica (v5 ja traz o identificador de layout)."""
    kv = base + ("+" + layout if layout else "")
    out = {"contract": "mainline-v1.0.0+fork-build", "family": "mainline-v1.0.0+fork",
           "state_version": version, "read_versions": [version], "write_versions": [version],
           "kv_layout": kv}
    if layout:
        out["state_layout"] = layout
    return out


# ---------------------------------------------------------------- unidade ----


@pytest.mark.parametrize("blob,engine,ok,reason", [
    (contract(4, L_A), contract(4, L_A), True, ""),
    (contract(5, L_A), contract(5, L_A), True, ""),
    (contract(4), contract(5), False, "state_version_mismatch(blob=4,engine=5)"),
    (contract(5), contract(4), False, "state_version_mismatch(blob=5,engine=4)"),
    # sem versao declarada de um dos lados: nada a comparar (comportamento anterior)
    ({"family": "mainline-v1.0.0+fork"}, contract(5), True, ""),
    (contract(5), None, True, ""),
    (None, None, True, ""),
])
def test_check_version(blob, engine, ok, reason):
    assert sc.check_version(blob, engine) == (ok, reason)
    # o motivo viaja em header: sem espacos
    assert " " not in reason


def test_version_of_so_aceita_int():
    assert sc.version_of(contract(5)) == 5
    assert sc.version_of({"state_version": "5"}) is None
    assert sc.version_of({}) is None and sc.version_of(None) is None


def test_accepted_versions_lista_ou_nativa():
    so_v4 = SimpleNamespace(state_version=4)
    lista = SimpleNamespace(state_version=4, state_versions_aceitos=[4, 5])
    assert sc.accepted_versions(so_v4) == (4,)
    assert sc.accepted_versions(lista) == (4, 5)
    assert sc.accepted_versions(SimpleNamespace(state_version=4, state_versions_aceitos=[])) == (4,)
    # dedup/ordem preservada e lixo descartado
    assert sc.accepted_versions(
        SimpleNamespace(state_version=4, state_versions_aceitos=[5, 5, 0, "4", 4])) == (5, 4)
    # `per_product` tem precedencia quando declara a propria lista
    assert sc.accepted_versions(lista, product_cfg=SimpleNamespace(
        state_version=5, state_versions_aceitos=[5])) == (5,)
    # sem lista no per_product, vale a global
    assert sc.accepted_versions(lista, product_cfg=SimpleNamespace(
        state_version=4, state_versions_aceitos=[])) == (4, 5)


def test_contract_accepted_usa_familia_layout_base_e_versao():
    req = UnitRouter._contract_core(contract(4))
    assert sc.contract_accepted(req, UnitRouter._contract_core(contract(4)), (4,)) is True
    assert sc.contract_accepted(req, UnitRouter._contract_core(contract(5)), (4,)) is False
    assert sc.contract_accepted(req, UnitRouter._contract_core(contract(5)), (4, 5)) is True
    # familia/layout base continuam exatos mesmo com a versao aceita
    outro = UnitRouter._contract_core(contract(5, layout=L_A, base="outro-layout"))
    assert sc.contract_accepted(req, outro, (4, 5)) is False
    v2 = {"family": "fork-v2", "kv_layout": "fork-v2", "state_version": 2,
          "read_versions": [2], "write_versions": [2]}
    assert sc.contract_accepted(req, v2, (4, 5)) is False
    # lista vazia = igualdade exata (comportamento anterior a t2415)
    assert sc.contract_accepted(req, UnitRouter._contract_core(contract(5)), ()) is False


def test_select_continua_recusando_blob_v4_contra_engine_v5():
    """A lista da config aceita as duas engines na frota; o BLOB continua preso ao engine."""
    assert sc.select(contract(5), contract(5)) == 5
    assert sc.select(contract(4), contract(5)) is None      # v4 nao le/escreve v5
    assert sc.select(contract(5), contract(4)) is None


# ----------------------------------------------------------------- config ----


def test_config_aceita_a_lista_e_valida():
    raw = units_block()
    raw["handoff"] = {**raw["handoff"], "state_versions_aceitos": [4, 5],
                      "per_product": {"27b": {"state_versions_aceitos": [4, 5],
                                              "cache_type_k": "q8_0", "cache_type_v": "q4_0"}}}
    cfg = cfgmod.from_dict({"backends": base_backends(),
                            "settings": {"units": raw}})
    assert cfg.settings.units.handoff.state_versions_aceitos == [4, 5]
    assert cfg.settings.units.handoff.per_product["27b"].state_versions_aceitos == [4, 5]
    # default: lista vazia = so `state_version` (config viva nao precisa mudar)
    base = units_config()
    assert base.settings.units.handoff.state_versions_aceitos == []


@pytest.mark.parametrize("valor", ["4", [0], ["4"], [4, None], [4.5], True])
def test_config_reprova_lista_invalida(valor):
    raw = units_block()
    raw["handoff"] = {**raw["handoff"], "state_versions_aceitos": valor}
    with pytest.raises(ValueError):
        cfgmod.from_dict({"backends": base_backends(),
                          "settings": {"units": raw}})


# ---------------------------------------------------- router de unidade ----


def hcfg(**handoff):
    """Config do parque com o bloco `units.handoff` estendido (os testes acima fixam o resto)."""
    return units_config(units_block(handoff=handoff))


async def test_handoff_v5_entre_unidades_aprova_com_a_lista(park):
    """27B v5 nas duas pontas: aprovado se a config declara a versao (ou a lista)."""
    handoff_park(park, contract=contract(5))
    v5_cfg = hcfg(state_versions_aceitos=[5])
    r = await router(park, v5_cfg)
    plan = await r.plan_handoff("27b", 9000)
    assert plan.contract["state_version"] == 5
    assert await r.execute_handoff(plan) is True

    # lista de transicao: v5 e v4 convivem (o BLOB continua tendo de bater com o engine)
    transicao = hcfg(state_versions_aceitos=[4, 5])
    r = await router(park, transicao)
    assert (await r.plan_handoff("27b", 9000)).contract["state_version"] == 5


async def test_handoff_v4_continua_aprovado_com_a_mesma_config(park):
    handoff_park(park)
    r = await router(park, hcfg(state_versions_aceitos=[4, 5]))
    plan = await r.plan_handoff("27b", 9000)
    assert plan.contract["state_version"] == 4


async def test_handoff_v5_recusado_com_motivo_na_config_antiga(park):
    handoff_park(park, contract=contract(5))
    r = await router(park, units_config())          # config de hoje: so v4
    with pytest.raises(HandoffRejected, match="fora do (v4|aceito)"):
        await r.plan_handoff("27b", 9000)

    # lista declarada que nao inclui a versao das pontas: motivo diz o que esta aceito
    r = await router(park, hcfg(state_versions_aceitos=[4]))
    with pytest.raises(HandoffRejected, match="aceitos v4"):
        await r.plan_handoff("27b", 9000)


async def test_per_product_tem_precedencia_no_handoff(park):
    handoff_park(park, contract=contract(5))
    cfg = hcfg(state_versions_aceitos=[4],
               per_product={"27b": {"state_versions_aceitos": [4, 5]}})
    r = await router(park, cfg)
    assert (await r.plan_handoff("27b", 9000)).contract["state_version"] == 5


# ---------------------------------------------------------------- scheduler --


def facts27(version, layout=L_A):
    return EndpointFacts(model_path="/models/27b.gguf", gguf_sha256="abc" * 8,
                         state_contract=contract(version, layout), ctx_slot=131072,
                         cache_type_k="q8_0", cache_type_v="q4_0", engine_epoch="e")


def test_veredito_do_scheduler_com_lista_de_versoes():
    antigo = ProductContract(product="27b")                     # so v4
    assert check_v4_compatibility(antigo, facts27(4), facts27(4), 1000).reason == "ok"
    verdict = check_v4_compatibility(antigo, facts27(5), facts27(5), 1000)
    assert verdict.compatible is False
    assert verdict.reason == "source_fork_state_version_v5"
    assert "aceitos v4" in verdict.pending_detail

    novo = ProductContract(product="27b", state_versions_aceitos=(4, 5))
    assert novo.versions() == (4, 5)
    assert check_v4_compatibility(novo, facts27(5), facts27(5), 1000).reason == "ok"
    # v4 x v5 nao e um par: o cofre de um nao serve no outro
    assert check_v4_compatibility(novo, facts27(4), facts27(5), 1000).reason != "ok"
    # v2 continua recusado com o detalhe historico (G4a/G4b)
    v2 = {"contract": "legacy-v2", "family": "fork-v2", "kv_layout": "fork-v2",
          "state_version": 2, "read_versions": [2], "write_versions": [2]}
    v2f = EndpointFacts(model_path="/models/27b.gguf", gguf_sha256="abc" * 8,
                        state_contract=v2, ctx_slot=131072, cache_type_k="q8_0",
                        cache_type_v="q4_0", engine_epoch="e")
    verdict = check_v4_compatibility(novo, v2f, facts27(5), 1000)
    assert verdict.reason == "source_fork_state_version_v2"
    assert "router" in verdict.pending_detail


def test_product_contract_versions_default():
    assert ProductContract(product="27b").versions() == (4,)
    assert ProductContract(product="27b", state_version=5).accepts(5) is True
    assert ProductContract(product="27b").accepts(None) is False


def test_contract_for_leva_a_lista_pela_config():
    from pool_proxy import scheduler as sch
    raw = units_block()
    raw["handoff"] = {**raw["handoff"], "state_versions_aceitos": [4, 5],
                      "per_product": {"27b": {"state_versions_aceitos": [5],
                                              "cache_type_k": "q8_0", "cache_type_v": "q4_0"}}}
    cfg = cfgmod.from_dict({"backends": base_backends(),
                            "settings": {"units": raw}})
    sched = SimpleNamespace(units_cfg=cfg.settings.units,
                            cfg=SimpleNamespace(allow_cold_fallback=True))
    c27 = sch.GlobalScheduler.contract_for(sched, "27b")
    c35 = sch.GlobalScheduler.contract_for(sched, "35b")
    assert c27.versions() == (5,) and c35.versions() == (4, 5)


# ------------------------------------------------------------------ bancada --


async def _prepared_versions(request, tmp_path, source, target):
    from test_contention import prepared as prepared_pair
    p, a, b, src = await prepared_pair(request, tmp_path)
    p.app.cfg.settings.contention_handoff = False
    a.wire_contract = source
    b.wire_contract = target
    return p, a, b, src


async def test_restore_recusa_blob_v4_em_engine_v5_com_motivo(setup_pair, tmp_path):
    """O caso que a config antiga deixava passar: blob v4 x engine v5, recusa ANTES do POST."""
    p, a, b, src = await _prepared_versions(setup_pair, tmp_path, contract(4), contract(5))
    try:
        entry = next(iter(p.app.sessions.entries.values()))
        entry["state_contract"] = contract(4)        # blob gravado pelo build v4
        refusal = {}
        assert await p.app.sessions.restore_into(p.app.pool.states["backend-e"], entry, 0,
                                                 refusal=refusal) is False
        assert refusal["restore_refused"] == "state_version_mismatch(blob=4,engine=5)"
        assert not [e for e in b.events if e[0] == "restore"]   # recusou ANTES do POST
        assert p.app.metrics.state_layout_refusals[("backend-e", "state_version_mismatch")] == 1

        # blob v5 no engine v5: o POST de restore sai
        entry5 = dict(entry, state_contract=contract(5))
        before = len([e for e in b.events if e[0] == "restore"])
        await p.app.sessions.restore_into(p.app.pool.states["backend-e"], entry5, 0)
        assert len([e for e in b.events if e[0] == "restore"]) == before + 1
    finally:
        release(p, src)


def test_par_de_handoff_recusa_versoes_diferentes_com_motivo():
    """No `prepare()` do cold handoff a recusa e um HandoffVersionMismatch (vira X-Pool-Reason)."""
    ok_state = {"state_contract": contract(5), "engine_epoch": "e", "engine_id": "x"}
    old_state = {"state_contract": contract(4), "engine_epoch": "e", "engine_id": "x"}
    ColdHandoff._check_version(ok_state, ok_state)          # nao levanta
    with pytest.raises(HandoffVersionMismatch) as err:
        ColdHandoff._check_version(old_state, ok_state)
    assert err.value.reason == "state_version_mismatch"
    assert str(err.value) == "state_version_mismatch(blob=4,engine=5)"
