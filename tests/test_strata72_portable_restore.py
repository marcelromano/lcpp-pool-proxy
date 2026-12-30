"""strata-hetero-dev#72: contrato STRSESS v3 portavel e restore cross-engine."""
from __future__ import annotations

import pytest

from test_contention import prepared, release
from test_handoff import setup_pair  # noqa: F401  (fixture do par de handoff)
from pool_proxy import state_contract as sc
from pool_proxy import strata
from pool_proxy.scheduler import EndpointFacts, ProductContract, check_v4_compatibility


PORTABLE = "strata-strsess-v3-portable"
Q4 = ProductContract(product="qwen4", state_versions_aceitos=(1, 2, 3))


def portable_contract(*, backend="cuda", layer_split="auto",
                      handoff_state_format=PORTABLE, model_digest="m" * 64,
                      tokenizer_digest="t" * 64, kv_type="q8_0",
                      state_version=3, portable_layout=True,
                      read_versions=(1, 2, 3), write_versions=(3,)):
    return {
        "contract": PORTABLE,
        "family": "strata-hetero",
        "kv_layout": PORTABLE,
        "state_version": state_version,
        "read_versions": list(read_versions),
        "write_versions": list(write_versions),
        "state_layout": "",
        "state_layout_descriptor": "",
        "handoff_state_format": handoff_state_format,
        "portable_layout": portable_layout,
        "kv_type": kv_type,
        "model_digest": model_digest,
        "tokenizer_digest": tokenizer_digest,
        "layer_split": layer_split,
        "backend": backend,
    }


def legacy_contract(version=1, **extra):
    contract = {
        "contract": f"strata-strsess-v{version}",
        "family": "strata-hibrida",
        "kv_layout": f"strata-strsess-v{version}",
        "state_version": version,
        "read_versions": [1, 2] if version >= 2 else [1],
        "write_versions": [version],
        "state_layout": "",
        "state_layout_descriptor": "",
    }
    return {**contract, **extra}


def facts(contract, *, gguf="a" * 64, path="/models/q.gguf", backend="",
          engine_id="", model="", child=""):
    return EndpointFacts(model_path=path, gguf_sha256=gguf, state_contract=contract,
                         ctx_slot=262144, cache_type_k="q8_0", cache_type_v="q4_0",
                         engine_epoch="e", engine_kind="strata", backend=backend,
                         engine_id=engine_id, model=model, child=child)


def test_normalize_preserva_campos_portateis_e_valida_bool():
    out = sc.normalize(portable_contract(backend="hip", layer_split="8,16"))
    assert out["portable_layout"] is True
    assert out["handoff_state_format"] == PORTABLE
    assert out["kv_type"] == "q8_0"
    assert out["model_digest"] == "m" * 64
    assert out["tokenizer_digest"] == "t" * 64
    assert out["layer_split"] == "8,16"
    with pytest.raises(sc.StateContractError):
        sc.normalize({**portable_contract(), "portable_layout": "sim"})


def test_strsess_reconhece_v1_v2_v3_e_leitura_na_transicao():
    assert strata.is_strsess(legacy_contract(1))
    assert strata.is_strsess(portable_contract())
    assert strata.is_portable(portable_contract())
    assert not strata.is_portable(legacy_contract(2))
    assert strata.strsess_version_ok(legacy_contract(1), portable_contract())
    assert strata.strsess_version_ok(legacy_contract(2), portable_contract())
    assert not strata.strsess_version_ok(portable_contract(), legacy_contract(1))
    assert strata.portable_field_mismatch(
        portable_contract(backend="cuda", layer_split="16,32"),
        portable_contract(backend="hip", layer_split="auto")) == ""


def test_portabilidade_exige_v3_e_booleano_afirmativo():
    assert strata.is_portable(portable_contract())
    assert not strata.is_portable(portable_contract(portable_layout=False))
    assert not strata.is_portable(legacy_contract(1, portable_layout=True))
    contraditorio = legacy_contract(2, portable_layout=True, contract=PORTABLE,
                                    kv_layout=PORTABLE, handoff_state_format=PORTABLE)
    assert strata.is_strsess(contraditorio)
    assert not strata.is_portable(contraditorio)
    assert strata.strsess_cross_allowed(contraditorio, portable_contract()) is False


def test_strsess_version_ok_usa_versao_efetiva_e_respeita_leitura_restrita():
    assert strata.strsess_version_ok(legacy_contract(1), portable_contract())
    assert strata.strsess_version_ok(legacy_contract(2), portable_contract())
    assert not strata.strsess_version_ok(legacy_contract(1),
                                         portable_contract(read_versions=[3]))
    assert not strata.strsess_version_ok(legacy_contract(2, write_versions=[1, 2, 3]),
                                         portable_contract(read_versions=[3]))
    assert not strata.strsess_version_ok(legacy_contract(2, write_versions=[1]),
                                         portable_contract(read_versions=[1, 2]))
    assert not strata.strsess_version_ok(portable_contract(write_versions=[1, 2, 3]),
                                         portable_contract(read_versions=[1, 2]))


def test_migracao_portatil_aceita_backend_e_layer_split_diferentes():
    source = facts(portable_contract(backend="cuda", layer_split="auto"),
                   gguf="a" * 64, path="/cuda/models/q.gguf")
    target = facts(portable_contract(backend="hip", layer_split="8,16"),
                   gguf="b" * 64, path="/hip/models/q.gguf")
    verdict = check_v4_compatibility(Q4, source, target, 1000)
    assert verdict.compatible and verdict.reason == "ok"


@pytest.mark.parametrize("field,value", [
    ("handoff_state_format", "outro-formato"),
    ("model_digest", "x" * 64),
    ("tokenizer_digest", "y" * 64),
    ("kv_type", "q4_0"),
])
def test_migracao_portatil_recusa_campo_divergente(field, value):
    source = facts(portable_contract())
    target = facts(portable_contract(**{field: value}))
    verdict = check_v4_compatibility(Q4, source, target, 1000)
    assert not verdict.compatible
    assert field in verdict.reason


def test_migracao_legado_nao_portatil_recusa_cross_engine():
    source = facts(legacy_contract(2, portable_layout=False, backend="cuda", layer_split="auto"))
    target = facts(legacy_contract(2, portable_layout=False, backend="hip", layer_split="auto"))
    verdict = check_v4_compatibility(Q4, source, target, 1000)
    assert not verdict.compatible and verdict.reason == "strata_contract_mismatch"
    assert check_v4_compatibility(Q4, source, source, 1000).compatible


@pytest.mark.parametrize("version", [1, 2])
def test_migracao_legado_contrato_identico_nao_cruza_engines_distintas(version):
    contract = legacy_contract(version)
    source = facts(dict(contract), backend="backend-au")
    target = facts(dict(contract), backend="backend-h")
    verdict = check_v4_compatibility(Q4, source, target, 1000)
    assert not verdict.compatible and verdict.reason == "strata_not_portable"
    assert check_v4_compatibility(Q4, source, source, 1000).compatible


def test_migracao_v2_com_metadados_portateis_contraditorios_nao_cruza():
    contraditorio = legacy_contract(2, portable_layout=True, contract=PORTABLE,
                                    kv_layout=PORTABLE, handoff_state_format=PORTABLE)
    source = facts(dict(contraditorio), backend="backend-au")
    target = facts(dict(contraditorio), backend="backend-h")
    verdict = check_v4_compatibility(Q4, source, target, 1000)
    assert not verdict.compatible and verdict.reason == "strata_not_portable"


def test_migracao_v3_nao_portavel_nao_cruza_engines_distintas():
    contract = portable_contract(portable_layout=False)
    source = facts(dict(contract), backend="backend-au")
    target = facts(dict(contract), backend="backend-h")
    verdict = check_v4_compatibility(Q4, source, target, 1000)
    assert not verdict.compatible and verdict.reason == "strata_not_portable"
    assert check_v4_compatibility(Q4, source, source, 1000).compatible


def test_migracao_portatil_exige_leitura_anunciada_pelo_destino():
    source = facts(portable_contract(), backend="backend-au")
    target = facts(portable_contract(read_versions=[2]), backend="backend-h")
    verdict = check_v4_compatibility(Q4, source, target, 1000)
    assert not verdict.compatible and verdict.reason == "state_version_mismatch"


def test_migracao_portatil_leitura_so_no_sentido_origem_destino():
    # A grava v3 e so anuncia leitura [2]; B grava v3 e anuncia leitura [3].
    source = facts(portable_contract(read_versions=[2]), backend="backend-au")
    target = facts(portable_contract(read_versions=[3]), backend="backend-h")
    verdict = check_v4_compatibility(Q4, source, target, 1000)
    assert verdict.compatible and verdict.reason == "ok"
    # O sentido inverso continua recusado: A nao le v3.
    reverse = check_v4_compatibility(Q4, target, source, 1000)
    assert not reverse.compatible and reverse.reason == "state_version_mismatch"


@pytest.mark.parametrize("identity", [
    {"engine_id": "c35", "model": "backend-l", "child": "backend-l"},
    {"engine_id": "c27-b", "model": "backend-h", "child": "backend-h"},
    {"engine_id": "c27", "model": "backend-l", "child": "backend-l"},
    {"engine_id": "c27", "model": "backend-h", "child": "backend-l"},
])
def test_migracao_legado_mesmo_alias_filhos_distintos_recusa(identity):
    contract = legacy_contract(2, portable_layout=False)
    source = facts(dict(contract), backend="backend-u", engine_id="c27",
                   model="backend-h", child="backend-h")
    target = facts(dict(contract), backend="backend-u", **identity)
    verdict = check_v4_compatibility(Q4, source, target, 1000)
    assert not verdict.compatible and verdict.reason == "strata_not_portable"
    same = facts(dict(contract), backend="backend-u", engine_id="c27",
                 model="backend-h", child="backend-h")
    assert check_v4_compatibility(Q4, source, same, 1000).compatible


async def test_plano_migracao_strata_legado_entre_placas_vai_para_fallback():
    from test_r0_scheduler import make_sched
    from pool_proxy.scheduler import MigrationOutcome, MigrationTrigger

    sched, park, *_ = make_sched("S-AG")
    legado = legacy_contract(2, portable_layout=False)
    for board in ("backend-au", "backend-a"):
        ref = park.facts[board]
        park.facts[board] = EndpointFacts(
            model_path=ref.model_path, gguf_sha256=ref.gguf_sha256,
            state_contract=dict(legado), ctx_slot=ref.ctx_slot, np=ref.np,
            cache_type_k=ref.cache_type_k, cache_type_v=ref.cache_type_v,
            engine_epoch="e", engine_kind="strata", backend=board)
    lease = await sched.submit("s-legado", "27b", 16000, 64)
    assert lease.board == "backend-au"
    await sched.complete_turn(lease, 16064)
    lease.release()
    sched.set_board_draining("backend-au", True)
    plan = await sched.plan_migration("s-legado", "backend-a", MigrationTrigger.DRAIN)
    assert plan.mode == "cold_fallback"
    assert plan.cold_fallback_reason == "strata_not_portable"
    result = await sched.execute_migration(plan)
    assert result.outcome == MigrationOutcome.COLD_FALLBACK
    assert not any(event[0] == "restore_v4" for event in park.events)


async def test_discover_aceita_campos_portateis_no_props():
    base = legacy_contract(1)
    base.update({"contract": PORTABLE, "kv_layout": PORTABLE, "family": "strata-hetero",
                 "state_version": 3, "read_versions": [1, 2, 3], "write_versions": [3]})
    props_fields = {**portable_contract(backend="hip", layer_split="8,16")}
    for key in ("contract", "family", "kv_layout", "state_version", "read_versions",
                "write_versions", "state_layout", "state_layout_descriptor"):
        props_fields.pop(key, None)

    async def request(method, path, body=None):
        if path == "/props":
            return {**props_fields, "state_contract": base}
        return {"engine_epoch": "e", "state_contract": base}

    state = await sc.discover(request)
    assert state["state_contract"]["portable_layout"] is True
    assert state["state_contract"]["handoff_state_format"] == PORTABLE
    assert state["state_contract"]["model_digest"] == "m" * 64
    assert state["state_contract"]["tokenizer_digest"] == "t" * 64
    assert state["state_contract"]["kv_type"] == "q8_0"


def _entry(p):
    return next(iter(p.app.sessions.entries.values()))


async def test_restore_cross_engine_portatil_aceita(setup_pair, tmp_path):
    p, a, b, source = await prepared(setup_pair, tmp_path)
    try:
        entry = _entry(p)
        entry["state_contract"] = portable_contract(backend="cuda", layer_split="16,32")
        entry["fmt"] = "formato-cuda-antigo"
        entry["model_canonical"] = "canonical-cuda"
        entry["model_engine_id"] = "engine-cuda"
        b.wire_contract = portable_contract(backend="hip", layer_split="auto")
        before = sum(event[0] == "restore" for event in b.events)
        refusal = {}
        assert await p.app.sessions.restore_into(
            p.app.pool.states["backend-e"], entry, 0, refusal=refusal) is True
        assert sum(event[0] == "restore" for event in b.events) == before + 1
        assert not refusal
    finally:
        release(p, source)


@pytest.mark.parametrize("field,value", [
    ("handoff_state_format", "outro-formato"),
    ("model_digest", "x" * 64),
    ("tokenizer_digest", "y" * 64),
    ("kv_type", "q4_0"),
])
async def test_restore_cross_engine_portatil_recusa_divergencia(setup_pair, tmp_path, field, value):
    p, a, b, source = await prepared(setup_pair, tmp_path)
    try:
        entry = _entry(p)
        entry["state_contract"] = portable_contract()
        b.wire_contract = portable_contract(**{field: value})
        before = sum(event[0] == "restore" for event in b.events)
        refusal = {}
        assert await p.app.sessions.restore_into(
            p.app.pool.states["backend-e"], entry, 0, refusal=refusal) is False
        assert sum(event[0] == "restore" for event in b.events) == before
        assert refusal["restore_refused"].startswith("strata_portable_")
    finally:
        release(p, source)


async def test_restore_portatil_recusa_leitura_restrita_no_destino(setup_pair, tmp_path):
    p, a, b, source = await prepared(setup_pair, tmp_path)
    try:
        entry = _entry(p)
        entry["state_contract"] = portable_contract()
        b.wire_contract = portable_contract(read_versions=[2])
        before = sum(event[0] == "restore" for event in b.events)
        refusal = {}
        assert await p.app.sessions.restore_into(
            p.app.pool.states["backend-e"], entry, 0, refusal=refusal) is False
        assert sum(event[0] == "restore" for event in b.events) == before
        assert refusal["restore_refused"].startswith("state_version_mismatch")
    finally:
        release(p, source)


async def test_restore_v3_nao_portavel_so_na_engine_que_gravou(setup_pair, tmp_path):
    p, a, b, source = await prepared(setup_pair, tmp_path)
    try:
        entry = _entry(p)
        contrato = portable_contract(portable_layout=False)
        entry["state_contract"] = contrato
        a.wire_contract = b.wire_contract = contrato
        refusal = {}
        assert await p.app.sessions.restore_into(
            p.app.pool.states["backend-e"], entry, 0, refusal=refusal) is False
        assert refusal["restore_refused"] == "strata_not_portable"
        before_a = sum(event[0] == "restore" for event in a.events)
        assert await p.app.sessions.restore_into(p.app.pool.states["3090"], entry, 0) is True
        assert sum(event[0] == "restore" for event in a.events) == before_a + 1
    finally:
        release(p, source)


@pytest.mark.parametrize("version", [1, 2])
async def test_restore_legado_so_na_engine_que_gravou(setup_pair, tmp_path, version):
    p, a, b, source = await prepared(setup_pair, tmp_path)
    try:
        entry = _entry(p)
        legacy = legacy_contract(version)
        entry["state_contract"] = legacy
        a.wire_contract = b.wire_contract = legacy
        before_b = sum(event[0] == "restore" for event in b.events)
        refusal = {}
        assert await p.app.sessions.restore_into(
            p.app.pool.states["backend-e"], entry, 0, refusal=refusal) is False
        assert refusal["restore_refused"] == "strata_not_portable"
        assert sum(event[0] == "restore" for event in b.events) == before_b
        before_a = sum(event[0] == "restore" for event in a.events)
        assert await p.app.sessions.restore_into(p.app.pool.states["3090"], entry, 0) is True
        assert sum(event[0] == "restore" for event in a.events) == before_a + 1
    finally:
        release(p, source)
