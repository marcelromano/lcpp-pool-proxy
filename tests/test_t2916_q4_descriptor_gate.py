"""t2916 — gate de DESCRITOR no handoff do Qwen4 (3090 curta -> par AMD longo).

O handoff denso->denso do `qwen4-35b` depende de as duas pontas publicarem a MESMA geometria de
estado. O identificador `state_layout` (`ss-<hex>`, t2405) ja' e' comparado antes do POST, mas ele
so' existe quando as duas pontas publicam tag: um par LEGACY x LEGACY passa pelo `check_layout`
sem provar NADA sobre o perfil especulativo (`rs_seq`/`rs_replay`) nem sobre o par de KV por
camada. E a t2900 mediu exatamente esse buraco: sem `--spec-type draft-mtp` as duas pontas ficam
LEGACY; com `draft-mtp` as duas publicam `ss-9a370dfc9404cc13`.

Por isso o backend que declara `handoff_require_descriptor: true` compara o
`state_layout_descriptor` CAMPO A CAMPO antes do save/POST. O que este modulo prova, em CPU:

1. `descriptor_fields()` extrai as folhas comparaveis (arch, kv_unified, n_seq_max, rs_seq,
   rs_replay e a assinatura de KV por camada) do descritor real do Qwen4;
2. `compare_descriptor()` aceita o par identico, recusa com motivo EXPLICADO quando uma folha
   diverge (`state_layout_descriptor_mismatch(rs_seq:3!=1)`) e recusa quando `required` e uma das
   pontas nao publica descritor (`state_layout_descriptor_unknown(origem|destino)`);
3. `ColdHandoff._check_layout(..., require_descriptor=True)` levanta `HandoffLayoutMismatch` com esse
   motivo (o mesmo que vira `X-Pool-Reason` no request-log) — e nao levanta quando o par bate;
4. `Handoff.contract()` nao exige `status.preset` de engine DIRETO (o `/models` do fork nao tem
   `status`; exigir matava todo handoff engine-direct em `router model not loaded`) e continua
   exigindo do ROUTER;
5. o `validate` recusa o arquivo quando dois backends do mesmo `handoff_state_format` exigem o
   descritor e declaram `handoff_preset` diferente (o erro e' do deploy, nao da janela);
6. a config combinada reflete a config viva (ponta curta Strata, ponta longa fork com
   `draft-mtp` e descritor exigido); o gate de par gêmeo segue provado em fork x fork.
"""
from __future__ import annotations

import asyncio
import copy
from types import SimpleNamespace

import pytest
import yaml

from pool_proxy import config as cfgmod
from pool_proxy import state_contract as sc
from pool_proxy.handoff import ColdHandoff, HandoffLayoutMismatch

from pathlib import Path

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parents[2]
COMBINED = ROOT / "containers" / "pool-proxy" / "deploy" / "config-t2318-combined.yaml"

CURTO = "backend-cd"
LONGO = "backend-d"
GGUF_PATH = "/models/qwen4-gsq-rco-mtp/Qwen4-35B-A3B-GSQ-RCO-MTPQ4K-00001-of-00002.gguf"
FORMAT = "mainline-v4-denso-rot-q8_0-q4_0-ckp32"
PRESET = {"cache-type-k": "q8_0", "cache-type-v": "q4_0", "kv-unified": "false",
          "spec-type": "draft-mtp"}


def desc(*, arch="qwen4exp", kv_unified="0", n_seq_max="1", rs_seq="3", rs_replay="1",
         kv="q8_0/544:q4_0/288", camadas=("l3", "l7")) -> str:
    """Descritor com a FORMA do que o `qwen4exp` publica (`/props.state_contract`).

    A forma importa: as folhas aparecem dentro de blocos aninhados (`hybrid{kv{...};rec{...}}`) e
    chaves repetidas (`n_seq_max` no `kv` e no `rec`) tem de virar UMA lista ordenada.
    """
    kt, vt = kv.split(":")
    kv_layers = ";".join(f"{c}:k={kt},v={vt}" for c in camadas)
    kv_layers_nodraft = ";".join(f"{c}:k={vt.split('/')[0]}/272,v=undefined/0" for c in camadas)
    rec = f"rec{{n_seq_max={n_seq_max};rs_seq={rs_seq};rs_replay={rs_replay};size=1;n_layer=40}}"
    return (f"container=4;schema=1;arch={arch};kv_unified={kv_unified};"
            f"mem=hybrid-idx{{hybrid{{kv{{streams=1;n_seq_max={n_seq_max};v_trans=0;n_swa=0;"
            f"rot_k=256;rot_v=64;n_layer=10}};{kv_layers};{rec};"
            f"l0:r=f32/229376,s=f32/2097152,p=0,spk=32768,spv=65536,spgb=1024}};"
            f"kv{{streams=1;n_seq_max={n_seq_max};v_trans=0;n_swa=0;rot_k=256;rot_v=0;n_layer=10}};"
            f"{kv_layers_nodraft}}}")


def contrato(descritor="", *, layout="", version=4):
    """Contrato como o engine publica (o descritor so' acompanha quando ha' tag)."""
    out = {"contract": "mainline-v1.0.0+fork-5cf5859", "family": "mainline-v1.0.0+fork",
           "state_version": version, "read_versions": [version], "write_versions": [version],
           "kv_layout": "upstream-v1.0.0-rotation" + (f"+{layout}" if layout else "")}
    if layout:
        out["state_layout"] = layout
    if descritor:
        out["state_layout_descriptor"] = descritor
    return out


# ---------------------------------------------------------------------------
# 1. extracao das folhas comparaveis
# ---------------------------------------------------------------------------


def test_extrai_as_folhas_de_geometria_e_do_perfil_especulativo():
    campos = sc.descriptor_fields(contrato(desc()))
    assert campos == {
        "arch": "qwen4exp",
        "kv_unified": "0",
        "n_seq_max": "1",
        # as duas ocorrencias de `n_seq_max` (bloco `kv` e bloco `rec`) viram UMA lista ordenada
        "rs_seq": "3",
        "rs_replay": "1",
        # os DOIS blocos `kv` do descritor real aparecem (o denso com V q4_0 e o do
        # bloco recorrente, que publica `v=undefined`): a assinatura e' por camada.
        "kv_layers": "l3:q4_0/undefined,l3:q8_0/q4_0,l7:q4_0/undefined,l7:q8_0/q4_0",
    }


def test_sem_descritor_devolve_vazio_e_nao_inventa_campos():
    assert sc.descriptor_fields(contrato("")) == {}
    assert sc.descriptor_fields(None) == {}
    assert sc.descriptor_fields({"state_contract": {"state_version": 4}}) == {}
    # entrada de blob (contrato aninhado) tambem e' lida
    assert sc.descriptor_fields({"state_contract": contrato(desc())})["arch"] == "qwen4exp"


# ---------------------------------------------------------------------------
# 2. comparacao com motivo explicado
# ---------------------------------------------------------------------------


def test_par_identico_passa_nas_duas_pontas_e_nas_duas_ordens():
    a = contrato(desc())
    assert sc.compare_descriptor(a, copy.deepcopy(a), required=True) == (True, "")
    # ordem dos campos no descritor nao muda o veredito (comparacao por campo, nao por string)
    b = contrato(desc(camadas=("l7", "l3")))
    assert sc.compare_descriptor(a, b, required=True) == (True, "")


@pytest.mark.parametrize("mudanca,motivo", [
    ({"rs_seq": "1"}, "state_layout_descriptor_mismatch(rs_seq:3!=1)"),
    ({"rs_replay": "0"}, "state_layout_descriptor_mismatch(rs_replay:1!=0)"),
    ({"kv_unified": "1"}, "state_layout_descriptor_mismatch(kv_unified:0!=1)"),
    ({"n_seq_max": "2"}, "state_layout_descriptor_mismatch(n_seq_max:1!=2)"),
    ({"kv": "q8_0/544:q8_0/288"}, "state_layout_descriptor_mismatch(kv_layers:"),
    ({"arch": "inkling2"}, "state_layout_descriptor_mismatch(arch:qwen4exp!=inkling2)"),
])
def test_divergir_numa_folha_recusa_com_o_campo_no_motivo(mudanca, motivo):
    fonte, alvo = contrato(desc()), contrato(desc(**mudanca))
    ok, why = sc.compare_descriptor(fonte, alvo, required=True)
    assert ok is False
    assert why.startswith(motivo), why
    # o motivo viaja em header (`X-Pool-Reason`): nada de espaco
    assert " " not in why


def test_required_recusa_quando_falta_descritor_e_o_default_aceita():
    com = contrato(desc(), layout="ss-9a370dfc9404cc13")
    sem = contrato("")
    assert sc.compare_descriptor(com, sem, required=True) == \
        (False, "state_layout_descriptor_unknown(destino)")
    assert sc.compare_descriptor(sem, com, required=True) == \
        (False, "state_layout_descriptor_unknown(origem)")
    # sem exigencia o comportamento e' o ANTERIOR (pares legados do 27B/35B continuam valendo)
    assert sc.compare_descriptor(sem, com) == (True, "")


# ---------------------------------------------------------------------------
# 3. o gate roda ANTES do save/POST, no mesmo ponto do `check_layout`
# ---------------------------------------------------------------------------


def test_check_layout_com_descritor_recusa_par_que_so_difere_no_draft():
    fonte = {"state_contract": contrato(desc(rs_seq="3", rs_replay="1"), layout="ss-9a370dfc9404cc13")}
    # a outra ponta subiu SEM `--spec-type draft-mtp`: mesma familia/versao, sem `rs_*`
    alvo = {"state_contract": contrato(desc(rs_seq="0", rs_replay="0"))}
    # o check antigo (layout) ate' pega o caso -- tag x legado e' `state_layout_mismatch`
    # (t2597, o sentido espelhado) -- mas o motivo nao diz QUAL folha divergiu
    with pytest.raises(HandoffLayoutMismatch) as exc:
        ColdHandoff._check_layout(fonte, alvo)
    assert exc.value.reason == "state_layout_mismatch"
    # com o descritor exigido e as duas pontas publicando, o motivo diz QUAL folha divergiu
    # mesma TAG nas duas pontas (o check de layout passa): e' so' o descritor que denuncia
    # a folha divergente -- defesa em profundidade contra uma build cujo hash nao cubra o
    # bloco recorrente.
    alvo_tag = {"state_contract": contrato(desc(rs_seq="1", rs_replay="1"),
                                          layout="ss-9a370dfc9404cc13")}
    with pytest.raises(HandoffLayoutMismatch) as exc:
        ColdHandoff._check_layout(fonte, alvo_tag, require_descriptor=True)
    assert exc.value.reason.startswith("state_layout_descriptor_mismatch(rs_seq:3!=1)"), \
        exc.value.reason
    # par identico: nao levanta
    ColdHandoff._check_layout(fonte, copy.deepcopy(fonte), require_descriptor=True)


def portable_desc():
    return (desc().replace("kv_unified=0;", "seq_scope=portable;")
            .replace("streams=1;", "").replace("n_seq_max=1;", "").replace(";size=1", ""))


def test_portable_handoff_ignores_context_geometry_but_keeps_hash_gate():
    source = {"total_slots": 1, "state_contract": contrato(portable_desc(), layout="ss-01")}
    target = {"total_slots": 2, "state_contract": contrato(portable_desc(), layout="ss-01")}
    ColdHandoff._check_layout(source, target, require_descriptor=True)
    ColdHandoff._check_layout(target, source, require_descriptor=True)
    target["state_contract"]["state_layout"] = "ss-02"
    with pytest.raises(HandoffLayoutMismatch) as exc:
        ColdHandoff._check_layout(source, target, require_descriptor=True)
    assert exc.value.reason == "state_layout_mismatch"


@pytest.mark.parametrize("format_desc,reason", [
    (portable_desc().replace("q8_0/544", "q8_0/576"), "seq_format"),
    (portable_desc().replace("rs_replay=1", "rs_replay=0"), "rs_replay:1!=0"),
    (desc(), "kv_unified:-!=0"),
])
def test_portable_handoff_rejects_format_drift_even_with_equal_id(format_desc, reason):
    source = {"state_contract": contrato(portable_desc(), layout="ss-01")}
    target = {"state_contract": contrato(format_desc, layout="ss-01")}
    with pytest.raises(HandoffLayoutMismatch) as exc:
        ColdHandoff._check_layout(source, target, require_descriptor=True)
    assert exc.value.reason == f"state_layout_descriptor_mismatch({reason})"


# ---------------------------------------------------------------------------
# 2b. F-1188: matriz CPU `seq_scope=portable` (np=1 <-> np=3 kv-unified)
# ---------------------------------------------------------------------------

PORTABLE_LAYOUT = "ss-0ace282b0556248a"
SAME_FORMAT = "seq-portable-v1"
SAME_PRESET = {"cache-type-k": "q8_0", "cache-type-v": "q4_0",
               "spec-type": "draft-mtp"}


def _portable_handoff_state(*, np: int, total_slots: int, kv_unified_ctx: int | None = None,
                            descriptor: str | None = None) -> dict:
    state = {"np": np, "total_slots": total_slots,
             "state_contract": contrato(descriptor or portable_desc(), layout=PORTABLE_LAYOUT)}
    if kv_unified_ctx is not None:
        state["kv_unified_ctx"] = kv_unified_ctx
    return state


def _np1():
    return _portable_handoff_state(np=1, total_slots=1)


def _np3():
    return _portable_handoff_state(np=3, total_slots=3, kv_unified_ctx=262144)


@pytest.mark.parametrize("origem,destino", [("np1", "np3"), ("np3", "np1")])
def test_portable_aceita_np1_sem_kv_unified_e_np3_kv_unified_nos_dois_sentidos(origem, destino):
    """F-1188: `seq_scope=portable` aceita np=1 (1 slot, sem kv_unified_ctx) <-> np=3 (3 slots, KV unificado)."""
    estados = {"np1": _np1(), "np3": _np3()}
    a, b = estados[origem], estados[destino]
    assert a["state_contract"] == b["state_contract"]
    assert sc.compare_descriptor(a["state_contract"], b["state_contract"], required=True) == (True, "")
    ColdHandoff._check_layout(a, b, require_descriptor=True)


@pytest.mark.parametrize("origem,destino,motivo", [
    ("portable", "legacy", "state_layout_descriptor_mismatch(kv_unified:-!=0)"),
    ("legacy", "portable", "state_layout_descriptor_mismatch(kv_unified:0!=-)"),
])
def test_handoff_recusa_portatil_e_legado_nos_dois_sentidos(origem, destino, motivo):
    estados = {
        "portable": _np1(),
        # mesma tag de proposito: quem precisa recusar e' o gate de descritor, nao o de layout
        "legacy": {"np": 1, "total_slots": 1,
                   "state_contract": contrato(desc(), layout=PORTABLE_LAYOUT)},
    }
    a, b = estados[origem], estados[destino]
    assert sc.compare_descriptor(a["state_contract"], b["state_contract"], required=True) == (False, motivo)
    with pytest.raises(HandoffLayoutMismatch) as exc:
        ColdHandoff._check_layout(a, b, require_descriptor=True)
    assert exc.value.reason == motivo


@pytest.mark.parametrize("origem,destino", [("base", "largura576"), ("largura576", "base")])
def test_portable_recusa_deriva_de_largura_como_seq_format_nos_dois_sentidos(origem, destino):
    """Mesmo `state_layout` e mesmas folhas diagnosticas: mudar a largura do KV ainda recusa `seq_format`."""
    estados = {
        "base": _np1(),
        "largura576": _portable_handoff_state(
            np=1, total_slots=1,
            descriptor=portable_desc().replace("q8_0/544", "q8_0/576")),
    }
    a, b = estados[origem], estados[destino]
    motivo = "state_layout_descriptor_mismatch(seq_format)"
    assert sc.compare_descriptor(a["state_contract"], b["state_contract"], required=True) == (False, motivo)
    with pytest.raises(HandoffLayoutMismatch) as exc:
        ColdHandoff._check_layout(a, b, require_descriptor=True)
    assert exc.value.reason == motivo


def _portable_pair_backends():
    return [
        {"name": "backend-cd", "url": "http://127.0.0.1:1", "np": 1,
         "handoff_state_format": SAME_FORMAT, "handoff_preset": dict(SAME_PRESET),
         "handoff_require_descriptor": True},
        {"name": "backend-d", "url": "http://127.0.0.1:2", "np": 3,
         "kv_unified_ctx": 262144,
         "handoff_state_format": SAME_FORMAT, "handoff_preset": dict(SAME_PRESET),
         "handoff_require_descriptor": True},
    ]


def test_validate_aceita_par_portatil_com_np_e_kv_unified_ctx_diferentes():
    cfg = cfgmod.from_dict({"backends": _portable_pair_backends()})
    curto = next(b for b in cfg.backends if b.name == "backend-cd")
    longo = next(b for b in cfg.backends if b.name == "backend-d")
    assert curto.np == 1 and curto.kv_unified_ctx == 0
    assert longo.np == 3 and longo.kv_unified_ctx == 262144
    assert curto.handoff_require_descriptor is True
    assert longo.handoff_require_descriptor is True
    assert curto.handoff_state_format == longo.handoff_state_format == SAME_FORMAT
    assert curto.handoff_preset == longo.handoff_preset == SAME_PRESET


def test_validate_ainda_recusa_preset_diferente_no_par_portatil():
    backends = _portable_pair_backends()
    backends[1]["handoff_preset"] = {**SAME_PRESET, "cache-type-v": "q8_0"}
    with pytest.raises(ValueError) as exc:
        cfgmod.from_dict({"backends": backends})
    assert "handoff_preset diferente" in str(exc.value)


def test_required_recusa_duas_pontas_legadas_que_o_check_antigo_aceitava():
    legado = {"state_contract": contrato("")}
    # comportamento anterior: LEGACY x LEGACY = "nada a comparar" (verde)
    ColdHandoff._check_layout(legado, copy.deepcopy(legado))
    # exigindo descritor: fail-closed, porque nao ha' prova do perfil especulativo
    with pytest.raises(HandoffLayoutMismatch) as exc:
        ColdHandoff._check_layout(legado, copy.deepcopy(legado), require_descriptor=True)
    assert exc.value.reason == "state_layout_descriptor_unknown(origem)"


def test_require_descriptor_vale_para_o_par_quando_um_dos_lados_exige():
    exigente = SimpleNamespace(cfg=SimpleNamespace(handoff_require_descriptor=True))
    tolerante = SimpleNamespace(cfg=SimpleNamespace(handoff_require_descriptor=False))
    assert ColdHandoff._require_descriptor(exigente, tolerante) is True
    assert ColdHandoff._require_descriptor(tolerante, exigente) is True
    assert ColdHandoff._require_descriptor(tolerante, tolerante) is False


# ---------------------------------------------------------------------------
# 4. `contract()`: router exige `status.preset`, engine direto nao
# ---------------------------------------------------------------------------


def _handoff():
    """Instancia sem `__init__`: os dois caminhos testados nao tocam no app."""
    return object.__new__(ColdHandoff)


def _st(router=False):
    return SimpleNamespace(cfg=SimpleNamespace(
        handoff_preset={"cache-type-k": "q8_0", "spec-type": "draft-mtp"}, router=router))


def test_engine_direto_nao_morre_em_router_model_not_loaded():
    obj = _handoff()

    async def boom(*a, **kw):                      # nao pode ser chamado no caminho direto
        raise AssertionError("engine direto nao deve consultar /models")

    obj.req = boom
    asyncio.run(obj.contract(_st(router=False)))   # nao levanta


def test_router_continua_exigindo_o_preset_declarado_no_modelo_carregado():
    obj = _handoff()
    presets = {"atual": "cache-type-k = q8_0\nspec-type = draft-mtp"}

    async def req(st, method, path, **kw):
        return {"data": [{"id": "qwen4-35b-mhip",
                          "status": {"value": "loaded", "preset": presets["atual"]}}]}

    obj.req = req
    obj.model_of = lambda st: "qwen4-35b-mhip"
    asyncio.run(obj.contract(_st(router=True)))                       # bate
    presets["atual"] = "cache-type-k = q8_0"                           # sem o perfil especulativo
    with pytest.raises(Exception) as exc:
        asyncio.run(obj.contract(_st(router=True)))
    assert "router preset contract mismatch (spec-type)" in str(exc.value)


# ---------------------------------------------------------------------------
# 5+6. a config combinada: par declarado igual, e o `validate` recusa divergencia
# ---------------------------------------------------------------------------


def _raw():
    return yaml.safe_load(COMBINED.read_text(encoding="utf-8"))


def test_as_duas_pontas_declaram_o_mesmo_perfil_especificativo():
    cfg = cfgmod.load(str(COMBINED))
    curto = next(b for b in cfg.backends if b.name == CURTO)
    longo = next(b for b in cfg.backends if b.name == LONGO)
    # Config viva (f0bd51b13): a ponta curta é Strata (`strata-strsess-v1`, sem preset de fork
    # nem descritor); a longa é fork com o perfil denso + `draft-mtp` e exige o descritor.
    assert curto.engine_kind == "strata"
    assert curto.handoff_state_format == "strata-strsess-v1"
    assert curto.handoff_preset == {}
    assert curto.handoff_require_descriptor is False
    assert longo.engine_kind in ("", "fork")
    assert longo.handoff_require_descriptor is True
    assert longo.handoff_preset == PRESET
    assert longo.handoff_state_format == FORMAT
    # e a `env-16.conf` do par entrega esse perfil (o wrapper do par liga `--spec-type draft-mtp`)
    env = (ROOT / "containers" / "amd" / "hip-q4" / "env-16.conf").read_text(encoding="utf-8")
    assert "backend-cx=draft-mtp" in env


def test_validate_recusa_o_mesmo_contrato_com_preset_diferente(tmp_path):
    """Par gêmeo fork x fork (cópia em memória do YAML): mesmo contrato, os dois exigem o
    descritor; mudar só o preset de KV de uma ponta tem de ser recusado no `validate`."""
    dados = _raw()
    curto = next(b for b in dados["backends"] if b["name"] == CURTO)
    curto.update({
        "engine_kind": "fork",
        "handoff_state_format": FORMAT,
        "handoff_preset": dict(PRESET),
        "handoff_require_descriptor": True,
        "handoff_model_path": GGUF_PATH,
        "handoff_gguf_path": GGUF_PATH,
    })
    longo = next(b for b in dados["backends"] if b["name"] == LONGO)
    longo["handoff_preset"] = {**PRESET, "cache-type-v": "q8_0"}
    alvo = tmp_path / "config.yaml"
    alvo.write_text(yaml.safe_dump(dados, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        cfgmod.load(str(alvo))
    assert "handoff_preset diferente" in str(exc.value)


def test_o_preset_do_par_bate_com_o_qwen4_medido_e_nao_inventa_campo():
    """`spec-type: draft-mtp` e' o UNICO campo novo; K/V/kv-unified continuam os do `env-16.conf`."""
    cfg = cfgmod.load(str(COMBINED))
    longo = next(b for b in cfg.backends if b.name == LONGO)
    env = {}
    for linha in (ROOT / "containers" / "amd" / "hip-q4" / "env-16.conf").read_text(
            encoding="utf-8").splitlines():
        linha = linha.strip()
        if linha and not linha.startswith("#") and "=" in linha:
            k, v = linha.split("=", 1)
            env[k.strip()] = v.strip()
    assert longo.handoff_preset["cache-type-k"] == env["backend-cl"]
    assert longo.handoff_preset["cache-type-v"] == env["backend-cm"]
    assert longo.handoff_preset["kv-unified"] == ("false" if env["backend-cr"] == "0" else "true")
    assert set(longo.handoff_preset) == {"cache-type-k", "cache-type-v", "kv-unified", "spec-type"}
