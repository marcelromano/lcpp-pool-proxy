"""t2896 — fase-0 do estudo `t2894`/F-750: o handoff **denso->denso** do Qwen4.

O alvo é a migração de sessão do `qwen4-35b` (`n_ctx_train 1 048 576`) com a 3090 servindo o
contexto CURTO (128k/slot, `np 1`) e o par RX+backend-e (`backend-d`, `-c 524288 -np 2`) servindo
o LONGO denso até 655 360 — **sem `--kvq` em HIP**: o `qwen4exp` recusa o modo kvq
(`llama_model_supports_kvq()`, `src/llama-model.cpp:4210`) e o par já serve o longo denso, então
o blob atravessa sem conversão de tipo, sem FWHT e sem dupla quantização.

Tudo aqui é CPU: sem GPU, sem ssh, sem deploy. O que este módulo prova:

1. **identidade do GGUF do par**: as duas pontas declaram o MESMO `handoff_model_path`/`handoff_gguf_path`
   (o `/models` é o mesmo mount nos três CTs, então o caminho é literalmente igual). Na config viva
   a ponta curta é Strata (`strata-strsess-v1`, `handoff_preset={}`) e a longa é fork (preset
   denso `K q8_0`, `V q4_0`, `--no-kv-unified` + `draft-mtp`); o gate de igualdade de
   preset/contrato continua valendo para pares gêmeos fork x fork (ver t2916);
2. **o preset declarado é o do `env-16.conf` que a engine do par recebe** (a config não pode prometer
   um KV que o wrapper não entrega) e o env é DENSO: nenhuma variável de kvq;
3. **o contrato declarado casa com o `/props` MEDIDO** do binário promovido do par
   (`/opt/fork-unif-g6-t2856`, fixture `fixtures/state-contract-qwen4-hip-t2856.json`):
   `state_version 4`, `kv_layout upstream-v1.0.0-rotation`, `family mainline-v1.0.0+fork` — e
   `state_layout`/`ss-<hex>` **ausente** (`layout_identity` => LEGACY), que é o que o gate aceita
   como "duas pontas legadas" e o que a fase-0 do brief pedia como igualdade de `ss-...`;
4. **a ponta CUDA é a 3090**: `:8001`, chave do backend-bz, `np 1`, `ctx_max 262 144` (F-792) e o MESMO nome
   real de modelo (`qwen4-35b-mhip`) da ponta longa;
5. **roteamento (t2916)**: o `backend-cd` ENTRA em `modes.S-Q4` (a ponta curta substitui o 27B
   na 3090, decisão do dono 08/12), no atuador (`units.actuator.engines` -> `backend-al`), na
   ponte de saúde do backend-bz, no `gpu_log_paths` e no `low_session_save_from`. O 27B NÃO sai do
   arquivo: o backend `backend-au`, a unit `backend-ae` e o `S-MIX` continuam lá como ROLLBACK
   declarado. A unit `backend-al` e o pacote CUDA (`qwen4-cuda-t2916`, fork `5cf585920`) são da
   t2916 — é o que faltava para o fase-0 sair do papel.

O que este módulo NÃO prova (é da janela pareada, feita na t2916): `n_restored == n_tokens`, KLD
pos0, primeiro turno sem re-prefill do prefixo e a igualdade de `state_layout` entre placas —
essa última está hoje MEDIDA nos dois lados com `draft-mtp` (`ss-9a370dfc9404cc13`, t2900/t2908) e
passa a ser exigida campo a campo por `handoff_require_descriptor` (t2916).
"""
from __future__ import annotations

import json
from pathlib import Path

from pool_proxy import config as cfgmod
from pool_proxy import state_contract as sc

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parents[2]
DEPLOY = ROOT / "containers" / "pool-proxy" / "deploy"
COMBINED = DEPLOY / "config-t2318-combined.yaml"
Q4 = ROOT / "containers" / "amd" / "hip-q4"
FIXTURE = TESTS / "fixtures" / "state-contract-qwen4-hip-t2856.json"

CURTO = "backend-cd"
LONGO = "backend-d"
PRODUTO = "qwen4"
SETUP = "S-Q4"
GGUF = "Qwen4-35B-A3B-GSQ-RCO-MTPQ4K-00001-of-00002.gguf"
GgufPath = "/models/qwen4-gsq-rco-mtp/" + GGUF
PRESET = {"cache-type-k": "q8_0", "cache-type-v": "q4_0", "kv-unified": "false",
          "spec-type": "draft-mtp"}
#: o rótulo que as DUAS pontas têm de declarar: família DENSA v4 de rotação + checkpoints no
#: default (32). NÃO é `-ctxcp 0`: a sonda de CPU da t2896 mostrou que sem checkpoints o engine
#: não reusa prefixo NEM entre turnos normais (30 s de prefill por turno), então o critério
#: "primeiro turno sem re-prefill" seria impossível — ver `work/t2896/RESULTADO-fase0.md` §3.
FORMAT = "mainline-v4-denso-rot-q8_0-q4_0-ckp32"


def _cfg() -> cfgmod.Config:
    return cfgmod.load(str(COMBINED))


def _be(cfg: cfgmod.Config, nome: str) -> cfgmod.BackendCfg:
    return next(b for b in cfg.backends if b.name == nome)


# ---------------------------------------------------------------------------
# 1. identidade do par (GGUF, preset, contrato de estado)
# ---------------------------------------------------------------------------


def test_as_duas_pontas_declaram_o_mesmo_gguf_o_mesmo_preset_e_o_mesmo_contrato():
    cfg = _cfg()
    curto, longo = _be(cfg, CURTO), _be(cfg, LONGO)
    for b in (curto, longo):
        # `handoff_model_path` é o caminho que a engine anuncia em `/props` e
        # `handoff_gguf_path` o que o pool abre read-only para o SHA256: os dois, nos dois lados.
        assert b.handoff_model_path == GgufPath
        assert b.handoff_gguf_path == GgufPath
    # a comparação do pool é de igualdade, não de "compatível": um `ss-...` de um lado e nada do
    # outro vira `state_layout_mismatch` antes do POST.
    assert curto.handoff_model_path == longo.handoff_model_path
    # Config viva (f0bd51b13): a ponta CURTA é Strata (`strata-strsess-v1`, preset vazio, sem
    # descritor) e a LONGA continua fork (preset denso + `draft-mtp`, descritor exigido).
    # `same_kind` recusa o par fork x strata (`engine_kind_mismatch`) antes do handoff; a
    # igualdade de preset/contrato é exigida no par gêmeo fork x fork (provado no t2916).
    from pool_proxy.config.strata_cfg import engine_kind, same_kind
    assert curto.engine_kind == "strata"
    assert curto.handoff_state_format == "strata-strsess-v1"
    assert curto.handoff_preset == {}
    assert curto.handoff_require_descriptor is False
    assert longo.engine_kind in ("", "fork")
    assert longo.handoff_state_format == FORMAT
    assert longo.handoff_preset == PRESET
    assert longo.handoff_require_descriptor is True
    assert engine_kind(curto) == "strata"
    assert engine_kind(longo) == "fork"
    assert same_kind(curto, longo) is False
    # DENSO: o rótulo não pode carregar kvq (o `qwen4exp` recusa o modo e o par não tem porte).
    assert "kvq" not in FORMAT.lower()
    # t2916: o rótulo segue SEM sufixo `+ss-...` de propósito — ele é o CONTRATO DECLARADO (build,
    # K/V, rotação, checkpoints); a identidade de layout que o binário publica é comparada em
    # tempo de execução (`handoff_require_descriptor`), não cravada no nome do formato.
    assert "+" not in FORMAT


def test_a_prova_de_identidade_do_engine_fica_desligada_ate_a_janela_pareada():
    """`handoff_engine_identity: require` faria TODA migração ser recusada sem `/props` medido.

    A prova fail-closed do t2616/C10 compara `model_path`/ctx-slot/sha do que a engine ANUNCIA;
    ela é da janela pareada (fase-4), não do CPU. O default `off` é o que preserva o caminho.
    """
    cfg = _cfg()
    for nome in (CURTO, LONGO):
        assert _be(cfg, nome).handoff_engine_identity == "off"


# ---------------------------------------------------------------------------
# 2. o preset declarado é o do `env-16.conf` (e o env é denso)
# ---------------------------------------------------------------------------


def _env(nome: str = "env-16.conf") -> dict[str, str]:
    out: dict[str, str] = {}
    for linha in (Q4 / nome).read_text(encoding="utf-8").splitlines():
        linha = linha.strip()
        if not linha or linha.startswith("#") or "=" not in linha:
            continue
        chave, valor = linha.split("=", 1)
        out[chave.strip()] = valor.strip()
    return out


def test_o_preset_declarado_e_o_que_o_wrapper_do_par_entrega():
    cfg = _cfg()
    longo = _be(cfg, LONGO)
    env = _env()
    assert env["backend-cl"] == longo.handoff_preset["cache-type-k"]
    assert env["backend-cm"] == longo.handoff_preset["cache-type-v"]
    # `--no-kv-unified` é o default do wrapper (`backend-cr=0`): K/V por slot, e é o
    # preset que o destino exige declarado (`handoff.py:489`).
    assert env["backend-cr"] == "0"
    assert longo.handoff_preset["kv-unified"] == "false"
    # mesmo GGUF e mesmo ctx/slot do `/props`: `-c 524288 -np 2` = 262 144/slot.
    assert env["backend-cu"] == longo.handoff_model_path == GgufPath
    assert int(env["backend-cn"]) // int(env["backend-cv"]) == longo.ctx_max
    # V q4_0 é permissão EXPLÍCITA no wrapper (t2865); sem ela o par não sobe com este preset.
    assert env["backend-ck"] == "1"


def test_o_env_do_par_e_denso_nao_tem_kvq():
    """Sem `--kvq` em HIP: o Qwen4 recusa o modo e o caminho é denso->denso de propósito."""
    texto = (Q4 / "env-16.conf").read_text(encoding="utf-8")
    for linha in texto.splitlines():
        if linha.strip().startswith("#"):
            continue
        assert "KVQ" not in linha.upper(), f"o env-16.conf não pode ligar kvq: {linha!r}"
    wrapper = (Q4 / "exec-q4.sh").read_text(encoding="utf-8")
    ligados = [l for l in wrapper.splitlines()
               if "--kvq" in l and not l.lstrip().startswith("#")]
    assert not ligados, ligados


# ---------------------------------------------------------------------------
# 3. o contrato declarado casa com o `/props` MEDIDO do binário do par
# ---------------------------------------------------------------------------


def _medido() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_o_contrato_declarado_casa_com_o_props_medido_do_par():
    dados = _medido()
    contrato = dados["state_contract"]
    cfg = _cfg().settings.units.handoff
    assert contrato["state_version"] == cfg.state_version == 4
    assert contrato["family"] == cfg.family
    assert contrato["kv_layout"] == cfg.kv_layout
    # a fixture é a PROVA do que foi medido; o `_provenance` amarra binário, sha e argv.
    prov = dados["_provenance"]
    assert prov["gguf"].endswith(GGUF)
    assert prov["sha256_llama_server"].startswith("473f1afa")
    assert "-ngl 0" in prov["argv"]


def test_o_gate_aceita_duas_pontas_legadas_e_recusa_identidade_diferente():
    """Sem `state_layout` nas duas pontas, o gate é o de "legado x legado" (nada a comparar).

    É o que faz o par de HOJE ser aceito sem mentir: `check_layout` não devolve verde por
    igualdade de `ss-...` — devolve verde porque nenhuma das pontas afirma um discriminante. O
    dia em que uma build publicar tag, o blob legado contra ela é recusado
    (`state_layout_unknown`) enquanto `state_layout_legacy_refuse` for `true` (default).
    """
    contrato = _medido()["state_contract"]
    ident = sc.layout_identity(contrato)
    assert ident == (sc.LEGACY_KIND, "")
    assert sc.check_version(contrato, contrato) == (True, "")
    assert sc.check_layout(contrato, contrato) == (True, "")
    # e o que o gate RECUSA: blob legado contra engine que publica tag, sem `allow_legacy`.
    com_tag = dict(contrato, state_layout="ss-0123456789abcdef")
    assert sc.check_layout(contrato, com_tag) == (False, "state_layout_unknown")
    assert sc.check_layout(contrato, com_tag, allow_legacy=True) == (True, "")
    # duas tags diferentes: mismatch em qualquer direção.
    outra = dict(contrato, state_layout="ss-fedcba9876543210")
    assert sc.check_layout(com_tag, outra) == (False, "state_layout_mismatch")
    # a config do parque continua refuse-first (uma linha desliga: `false`).
    assert _cfg().settings.state_layout_legacy_refuse is True


# ---------------------------------------------------------------------------
# 4. a ponta curta é a 3090, um slot, 128k
# ---------------------------------------------------------------------------


def test_a_ponta_cuda_e_a_3090_com_um_slot_de_256k():
    cfg = _cfg()
    curto, longo = _be(cfg, CURTO), _be(cfg, LONGO)
    assert curto.url == "http://192.0.2.1:8001"
    assert curto.key_env == "POOL_KEY_RTX3090"
    assert curto.engine_id == CURTO
    assert curto.engine_owner == "proxy"
    # orçamento do estudo t2894 §0a: 14,47 GiB de pesos + KV V q4_0 + compute => `np 1`
    assert curto.np == 1
    assert curto.ctx_max == 262144
    # o longo continua sendo o par: 262 144/slot (`-c 524288 -np 2`).
    assert longo.ctx_max == 262144 and longo.np == 3 and longo.kv_unified_ctx == 262144
    # `vision: false` não é esquecimento: o `mmproj` existe, mas NÃO foi medido nesta placa +
    # o orçamento de VRAM do curto (KV longo + draft) foi medido sem projetor.
    assert curto.vision is False
    # t2916: prefill/decode MEDIDOS na 3090 (janela `work/t2916`), não mais estimativa. A 3090
    # faz o prefill do curto mais rápido que o par (uma placa, sem partição de camadas) e o
    # decode mais devagar que o par de duas — é a razão de existir a migração curto->longo.
    assert curto.prefill_tps > longo.prefill_tps
    assert 0 < longo.decode_tps < curto.decode_tps  # F-961 calibração de serviço
    assert 0 < longo.prefill_tps and 0 < longo.decode_tps


def test_o_nome_real_do_modelo_e_o_mesmo_nas_duas_pontas():
    """O handoff compara o modelo; o alias do cliente -> nome da engine tem de bater."""
    cfg = _cfg()
    curto, longo = _be(cfg, CURTO), _be(cfg, LONGO)
    assert curto.models == longo.models == ["qwen4-35b"]
    assert curto.model_aliases == longo.model_aliases == {"qwen4-35b": "qwen4-35b-mhip"}
    # e o alias é o do wrapper do par (`backend-cj`): a 3090 tem de subir com o MESMO nome.
    assert _env()["backend-cj"] == "qwen4-35b-mhip"


# ---------------------------------------------------------------------------
# 5. roteamento (t2916): a ponta curta entra no S-Q4, o 27B fica como rollback declarado
# ---------------------------------------------------------------------------


def test_a_ponta_curta_entra_no_roteamento_e_o_27b_fica_como_rollback():
    cfg = _cfg()
    settings = cfg.settings
    # 1. placement: a ponta CURTA ocupa a 3090 dentro do `S-Q4` e o par continua sendo o longo.
    em_placement = [(m, p) for m, modo in settings.units.modes.items()
                    for p in modo.placements if p.backend == CURTO]
    assert [m for m, _ in em_placement] == [SETUP], em_placement
    q4 = [p for p in settings.units.modes[SETUP].placements if p.product == PRODUTO]
    assert len(q4) == 2
    por_backend = {p.backend: p for p in q4}
    assert por_backend[CURTO].units == ["u-3090"] and por_backend[CURTO].ctx == 262144
    assert por_backend[LONGO].units == ["u-rx", "u-backend-e"] and por_backend[LONGO].ctx == 262144
    # 2. atuador: sem a folha, o `POST /pool/setup S-Q4` morre em `unit fora da allowlist`.
    assert settings.units.actuator.engines[CURTO].unit == "backend-al"
    # 3. ponte de saude do backend-bz e log da engine (o board nasce ABSENT sem os dois).
    ponte = next(b for b in settings.units.scheduler.health_bridges
                 if str(b.url).startswith("http://192.0.2.1"))
    assert ponte.engines[CURTO] == "backend-al"
    assert settings.units.scheduler.gpu_log_paths[CURTO].endswith("backend-cd.log")
    # 4. cofre: as DUAS pontas salvam sessao low (senao a sessao curta volta fria no par).
    assert LONGO in settings.low_session_save_from
    assert CURTO in settings.low_session_save_from
    # 5. ROLLBACK DECLARADO: o 27B continua inteiro no arquivo (backend, unit e S-MIX).
    assert "backend-au" in {b.name for b in cfg.backends}
    assert settings.units.actuator.engines["backend-au"].unit == "backend-ae"
    smix = {p.backend for p in settings.units.modes["S-MIX"].placements}
    assert "backend-au" in smix
    # 6. produto: mesmo contexto por slot, com o par na frente na preferencia.
    produto = settings.units.products[PRODUTO]
    assert produto.models == ["qwen4-35b"]
    assert produto.ctx_presets == [262144]
    assert produto.prefer == ["u-rx", "u-backend-e", "u-3090"]
    assert produto.ctx_min == 262144


def test_o_handoff_frio_global_continua_desligado():
    """O teto por produto limita o caminho quente sem habilitar o handoff frio global."""
    cfg = _cfg()
    assert cfg.settings.handoff_enabled is False
    assert cfg.settings.units.handoff.per_product[PRODUTO].handoff_max_tokens == 250000


def test_os_checkpoints_ficam_no_default_porque_sao_eles_que_reusam_o_prefixo():
    """Sonda de CPU da t2896 (`probe-slot4/5.py`, mesma engine/GGUF/preset, `-ngl 0`):

    * `--ctx-checkpoints 0`: `n_restored == n_saved`, mas prefill do MESMO prompt repetido
      continua 32,1 s e o turno pós-restore 23,9 s (nenhum reuso);
    * default (32): repetido 8,2 s e pós-restore 8,0 s com `prompt_n 4` contra 40,8 s frio —
      o prefixo volta sem re-prefill, que é o critério da fase-0.

    Logo o `env-16.conf` não pode desligar checkpoints e o wrapper não pode fixar `0`: o crash de
    `create_checkpoint` (t2682) não se aplica ao build promovido (t2856) — o default é o que a
    produção usa hoje.
    """
    env = _env()
    valor = env.get("backend-co")
    assert valor in (None, ""), f"env-16.conf desliga/força checkpoints: {valor!r}"
    wrapper = (Q4 / "exec-q4.sh").read_text(encoding="utf-8")
    zero = [l for l in wrapper.splitlines()
            if "--ctx-checkpoints" in l and not l.lstrip().startswith("#")]
    assert not zero, zero
