"""t2142/G4b — variante preparada: o 27B das AMD no Swift 1.5 (sem deploy).

Gate de configuracao da terceira entrega do brief `t-g4b-contrato-pool.md`:

* o candidato `deploy/config-swift15-amd-candidate.yaml` poe as TRES pontas do 27B no
  mesmo GGUF (`swift15-27b-gsqrco-iq3s-mtp/`), que e o da 3090 de producao;
* com ele o veredito de contrato v4 3090<->AMD fica `ok` (era `gguf_sha256_mismatch`);
* nada de producao foi tocado: o preset do mi50-host (`etc/models.ini`) e a config da
  unidade RX (`config-units-rx.yaml`) continuam no Qwen3.8;
* o preset candidato do `mi50-router` e o env candidato da RX carregam o mmproj do
  diretorio do Qwen3.8 (o release do Swift nao traz projetor).
"""
from __future__ import annotations

from pathlib import Path

from pool_proxy import config as cfgmod
from pool_proxy.scheduler import ProductContract, check_v4_compatibility
from pool_proxy.units import EndpointFacts

DEPLOY = Path(__file__).resolve().parents[1] / "deploy"


def _repo_root() -> Path:
    """Sobe ate a raiz do repo (o teste tambem roda em copias de bancada)."""
    for base in Path(__file__).resolve().parents:
        if (base / "containers/amd/mi50-router/etc/models.ini").is_file():
            return base
    raise AssertionError("raiz do repo nao encontrada a partir de %s" % __file__)


REPO = _repo_root()

SWIFT_DIR = "swift15-27b-gsqrco-iq3s-mtp"
SWIFT_GGUF = "/models/%s/Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf" % SWIFT_DIR
SWIFT_SHA = "9aecf1cd41b2cb2f32a74e0d889e33855ebef43b26f43b43feb5720239e677e5"  # SHA256SUMS do release (g4a §5)
QWEN_DIR = "qwen3.8-27b-gsqrco-iq3s-mtp"
QWEN_GGUF = "/models/%s/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf" % QWEN_DIR
QWEN_SHA = "58fd826723939933dc86f45b7fe04545cbc2de1c70f6fe2cdd3858c87a98c12f"
MMPROJ_QWEN = "/models/%s/mmproj-BF16.gguf" % QWEN_DIR

V4 = {
    "contract": "mainline-v1.0.0+fork-cd18e6ef5",
    "family": "mainline-v1.0.0+fork",
    "kv_layout": "upstream-v1.0.0-rotation",
    "state_version": 4,
    "read_versions": [4],
    "write_versions": [4],
}


def _facts(path: str, sha: str, *, ctx_slot: int, np: int, k: str = "q8_0", v: str = "q4_0") -> EndpointFacts:
    return EndpointFacts(model_path=path, gguf_sha256=sha, state_contract=dict(V4),
                         ctx_slot=ctx_slot, np=np, cache_type_k=k, cache_type_v=v)


def _backends(name: str):
    cfg = cfgmod.load(str(DEPLOY / name))
    return {b.name: b for b in cfg.backends}


def test_candidato_poe_as_tres_pontas_do_27b_no_mesmo_swift():
    bs = _backends("config-swift15-amd-candidate.yaml")
    for name in ("rx-27b", "mi50-router", "rtx3090-27b"):
        b = bs[name]
        assert b.handoff_model_path == SWIFT_GGUF, name
        assert b.handoff_gguf_path == SWIFT_GGUF, name
    assert bs["mi50-router"].handoff_model == "mi50-27b"


def test_candidato_preserva_o_kv_do_contrato_por_produto():
    bs = _backends("config-swift15-amd-candidate.yaml")
    presets = [dict(bs[n].handoff_preset) for n in ("rx-27b", "mi50-router", "rtx3090-27b")]
    assert presets[0] == presets[1] == presets[2]
    assert presets[0]["cache-type-k"] == "q8_0"
    assert presets[0]["cache-type-v"] == "q4_0"


def test_veredito_v4_3090_amd_case_com_o_swift_e_nao_com_o_qwen3_8():
    cfg = cfgmod.load(str(DEPLOY / "config-swift15-amd-candidate.yaml"))
    contract = ProductContract(product="27b")
    bs = {b.name: b for b in cfg.backends}
    rtx = _facts(bs["rtx3090-27b"].handoff_gguf_path, SWIFT_SHA, ctx_slot=131072, np=2)
    rx = _facts(bs["rx-27b"].handoff_gguf_path, SWIFT_SHA, ctx_slot=131072, np=2)
    mi50 = _facts(bs["mi50-router"].handoff_gguf_path, SWIFT_SHA, ctx_slot=131072, np=2)

    for target in (rx, mi50):
        verdict = check_v4_compatibility(contract, rtx, target, 16000)
        assert verdict.compatible is True, verdict
        assert verdict.reason == "ok"
        assert verdict.pending_fork_compat is False
        # G4a: o draft MTP viaja no snapshot v4
        assert verdict.mtp_draft_reset_expected is False

    # contra o Qwen3.8 (estado de hoje) o veredito e a pendencia que resta: GGUF diferente
    qwen = _facts(QWEN_GGUF, QWEN_SHA, ctx_slot=131072, np=2)
    before = check_v4_compatibility(contract, rtx, qwen, 16000)
    assert before.compatible is False
    assert before.reason == "gguf_sha256_mismatch"
    assert before.pending_fork_compat is True


def test_producao_intocada_mi50_router_continua_no_qwen3_8():
    ini = (REPO / "containers/amd/mi50-router/etc/models.ini").read_text(encoding="utf-8")
    secao = ini.split("[mi50-27b]", 1)[1].split("\n[", 1)[0]
    assert "model = %s" % QWEN_GGUF in secao
    assert SWIFT_GGUF not in ini


def test_producao_intocada_unidade_rx_continua_no_qwen3_8():
    bs = _backends("config-units-rx.yaml")
    assert bs["rx-27b"].handoff_gguf_path == QWEN_GGUF
    assert bs["mi50-router"].handoff_gguf_path == QWEN_GGUF


def test_preset_candidato_do_router_swift_com_mmproj_do_qwen3_8():
    texto = (REPO / "containers/amd/mi50-router/candidates/models.swift15.candidate.ini").read_text(encoding="utf-8")
    assert "[mi50-27b]" in texto
    corpo = texto.split("[mi50-27b]", 1)[1]
    assert "model = %s" % SWIFT_GGUF in corpo
    assert "mmproj = %s" % MMPROJ_QWEN in corpo
    # mesmo contrato de KV/handoff do preset de producao: so model/mmproj mudam
    producao = (REPO / "containers/amd/mi50-router/etc/models.ini").read_text(encoding="utf-8")
    prod_sec = producao.split("[mi50-27b]", 1)[1].split("\n[", 1)[0]

    def chaves(bloco: str) -> dict[str, str]:
        out = {}
        for linha in bloco.splitlines():
            linha = linha.strip()
            if not linha or linha.startswith(";") or "=" not in linha:
                continue
            k, v = linha.split("=", 1)
            out[k.strip()] = v.strip()
        return out

    cand = chaves(corpo)
    prod = chaves(prod_sec)
    for chave in ("cache-type-k", "cache-type-v", "kv-unified", "ctx-size", "parallel",
                  "spec-type", "spec-draft-n-max", "slot-save-path",
                  "slot-operation-engine-id", "slot-operation-owner", "tensor-split"):
        assert cand[chave] == prod[chave], chave
    assert cand["model"] != prod["model"]
    assert cand["mmproj"] == prod["mmproj"]


def test_env_candidato_da_rx_swift_com_mmproj_do_qwen3_8():
    texto = (REPO / "containers/amd/rx-27b/27b.swift15.candidate.env").read_text(encoding="utf-8")
    assert "U_RX_MODEL=%s" % SWIFT_GGUF in texto
    assert "U_RX_MMPROJ=%s" % MMPROJ_QWEN in texto
    base = (REPO / "containers/amd/rx-27b/27b.env").read_text(encoding="utf-8")
    assert "U_RX_MODEL=%s" % QWEN_GGUF in base
