"""Testes offline do quant único do 35B (t2172): IQ3_S nas DUAS pontas da migração v4.

Sem GPU, sem rede, sem produção. O que fica provado:

* o drop-in `iq3s.conf` da `u-hip-35b` carrega `/etc/u-hip/35b.iq3s.env` **depois** do
  `/etc/u-hip/35b.env` (é o que faz o `U_HIP_MODEL` do IQ3_S vencer sem editar a receita
  t2118/t2135) e aponta o GGUF exato do IQ3_S;
* o instalador (`install-iq3s.sh`) tem rollback literal (`--uninstall --yes`) e nunca
  inicia/habilita/reinicia a unit; o `--verify` compara o `U_HIP_MODEL` do env com o GGUF
  esperado;
* a config do pool declara **o mesmo** `handoff_model_path`/`handoff_gguf_path` para
  `amd-block-35b` e `rtx3090-35b` — condição `check_v4_compatibility` (t2163 §4.4) para a
  migração v4 entre as pontas; e a sessão de 35B deixa de ser "não existe" no S-35N;
* o contrato do produto 35b continua v4 (q8_0/q8_0) e o `amd-block-35b` continua com
  `engine_id`/`handoff_preset` que a engine de produção anuncia.
"""
from __future__ import annotations

import re
from pathlib import Path

PKG = Path(__file__).resolve().parents[1].parent / "amd" / "hip-35b"
CONF = (Path(__file__).resolve().parents[1] / "deploy" / "config-r1-candidate.yaml")
DROPIN = PKG / "u-hip-35b.service.d" / "iq3s.conf"
ENVFILE = PKG / "35b.iq3s.env"
INSTALLER = PKG / "install-iq3s.sh"
BASE_ENV = PKG / "35b.env"

IQ3S = "/models/qwen3.6-35b-a3b-iq3s/Qwen3.6-35B-A3B-IQ3_S-3.06bpw.gguf"
IQ4XS = "/models/qwen3.6-35b-a3b-iq4xs/Qwen3.6-35B-A3B-IQ4_XS-4.19bpw.gguf"


def _backend_block(text: str, name: str) -> str:
    """Texto do backend `name` do config (do `- name:` ate o proximo `- name:`)."""
    start = text.index("- name: %s" % name)
    nxt = text.find("\n- name:", start + 1)
    return text[start:nxt if nxt > 0 else len(text)]


def test_dropin_carrega_env_do_iq3s_depois_da_receita():
    assert DROPIN.is_file() and ENVFILE.is_file()
    dropin = DROPIN.read_text(encoding="utf-8")
    assert "EnvironmentFile=-/etc/u-hip/35b.iq3s.env" in dropin
    # ordem: a unit principal carrega o 35b.env e os drop-ins vem depois => a ultima vence
    assert "[Service]" in dropin
    env = ENVFILE.read_text(encoding="utf-8")
    models = re.findall(r"^U_HIP_MODEL=(\S+)$", env, re.M)
    assert models == [IQ3S], models


def test_receita_base_intocada():
    base = BASE_ENV.read_text(encoding="utf-8")
    models = re.findall(r"^U_HIP_MODEL=(\S+)$", base, re.M)
    assert models == [IQ4XS], "35b.env tem de continuar na receita t2118 (IQ4_XS)"
    assert "U_HIP_SLOT_SAVE_PATH" not in base


def test_instalador_tem_rollback_literal_e_nao_sobe_unit():
    t = INSTALLER.read_text(encoding="utf-8")
    assert "--uninstall" in t and "--yes" in t and "--verify" in t
    assert 'rm -f "$f"' in t  # rollback = remocao do drop-in e do env
    assert 'install -m 0644 "$src" "$dst"' in t
    # nunca inicia/habilita/reinicia a unit (so em comentario de rollback, nunca executado)
    code = chr(10).join(ln for ln in t.splitlines() if not ln.lstrip().startswith("#"))
    for bad in ("systemctl start", "systemctl enable", "systemctl restart"):
        assert bad not in code, bad
    assert "daemon-reload" in t
    assert IQ3S in t


def test_config_do_pool_une_as_pontas_do_35b():
    text = CONF.read_text(encoding="utf-8")
    amd = _backend_block(text, "amd-block-35b")
    n3090 = _backend_block(text, "rtx3090-35b")
    assert IQ3S in amd and IQ3S in n3090
    assert IQ4XS not in amd, "o par AMD nao pode mais anunciar o IQ4_XS no contrato v4"
    for key in ("handoff_gguf_path", "handoff_model_path"):
        va = re.search(r"^\s+%s:\s*(\S+)" % key, amd, re.M)
        vn = re.search(r"^\s+%s:\s*(\S+)" % key, n3090, re.M)
        assert va and vn and va.group(1) == vn.group(1) == IQ3S, (key, va, vn)
    # contrato por produto continua v4 e q8_0/q8_0 (o mesmo preset das duas engines)
    assert re.search(r'"35b":\s*\n\s+family: mainline-v1\.0\.0\+fork', text)
    assert re.search(r'"35b":(.|\n)*?cache_type_v: q8_0', text)
    assert "engine_id: amd-block-35b" in amd
    assert "kv-unified: 'false'" in amd
    # a descricao do S-35N nao pode mais dizer que a sessao de 35B do S-MIX "nao existe"
    assert "sao estacionadas/recusadas com 503 claro" not in text


def test_produto_35b_aparece_nos_dois_setups():
    text = CONF.read_text(encoding="utf-8")
    smix = text[text.index("S-MIX:"):text.index("S-35N:")]
    s35n = text[text.index("S-35N:"):text.index("policy:")]
    assert 'product: "35b", backend: amd-block-35b' in smix
    assert 'product: "35b", backend: rtx3090-35b' in s35n
