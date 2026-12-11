"""t2738 — passo de build do kernel nativo (`tools/build_tqkern.sh`).

O que este arquivo cobra (brief `ai-docs/briefs/t-cofre-codec-gpu.md`, item 2):

* o build do `tqkern.c` e' **um passo explicito** (`tools/build_tqkern.sh`), com as flags que
  a t2735 provou obrigatorias (`-ffp-contract=off`, `-fno-fast-math`) — sem elas o kernel
  deixa de gravar os mesmos bytes do caminho puro;
* o binario produzido **carrega** pelo carregador real do pacote e responde
  `tq_kernel_version() == 1`; o script recusa publicar um `.so` que nao carrega;
* o sha256 fica ao lado (`libtqkern.so.sha256`) — e' o numero que o deploy leva ao manifesto;
* esta entrada do pacote (`lib/`) e' o primeiro lugar onde o carregador procura, e o
  `/opt/pool-proxy/lib` (destino do deploy) e' o ultimo: os dois estao cobertos.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1]
SCRIPT = PKG / "tools" / "build_tqkern.sh"
FUENTE = PKG / "pool_proxy" / "tqkern.c"

pytestmark = pytest.mark.skipif(
    shutil.which("bash") is None, reason="build_tqkern.sh e' bash")


def _bash() -> str:
    return shutil.which("bash") or "bash"


def _python() -> str:
    return sys.executable


def test_script_existe_e_tem_as_flags_obrigatorias():
    assert SCRIPT.is_file(), SCRIPT
    texto = SCRIPT.read_text(encoding="utf-8")
    assert "-ffp-contract=off" in texto, "FMA mudaria o byte gravado (t2735 §2.2)"
    assert "-fno-fast-math" in texto
    assert "-march=" in texto                      # piso do parque, declarado
    assert "tq_kernel_version" in texto             # o script confere o contrato do kernel
    assert "sha256" in texto
    # `bash -n` (sintaxe) roda no Windows e no Linux
    proc = subprocess.run([_bash(), "-n", str(SCRIPT)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_fonte_do_kernel_esta_no_pacote():
    assert FUENTE.is_file()
    texto = FUENTE.read_text(encoding="utf-8", errors="replace")
    assert "tq_kernel_version" in texto and "tq_encode_rows" in texto


@pytest.mark.skipif(shutil.which("gcc") is None and shutil.which("cc") is None,
                    reason="sem compilador C neste host (o build do control-host tambem nao tem)")
def test_build_produz_binario_que_carrega_e_sha256(tmp_path):
    out = tmp_path / "libtqkern.so"
    env = dict(os.environ, PACKAGE_PY=_python())
    proc = subprocess.run([_bash(), str(SCRIPT), "--out", str(out)], capture_output=True,
                          text=True, env=env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert out.is_file() and out.stat().st_size > 0
    sha_file = Path(str(out) + ".sha256")
    assert sha_file.is_file()
    esperado = sha_file.read_text(encoding="utf-8").split()[0]
    import hashlib
    obtido = hashlib.sha256(out.read_bytes()).hexdigest()
    assert esperado == obtido
    assert "carrega e responde" in (proc.stdout + proc.stderr)
    # o carregador REAL do pacote acha o binario pelo env e responde a versao de contrato
    env2 = dict(os.environ, POOL_PROXY_TQ_KERNEL=str(out), PYTHONPATH=str(PKG))
    proc = subprocess.run([_python(), "-c",
                           "from pool_proxy import tqkern_native as t;"
                           "print(t.describe()['native'], t.describe()['version'])"],
                          capture_output=True, text=True, env=env2, cwd=str(PKG))
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.split() == ["True", "1"]


@pytest.mark.skipif(shutil.which("gcc") is None and shutil.which("cc") is None,
                    reason="sem compilador C neste host")
def test_check_verifica_o_que_existe(tmp_path):
    out = tmp_path / "libtqkern.so"
    env = dict(os.environ, PACKAGE_PY=_python())
    assert subprocess.run([_bash(), str(SCRIPT), "--out", str(out)], capture_output=True,
                          env=env).returncode == 0
    proc = subprocess.run([_bash(), str(SCRIPT), "--out", str(out), "--check"],
                          capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "sha256 confere" in (proc.stdout + proc.stderr)
    # binario adulterado: o --check tem de acusar
    with open(out, "ab") as fh:
        fh.write(b"\0")
    proc = subprocess.run([_bash(), str(SCRIPT), "--out", str(out), "--check"],
                          capture_output=True, text=True, env=env)
    assert proc.returncode == 1
    assert "sha256 do .so" in (proc.stdout + proc.stderr)


def test_ordem_de_busca_do_carregador_cobre_o_pacote_e_o_deploy():
    from pool_proxy import tqkern_native as tk
    busca = [str(p).replace("\\", "/") for p in tk.SEARCH_DIRS]
    assert (Path(tk.__file__).resolve().parents[1] / "lib").as_posix() in busca, busca
    assert any(p.endswith("/opt/pool-proxy/lib") for p in busca), busca
    assert tk.LIB_NAME in ("libtqkern.so", "tqkern.dll")
