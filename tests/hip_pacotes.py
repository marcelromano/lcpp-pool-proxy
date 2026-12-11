"""Pacotes de engine HIP do parque: dados e duplos compartilhados (t2529/F-448).

Os testes `tests/test_t2143_u_hip_35b.py` e `tests/test_t2179_hip27b.py` nasceram como duas
copias do MESMO contrato de wrapper de engine (argv, pins, Tensile, VRAM, gate termico),
parametrizadas por acidente em dois arquivos. Este modulo e' a fonte unica:

* `P35`/`P27` — o que **difere por produto** como DADO (prefixo de env, secao do preset,
  ctx/np/cache/KV, `Conflicts=`, pins, tokens proprios do argv, mutacoes que o wrapper tem de
  recusar);
* os duplos do pacote (`fake_engine`, `fake_drm`, `base_env`, `pin_env`) e o runner do
  wrapper, que eram duplicados byte a byte nos dois arquivos.

Os testes genericos vivem em `tests/test_t2529_u_hip_contrato.py` (uma funcao -> dois casos,
um por produto). O que e' **proprio de um produto** (config do pool/`S-MIX`, proposta `S-AG`,
slot-ops do 27B, `U_HIP_PP_OFF` do 35B) continua no arquivo daquele produto, importando
daqui os dados e os duplos.

Nada aqui e' coletado pelo pytest (nome sem `test_`); a guarda de fakes
(`tests/test_suite_layout.py::test_fakes_live_in_bench`) olha classes `Fake*`, e estes duplos
sao scripts de shell falsos + funcoes, como ja' eram nos dois arquivos originais.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]          # containers/pool-proxy
AMD = HERE.parent / "amd"
#: os pacotes `hip-35b`/`hip-27b` vivem no monorepo (`containers/amd`), fora do export publico.
#: Sem eles, os testes que dependem de unit/env/preset reais pulam com motivo (ver t2529).
AMD_DISPONIVEL = (AMD / "hip-35b").is_dir() and (AMD / "hip-27b").is_dir()

RX_UUID = "GPU-2d4056c3af2f7817"
MI50_UUID = "GPU-13e83841732c730c"


@dataclass(frozen=True)
class Pacote:
    """Diferencas POR PRODUTO do contrato do wrapper (o resto e' o mesmo teste)."""

    nome: str                      # '35b' / '27b'
    dirname: str                   # containers/amd/hip-<nome>
    prefixo: str                   # prefixo das variaveis de ambiente (U_HIP / U_HIP27)
    env: str                       # EnvironmentFile do pacote
    preset: str                    # preset.ini do pacote
    secao: str                     # secao do preset (dialeto do parkpipe)
    unit: str                      # unit systemd
    alias: str
    ctx: int
    np: int
    cache_k: str
    cache_v: str
    kv_unified: bool               # contrato de producao: True = --kv-unified
    conflicts: str                 # linha `Conflicts=` exata da unit
    exec_pre: str
    exec_start: str
    env_file_unit: str
    port: str
    spec_max_slots: str
    server_pin: str                # prefixo do sha256 pinado no env
    lib_pin: str
    tensile: str
    fallback_count: str
    #: tokens do argv que SO' este produto tem (o resto e' comum e sai do env)
    argv_extra: tuple[str, ...] = ()
    #: chaves do preset que SO' este produto declara
    preset_extra: tuple[str, ...] = ()
    #: chaves do preset que este produto NAO pode ter (segunda verdade)
    preset_ausente: tuple[str, ...] = ()
    #: o preset declara `--n-cpu-moe 0` em comentario (o dialeto nao representa o par)
    preset_comenta_ncpu: bool = False
    #: `-ts` vem do env (fixo) ou e' derivado da VRAM livre no start
    ts_origem: str = "derivado"    # 'env' | 'derivado'
    #: (sufixo da variavel, valor injetado, agulha no stderr/stdout) que o wrapper RECUSA
    recusas: tuple[tuple[str, str, str], ...] = ()
    #: (arquivo, trecho) que a unit/env precisam provar alem do comum
    unit_extra: tuple[tuple[Path, str], ...] = ()
    #: trechos que o instalador do pacote NAO pode ter (nunca habilitar/startar sozinho)
    install_proibido: tuple[str, ...] = ("systemctl enable", "systemctl start")
    #: trecho que o instalador PRECISA ter (instalada desabilitada)
    install_exige: tuple[str, ...] = ()

    @property
    def pkg(self) -> Path:
        return AMD / self.dirname

    def var(self, nome: str) -> str:
        """`var('CTX')` -> `U_HIP_CTX` / `U_HIP27_CTX`."""
        return f"{self.prefixo}_{nome}"

    @property
    def kv_flag(self) -> str:
        return "--kv-unified" if self.kv_unified else "--no-kv-unified"


P35 = Pacote(
    nome="35b",
    dirname="hip-35b",
    prefixo="U_HIP",
    env="35b.env",
    preset="35b.preset.ini",
    secao="qwen35b-mhip",
    unit="u-hip-35b.service",
    alias="qwen3.6-35b-mhip",
    ctx=786432,
    np=3,
    cache_k="q8_0",
    cache_v="q8_0",
    kv_unified=False,
    conflicts="Conflicts=u-rx-27b.service",
    exec_pre="/usr/local/lib/u-hip/thermal-gate.sh",
    exec_start="/usr/local/lib/u-hip/exec-35b.sh",
    env_file_unit="/etc/servico.env",
    port="8005",
    spec_max_slots="1",
    server_pin="6725b4e5",
    lib_pin="933d0df7",
    tensile="/opt/rocm-t2118-tensile",
    fallback_count="54",
    argv_extra=("-ot t1914_nomatch=CPU", "--cache-ram 8192"),
    preset_extra=("tensor-split", "cache-ram"),
    preset_comenta_ncpu=True,
    ts_origem="env",
    recusas=(("PP_OFF", "invalid", "U_HIP_PP_OFF"),
             ("CACHE_TYPE_V", "q4_0", "cache-type")),
    unit_extra=((AMD / "rx-27b" / "u-rx-27b.service", "Conflicts=u-hip-35b.service"),),
    install_exige=("systemctl disable u-hip-35b.service",),
)

P27 = Pacote(
    nome="27b",
    dirname="hip-27b",
    prefixo="U_HIP27",
    env="27b.env",
    preset="27b.preset.ini",
    secao="qwen27b-mhip",
    unit="u-hip-27b.service",
    alias="qwen3.8-27b-mhip",
    ctx=131072,
    np=2,
    cache_k="q8_0",
    cache_v="q4_0",
    kv_unified=True,
    conflicts="Conflicts=u-rx-27b.service u-hip-35b.service",
    exec_pre="/usr/local/lib/u-hip27/thermal-gate.sh",
    exec_start="/usr/local/lib/u-hip27/exec-27b.sh",
    env_file_unit="/etc/servico.env",
    port="8005",
    spec_max_slots="0",
    server_pin="bd46c16b",
    lib_pin="13995f4d",
    tensile="/opt/rocm-t2118-tensile",
    fallback_count="54",
    argv_extra=("--spec-draft-n-max 2",),
    preset_ausente=("tensor-split",),
    ts_origem="derivado",
    recusas=(("CACHE_TYPE_K", "q4_0", "cache-type-k"),
             ("CACHE_TYPE_V", "q5_1", "cache-type-v"),
             ("KV_UNIFIED", "0", "kv-unified")),
)

PACKAGES = (P35, P27)
PACOTE_PARAMS = [(p.nome, p) for p in PACKAGES]


# ------------------------------------------------------------------ leitura do pacote
def env_file(path: Path) -> dict[str, str]:
    """Le um EnvironmentFile do systemd (`K=V`, `#` comenta) sem shell."""
    out: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        chave, _, valor = line.partition("=")
        out[chave.strip()] = valor.strip()
    return out


def pacote_env(p: Pacote) -> dict[str, str]:
    return env_file(p.pkg / p.env)


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bashpath(p) -> str:
    """Caminho visivel para o bash do teste (no Linux e' o proprio; no MSYS, `cygpath -u`)."""
    p = Path(str(p))
    if os.name == "nt":
        try:
            out = subprocess.run(["cygpath", "-u", str(p)], capture_output=True, text=True,
                                 timeout=20)
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return p.as_posix()


def preset_expect(p: Pacote, env: dict[str, str]) -> dict[str, str]:
    """Chaves do preset que TEM de espelhar o env (o contrato que o parkpipe aprova)."""
    v = p.var
    expect = {
        "model": env[v("MODEL")],
        "mmproj": env[v("MMPROJ")],
        "ctx-size": env[v("CTX")],
        "n-gpu-layers": env[v("NGL")],
        "split-mode": env[v("SPLIT_MODE")],
        "parallel": env[v("NP")],
        "cache-type-k": env[v("CACHE_TYPE_K")],
        "cache-type-v": env[v("CACHE_TYPE_V")],
        "spec-type": env[v("SPEC_TYPE")],
        "batch-size": env[v("BATCH")],
        "ubatch-size": env[v("UBATCH")],
        "threads": env[v("THREADS")],
        "threads-batch": env[v("THREADS")],
        "host": env[v("HOST")],
        "port": env[v("PORT")],
        "alias": env[v("ALIAS")],
        "flash-attn": "on",
        "metrics": "true",
        "jinja": "true",
    }
    if "tensor-split" in p.preset_extra:      # o 35B fixa -ts no preset; o 27B deriva
        expect["tensor-split"] = env[v("TENSOR_SPLIT")]
    if "cache-ram" in p.preset_extra:
        expect["cache-ram"] = env[v("CACHE_RAM")]
    return expect


def ts_esperado(p: Pacote, env: dict[str, str]) -> str:
    """Valor de `-ts` que o wrapper tem de montar (fixo do env ou derivado da VRAM)."""
    if p.ts_origem == "env":
        return env[p.var("TENSOR_SPLIT")]
    # derivado: RX 20 GiB / MI50 16 GiB (fake_drm) -> 0.556,0.444
    return "0.556,0.444"


def argv_esperado(p: Pacote, env: dict[str, str]) -> tuple[str, ...]:
    """Tokens do argv de exec do wrapper (os comuns saem do env; os proprios, do pacote)."""
    v = p.var
    return (
        f"-c {env[v('CTX')]}",
        f"-np {env[v('NP')]}",
        p.kv_flag,
        f"-ctk {env[v('CACHE_TYPE_K')]}",
        f"-ctv {env[v('CACHE_TYPE_V')]}",
        "-fa on",
        "--spec-type draft-mtp",
        f"-b {env[v('BATCH')]}",
        f"-ub {env[v('UBATCH')]}",
        "--split-mode layer",
        f"-ts {ts_esperado(p, env)}",
        "--n-cpu-moe 0",
        f"-ngl {env[v('NGL')]}",
        f"--host {env[v('HOST')]}",
        f"--port {env[v('PORT')]}",
        "--metrics",
        "--jinja",
        f"-a {env[v('ALIAS')]}",
    ) + p.argv_extra


# ------------------------------------------------------------------ duplos do pacote
def fake_engine(tmp: Path) -> Path:
    """Engine falsa: um script que imprime o argv, com o sha que o env pinar."""
    bindir = tmp / "bin"
    bindir.mkdir()
    server = bindir / "llama-server"
    server.write_text("#!/bin/sh\necho FAKE-SERVER\n", encoding="utf-8")
    server.chmod(0o755)
    (bindir / "libggml-hip.so.1.0.0").write_bytes(b"\x7fELF-fake")
    tensile = tmp / "tensile"
    tensile.mkdir()
    for i in range(54):
        (tensile / f"TensileLibrary_Type_{i:02d}_fallback.dat").write_bytes(b"dat")
    return bindir


def fake_drm(tmp: Path, *, rx_used_b: int = 0, mi50_used_b: int = 0) -> Path:
    """sysfs falso: RX (card1) com 20 GiB e MI50 (card0) com 16 GiB.

    `unique_id` sem o prefixo `GPU-` (e' o que o gate casa). Os dois produtos leem a mesma
    arvore: o 35B so' a VRAM USADA; o 27B deriva `-ts` do total menos usado.
    """
    drm = tmp / "drm"
    for name, uuid, total, used in (
            ("card0", MI50_UUID, 16 * 2 ** 30, mi50_used_b),
            ("card1", RX_UUID, 20 * 2 ** 30, rx_used_b)):
        d = drm / name / "device"
        d.mkdir(parents=True)
        (d / "unique_id").write_text(uuid[4:], encoding="utf-8")
        (d / "mem_info_vram_total").write_text(str(total), encoding="utf-8")
        (d / "mem_info_vram_used").write_text(str(used), encoding="utf-8")
    return drm


def base_env(p: Pacote, tmp: Path, *, bindir: Path, drm: Path) -> dict[str, str]:
    """Ambiente do wrapper: env do pacote + seams de teste + caminhos falsos."""
    env = {k: os.environ[k] for k in ("PATH", "HOME") if k in os.environ}
    env.update(env_file(p.pkg / p.env))
    v = p.var
    # caminhos na forma que o bash enxerga (backslash e' escape de glob)
    env[v("BINDIR")] = bashpath(bindir)
    env[v("DRM_ROOT")] = bashpath(drm)
    env[v("KFD")] = bashpath(tmp / "kfd")
    env[v("MODEL")] = bashpath(tmp / "model.gguf")
    env[v("MMPROJ")] = bashpath(tmp / "mmproj.gguf")
    env[v("TENSILE_LIBPATH")] = bashpath(tmp / "tensile")
    # caminhos nativos (Windows) para o proprio teste ler/hashear os arquivos falsos
    env["_TEST_BINDIR"] = str(bindir)
    env["_TEST_TENSILE"] = str(tmp / "tensile")
    (tmp / "kfd").write_text("", encoding="utf-8")
    (tmp / "model.gguf").write_bytes(b"gguf")
    (tmp / "mmproj.gguf").write_bytes(b"gguf")
    # numactl falso: so publica o argv e o env que o wrapper exportou
    fakeb = tmp / "fakebin"
    fakeb.mkdir(exist_ok=True)
    numactl = fakeb / "numactl"
    numactl.write_text('#!/bin/sh\necho "NUMACTL $*"\n'
                       'echo "SPEC_MAX_SLOTS=$LLAMA_SPEC_MAX_SLOTS"\n'
                       'echo "TENSILE=$ROCBLAS_TENSILE_LIBPATH"\n', encoding="utf-8")
    numactl.chmod(0o755)
    env["PATH"] = f"{bashpath(fakeb)}:{env.get('PATH', '')}"
    return env


def run_wrapper(p: Pacote, env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(p.pkg / f"exec-{p.nome}.sh")], env=env,
                          capture_output=True, text=True, timeout=120)


def run_thermal_gate(p: Pacote, env: dict[str, str]) -> subprocess.CompletedProcess:
    """Roda o `thermal-gate.sh` do pacote (o `ExecStartPre` da unit)."""
    return subprocess.run(["bash", str(p.pkg / "thermal-gate.sh")], env=env,
                          capture_output=True, text=True, timeout=120)


def pin_env(p: Pacote, env: dict[str, str], *, server_sha=None, tensile_set=None,
            policy: str = "fail") -> dict[str, str]:
    """Ajusta os pins do env aos alvos falsos (o teste prova o pin, nao o valor)."""
    v = p.var
    bindir = Path(env["_TEST_BINDIR"])
    env[v("SERVER_SHA256")] = server_sha or sha256(bindir / "llama-server")
    env[v("LIBGGML_HIP_SHA256")] = sha256(bindir / "libggml-hip.so.1.0.0")
    tensile = Path(env["_TEST_TENSILE"])
    if tensile_set is None:
        out = subprocess.run(["bash", "-c", "sha256sum *_fallback.dat | sha256sum"],
                             cwd=tensile, capture_output=True, text=True, check=True)
        tensile_set = out.stdout.split()[0]
    env[v("TENSILE_SET_SHA256")] = tensile_set
    env[v("TENSILE_FALLBACK_COUNT")] = "54"
    env[v("SHA256_POLICY")] = policy
    return env


def argv_do_run(run: subprocess.CompletedProcess) -> str:
    """A linha `NUMACTL ...` que o wrapper produziu (o argv que o binario receberia)."""
    return [ln for ln in run.stdout.splitlines() if ln.startswith("NUMACTL")][0]


def thermal_env(p: Pacote) -> dict[str, str]:
    """Ambiente do `thermal-gate.sh` (sem os seams do wrapper)."""
    env = {k: os.environ[k] for k in ("PATH",) if k in os.environ}
    env.update(env_file(p.pkg / p.env))
    return env
