"""Testes offline do pacote `u-hip-27b` (27B M-HIP RX+MI50) e da proposta de setup S-AG — t2179/G2.

Sem GPU, sem rede, sem produção, sem host:

* a proposta `deploy/setups/s-ag-mhip.yaml` carrega no parser real (`config.load`) e move o 27B
  do S-AG/S-35N para o par M-HIP (`amd-block-27b`, :8005, unit `u-hip-27b`), com atuador e
  ponte de saúde amarrados à unit nova e o contrato v4 no GGUF do Swift 1.5;
* o pacote da engine (`containers/amd/hip-27b/`) é coerente: `27b.env`, `27b.preset.ini` e o
  argv do `exec-27b.sh` dizem o MESMO contrato (o do 27B de produção), e a unit tem
  `Conflicts=` nas duas engines que já existem no rx-host (`u-rx-27b`, `u-hip-35b`);
* `exec-27b.sh` é fail-closed no que importa (placa errada, artefato fora do pin, Tensile
  incompleto, contrato reduzido — inclusive `--no-kv-unified` —, VRAM de outro dono) e deriva
  `-ts` da VRAM livre quando `U_HIP27_TS` está vazio;
* `thermal-gate.sh` aponta o gate COMPARTILHADO da u-rx para a RX, tolera o DPM assentar e
  falha fechado no fim.

Os "seams" de teste (`U_HIP27_DRM_ROOT`, `U_HIP27_KFD`, `U_HIP27_THERMAL_CHECK`) existem só
para isso.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

import pytest

from pool_proxy import config as cfgmod

HERE = Path(__file__).resolve().parents[1]          # containers/pool-proxy
AMD = HERE.parent / "amd"
PKG = AMD / "hip-27b"
PROPOSAL = HERE / "deploy" / "setups" / "s-ag-mhip.yaml"

RX_UUID = "GPU-2d4056c3af2f7817"
MI50_UUID = "GPU-13e83841732c730c"
SWIFT = ("/models/swift15-27b-gsqrco-iq3s-mtp/"
         "Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf")
MMPROJ = "/models/qwen3.8-27b-gsqrco-iq3s-mtp/mmproj-BF16.gguf"


# ------------------------------------------------------------------ helpers
def env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        k, _, v = line.partition("=")
        out[k.strip()] = v.strip()
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bashpath(p) -> str:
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


def load_cfg():
    assert PROPOSAL.is_file(), f"proposta ausente: {PROPOSAL}"
    return cfgmod.load(str(PROPOSAL))


# ------------------------------------------------------------------ proposta no pool
def test_proposta_carrega_e_move_o_27b_para_o_par_mhip():
    cfg = load_cfg()
    units = cfg.settings.units
    assert units.enabled is True
    assert set(units.modes) >= {"S-AG", "S-MIX", "S-35N", "M-sep"}
    s_ag = {(p.product, p.backend, tuple(p.units))
            for p in units.modes["S-AG"].placements}
    assert s_ag == {("27b", "rtx3090-27b", ("u-3090",)),
                    ("27b", "amd-block-27b", ("u-rx", "u-mi50"))}
    s_35n = {(p.product, p.backend, tuple(p.units))
             for p in units.modes["S-35N"].placements}
    assert s_35n == {("35b", "rtx3090-35b", ("u-3090",)),
                     ("27b", "amd-block-27b", ("u-rx", "u-mi50"))}
    # S-MIX não muda (o par continua servindo o 35B)
    s_mix = {(p.product, p.backend) for p in units.modes["S-MIX"].placements}
    assert s_mix == {("27b", "rtx3090-27b"), ("35b", "amd-block-35b")}
    # o par de 27B é o bloco (u-rx + u-mi50): a troca troca os DOIS processos
    assert units.modes["S-AG"].block is True and units.modes["S-35N"].block is True


def test_proposta_amarra_atuador_e_ponte_de_saude_da_unit_nova():
    units = load_cfg().settings.units
    # atuador: sem esta entrada o pool não sobe/derruba a `u-hip-27b`
    assert units.actuator.enabled is True
    eng = units.actuator.engines.get("amd-block-27b")
    assert eng is not None and eng.unit == "u-hip-27b"
    assert eng.host.endswith("rx-host")
    # ponte de saúde: o mapeamento do backend tem de ser a unit NOVA
    bridges = [b for b in units.scheduler.health_bridges
               if "rx-host" in getattr(b, "url", "")]
    assert bridges, "proposta sem ponte do rx-host"
    assert bridges[0].engines["amd-block-27b"] == "u-hip-27b"


def test_backend_amd_block_27b_herda_o_contrato_v4_do_27b():
    cfg = load_cfg()
    backends = {b.name: b for b in cfg.backends}
    b27 = backends["amd-block-27b"]
    rx = backends["rx-27b"]
    env = env_file(PKG / "27b.env")
    assert b27.url.endswith(":" + env["U_HIP27_PORT"])
    assert b27.ctx_max == int(env["U_HIP27_CTX"]) == 131072
    assert b27.np == int(env["U_HIP27_NP"]) == 2
    assert b27.model_aliases == {"local/pool": env["U_HIP27_ALIAS"],
                                 "qwen3.8-27b": env["U_HIP27_ALIAS"]}
    assert b27.engine_id == "amd-block-27b"
    # contrato v4: MESMO caminho de GGUF que a produção da 3090/RX (senão
    # `gguf_sha256_mismatch` e a sessão cai em prefill frio)
    assert b27.handoff_model_path == rx.handoff_model_path == SWIFT
    assert b27.handoff_gguf_path == rx.handoff_gguf_path == SWIFT
    assert b27.handoff_preset == {"cache-type-k": "q8_0", "cache-type-v": "q4_0",
                                  "kv-unified": "true"}
    assert env["U_HIP27_MODEL"] == SWIFT


# ------------------------------------------------------------------ coesão pacote × preset
def test_env_e_preset_dizem_o_mesmo_contrato():
    from parkpipe import preset_contract

    env = env_file(PKG / "27b.env")
    data = preset_contract.read_preset(PKG / "27b.preset.ini")
    assert "qwen27b-mhip" in data["sections"]
    sec = data["sections"]["qwen27b-mhip"]
    expect = {
        "model": env["U_HIP27_MODEL"],
        "mmproj": env["U_HIP27_MMPROJ"],
        "ctx-size": env["U_HIP27_CTX"],
        "n-gpu-layers": env["U_HIP27_NGL"],
        "split-mode": env["U_HIP27_SPLIT_MODE"],
        "parallel": env["U_HIP27_NP"],
        "cache-type-k": env["U_HIP27_CACHE_TYPE_K"],
        "cache-type-v": env["U_HIP27_CACHE_TYPE_V"],
        "spec-type": env["U_HIP27_SPEC_TYPE"],
        "batch-size": env["U_HIP27_BATCH"],
        "ubatch-size": env["U_HIP27_UBATCH"],
        "threads": env["U_HIP27_THREADS"],
        "threads-batch": env["U_HIP27_THREADS"],
        "host": env["U_HIP27_HOST"],
        "port": env["U_HIP27_PORT"],
        "alias": env["U_HIP27_ALIAS"],
        "flash-attn": "on",
        "metrics": "true",
        "jinja": "true",
    }
    for key, want in expect.items():
        assert sec.get(key) == want, f"preset[{key}]={sec.get(key)!r} != env {want!r}"
    # o 27B de produção é `--kv-unified` (oposto do 35B M-HIP)
    assert sec["kv-unified"] == "true" and env["U_HIP27_KV_UNIFIED"] == "1"
    assert "--kv-unified" in preset_contract.section_argv(sec)["argv"]
    assert "--no-kv-unified" not in preset_contract.section_argv(sec)["argv"]
    # `-ts` é derivado em runtime: não pode estar fixo no preset (seria uma segunda verdade)
    assert "tensor-split" not in sec


def test_unit_amarra_gate_pins_e_exclusao_mutua():
    unit = (PKG / "u-hip-27b.service").read_text(encoding="utf-8")
    env = env_file(PKG / "27b.env")
    # uma GPU, uma engine: as TRÊS engines do rx-host se excluem
    assert "Conflicts=u-rx-27b.service u-hip-35b.service" in unit
    assert "ExecStartPre=/usr/local/lib/u-hip27/thermal-gate.sh" in unit
    assert "ExecStart=/usr/local/lib/u-hip27/exec-27b.sh" in unit
    assert "EnvironmentFile=/etc/u-hip27/27b.env" in unit
    assert "WantedBy=multi-user.target" in unit
    gate = (PKG / "thermal-gate.sh").read_text(encoding="utf-8")
    assert "/usr/local/lib/u-rx/thermal-check.sh" in gate
    assert env["ROCR_VISIBLE_DEVICES"] == f"{RX_UUID},{MI50_UUID}"
    assert env["U_HIP27_PORT"] == "8005"
    assert env["U_HIP27_CTX"] == "131072" and env["U_HIP27_NP"] == "2"
    assert env["U_HIP27_CACHE_TYPE_K"] == "q8_0"
    assert env["U_HIP27_CACHE_TYPE_V"] == "q4_0"      # contrato de produção do 27B
    assert env["U_HIP27_KV_UNIFIED"] == "1"
    assert env["U_HIP27_SPEC_DRAFT_N_MAX"] == "2"
    assert env["U_HIP27_TS"] == ""                   # derivado da VRAM livre
    assert env["U_HIP27_SHA256_POLICY"] == "fail"
    assert env["U_HIP27_TENSILE_LIBPATH"] == "/opt/rocm-t2118-tensile"
    assert env["U_HIP27_TENSILE_FALLBACK_COUNT"] == "54"
    assert env["U_HIP27_SERVER_SHA256"].startswith("bd46c16b")     # g4a (u-rx-27b)
    assert env["U_HIP27_LIBGGML_HIP_SHA256"].startswith("13995f4d")
    install = (PKG / "install-rx.sh").read_text(encoding="utf-8")
    assert "systemctl enable" not in install and "systemctl start" not in install


def test_slotops_casa_o_engine_id_do_backend():
    env = env_file(PKG / "27b.slotops.env")
    assert env["U_HIP27_SLOT_OP_ENGINE_ID"] == "amd-block-27b"
    assert env["U_HIP27_SLOT_OP_OWNER"] == "proxy"
    assert env["U_HIP27_SLOT_SAVE_PATH"].endswith("/kvslots/handoff")
    dropin = (PKG / "u-hip-27b.service.d" / "slotops.conf").read_text(encoding="utf-8")
    assert "EnvironmentFile=/etc/u-hip27/27b.slotops.env" in dropin
    backends = {b.name: b for b in load_cfg().backends}
    assert backends["amd-block-27b"].engine_id == env["U_HIP27_SLOT_OP_ENGINE_ID"]


# ------------------------------------------------------------------ wrapper (fail-closed)
def fake_engine(tmp: Path) -> Path:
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


def fake_drm(tmp: Path, *, rx_used_b: int = 0) -> Path:
    """sysfs falso: RX (card1) com 20 GiB e MI50 (card0) com 16 GiB; `unique_id` sem `GPU-`."""
    drm = tmp / "drm"
    for name, uuid, total, used in (
            ("card0", MI50_UUID, 16 * 2 ** 30, 0),
            ("card1", RX_UUID, 20 * 2 ** 30, rx_used_b)):
        d = drm / name / "device"
        d.mkdir(parents=True)
        (d / "unique_id").write_text(uuid[4:], encoding="utf-8")
        (d / "mem_info_vram_total").write_text(str(total), encoding="utf-8")
        (d / "mem_info_vram_used").write_text(str(used), encoding="utf-8")
    return drm


def base_env(tmp: Path, *, bindir: Path, drm: Path) -> dict[str, str]:
    env = {k: os.environ[k] for k in ("PATH", "HOME") if k in os.environ}
    env.update(env_file(PKG / "27b.env"))
    env["U_HIP27_BINDIR"] = bashpath(bindir)
    env["U_HIP27_DRM_ROOT"] = bashpath(drm)
    env["U_HIP27_KFD"] = bashpath(tmp / "kfd")
    env["U_HIP27_MODEL"] = bashpath(tmp / "model.gguf")
    env["U_HIP27_MMPROJ"] = bashpath(tmp / "mmproj.gguf")
    env["U_HIP27_TENSILE_LIBPATH"] = bashpath(tmp / "tensile")
    env["_TEST_BINDIR"] = str(bindir)
    env["_TEST_TENSILE"] = str(tmp / "tensile")
    (tmp / "kfd").write_text("", encoding="utf-8")
    (tmp / "model.gguf").write_bytes(b"gguf")
    (tmp / "mmproj.gguf").write_bytes(b"gguf")
    fakeb = tmp / "fakebin"
    fakeb.mkdir(exist_ok=True)
    numactl = fakeb / "numactl"
    numactl.write_text('#!/bin/sh\necho "NUMACTL $*"\n'
                       'echo "SPEC_MAX_SLOTS=$LLAMA_SPEC_MAX_SLOTS"\n'
                       'echo "TENSILE=$ROCBLAS_TENSILE_LIBPATH"\n', encoding="utf-8")
    numactl.chmod(0o755)
    env["PATH"] = f"{bashpath(fakeb)}:{env.get('PATH', '')}"
    return env


def run_wrapper(env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(PKG / "exec-27b.sh")], env=env, capture_output=True,
                          text=True, timeout=120)


def pin_env(env: dict[str, str], *, server_sha=None, tensile_set=None,
            policy="fail") -> dict[str, str]:
    bindir = Path(env["_TEST_BINDIR"])
    env["U_HIP27_SERVER_SHA256"] = server_sha or sha256(bindir / "llama-server")
    env["U_HIP27_LIBGGML_HIP_SHA256"] = sha256(bindir / "libggml-hip.so.1.0.0")
    tensile = Path(env["_TEST_TENSILE"])
    if tensile_set is None:
        out = subprocess.run(["bash", "-c", "sha256sum *_fallback.dat | sha256sum"],
                             cwd=tensile, capture_output=True, text=True, check=True)
        tensile_set = out.stdout.split()[0]
    env["U_HIP27_TENSILE_SET_SHA256"] = tensile_set
    env["U_HIP27_TENSILE_FALLBACK_COUNT"] = "54"
    env["U_HIP27_SHA256_POLICY"] = policy
    return env


def test_wrapper_monta_o_argv_do_27b_mhip(tmp_path):
    bindir = fake_engine(tmp_path)
    env = pin_env(base_env(tmp_path, bindir=bindir, drm=fake_drm(tmp_path)))
    run = run_wrapper(env)
    assert run.returncode == 0, run.stderr
    argv = [ln for ln in run.stdout.splitlines() if ln.startswith("NUMACTL")][0]
    for tok in ("-c 131072", "-np 2", "--kv-unified", "-ctk q8_0", "-ctv q4_0", "-fa on",
                "--spec-type draft-mtp", "--spec-draft-n-max 2", "-b 2048", "-ub 512",
                "--split-mode layer", "--n-cpu-moe 0", "-ngl 99",
                "--host 0.0.0.0", "--port 8005", "--metrics", "--jinja",
                "-a qwen3.8-27b-mhip"):
        assert tok in argv, f"{tok} ausente do argv: {argv}"
    # `-ts` derivado da VRAM LIVRE: RX 20 GiB / MI50 16 GiB -> 0.556,0.444
    assert "-ts 0.556,0.444" in argv, argv
    assert "SPEC_MAX_SLOTS=0" in run.stdout          # política de produção (MTP em 2 slots)
    assert "--cpunodebind=1" in argv and "--membind=1" in argv


def test_wrapper_aceita_ts_explicito_e_slotops(tmp_path):
    bindir = fake_engine(tmp_path)
    slots = tmp_path / "kvslots"
    slots.mkdir()
    env = pin_env(base_env(tmp_path, bindir=bindir, drm=fake_drm(tmp_path)))
    env.update({"U_HIP27_TS": "0.72,0.28",
                "U_HIP27_SLOT_SAVE_PATH": bashpath(slots)})
    run = run_wrapper(env)
    assert run.returncode == 0, run.stderr
    argv = [ln for ln in run.stdout.splitlines() if ln.startswith("NUMACTL")][0]
    assert "-ts 0.72,0.28" in argv
    assert f"--slot-save-path {bashpath(slots)}" in argv
    assert "--slot-operation-owner proxy" in argv
    assert "--slot-operation-engine-id amd-block-27b" in argv


@pytest.mark.parametrize("mutate,needle", [
    (lambda e: e.update(ROCR_VISIBLE_DEVICES=MI50_UUID), "ROCR_VISIBLE_DEVICES"),
    (lambda e: e.update(U_HIP27_CTX="65536"), "ctx"),
    (lambda e: e.update(U_HIP27_NP="1"), "np"),
    (lambda e: e.update(U_HIP27_CACHE_TYPE_K="q4_0"), "cache-type-k"),
    (lambda e: e.update(U_HIP27_CACHE_TYPE_V="q5_1"), "cache-type-v"),
    (lambda e: e.update(U_HIP27_KV_UNIFIED="0"), "kv-unified"),
])
def test_wrapper_recusa_contrato_reduzido(tmp_path, mutate, needle):
    bindir = fake_engine(tmp_path)
    env = pin_env(base_env(tmp_path, bindir=bindir, drm=fake_drm(tmp_path)))
    mutate(env)
    run = run_wrapper(env)
    assert run.returncode != 0
    assert needle in (run.stderr + run.stdout)


def test_wrapper_recusa_pin_fora(tmp_path):
    bindir = fake_engine(tmp_path)
    drm = fake_drm(tmp_path)
    env = pin_env(base_env(tmp_path, bindir=bindir, drm=drm), server_sha="0" * 64)
    run = run_wrapper(env)
    assert run.returncode != 0 and "sha256" in run.stderr
    env = pin_env(base_env(tmp_path, bindir=bindir, drm=drm), server_sha="0" * 64,
                  policy="warn")
    run = run_wrapper(env)
    assert run.returncode == 0 and "AVISO" in run.stderr


def test_wrapper_recusa_tensile_incompleto(tmp_path):
    bindir = fake_engine(tmp_path)
    env = pin_env(base_env(tmp_path, bindir=bindir, drm=fake_drm(tmp_path)),
                  tensile_set="0" * 64)
    run = run_wrapper(env)
    assert run.returncode != 0 and "Tensile" in run.stderr


def test_wrapper_espera_vram_e_desiste(tmp_path):
    bindir = fake_engine(tmp_path)
    drm = fake_drm(tmp_path, rx_used_b=18 * 2 ** 30)
    env = pin_env(base_env(tmp_path, bindir=bindir, drm=drm))
    env["U_HIP27_VRAM_WAIT_S"] = "1"
    run = run_wrapper(env)
    assert run.returncode != 0 and "VRAM ocupada" in run.stderr


def test_thermal_gate_aponta_o_gate_compartilhado_para_a_rx(tmp_path):
    fake = tmp_path / "gate.sh"
    fake.write_text('#!/bin/sh\necho "GATE UUID=$ROCR_VISIBLE_DEVICES CAP=$U_RX_EXPECT_CAP_UW"\n',
                    encoding="utf-8")
    fake.chmod(0o755)
    env = {k: os.environ[k] for k in ("PATH",) if k in os.environ}
    env.update(env_file(PKG / "27b.env"))
    env["U_HIP27_THERMAL_CHECK"] = str(fake)
    run = subprocess.run(["bash", str(PKG / "thermal-gate.sh")], env=env,
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    assert f"GATE UUID={RX_UUID} CAP=238000000" in run.stdout
    env["U_HIP27_THERMAL_CHECK"] = str(tmp_path / "nao-existe.sh")
    run = subprocess.run(["bash", str(PKG / "thermal-gate.sh")], env=env,
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 2 and "gate ausente" in run.stderr


def test_thermal_gate_tolera_o_dpm_assentar(tmp_path):
    state = tmp_path / "n"
    state.write_text("0", encoding="utf-8")
    fake = tmp_path / "gate_flaky.sh"
    lines = [
        "#!/bin/sh",
        f"n=$(cat {state.as_posix()})",
        f"echo $((n + 1)) > {state.as_posix()}",
        '[ "$n" -lt 1 ] && { echo "REGIME FORA DO CONTRATO: pp_dpm_sclk corrente=1" >&2; exit 1; }',
        'echo "OK (cap 238 W, manual, sclk nivel 2)"',
        "exit 0",
    ]
    fake.write_text(chr(10).join(lines) + chr(10), encoding="utf-8")
    fake.chmod(0o755)
    env = {k: os.environ[k] for k in ("PATH",) if k in os.environ}
    env.update(env_file(PKG / "27b.env"))
    env.update({"U_HIP27_THERMAL_CHECK": bashpath(fake), "U_HIP27_THERMAL_WAIT_S": "20",
                "U_HIP27_THERMAL_STEP_S": "1"})
    run = subprocess.run(["bash", str(PKG / "thermal-gate.sh")], env=env,
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    assert "OK (cap 238 W" in run.stdout and "tentativa 2" in run.stderr
    state.write_text("0", encoding="utf-8")
    env["U_HIP27_THERMAL_WAIT_S"] = "0"
    run = subprocess.run(["bash", str(PKG / "thermal-gate.sh")], env=env,
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 1 and "fora do contrato depois de 0s" in run.stderr
