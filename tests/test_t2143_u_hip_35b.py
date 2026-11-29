"""Testes offline da unidade `u-hip-35b` (35B M-HIP RX+MI50) e da config S-MIX — t2143/H2.

Sem GPU, sem rede, sem produção, sem host:

* a config preparada (`deploy/config-units-hip35b.yaml`) carrega no parser real e declara o
  S-MIX da H2: 27B na 3090 (`u-3090`) e 35B M-HIP numa unidade própria (`u-hip-35b`, :8005),
  com gate térmico da RX na unidade e `scheduler.rx_thermal_units` apontando para ela;
* o pacote da engine (`containers/amd/hip-35b/`) é coerente: o `35b.env`, o
  `35b.preset.ini` e o argv do `exec-35b.sh` dizem o MESMO contrato (o que o portão
  `parkpipe.preset_contract` aprova é o que a unit roda), e a unit tem `Conflicts=` nos dois
  lados com a `u-rx-27b`;
* `exec-35b.sh` é fail-closed nos casos que importam (placa errada, artefato fora do pin,
  conjunto Tensile incompleto, contrato reduzido, VRAM de outro dono) e monta o argv da
  receita vencedora quando está tudo no contrato — exercitado com `/sys`, `/dev/kfd` e
  `numactl` falsos, sem tocar placa nenhuma;
* `thermal-gate.sh` aponta o gate COMPARTILHADO da u-rx para a RX e falha fechado sem ele.

Os "seams" de teste do wrapper (`U_HIP_DRM_ROOT`, `U_HIP_KFD`, `U_HIP_THERMAL_CHECK`) existem
só para isso e estão comentados lá.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

from pool_proxy import config as cfgmod

HERE = Path(__file__).resolve().parents[1]          # containers/pool-proxy
AMD = HERE.parent / "amd"
PKG = AMD / "hip-35b"
RX_PKG = AMD / "rx-27b"
CFG = HERE / "deploy" / "config-units-hip35b.yaml"

RX_UUID = "GPU-2d4056c3af2f7817"
MI50_UUID = "GPU-13e83841732c730c"


# ------------------------------------------------------------------ helpers
def env_file(path: Path) -> dict[str, str]:
    """Lê um EnvironmentFile do systemd (`K=V`, `#` comenta) sem shell."""
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        k, _, v = line.partition("=")
        out[k.strip()] = v.strip()
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def bashpath(p) -> str:
    """Caminho visível para o bash do teste (no Linux é o próprio; no MSYS, `cygpath -u`)."""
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
    assert CFG.is_file(), f"config preparada ausente: {CFG}"
    return cfgmod.load(str(CFG))


# ------------------------------------------------------------------ config do pool
def test_config_carrega_e_declara_o_s_mix():
    cfg = load_cfg()
    units = cfg.settings.units
    assert units.enabled is True
    assert units.default_mode == "S-MIX"
    assert set(units.modes) == {"S-MIX"}
    mode = units.modes["S-MIX"]
    assert mode.block is True
    placed = {(p.product, p.backend, tuple(p.units)) for p in mode.placements}
    assert placed == {("27b", "rtx3090-27b", ("u-3090",)),
                      ("35b", "amd-block-35b", ("u-hip-35b",))}


def test_35b_e_uma_unidade_propria_com_gate_termico():
    units = load_cfg().settings.units
    u = units.units["u-hip-35b"]
    assert u.arch == "hip"
    assert u.host == "rx"
    # as duas placas no mesmo processo: RX 19,2 + MI50 15,4 GiB
    assert u.vram_gib == pytest.approx(34.6)
    assert u.thermal_gate is True
    assert u.thermal_power_cap_w == 238.0
    assert u.thermal_sclk_mhz == 2075
    # o gate do scheduler olha a unidade do bloco (a RX dela), não a u-rx
    assert units.scheduler.rx_thermal_gate is True
    assert units.scheduler.rx_thermal_units == ["u-hip-35b"]
    assert units.scheduler.rx_thermal_power_cap_w == 238.0
    assert units.scheduler.rx_thermal_sclk_mhz == 2075


def test_produtos_e_backend_do_35b_casam_com_o_contrato_da_unit():
    cfg = load_cfg()
    units = cfg.settings.units
    env = env_file(PKG / "35b.env")
    backend = {b.name: b for b in cfg.backends}["amd-block-35b"]
    assert backend.url.endswith(":" + env["U_HIP_PORT"])
    assert int(env["U_HIP_CTX"]) == 786432
    assert backend.ctx_max == int(env["U_HIP_CTX"]) // int(env["U_HIP_NP"]) == 262144
    assert backend.np == int(env["U_HIP_NP"]) == 3
    assert backend.model_aliases == {"qwen3.6-35b": env["U_HIP_ALIAS"]}
    assert units.products["35b"].ctx_min == 262144
    assert units.products["35b"].prefer[0] == "u-hip-35b"
    anchor = units.modes["S-MIX"].placements
    ctx35 = [p.ctx for p in anchor if p.product == "35b"][0]
    assert ctx35 == 262144
    assert units.handoff.enabled is False
    assert units.admission.enabled is False


@pytest.mark.parametrize("relative", [
    "config-r1-candidate.yaml", "config-units-hip35b.yaml",
    "setups/s-mix.yaml", "setups/s-ag.yaml", "setups/s-ag-mhip.yaml",
    "setups/s-fn.yaml", "setups/s-35n.yaml",
])
def test_ctx_por_slot_em_todos_os_configs_amd(relative):
    env = env_file(PKG / "35b.env")
    cfg = cfgmod.load(str(HERE / "deploy" / relative))
    slot = int(env["U_HIP_CTX"]) // int(env["U_HIP_NP"])
    assert slot == 262144
    backend = next(b for b in cfg.backends if b.name == "amd-block-35b")
    assert backend.ctx_max == slot
    assert backend.np == int(env["U_HIP_NP"]) == 3
    # t2269/F6 t2265: a 3090 tambem passou a 262144/slot, entao o piso compartilhado
    # do produto nao e mais o menor slot entre placas — coincide com a capacidade AMD.
    assert cfg.settings.units.products["35b"].ctx_min == slot
    placements = [p for mode in cfg.settings.units.modes.values()
                  for p in mode.placements if p.backend == "amd-block-35b"]
    assert placements and all(p.ctx == slot for p in placements)


def test_piso_total_permanece_380000():
    wrapper = (PKG / "exec-35b.sh").read_text(encoding="utf-8")
    assert "CTX_MIN=${U_HIP_CTX_MIN:-380000}" in wrapper


# ------------------------------------------------------------------ coesão pacote × preset
def test_env_e_preset_dizem_o_mesmo_contrato():
    from parkpipe import preset_contract

    env = env_file(PKG / "35b.env")
    data = preset_contract.read_preset(PKG / "35b.preset.ini")
    assert "qwen35b-mhip" in data["sections"]
    sec = data["sections"]["qwen35b-mhip"]
    expect = {
        "model": env["U_HIP_MODEL"],
        "mmproj": env["U_HIP_MMPROJ"],
        "ctx-size": env["U_HIP_CTX"],
        "n-gpu-layers": env["U_HIP_NGL"],
        "split-mode": env["U_HIP_SPLIT_MODE"],
        "tensor-split": env["U_HIP_TENSOR_SPLIT"],
        "parallel": env["U_HIP_NP"],
        "cache-type-k": env["U_HIP_CACHE_TYPE_K"],
        "cache-type-v": env["U_HIP_CACHE_TYPE_V"],
        "cache-ram": env["U_HIP_CACHE_RAM"],
        "spec-type": env["U_HIP_SPEC_TYPE"],
        "batch-size": env["U_HIP_BATCH"],
        "ubatch-size": env["U_HIP_UBATCH"],
        "threads": env["U_HIP_THREADS"],
        "threads-batch": env["U_HIP_THREADS"],
        "host": env["U_HIP_HOST"],
        "port": env["U_HIP_PORT"],
        "alias": env["U_HIP_ALIAS"],
        "flash-attn": "on",
        "metrics": "true",
        "jinja": "true",
    }
    for key, want in expect.items():
        assert sec.get(key) == want, f"preset[{key}]={sec.get(key)!r} != env {want!r}"
    # kv-unified=false no preset == --no-kv-unified == U_HIP_KV_UNIFIED=0 no env
    assert sec["kv-unified"] == "false" and env["U_HIP_KV_UNIFIED"] == "0"
    assert "--no-kv-unified" in preset_contract.section_argv(sec)["argv"]
    # plumbing do router não vai ao binário
    assert "stop-timeout" in preset_contract.section_argv(sec)["router_keys"]
    # `--n-cpu-moe 0` não é representável no dialeto (0 vira `--no-flag`): fica declarado em
    # comentário e é conferido no argv do wrapper (test_wrapper_monta_o_argv_do_vencedor).
    assert "n-cpu-moe" not in sec
    presets = (PKG / "35b.preset.ini").read_text(encoding="utf-8")
    assert "--n-cpu-moe 0" in presets  # declarado em comentário (o dialeto não o representa)


def test_unit_e_env_amarram_gate_pins_e_exclusao_mutua():
    unit = (PKG / "u-hip-35b.service").read_text(encoding="utf-8")
    env = env_file(PKG / "35b.env")
    # exclusão mútua com a produção do 27B na RX (a trava de uma GPU por engine)
    assert "Conflicts=u-rx-27b.service" in unit
    assert "After=network-online.target u-rx-27b.service" in unit
    assert "Conflicts=u-hip-35b.service" in (RX_PKG / "u-rx-27b.service").read_text(encoding="utf-8")
    # o gate térmico é ExecStartPre e é o compartilhado, via wrapper
    assert "ExecStartPre=/usr/local/lib/u-hip/thermal-gate.sh" in unit
    assert "ExecStart=/usr/local/lib/u-hip/exec-35b.sh" in unit
    gate = (PKG / "thermal-gate.sh").read_text(encoding="utf-8")
    assert "/usr/local/lib/u-rx/thermal-check.sh" in gate
    # env versionado com as duas placas, o spec e os pins
    assert env["ROCR_VISIBLE_DEVICES"] == f"{RX_UUID},{MI50_UUID}"
    assert env["U_HIP_RX_UUID"] == RX_UUID and env["U_HIP_MI50_UUID"] == MI50_UUID
    assert env["U_HIP_SPEC_MAX_SLOTS"] == "1"
    assert env["U_HIP_PORT"] == "8005"
    assert env["U_HIP_CTX"] == "786432" and env["U_HIP_NP"] == "3"
    assert env["U_HIP_PP_OFF"] == "1"
    assert env["U_HIP_CACHE_TYPE_K"] == env["U_HIP_CACHE_TYPE_V"] == "q8_0"
    assert env["U_HIP_KV_UNIFIED"] == "0"
    assert env["U_HIP_SHA256_POLICY"] == "fail"
    assert env["U_HIP_TENSILE_LIBPATH"] == "/opt/rocm-t2118-tensile"
    assert env["U_HIP_TENSILE_FALLBACK_COUNT"] == "54"
    assert env["U_HIP_SERVER_SHA256"].startswith("6725b4e5")
    assert env["U_HIP_LIBGGML_HIP_SHA256"].startswith("933d0df7")
    assert "EnvironmentFile=/etc/u-hip/35b.env" in unit
    # instalada desabilitada (nunca no boot brigando pela RX)
    assert "WantedBy=multi-user.target" in unit
    install = (PKG / "install-rx.sh").read_text(encoding="utf-8")
    assert "systemctl disable u-hip-35b.service" in install
    assert "systemctl enable" not in install and "systemctl start" not in install


# ------------------------------------------------------------------ wrapper (fail-closed)
def fake_engine(tmp: Path, *, pin_ok=True) -> Path:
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


def fake_drm(tmp: Path) -> Path:
    drm = tmp / "drm"
    # sysfs do amdgpu: `unique_id` é hex SEM o prefixo `GPU-` (é o que o gate casa)
    for name, uuid, dev in (("card0", MI50_UUID, "0x66a1"), ("card1", RX_UUID, "0x744c")):
        d = drm / name / "device"
        d.mkdir(parents=True)
        (d / "unique_id").write_text(uuid[4:], encoding="utf-8")
        (d / "mem_info_vram_used").write_text("0", encoding="utf-8")
    return drm


def base_env(tmp: Path, *, bindir: Path, drm: Path) -> dict[str, str]:
    env = {k: os.environ[k] for k in ("PATH", "HOME") if k in os.environ}
    env.update(env_file(PKG / "35b.env"))
    # caminhos na forma que o bash enxerga (backslash é escape de glob)
    env["U_HIP_BINDIR"] = bashpath(bindir)
    env["U_HIP_DRM_ROOT"] = bashpath(drm)
    env["U_HIP_KFD"] = bashpath(tmp / "kfd")
    env["U_HIP_MODEL"] = bashpath(tmp / "model.gguf")
    env["U_HIP_MMPROJ"] = bashpath(tmp / "mmproj.gguf")
    env["U_HIP_TENSILE_LIBPATH"] = bashpath(tmp / "tensile")
    # caminhos nativos (Windows) para o próprio teste ler/hashear os arquivos falsos
    env["_TEST_BINDIR"] = str(bindir)
    env["_TEST_TENSILE"] = str(tmp / "tensile")
    (tmp / "kfd").write_text("", encoding="utf-8")
    (tmp / "model.gguf").write_bytes(b"gguf")
    (tmp / "mmproj.gguf").write_bytes(b"gguf")
    # numactl falso: só publica o argv e o env que o wrapper exportou
    fakeb = tmp / "fakebin"
    fakeb.mkdir(exist_ok=True)
    numactl = fakeb / "numactl"
    numactl.write_text('#!/bin/sh\necho "NUMACTL $*"\necho "SPEC_MAX_SLOTS=$LLAMA_SPEC_MAX_SLOTS"\n'
                       'echo "TENSILE=$ROCBLAS_TENSILE_LIBPATH"\n', encoding="utf-8")
    numactl.chmod(0o755)
    env["PATH"] = f"{bashpath(fakeb)}:{env.get('PATH', '')}"
    return env


def run_wrapper(env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(PKG / "exec-35b.sh")], env=env, capture_output=True,
                          text=True, timeout=120)


def pin_env(env: dict[str, str], tmp: Path, *, server_sha=None, tensile_set=None,
            policy="fail") -> dict[str, str]:
    """Ajusta os pins do env aos alvos falsos (o teste prova o pin, não o valor)."""
    bindir = Path(env["_TEST_BINDIR"])
    env["U_HIP_SERVER_SHA256"] = server_sha or sha256(bindir / "llama-server")
    env["U_HIP_LIBGGML_HIP_SHA256"] = sha256(bindir / "libggml-hip.so.1.0.0")
    tensile = Path(env["_TEST_TENSILE"])
    if tensile_set is None:
        out = subprocess.run(["bash", "-c", "sha256sum *_fallback.dat | sha256sum"],
                             cwd=tensile, capture_output=True, text=True, check=True)
        tensile_set = out.stdout.split()[0]
    env["U_HIP_TENSILE_SET_SHA256"] = tensile_set
    env["U_HIP_TENSILE_FALLBACK_COUNT"] = "54"
    env["U_HIP_SHA256_POLICY"] = policy
    return env


def test_wrapper_monta_o_argv_do_vencedor(tmp_path):
    bindir = fake_engine(tmp_path)
    env = pin_env(base_env(tmp_path, bindir=bindir, drm=fake_drm(tmp_path)), tmp_path)
    run = run_wrapper(env)
    assert run.returncode == 0, run.stderr
    argv = [ln for ln in run.stdout.splitlines() if ln.startswith("NUMACTL")][0]
    for tok in ("-c 786432", "-np 3", "-ot t1914_nomatch=CPU", "--no-kv-unified", "-ctk q8_0", "-ctv q8_0", "-fa on",
                "--spec-type draft-mtp", "--cache-ram 8192", "-b 2048",
                f"-ub {env['U_HIP_UBATCH']}",
                "--split-mode layer", f"-ts {env['U_HIP_TENSOR_SPLIT']}", "--n-cpu-moe 0", "-ngl 999",
                "--host 0.0.0.0", "--port 8005", "--metrics", "--jinja",
                "-a qwen3.6-35b-mhip"):
        assert tok in argv, f"{tok} ausente do argv: {argv}"
    # a política do c2 é exportada para o processo (não é flag)
    assert "SPEC_MAX_SLOTS=1" in run.stdout
    assert f"TENSILE={bashpath(tmp_path / 'tensile')}" in run.stdout
    # numactl com a afinidade do contrato
    assert "--cpunodebind=1" in argv and "--membind=1" in argv


@pytest.mark.parametrize("pp_off", ["0", None])
def test_wrapper_pp_off_desligado_ou_ausente_preserva_argv(tmp_path, pp_off):
    bindir = fake_engine(tmp_path)
    env = pin_env(base_env(tmp_path, bindir=bindir, drm=fake_drm(tmp_path)), tmp_path)
    if pp_off is None:
        env.pop("U_HIP_PP_OFF")
    else:
        env["U_HIP_PP_OFF"] = pp_off
    run = run_wrapper(env)
    assert run.returncode == 0, run.stderr
    argv = next(ln for ln in run.stdout.splitlines() if ln.startswith("NUMACTL"))
    assert "-ot" not in argv and "t1914_nomatch" not in argv
    assert "-c 786432" in argv and "-np 3" in argv


@pytest.mark.parametrize("mutate,needle", [
    (lambda e: e.update(ROCR_VISIBLE_DEVICES=MI50_UUID), "ROCR_VISIBLE_DEVICES"),
    (lambda e: e.update(U_HIP_CTX="131072"), "ctx"),
    (lambda e: e.update(U_HIP_NP="1"), "np"),
    (lambda e: e.update(U_HIP_PP_OFF="invalid"), "U_HIP_PP_OFF"),
    (lambda e: e.update(U_HIP_CACHE_TYPE_V="q4_0"), "cache-type"),
])
def test_wrapper_recusa_contrato_reduzido(tmp_path, mutate, needle):
    bindir = fake_engine(tmp_path)
    env = pin_env(base_env(tmp_path, bindir=bindir, drm=fake_drm(tmp_path)), tmp_path)
    mutate(env)
    run = run_wrapper(env)
    assert run.returncode != 0
    assert needle in (run.stderr + run.stdout)


def test_wrapper_recusa_pin_fora(tmp_path):
    bindir = fake_engine(tmp_path)
    drm = fake_drm(tmp_path)
    env = pin_env(base_env(tmp_path, bindir=bindir, drm=drm), tmp_path,
                  server_sha="0" * 64)
    run = run_wrapper(env)
    assert run.returncode != 0 and "sha256" in run.stderr
    # warn só registra e segue (política declarada, nunca o default)
    env = pin_env(base_env(tmp_path, bindir=bindir, drm=drm), tmp_path,
                  server_sha="0" * 64, policy="warn")
    run = run_wrapper(env)
    assert run.returncode == 0 and "AVISO" in run.stderr


def test_wrapper_recusa_tensile_incompleto(tmp_path):
    bindir = fake_engine(tmp_path)
    env = pin_env(base_env(tmp_path, bindir=bindir, drm=fake_drm(tmp_path)), tmp_path,
                  tensile_set="0" * 64)
    run = run_wrapper(env)
    assert run.returncode != 0 and "Tensile" in run.stderr


def test_wrapper_espera_vram_e_desiste(tmp_path):
    bindir = fake_engine(tmp_path)
    drm = fake_drm(tmp_path)
    (drm / "card1" / "device" / "mem_info_vram_used").write_text(str(15 * 1024 * 1024 * 1024),
                                                                encoding="utf-8")
    env = pin_env(base_env(tmp_path, bindir=bindir, drm=drm), tmp_path)
    env["U_HIP_VRAM_WAIT_S"] = "1"
    run = run_wrapper(env)
    assert run.returncode != 0 and "VRAM ocupada" in run.stderr


def test_thermal_gate_aponta_o_gate_compartilhado_para_a_rx(tmp_path):
    fake = tmp_path / "gate.sh"
    fake.write_text('#!/bin/sh\necho "GATE UUID=$ROCR_VISIBLE_DEVICES CAP=$U_RX_EXPECT_CAP_UW"\n',
                    encoding="utf-8")
    fake.chmod(0o755)
    env = {k: os.environ[k] for k in ("PATH",) if k in os.environ}
    env.update(env_file(PKG / "35b.env"))
    env["U_HIP_THERMAL_CHECK"] = str(fake)
    run = subprocess.run(["bash", str(PKG / "thermal-gate.sh")], env=env,
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    assert f"GATE UUID={RX_UUID} CAP=238000000" in run.stdout
    # sem o gate compartilhado: falha fechado (não sobe engine sem regime verificado)
    env["U_HIP_THERMAL_CHECK"] = str(tmp_path / "nao-existe.sh")
    run = subprocess.run(["bash", str(PKG / "thermal-gate.sh")], env=env,
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 2 and "gate ausente" in run.stderr


def test_thermal_gate_tolera_o_dpm_assentar(tmp_path):
    """t2143: logo após a `Conflicts=` a RX reporta nível 1; o gate re-tenta e não derruba a unit."""
    state = tmp_path / "n"
    state.write_text("0", encoding="utf-8")
    fake = tmp_path / "gate_flaky.sh"
    nl = chr(10)
    lines = [
        "#!/bin/sh",
        f"n=$(cat {state.as_posix()})",
        f"echo $((n + 1)) > {state.as_posix()}",
        '[ "$n" -lt 1 ] && { echo "REGIME FORA DO CONTRATO: pp_dpm_sclk corrente=1" >&2; exit 1; }',
        'echo "OK (cap 238 W, manual, sclk nivel 2)"',
        "exit 0",
    ]
    fake.write_text(nl.join(lines) + nl, encoding="utf-8")
    fake.chmod(0o755)
    env = {k: os.environ[k] for k in ("PATH",) if k in os.environ}
    env.update(env_file(PKG / "35b.env"))
    env.update({"U_HIP_THERMAL_CHECK": bashpath(fake), "U_HIP_THERMAL_WAIT_S": "20",
                "U_HIP_THERMAL_STEP_S": "1"})
    run = subprocess.run(["bash", str(PKG / "thermal-gate.sh")], env=env,
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    assert "OK (cap 238 W" in run.stdout and "tentativa 2" in run.stderr
    # sem tolerância, o mesmo gate reprova (fail-closed não virou fail-open)
    state.write_text("0", encoding="utf-8")
    env["U_HIP_THERMAL_WAIT_S"] = "0"
    run = subprocess.run(["bash", str(PKG / "thermal-gate.sh")], env=env,
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 1 and "fora do contrato depois de 0s" in run.stderr
