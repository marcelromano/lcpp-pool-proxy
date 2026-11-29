"""Testes offline do slot-operations do `u-hip-35b` (t2165).

Sem GPU, sem rede, sem produção, sem host. O que fica provado:

* o wrapper (`exec-35b.sh`) só acrescenta `--slot-save-path/--slot-operation-owner/
  --slot-operation-engine-id` quando `U_HIP_SLOT_SAVE_PATH` existe e aponta um diretório —
  sem a variável o argv é o mesmo da t2143 (é o que faz o rollback ser remoção de arquivo);
* `engine-id` default é `amd-block-35b` (o `engine_id` do backend no pool) e o wrapper recusa
  id vazio e diretório inexistente (fail-closed: engine que não salva não sobe);
* o pacote entrega o drop-in + o env de slotops com os três valores, o drop-in carrega o env
  e **o `/etc/u-hip/35b.env` da receita continua sem slotops** (intocado);
* o instalador tem rollback literal (`--uninstall --yes`) e nunca inicia/habilita a unit.
"""
from __future__ import annotations

from pathlib import Path

from test_t2143_u_hip_35b import (  # noqa: F401 - fixtures/fakes do pacote
    bashpath,
    base_env,
    env_file,
    fake_drm,
    fake_engine,
    pin_env,
    run_wrapper,
)

PKG = Path(__file__).resolve().parents[1].parent / "amd" / "hip-35b"
DROPIN = PKG / "u-hip-35b.service.d" / "slotops.conf"
SLOT_ENV = PKG / "35b.slotops.env"


def argv_line(run) -> str:
    return [ln for ln in run.stdout.splitlines() if ln.startswith("NUMACTL")][0]


def with_slotpath(env: dict[str, str], tmp_path: Path) -> dict[str, str]:
    slot = tmp_path / "kvslots" / "handoff"
    slot.mkdir(parents=True, exist_ok=True)
    env["U_HIP_SLOT_SAVE_PATH"] = bashpath(slot)
    return env


# ------------------------------------------------------------------ wrapper
def test_sem_slotpath_o_argv_e_o_da_t2143(tmp_path):
    bindir = fake_engine(tmp_path)
    env = pin_env(base_env(tmp_path, bindir=bindir, drm=fake_drm(tmp_path)), tmp_path)
    run = run_wrapper(env)
    assert run.returncode == 0, run.stderr
    argv = argv_line(run)
    assert "--slot-save-path" not in argv
    assert "--slot-operation-owner" not in argv
    assert "--slot-operation-engine-id" not in argv
    # ... e o resto do contrato continua la
    assert "-c 786432" in argv and "-np 3" in argv and "--no-kv-unified" in argv
    assert "-ot t1914_nomatch=CPU" in argv


def test_com_slotpath_o_argv_ganha_o_contrato_v4(tmp_path):
    bindir = fake_engine(tmp_path)
    env = with_slotpath(pin_env(base_env(tmp_path, bindir=bindir, drm=fake_drm(tmp_path)),
                                tmp_path), tmp_path)
    run = run_wrapper(env)
    assert run.returncode == 0, run.stderr
    argv = argv_line(run)
    assert f"--slot-save-path {env['U_HIP_SLOT_SAVE_PATH']}" in argv
    assert "--slot-operation-owner proxy" in argv              # default do parque
    assert "--slot-operation-engine-id amd-block-35b" in argv   # default = engine_id do pool
    # o resto do contrato nao muda com slot ops
    assert "-c 786432" in argv and "--spec-type draft-mtp" in argv


def test_engine_id_e_owner_do_env_sao_respeitados(tmp_path):
    bindir = fake_engine(tmp_path)
    env = with_slotpath(pin_env(base_env(tmp_path, bindir=bindir, drm=fake_drm(tmp_path)),
                                tmp_path), tmp_path)
    env["U_HIP_SLOT_OP_ENGINE_ID"] = "outra-ponta"
    env["U_HIP_SLOT_OP_OWNER"] = "t2165"
    run = run_wrapper(env)
    assert run.returncode == 0, run.stderr
    argv = argv_line(run)
    assert "--slot-operation-engine-id outra-ponta" in argv
    assert "--slot-operation-owner t2165" in argv


def test_slotpath_inexistente_recusa_subir(tmp_path):
    bindir = fake_engine(tmp_path)
    env = pin_env(base_env(tmp_path, bindir=bindir, drm=fake_drm(tmp_path)), tmp_path)
    env["U_HIP_SLOT_SAVE_PATH"] = bashpath(tmp_path / "nao-existe")
    run = run_wrapper(env)
    assert run.returncode != 0
    assert "slot-save-path" in (run.stderr + run.stdout)


def test_engine_id_vazio_recusa_subir(tmp_path):
    bindir = fake_engine(tmp_path)
    env = with_slotpath(pin_env(base_env(tmp_path, bindir=bindir, drm=fake_drm(tmp_path)),
                                tmp_path), tmp_path)
    env["U_HIP_SLOT_OP_ENGINE_ID"] = ""
    run = run_wrapper(env)
    assert run.returncode != 0
    assert "U_HIP_SLOT_OP_ENGINE_ID" in (run.stderr + run.stdout)


# ------------------------------------------------------------------ pacote
def test_pacote_entrega_dropin_e_env_coerentes():
    assert SLOT_ENV.is_file() and DROPIN.is_file()
    slot = env_file(SLOT_ENV)
    assert slot["U_HIP_SLOT_SAVE_PATH"] == "/kvslots/handoff"
    assert slot["U_HIP_SLOT_OP_OWNER"] == "proxy"
    assert slot["U_HIP_SLOT_OP_ENGINE_ID"] == "amd-block-35b"
    dropin = DROPIN.read_text(encoding="utf-8")
    assert "EnvironmentFile=/etc/u-hip/35b.slotops.env" in dropin
    # o argv continua vindo do wrapper da unit (o drop-in NAO sobrescreve ExecStart)
    code = [ln for ln in dropin.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    assert code == ["[Service]", "EnvironmentFile=/etc/u-hip/35b.slotops.env"]


def test_receita_do_35b_fica_sem_slotops():
    """O `/etc/u-hip/35b.env` (receita t2118/t2135) nao ganha slotops: o liga/desliga e drop-in."""
    base = env_file(PKG / "35b.env")
    assert not [k for k in base if k.startswith("U_HIP_SLOT_OP") or k == "U_HIP_SLOT_SAVE_PATH"]
    # o preset (portao parkpipe) tambem segue sem as flags: elas sao do drop-in, nao do argv base
    preset = (PKG / "35b.preset.ini").read_text(encoding="utf-8")
    keys = [ln.split("=")[0].strip() for ln in preset.splitlines()
            if ln.strip() and not ln.strip().startswith(";") and "=" in ln]
    assert "slot-save-path" not in keys
    assert "slot-operation-engine-id" not in keys


def test_instalador_tem_rollback_e_nao_inicia_nada():
    text = (PKG / "install-slotops.sh").read_text(encoding="utf-8")
    assert "--uninstall" in text and "--yes" in text
    assert "systemctl daemon-reload" in text
    assert "systemctl start" not in text and "systemctl enable" not in text
    assert "systemctl restart" not in text
    # usa os arquivos do diretorio do proprio script (nada de copiar de /opt)
    assert "HERE=" in text
