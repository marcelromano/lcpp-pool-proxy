"""Contrato do wrapper de engine HIP, por produto — consolidacao de t2143 e t2179 (F-448).

Antes: `tests/test_t2143_u_hip_35b.py` (26 casos) e `tests/test_t2179_hip27b.py` (19 casos)
eram duas copias do mesmo teste, com os helpers duplicados byte a byte e o contrato do
wrapper (argv/pins/Tensile/VRAM/gate termico) reescrito em cada arquivo. Depois: os dados e
duplos vivem em `tests/hip_pacotes.py` (`P35`/`P27`), e cada funcao abaixo roda **uma vez por
produto**, com as diferencas declaradas como dado (`kv_unified`, `ts_origem`, `recusas`,
`conflicts`, `argv_extra`...).

Onde cada caso antigo passou a ser coberto (nada de cobertura perdida):

| caso nos arquivos antigos (`35b` e `27b`) | cobertura agora |
|---|---|
| `test_env_e_preset_dizem_o_mesmo_contrato` (ambos) | `test_env_e_preset_dizem_o_mesmo_contrato[35b/27b]` |
| `test_unit_amarra_...` (ambos) | `test_unit_amarra_gate_pins_e_exclusao_mutua[35b/27b]` |
| `test_wrapper_monta_o_argv_...` (ambos) | `test_wrapper_monta_o_argv_do_vencedor[35b/27b]` |
| `test_wrapper_recusa_contrato_reduzido` (5 param. no 35B, 6 no 27B) | `test_wrapper_recusa_contrato_reduzido[35b-*/27b-*]` (11, um por mutacao declarada em `Pacote.recusas`) |
| `test_wrapper_recusa_pin_fora` (ambos) | `test_wrapper_recusa_pin_fora[35b/27b]` (fail + warn) |
| `test_wrapper_recusa_tensile_incompleto` (ambos) | `test_wrapper_recusa_tensile_incompleto[35b/27b]` |
| `test_wrapper_espera_vram_e_desiste` (ambos) | `test_wrapper_espera_vram_e_desiste[35b/27b]` |
| `test_thermal_gate_aponta_o_gate_compartilhado_para_a_rx` (ambos) | `test_thermal_gate_aponta_o_gate_compartilhado_para_a_rx[35b/27b]` |
| `test_thermal_gate_tolera_o_dpm_assentar` (ambos) | `test_thermal_gate_tolera_o_dpm_assentar[35b/27b]` |

O que FICA no arquivo do produto (nao e' duplicata: e' contrato so' daquele produto):

* 35B (`tests/test_t2143_u_hip_35b.py`): a config do pool `S-MIX`/`config-units-hip35b.yaml`,
  o piso de ctx 380 000, `ctx` por slot em todos os configs AMD e o `U_HIP_PP_OFF`;
* 27B (`tests/test_t2179_hip27b.py`): a proposta de setup `S-AG`, atuador/ponte de saude,
  contrato v4 do backend `amd-block-27b`, slot-ops (`27b.slotops.env` + drop-in) e o `-ts`
  explicito.
"""
from __future__ import annotations

import pytest

from hip_pacotes import (AMD, AMD_DISPONIVEL, PACOTE_PARAMS, RX_UUID, argv_do_run,
                         argv_esperado, base_env, fake_drm, fake_engine, pacote_env, pin_env,
                         preset_expect, run_thermal_gate, run_wrapper, thermal_env)

#: no export publico nao ha `containers/amd` (hip-35b/hip-27b): o contrato inteiro depende das
#: units, envs e presets reais, entao o modulo pula em bloco com o motivo, sem copiar dados.
pytestmark = pytest.mark.skipif(
    not AMD_DISPONIVEL,
    reason=f"pacotes HIP ausentes em {AMD} (containers/amd so' existe no monorepo)")

#: (produto, pacote, sufixo da variavel, valor injetado, agulha) — uma linha por mutacao
#: declarada em `Pacote.recusas`. Nada de produto cartesiano entre produtos: cada mutacao
#: pertence ao produto que a declarou.
RECUSAS = [(nome, pac, sufixo, valor, agulha)
           for nome, pac in PACOTE_PARAMS
           for sufixo, valor, agulha in pac.recusas]


# ------------------------------------------------------------------ preset × env
@pytest.mark.parametrize("nome,p", PACOTE_PARAMS, ids=[n for n, _ in PACOTE_PARAMS])
def test_env_e_preset_dizem_o_mesmo_contrato(nome, p):
    """O preset (o que o portao `parkpipe.preset_contract` aprova) e o env sao a MESMA verdade."""
    preset_contract = pytest.importorskip(
        "parkpipe.preset_contract",
        reason="`parkpipe` vive em scripts/build-registry/ (fora do pacote publico)")
    env = pacote_env(p)
    data = preset_contract.read_preset(p.pkg / p.preset)
    assert p.secao in data["sections"]
    sec = data["sections"][p.secao]
    for chave, esperado in preset_expect(p, env).items():
        assert sec.get(chave) == esperado, (
            f"[{nome}] preset[{chave}]={sec.get(chave)!r} != env {esperado!r}")
    # KV unificado e' o que MAIS difere entre os produtos: o preset tem de dizer o mesmo
    assert (sec["kv-unified"] == "true") is p.kv_unified
    assert p.kv_flag in preset_contract.section_argv(sec)["argv"]
    for outra in ("--kv-unified", "--no-kv-unified"):
        if outra != p.kv_flag:
            assert outra not in preset_contract.section_argv(sec)["argv"]
    # `-ts` derivado em runtime nao pode estar fixo no preset (seria uma segunda verdade)
    for chave in p.preset_ausente:
        assert chave not in sec, f"[{nome}] preset tem {chave!r} fixo (deveria derivar)"
    # plumbing do router nao vai ao binario
    assert "stop-timeout" in preset_contract.section_argv(sec)["router_keys"]
    texto = (p.pkg / p.preset).read_text(encoding="utf-8")
    # `--n-cpu-moe 0` nao e' representavel no dialeto (0 vira `--no-flag`): fica declarado em
    # comentario e e' conferido no argv do wrapper (test_wrapper_monta_o_argv_do_vencedor).
    assert "n-cpu-moe" not in [k.lower() for k in sec]
    if p.preset_comenta_ncpu:
        assert "--n-cpu-moe 0" in texto


# ------------------------------------------------------------------ unit × env
@pytest.mark.parametrize("nome,p", PACOTE_PARAMS, ids=[n for n, _ in PACOTE_PARAMS])
def test_unit_amarra_gate_pins_e_exclusao_mutua(nome, p):
    unit = (p.pkg / p.unit).read_text(encoding="utf-8")
    env = pacote_env(p)
    assert p.conflicts in unit
    assert f"ExecStartPre={p.exec_pre}" in unit
    assert f"ExecStart={p.exec_start}" in unit
    assert f"EnvironmentFile={p.env_file_unit}" in unit
    assert "WantedBy=multi-user.target" in unit
    # o gate termico e' o COMPARTILHADO da u-rx, via wrapper
    gate = (p.pkg / "thermal-gate.sh").read_text(encoding="utf-8")
    assert "/usr/local/lib/u-rx/thermal-check.sh" in gate
    # env versionado com as duas placas, a porta e o spec
    assert env["ROCR_VISIBLE_DEVICES"].split(",")[0] == RX_UUID
    assert env[p.var("PORT")] == p.port
    assert env[p.var("CTX")] == str(p.ctx) and env[p.var("NP")] == str(p.np)
    assert env[p.var("CACHE_TYPE_K")] == p.cache_k
    assert env[p.var("CACHE_TYPE_V")] == p.cache_v
    assert env[p.var("KV_UNIFIED")] == ("1" if p.kv_unified else "0")
    assert env[p.var("SHA256_POLICY")] == "fail"
    assert env[p.var("TENSILE_LIBPATH")] == p.tensile
    assert env[p.var("TENSILE_FALLBACK_COUNT")] == p.fallback_count
    assert env[p.var("SERVER_SHA256")].startswith(p.server_pin)
    assert env[p.var("LIBGGML_HIP_SHA256")].startswith(p.lib_pin)
    assert env[p.var("SPEC_MAX_SLOTS")] == p.spec_max_slots
    for arquivo, trecho in p.unit_extra:
        assert trecho in arquivo.read_text(encoding="utf-8"), f"{arquivo}: sem {trecho!r}"
    # instalada desabilitada (nunca no boot brigando pela RX)
    install = (p.pkg / "install-rx.sh").read_text(encoding="utf-8")
    for proibido in p.install_proibido:
        assert proibido not in install
    for exigido in p.install_exige:
        assert exigido in install


# ------------------------------------------------------------------ wrapper: argv feliz
@pytest.mark.parametrize("nome,p", PACOTE_PARAMS, ids=[n for n, _ in PACOTE_PARAMS])
def test_wrapper_monta_o_argv_do_vencedor(nome, p, tmp_path):
    env = pin_env(p, base_env(p, tmp_path, bindir=fake_engine(tmp_path),
                              drm=fake_drm(tmp_path)))
    run = run_wrapper(p, env)
    assert run.returncode == 0, run.stderr
    argv = argv_do_run(run)
    for token in argv_esperado(p, env):
        assert token in argv, f"[{nome}] {token!r} ausente do argv: {argv}"
    # a politica do spec vai por ENV para o processo (nao e' flag) e o Tensile idem
    assert f"SPEC_MAX_SLOTS={env[p.var('SPEC_MAX_SLOTS')]}" in run.stdout
    assert f"TENSILE={env[p.var('TENSILE_LIBPATH')]}" in run.stdout
    # numactl com a afinidade do contrato
    assert "--cpunodebind=1" in argv and "--membind=1" in argv


# ------------------------------------------------------------------ wrapper: fail-closed
@pytest.mark.parametrize("nome,p,sufixo,valor,agulha", RECUSAS,
                         ids=[f"{nome}-{sufixo}" for nome, _p, sufixo, _v, _a in RECUSAS])
def test_wrapper_recusa_contrato_reduzido(nome, p, sufixo, valor, agulha, tmp_path):
    """Cada produto declara as suas mutacoes (`Pacote.recusas`); o wrapper recusa todas."""
    env = pin_env(p, base_env(p, tmp_path, bindir=fake_engine(tmp_path),
                              drm=fake_drm(tmp_path)))
    env[p.var(sufixo)] = valor
    run = run_wrapper(p, env)
    assert run.returncode != 0
    assert agulha in (run.stderr + run.stdout)


@pytest.mark.parametrize("nome,p", PACOTE_PARAMS, ids=[n for n, _ in PACOTE_PARAMS])
def test_wrapper_recusa_pin_fora(nome, p, tmp_path):
    bindir = fake_engine(tmp_path)
    drm = fake_drm(tmp_path)
    env = pin_env(p, base_env(p, tmp_path, bindir=bindir, drm=drm), server_sha="0" * 64)
    run = run_wrapper(p, env)
    assert run.returncode != 0 and "sha256" in run.stderr
    # warn so registra e segue (politica declarada, nunca o default)
    env = pin_env(p, base_env(p, tmp_path, bindir=bindir, drm=drm), server_sha="0" * 64,
                  policy="warn")
    run = run_wrapper(p, env)
    assert run.returncode == 0 and "AVISO" in run.stderr


@pytest.mark.parametrize("nome,p", PACOTE_PARAMS, ids=[n for n, _ in PACOTE_PARAMS])
def test_wrapper_recusa_tensile_incompleto(nome, p, tmp_path):
    env = pin_env(p, base_env(p, tmp_path, bindir=fake_engine(tmp_path),
                              drm=fake_drm(tmp_path)), tensile_set="0" * 64)
    run = run_wrapper(p, env)
    assert run.returncode != 0 and "Tensile" in run.stderr


@pytest.mark.parametrize("nome,p", PACOTE_PARAMS, ids=[n for n, _ in PACOTE_PARAMS])
def test_wrapper_espera_vram_e_desiste(nome, p, tmp_path):
    """A RX com 15 GiB usados (a MI50 livre) e' o caso do 35B; o 27B usa 18 GiB."""
    usado = 15 * 2 ** 30 if nome == "35b" else 18 * 2 ** 30
    env = pin_env(p, base_env(p, tmp_path, bindir=fake_engine(tmp_path),
                              drm=fake_drm(tmp_path, rx_used_b=usado)))
    env[p.var("VRAM_WAIT_S")] = "1"
    run = run_wrapper(p, env)
    assert run.returncode != 0 and "VRAM ocupada" in run.stderr


# ------------------------------------------------------------------ gate termico
@pytest.mark.parametrize("nome,p", PACOTE_PARAMS, ids=[n for n, _ in PACOTE_PARAMS])
def test_thermal_gate_aponta_o_gate_compartilhado_para_a_rx(nome, p, tmp_path):
    fake = tmp_path / "gate.sh"
    fake.write_text('#!/bin/sh\necho "GATE UUID=$ROCR_VISIBLE_DEVICES CAP=$U_RX_EXPECT_CAP_UW"\n',
                    encoding="utf-8")
    fake.chmod(0o755)
    env = thermal_env(p)
    env[p.var("THERMAL_CHECK")] = str(fake)
    run = run_thermal_gate(p, env)
    assert run.returncode == 0, run.stderr
    assert f"GATE UUID={RX_UUID} CAP=238000000" in run.stdout
    # sem o gate compartilhado: falha fechado (nao sobe engine sem regime verificado)
    env[p.var("THERMAL_CHECK")] = str(tmp_path / "nao-existe.sh")
    run = run_thermal_gate(p, env)
    assert run.returncode == 2 and "gate ausente" in run.stderr


@pytest.mark.parametrize("nome,p", PACOTE_PARAMS, ids=[n for n, _ in PACOTE_PARAMS])
def test_thermal_gate_tolera_o_dpm_assentar(nome, p, tmp_path):
    """Logo apos a `Conflicts=` a RX reporta nivel 1; o gate re-tenta e nao derruba a unit."""
    state = tmp_path / "n"
    state.write_text("0", encoding="utf-8")
    fake = tmp_path / "gate_flaky.sh"
    linhas = [
        "#!/bin/sh",
        f"n=$(cat {state.as_posix()})",
        f"echo $((n + 1)) > {state.as_posix()}",
        '[ "$n" -lt 1 ] && { echo "REGIME FORA DO CONTRATO: pp_dpm_sclk corrente=1" >&2; exit 1; }',
        'echo "OK (cap 238 W, manual, sclk nivel 2)"',
        "exit 0",
    ]
    fake.write_text(chr(10).join(linhas) + chr(10), encoding="utf-8")
    fake.chmod(0o755)
    env = thermal_env(p)
    env.update({p.var("THERMAL_CHECK"): str(fake), p.var("THERMAL_WAIT_S"): "20",
                p.var("THERMAL_STEP_S"): "1"})
    run = run_thermal_gate(p, env)
    assert run.returncode == 0, run.stderr
    assert "OK (cap 238 W" in run.stdout and "tentativa 2" in run.stderr
    # sem tolerancia, o mesmo gate reprova (fail-closed nao virou fail-open)
    state.write_text("0", encoding="utf-8")
    env[p.var("THERMAL_WAIT_S")] = "0"
    run = run_thermal_gate(p, env)
    assert run.returncode == 1 and "fora do contrato depois de 0s" in run.stderr
