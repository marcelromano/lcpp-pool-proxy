"""F-940 — `--durations N` no portao de pre-deploy (`tools/predeploy_gate.py`).

Cobre SEM rodar suíte real: o argv (`--durations=N` no pytest da suíte `pool:fast`, local e
remoto), o parser da seção `slowest ... durations` do pytest (formato `{seg}s {fase} {nodeid}`)
e a mesclagem/limite de N itens no resultado. O formato do parser e' o do proprio pytest
(`src/_pytest/runner.py::pytest_terminal_summary`: `f"{rep.duration:02.2f}s {rep.when:<8}
{rep.nodeid}"`, N=0 = todas).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _gate():
    caminho = ROOT / "tools" / "predeploy_gate.py"
    spec = importlib.util.spec_from_file_location("predeploy_gate_f940", caminho)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


#: Secao como o pytest escreve: 3 testes, um com setup+call+teardown (soma 2.50).
SAIDA_DURATIONS = """\
=========================== slowest 3 durations ============================
0.10s setup    tests/test_a.py::test_setup
1.00s call     tests/test_a.py::test_lento
0.30s teardown tests/test_a.py::test_setup
0.20s call     tests/test_b.py::test_medio
0.01s call     tests/test_c.py::test_rapido
=========================== short test summary info ============================
1 passed in 1.53s
"""


def test_argv_local_e_remoto_levarao_durations(gate=None):
    g = gate or _gate()
    # default 0: argv de hoje nao muda
    assert "--durations" not in g.fast_command("py", ROOT, posix_only=False,
                                               workers=0, durations=0)
    # N>0: `--durations N` antes das fatias (default `tests` no fim)
    cmd = g.fast_command("py", ROOT, posix_only=False, workers=0, durations=3)
    assert cmd[cmd.index("--durations") + 1] == "3"
    assert cmd[-1] == "tests"
    # N<=0 nao inventa a flag
    assert "--durations" not in g.fast_command("py", ROOT, posix_only=False,
                                               workers=0, durations=-1)
    # modo remoto: so' a suíte `pool:fast` leva (as dos pacotes nao marcam nada)
    ator = {"nome": "CT-ID", "host": "h", "python": "py", "bind": "control-host"}
    suites = g.suites_remotas(ator, "/tmp/x", ["containers/amd/hip-q4/tests"],
                              durations=5)
    pool_argv = suites[0]["argv"]
    assert pool_argv[pool_argv.index("--durations") + 1] == "5"
    assert "--durations" not in suites[1]["argv"], suites[1]["argv"]
    # default remoto: nada muda
    assert all("--durations" not in s["argv"]
               for s in g.suites_remotas(ator, "/tmp/x", []))


def test_parse_durations_le_a_secao_e_soma_as_fases():
    g = _gate()
    itens = g.parse_durations(SAIDA_DURATIONS)
    # test_a::test_setup soma setup+teardown (0.10+0.30 = 0.40); ordenacao e' decrescente
    por_test = {item["test"]: item["seconds"] for item in itens}
    assert por_test == {"tests/test_a.py::test_lento": 1.0,
                        "tests/test_a.py::test_setup": 0.4,
                        "tests/test_b.py::test_medio": 0.2,
                        "tests/test_c.py::test_rapido": 0.01}
    assert [item["seconds"] for item in itens] == sorted(
        (item["seconds"] for item in itens), reverse=True)
    # sem a secao (suite sem `--durations`): lista vazia, nunca erro
    assert g.parse_durations("1 passed in 0.5s") == []
    assert g.parse_durations("") == []
    # a saida do parser nao casa com linhas fora da secao (resumo, dots)
    assert all("::" in item["test"] for item in itens)


def test_merge_gate_limite_e_mescla_o_slowest():
    g = _gate()
    resultados = [
        {"rc": 0, "counts": {"passed": 2, "seconds": 1.0}, "failures": [], "seconds": 1.0,
         "slowest": [{"test": "tests/a.py::test_1", "seconds": 3.0},
                     {"test": "tests/b.py::test_2", "seconds": 2.0}]},
        {"rc": 0, "counts": {"passed": 1, "seconds": 1.0}, "failures": [], "seconds": 1.0,
         "slowest": [{"test": "tests/c.py::test_3", "seconds": 2.5}]},
    ]
    # sem durations (default): a chave `slowest` nao aparece
    assert "slowest" not in g.merge_gate(resultados)
    # N=2: ate' 2 itens, decrescente, mescla as suites
    mesclado = g.merge_gate(resultados, durations=2)
    assert mesclado["slowest"] == [{"test": "tests/a.py::test_1", "seconds": 3.0},
                                   {"test": "tests/c.py::test_3", "seconds": 2.5}]
    # N maior que o total: devolve o que existe (sem inventar)
    assert len(g.merge_gate(resultados, durations=10)["slowest"]) == 3