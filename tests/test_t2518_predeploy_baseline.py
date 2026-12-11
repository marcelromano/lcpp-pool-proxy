"""F-398 (t2518) — a baseline de falhas de ambiente e' **dado versionado** por plataforma.

Antes: `tools/predeploy_gate.py` carregava `WINDOWS_BASELINE` como um tuple no codigo — mudar
a baseline exigia editar codigo, sem data, sem motivo e sem revisao; e a lista de falhas do
Windows ficava invisivel para quem so' le' o repositorio.

Agora o portao le' `tests/baseline-<plataforma>.txt` (uma falha conhecida por linha, `#`
comenta) e o `--baseline ARQUIVO` continua vencendo. Este arquivo guarda o dado:

* os arquivos existem e mudam com a plataforma (`Windows` -> `baseline-windows.txt`,
  `Linux`/`Darwin` -> `baseline-posix.txt`);
* cada linha aponta para arquivo de teste que existe (falha de ambiente que nao casa com
  nenhum teste e' lista morta: nunca mais reprova nem protege);
* nenhuma linha aparece nas duas baselines (uma falha POSIX na baseline do Windows
  esconderia uma regressao real);
* o cabecalho diz de onde veio e como regerar (dado sem procedencia envelhece igual ao
  tuple, so' que mais longe do codigo).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"


def _gate():
    spec = importlib.util.spec_from_file_location(
        "predeploy_gate", ROOT / "tools" / "predeploy_gate.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_a_plataforma_escolhe_o_arquivo():
    g = _gate()
    assert g.platform_baseline(ROOT, "Windows") == TESTS / "baseline-windows.txt"
    assert g.platform_baseline(ROOT, "Linux") == TESTS / "baseline-posix.txt"
    assert g.platform_baseline(ROOT, "Darwin") == TESTS / "baseline-posix.txt"
    # t2885: o portao REMOTO do CT tem lista propria (a suite roda com as suites dos pacotes
    # e sem os `--ignore` do Windows) — nao herda a do POSIX nem a do Windows.
    assert g.platform_baseline(ROOT, "control-host") == TESTS / "baseline-control-host.txt"
    # plataforma desconhecida cai no POSIX (o CT e' o ambiente oficial do deploy)
    assert g.platform_baseline(ROOT, "FreeBSD") == TESTS / "baseline-posix.txt"


def test_as_baselines_existem_e_tem_procedencia():
    for nome in ("baseline-windows.txt", "baseline-posix.txt", "baseline-control-host.txt"):
        path = TESTS / nome
        assert path.is_file(), f"{nome} sumiu (F-398: e' dado do repositorio)"
        texto = path.read_text(encoding="utf-8")
        assert texto.startswith("#"), f"{nome}: cabecalho ausente"
        assert "predeploy_gate" in texto, f"{nome}: nao diz quem le^"
        assert "F-398" in texto, f"{nome}: sem a origem (t2518/F-398)"


def test_le_comentario_e_linha_vazia():
    g = _gate()
    # o proprio arquivo versionado: comentario nao vira "falha conhecida"
    linhas = g.load_baseline(TESTS / "baseline-windows.txt")
    assert linhas, "baseline do Windows vazia"
    assert all(not ln.startswith("#") and ln.strip() == ln for ln in linhas)
    # e a leitura e' literal linha a linha, com `#` no fim da linha
    assert g.load_baseline(TESTS / "baseline-posix.txt") == ()
    assert g.load_baseline(TESTS / "baseline-control-host.txt") == ()   # CT medido em 08/12: verde
    assert g.load_baseline(ROOT / "tests" / "nao-existe.txt") == ()


def test_cada_falha_de_base_aponta_para_um_teste_que_existe():
    g = _gate()
    linhas = (g.load_baseline(TESTS / "baseline-windows.txt")
              + g.load_baseline(TESTS / "baseline-control-host.txt"))
    problemas = []
    for linha in linhas:
        arquivo = linha.split("::", 1)[0]
        if not (ROOT / arquivo).is_file():
            problemas.append(f"{linha!r}: {arquivo} nao existe")
        if not linha.startswith("tests/"):
            problemas.append(f"{linha!r}: fora de tests/ (o portao so' roda tests/)")
    assert not problemas, "baseline morta:\\n  " + "\\n  ".join(problemas)


def test_as_baselines_nao_se_sobrepoem():
    g = _gate()
    listas = {nome: set(g.load_baseline(TESTS / f"baseline-{nome}.txt"))
              for nome in ("windows", "posix", "control-host")}
    for a, b in (("windows", "posix"), ("windows", "control-host"), ("posix", "control-host")):
        comum = listas[a] & listas[b]
        assert not comum, f"falha declarada em {a} E {b}: {sorted(comum)}"


def test_baseline_explicita_vence_a_da_plataforma(tmp_path):
    g = _gate()
    path = tmp_path / "minha-baseline.txt"
    path.write_text("# comentario\ntests/test_x.py::test_y\n", encoding="utf-8")
    assert g._baseline(str(path), ROOT, "Linux") == ("tests/test_x.py::test_y",)
    # sem `--baseline`, vale a versionada da plataforma
    assert g._baseline(None, ROOT, "Windows") == g.load_baseline(
        TESTS / "baseline-windows.txt")
    assert g._baseline(None, ROOT, "Linux") == ()
    assert g._baseline(None, ROOT, "control-host") == ()


@pytest.mark.parametrize("plataforma", ["Windows", "Linux"])
def test_o_portao_nao_reprova_pela_baseline_da_propria_plataforma(monkeypatch, plataforma):
    """Contraprova do `rc`: falha declarada na baseline da plataforma nao vira regressao."""
    g = _gate()
    baseline = g.load_baseline(g.platform_baseline(ROOT, plataforma))
    if not baseline:                      # POSIX: sem baseline, qualquer falha reprova
        pytest.skip("POSIX nao tem falha de ambiente declarada")
    class Fake:
        returncode = 1
        stdout = ("FAILED " + baseline[0] + " - ambiente\\n"
                  "==== 1 failed, 10 passed in 1.0s ====\\n")
        stderr = ""
    monkeypatch.setattr(g.subprocess, "run", lambda *a, **k: Fake())
    res = g.run_gate(sys.executable, ROOT, "tests/test_x.py", baseline=baseline)
    assert res["rc"] == 0 and res["novas"] == []
