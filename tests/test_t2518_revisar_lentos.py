"""F-401 (t2518) — o runner que MEDE a frente lenta do pool (`tools/revisar_lentos.py`).

O guarda estatico (`tests/test_cortados.py`) cobra motivo, medida e revisao no
`tests/cortados.json`; ele nao mede nada de proposito (sem subprocesso). A metade que mede e'
este runner: roda `-m slow` com `--junitxml`, soma o wall **por arquivo**, compara com o
declarado (drift) e, no CT, regrava `segundos`/`medido_em`/`revisao` quando a suite esta'
verde.

Aqui testamos as partes puras (junit -> tempos por arquivo, drift, validade, limiar por
plataforma) e o CLI com `rodar` substituido — nada de rodar a suite duas vezes dentro da
suite.
"""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _runner():
    spec = importlib.util.spec_from_file_location(
        "revisar_lentos", ROOT / "tools" / "revisar_lentos.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


JUNIT = """<?xml version="1.0" encoding="utf-8"?>
<testsuites>
  <testsuite name="pytest">
    <testcase classname="suite.test_lento.T" name="a" time="2.5"/>
    <testcase classname="suite.test_lento.T" name="b" time="1.5"/>
    <testcase classname="suite.test_rapido" name="c" time="0.25">
      <failure message="boom">traceback</failure>
    </testcase>
    <testcase classname="outro.modulo" name="d" time="9.0"/>
  </testsuite>
</testsuites>
"""


@pytest.fixture()
def suite(tmp_path):
    raiz = tmp_path / "suite"
    raiz.mkdir()
    (raiz / "test_lento.py").write_text("def test_a():\n    pass\n", encoding="utf-8")
    (raiz / "test_rapido.py").write_text("def test_c():\n    pass\n", encoding="utf-8")
    xml = tmp_path / "r.xml"
    xml.write_text(JUNIT, encoding="utf-8")
    return tmp_path, raiz, xml


def test_tempos_por_arquivo_somam_por_modulo(suite):
    r = _runner()
    tmp, raiz, xml = suite
    tempos = r.tempos_por_arquivo(xml, raiz, tmp)
    assert tempos == {"suite/test_lento.py": pytest.approx(4.0),
                      "suite/test_rapido.py": pytest.approx(0.25)}, tempos
    # caso de modulo fora da arvore nao entra (nao ha' arquivo para declarar no JSON)
    assert "outro/modulo.py" not in tempos


def test_falhas_do_xml_viram_nodeids(suite):
    r = _runner()
    tmp, raiz, xml = suite
    assert r.falhas_do_xml(xml, raiz, tmp) == {"suite/test_rapido.py::c"}


def test_drift_tem_piso_de_tolerancia():
    """5 s de folga cobre a variancia do Windows; 1,5x cobre o crescimento proporcional."""
    r = _runner()
    assert r.drift(10.0, 10.0) == "ok"
    assert r.drift(10.0, 14.0) == "ok"          # +40% ainda cabe em max(15, 15)
    assert r.drift(10.0, 15.0) == "ok"          # limite exato do piso (base + 5 s)
    assert r.drift(10.0, 15.5) == "DRIFT"
    assert r.drift(2.0, 6.9) == "ok"            # piso vence o fator: 2 + 5 = 7
    assert r.drift(2.0, 7.5) == "DRIFT"
    assert r.drift(None, 3.0) == "—" and r.drift(3.0, None) == "—"
    # no Windows (medicao nao oficial) o drift nao acusa
    assert r.drift(10.0, 100.0, oficial=False) == "ok"


def test_limiar_depende_da_plataforma():
    r = _runner()
    cfg = json.loads((ROOT / "tests" / "cortados.json").read_text(encoding="utf-8"))
    assert r.limiar_do_ambiente(cfg, "Linux") == cfg["limiares"]["fast_ct"]
    assert r.limiar_do_ambiente(cfg, "Windows") == cfg["limiares"]["fast_windows"]
    assert r.limiar_do_ambiente(cfg, "Plan9") is None


def test_revisao_vencida_e_funcao_pura():
    r = _runner()
    assert not r.revisao_vencida("2026-12-01", 180, dt.date(2027, 5, 29))
    assert r.revisao_vencida("2026-12-01", 180, dt.date(2027, 5, 31))


def test_cli_recusa_raiz_ou_ledger_invalidos(tmp_path):
    r = _runner()
    assert r.main(["--raiz", str(tmp_path / "nao-existe"), "--so-lento"]) == 2
    assert r.main(["--ledger", str(tmp_path / "nao-existe.json"), "--so-lento"]) == 2
    ruim = tmp_path / "ruim.json"
    ruim.write_text('{"schema": "outra-coisa"}', encoding="utf-8")
    assert r.main(["--ledger", str(ruim), "--so-lento"]) == 2


def _rodar_falso(tempos, *, falhas=(), rc=0, wall=1.0):
    def rodar(selecao, diretorio, raiz_mae, timeout, python, **_kw):
        return {"rc": rc, "wall": wall, "resumo": f"{selecao}: {rc}",
                "tempos": dict(tempos) if selecao == "slow" else {},
                "falhas": set(falhas) if selecao == "slow" else set()}
    return rodar


def test_cli_drift_sai_com_rc_1_sem_tocar_no_ledger(tmp_path, monkeypatch, capsys):
    r = _runner()
    ledger = tmp_path / "cortados.json"
    ledger.write_text(json.dumps({
        "schema": "testes-cortados/1",
        "revisao": "2026-12-01", "validade_dias": 180,
        "limiares": {"fast_ct": 60, "fast_windows": 90},
        "arquivos": {"tests/test_lento.py": {"marcadores": ["slow"], "motivo": "x" * 40,
                                             "segundos": 1.0, "medido_em": "2026-12-01",
                                             "onde": "ct"}},
    }), encoding="utf-8")
    before = ledger.read_text(encoding="utf-8")
    monkeypatch.setattr(r, "rodar", _rodar_falso({"tests/test_lento.py": 60.0}))
    monkeypatch.setattr(r.platform, "system", lambda: "Linux")
    assert r.main(["--raiz", str(ROOT / "tests"), "--ledger", str(ledger)]) == 1
    assert "DRIFT" in capsys.readouterr().out
    assert ledger.read_text(encoding="utf-8") == before      # medir nao e' atualizar


def test_atualizar_regrava_segundos_e_revisao_no_ct(tmp_path, monkeypatch):
    r = _runner()
    ledger = tmp_path / "cortados.json"
    ledger.write_text(json.dumps({
        "schema": "testes-cortados/1", "revisao": "2026-01-01", "validade_dias": 180,
        "limiares": {"fast_ct": 60, "fast_windows": 90},
        "arquivos": {"tests/test_lento.py": {"marcadores": ["slow"], "motivo": "x" * 40,
                                             "segundos": None, "medido_em": "2026-01-01",
                                             "onde": "windows"}},
    }), encoding="utf-8")
    monkeypatch.setattr(r, "rodar", _rodar_falso({"tests/test_lento.py": 3.25}))
    monkeypatch.setattr(r.platform, "system", lambda: "Linux")
    # t2527: a medicao "oficial" tem de ser de host vazio; aqui o loadavg da maquina de teste
    # e' irrelevante, entao o teto de carga e' explicitamente alto (o guarda tem teste proprio)
    monkeypatch.setattr(r, "loadavg", lambda: None)
    hoje = dt.date.today().isoformat()
    assert r.main(["--raiz", str(ROOT / "tests"), "--ledger", str(ledger),
                   "--atualizar", "--json"]) == 0
    cfg = json.loads(ledger.read_text(encoding="utf-8"))
    entrada = cfg["arquivos"]["tests/test_lento.py"]
    assert entrada["segundos"] == pytest.approx(3.25)
    assert entrada["medido_em"] == hoje
    assert entrada["onde"] == "ct"
    assert cfg["revisao"] == hoje


def test_atualizar_recusa_fora_do_ct_e_com_suite_vermelha(tmp_path, monkeypatch, capsys):
    r = _runner()
    ledger = tmp_path / "cortados.json"
    ledger.write_text(json.dumps({
        "schema": "testes-cortados/1", "revisao": "2026-01-01", "validade_dias": 180,
        "limiares": {"fast_ct": 60},
        "falhas_base": {"fast": [], "lento": []},
        "arquivos": {},
    }), encoding="utf-8")
    before = ledger.read_text(encoding="utf-8")
    monkeypatch.setattr(r, "rodar", _rodar_falso({}))
    monkeypatch.setattr(r.platform, "system", lambda: "Windows")
    assert r.main(["--raiz", str(ROOT / "tests"), "--ledger", str(ledger),
                   "--atualizar"]) == 2
    assert "recusado fora do CT" in capsys.readouterr().err
    # CT, mas suite vermelha: numero de execucao quebrada nao entra na tabela
    monkeypatch.setattr(r.platform, "system", lambda: "Linux")
    monkeypatch.setitem(r.__dict__, "rodar",
                        _rodar_falso({}, falhas={"tests/test_x.py::test_y"}, rc=1))
    assert r.main(["--raiz", str(ROOT / "tests"), "--ledger", str(ledger),
                   "--atualizar", "--so-lento"]) == 1
    assert ledger.read_text(encoding="utf-8") == before


# ------------------------------------------------------------------ carga do host (t2527)
def _ledger_minimo(tmp_path):
    ledger = tmp_path / "cortados.json"
    ledger.write_text(json.dumps({
        "schema": "testes-cortados/1", "revisao": "2026-01-01", "validade_dias": 180,
        "limiares": {"fast_ct": 40},
        "falhas_base": {"fast": [], "lento": []},
        "arquivos": {},
    }), encoding="utf-8")
    return ledger


def test_loadavg_medido_entra_no_ledger_e_o_teto_recusa(tmp_path, monkeypatch, capsys):
    """t2527: numero de execucao CONTAMINADA nao entra na tabela (e o teto e' do CLI)."""
    r = _runner()
    ledger = _ledger_minimo(tmp_path)
    before = ledger.read_text(encoding="utf-8")
    monkeypatch.setattr(r, "rodar", _rodar_falso({}, wall=30.0))
    monkeypatch.setattr(r.platform, "system", lambda: "Linux")
    monkeypatch.setattr(r, "loadavg", lambda: (3.5, 2.0, 1.0))
    # host carregado: --atualizar recusa e nem toca no ledger
    assert r.main(["--raiz", str(ROOT / "tests"), "--ledger", str(ledger),
                   "--atualizar", "--max-load", "2"]) == 1
    assert "host carregado" in capsys.readouterr().err
    assert ledger.read_text(encoding="utf-8") == before
    # host vazio: grava, e a medicao carrega o loadavg e os workers usados
    monkeypatch.setattr(r, "loadavg", lambda: (0.4, 0.5, 0.6))
    assert r.main(["--raiz", str(ROOT / "tests"), "--ledger", str(ledger),
                   "--atualizar", "--max-load", "2", "--workers", "3"]) == 0
    cfg = json.loads(ledger.read_text(encoding="utf-8"))
    assert cfg["medicao"]["loadavg"] == [0.4, 0.5, 0.6]
    assert cfg["medicao"]["workers"] == 3
    assert cfg["medicao"]["rapido_s"] == 30.0


def test_limiar_estourado_sob_carga_e_aviso_nao_reprovacao(tmp_path, monkeypatch, capsys):
    """Sob carga o limiar nao reprova (a suite nao mede nada util); sem carga, reprova."""
    r = _runner()
    ledger = _ledger_minimo(tmp_path)
    texto = ledger.read_text(encoding="utf-8").replace(
        '"limiares": {"fast_ct": 40}', '"limiares": {"fast_ct": 40}, "carga": 0')
    ledger.write_text(texto, encoding="utf-8")
    monkeypatch.setattr(r, "rodar", _rodar_falso({}, wall=90.0))
    monkeypatch.setattr(r.platform, "system", lambda: "Linux")
    monkeypatch.setattr(r, "loadavg", lambda: (3.5, 2.0, 1.0))
    assert r.main(["--raiz", str(ROOT / "tests"), "--ledger", str(ledger),
                   "--max-load", "2"]) == 0, capsys.readouterr().out
    saida = capsys.readouterr().out
    assert "host carregado: numero NAO oficial" in saida
    # e sem carga o mesmo 90 s reprova o limiar de 40 s
    monkeypatch.setattr(r, "loadavg", lambda: (0.1, 0.1, 0.1))
    assert r.main(["--raiz", str(ROOT / "tests"), "--ledger", str(ledger),
                   "--max-load", "2"]) == 1
    assert "ESTOUROU" in capsys.readouterr().out


def test_rodar_usa_n_e_loadfile_so_no_caminho_rapido(monkeypatch):
    """t2527: paralelo no `fast` (argv), sequencial no `slow`; `-n` nao aparece no slow."""
    r = _runner()
    vistos = []

    class Proc:
        returncode = 0
        stdout = "1 passed"
        stderr = ""

    def fake_run(argv, **kw):
        vistos.append(argv)
        destino = Path(argv[argv.index("--junitxml") + 1])
        destino.write_text('<?xml version="1.0"?><testsuites>'
                           '<testsuite name="pytest"><testcase classname="tests.test_x" '
                           'name="a" time="1.0"/></testsuite></testsuites>', encoding="utf-8")
        return Proc()

    monkeypatch.setattr(r.subprocess, "run", fake_run)
    monkeypatch.setattr(r, "workers_padrao", lambda: 4)
    r.rodar("fast", ROOT / "tests", ROOT, 30, "py")
    r.rodar("slow", ROOT / "tests", ROOT, 30, "py")
    rapido, lento = vistos
    assert "-n" in rapido and rapido[rapido.index("-n") + 1] == "4"
    assert rapido[rapido.index("--dist") + 1] == "loadfile"
    assert "-n" not in lento and "--dist" not in lento
    # `workers=0` (ou POOL_PYTEST_WORKERS=0) desliga o paralelo
    vistos.clear()
    r.rodar("fast", ROOT / "tests", ROOT, 30, "py", workers=0)
    assert "-n" not in vistos[0]
