"""F-241/F-275 (t2514) — os dois portoes/alertas que rodam FORA do processo do pool.

* `tools/pp_alert.py` — F-241: `pool_setup_switches_15m > 2` vira item no CANAL DO DONO
  (dropbox `fila-ingest/1`, o mesmo do `restart-loop-alert.sh`/`alerta_fila.sh`), com
  cooldown e sem segredo no texto. Ate' aqui a metrica e o WARNING existiam, mas o
  incidente de 29/11 so' apareceu porque alguem abriu o `journalctl`.
* `tools/predeploy_gate.py` — F-275: a suite rapida (`-m fast`) como portao de pre-deploy,
  com o rc que o `apply` pode ler e a baseline de ambiente separada de regressao real.

Nenhum dos dois toca em engine, config ou git: um le metrica/roda pytest, o outro escreve um
arquivo no dropbox. Os testes rodam os scripts pelo CLI (subprocesso) e pelas funcoes puras.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _carrega(nome: str):
    caminho = ROOT / "tools" / f"{nome}.py"
    spec = importlib.util.spec_from_file_location(nome, caminho)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# F-241: alerta de flapping
# ---------------------------------------------------------------------------

METRICS_OK = """# HELP pool_setup_switches_15m Trocas de setup concluidas nos ultimos 15 min
# TYPE pool_setup_switches_15m gauge
pool_setup_switches_15m 0
# TYPE pool_setup_flap_total counter
pool_setup_flap_total{profile="inkling"} 0
"""

METRICS_FLAP = """# TYPE pool_setup_switches_15m gauge
pool_setup_switches_15m 4
# TYPE pool_setup_flap_total counter
pool_setup_flap_total{profile="inkling"} 2
pool_setup_switch_seconds_count{from="S-INK-35",to="S-MIX",result="ok"} 2
"""


def test_parse_e_regra_do_alerta():
    m = _carrega("pp_alert")
    samples = m.parse_metrics(METRICS_OK)
    assert samples["pool_setup_switches_15m"] == 0
    assert m.avaliar(samples)["flapping"] is False
    assert m.avaliar(m.parse_metrics(METRICS_FLAP))["flapping"] is True
    # a regra e' a MESMA do expositor (o limite 2 vem da t2487): 2 nao e' flapping, 3 e'
    dois = "pool_setup_switches_15m 2\n"
    tres = "pool_setup_switches_15m 3\n"
    assert m.avaliar(m.parse_metrics(dois))["flapping"] is False
    assert m.avaliar(m.parse_metrics(tres))["flapping"] is True
    # metrica ausente nao vira "0 trocas" silencioso
    vazio = m.avaliar(m.parse_metrics("pool_outra 1\n"))
    assert vazio["ok"] is False and vazio["switches"] is None


def test_item_do_alerta_nao_leva_segredo_e_diz_o_que_fazer():
    m = _carrega("pp_alert")
    veredito = m.avaliar(m.parse_metrics(METRICS_FLAP))
    item = m.montar_item(veredito, origem="teste")
    assert item["schema"] == "fila-ingest/1"
    assert item["chave"] == m.CHAVE
    assert item["gpu_h"] == 0 and item["placa"] == "—"
    assert "flapping" in item["titulo"]
    assert "4" in item["titulo"]
    # o texto do item so' tem numeros e o veredito (nada de chave/prompt/conteudo)
    texto = json.dumps(item, ensure_ascii=False)
    for proibido in ("Bearer", "POOL_CLIENT_KEY", "Authorization", "sk-"):
        assert proibido not in texto
    assert "/stats" in item["contexto"] and "pool_setup_switch_seconds" in item["contexto"]
    assert "Nada foi reiniciado" in item["contexto"]


def test_cli_emite_item_no_dropbox_e_respeita_o_cooldown(tmp_path, capsys):
    m = _carrega("pp_alert")
    metrics = tmp_path / "metrics.txt"
    metrics.write_text(METRICS_FLAP, encoding="utf-8")
    dropbox = tmp_path / "dropbox"
    estado = tmp_path / "estado"
    argv = ["--metrics-file", str(metrics), "--dropbox", str(dropbox),
            "--estado", str(estado), "--json"]

    assert m.main(argv) == 10                       # emitiu
    itens = list(dropbox.glob("fila-*.json"))
    assert len(itens) == 1
    item = json.loads(itens[0].read_text(encoding="utf-8"))
    assert item["schema"] == "fila-ingest/1"
    assert item["fonte"] == str(itens[0])
    assert (estado / "pool_flap_setup_switches_15m.ultimo").exists()

    # segundo disparo dentro do cooldown: nao duplica o item (nada de spam)
    assert m.main(argv) == 0
    assert len(list(dropbox.glob("fila-*.json"))) == 1
    assert "cooldown" in capsys.readouterr().out


def test_cli_sem_flapping_nao_escreve_nada(tmp_path):
    m = _carrega("pp_alert")
    metrics = tmp_path / "metrics.txt"
    metrics.write_text(METRICS_OK, encoding="utf-8")
    dropbox = tmp_path / "dropbox"
    assert m.main(["--metrics-file", str(metrics), "--dropbox", str(dropbox),
                   "--estado", str(tmp_path / "e")]) == 0
    assert not dropbox.exists() or list(dropbox.iterdir()) == []


def test_cli_dry_run_nao_grava(tmp_path):
    m = _carrega("pp_alert")
    metrics = tmp_path / "metrics.txt"
    metrics.write_text(METRICS_FLAP, encoding="utf-8")
    dropbox = tmp_path / "dropbox"
    assert m.main(["--metrics-file", str(metrics), "--dropbox", str(dropbox),
                   "--estado", str(tmp_path / "e"), "--dry-run"]) == 0
    assert not dropbox.exists() or list(dropbox.iterdir()) == []


def test_cli_metrica_ilegivel_sai_com_rc_3(tmp_path):
    m = _carrega("pp_alert")
    assert m.main(["--metrics-file", str(tmp_path / "nao-existe.txt")]) == 3


# ---------------------------------------------------------------------------
# F-275: portao de pre-deploy (-m fast)
# ---------------------------------------------------------------------------


def test_comando_do_portao_e_o_fast_com_os_ignores_de_ambiente(monkeypatch):
    g = _carrega("predeploy_gate")
    # t2518/F-274: a lista e' vazia hoje (os arquivos do plugin usam `importorskip`), mas o
    # mecanismo continua coberto: um arquivo POSIX-only futuro vira `--ignore`.
    monkeypatch.setattr(g, "POSIX_ONLY", ("tests/test_posix_only.py",))
    cmd = g.fast_command("py", ROOT, posix_only=True, workers=0)
    assert cmd[:5] == ["py", "-m", "pytest", "-q", "-m"]
    assert cmd[5] == "fast"
    assert "-p" in cmd and "no:cacheprovider" in cmd
    for arq in g.POSIX_ONLY:
        assert "--ignore" in cmd and arq in cmd
    # lista vazia (o caso de hoje) nao inventa `--ignore`
    monkeypatch.setattr(g, "POSIX_ONLY", ())
    assert "--ignore" not in g.fast_command("py", ROOT, posix_only=True, workers=0)
    # no POSIX a lista de ignores some e o alvo default e' `tests`
    assert g.fast_command("py", ROOT, posix_only=False, workers=0) == [
        "py", "-m", "pytest", "-q", "-m", "fast", "-p", "no:cacheprovider", "tests"]
    # fatias explicitas vao no fim, na ordem
    assert g.fast_command("py", ROOT, "tests/test_x.py", posix_only=False, workers=0)[-1] == \
        "tests/test_x.py"


def test_comando_do_portao_em_paralelo_usa_loadfile(monkeypatch):
    """t2527: `-n N --dist loadfile` — `loadfile` para fixture `scope="module"` rodar 1x."""
    g = _carrega("predeploy_gate")
    cmd = g.fast_command("py", ROOT, posix_only=False, workers=4)
    assert cmd[cmd.index("-n") + 1] == "4"
    assert cmd[cmd.index("--dist") + 1] == "loadfile"
    assert cmd[-1] == "tests"
    # `workers=0` nao inventa `-n` (sequencial deterministico)
    assert "-n" not in g.fast_command("py", ROOT, posix_only=False, workers=0)
    # o default vem do ambiente (`POOL_PYTEST_WORKERS`); a deteccao de xdist fica de fora
    monkeypatch.setenv("POOL_PYTEST_WORKERS", "0")
    assert g.workers_padrao() == 0
    monkeypatch.setenv("POOL_PYTEST_WORKERS", "3")
    assert g.workers_padrao() == 3
    monkeypatch.delenv("POOL_PYTEST_WORKERS")
    monkeypatch.setattr(g, "xdist_disponivel", lambda: False)
    assert g.workers_padrao() == 0


def test_resumo_e_lista_de_falhas_do_pytest():
    g = _carrega("predeploy_gate")
    saida = (
        "FAILED tests/a.py::test_um - assert 1\n"
        "FAILED tests/b.py::test_dois - assert 2\n"
        "ERROR tests/c.py - ModuleNotFoundError: No module named 'fcntl'\n"
        "============ 2 failed, 1317 passed, 1 skipped, 440 deselected in 77.74s ============\n"
    )
    counts = g.parse_summary(saida)
    assert counts["failed"] == 2 and counts["passed"] == 1317
    assert counts["skipped"] == 1 and counts["seconds"] == pytest.approx(77.74)
    assert g.failures(saida) == ["tests/a.py::test_um - assert 1",
                                 "tests/b.py::test_dois - assert 2",
                                 "tests/c.py - ModuleNotFoundError: No module named 'fcntl'"]


def test_baseline_de_ambiente_nao_reprova_o_portao(monkeypatch, tmp_path):
    g = _carrega("predeploy_gate")
    baseline = g.load_baseline(ROOT / "tests" / "baseline-windows.txt")
    assert baseline, "tests/baseline-windows.txt vazio (F-398)"
    class Fake:
        returncode = 1
        stdout = ("FAILED " + baseline[0] + " - erro POSIX\n"
                  "==== 1 failed, 10 passed in 1.0s ====\n")
        stderr = ""
    monkeypatch.setattr(g.subprocess, "run", lambda *a, **k: Fake())
    res = g.run_gate(sys.executable, ROOT, "tests/test_x.py", baseline=baseline)
    assert res["rc"] == 0                       # so' falha conhecida do Windows
    assert res["novas"] == []
    # e uma falha NOVA reprova
    class Fake2(Fake):
        stdout = ("FAILED tests/test_novo.py::test_y - assert 3\n"
                  "==== 1 failed, 10 passed in 1.0s ====\n")
    monkeypatch.setattr(g.subprocess, "run", lambda *a, **k: Fake2())
    res = g.run_gate(sys.executable, ROOT, "tests/test_x.py", baseline=baseline)
    assert res["rc"] == 10
    assert res["novas"] == ["tests/test_novo.py::test_y - assert 3"]


def test_portao_verde_e_timeout(monkeypatch):
    g = _carrega("predeploy_gate")
    class OK:
        returncode = 0
        stdout = "1317 passed in 77.0s\n"
        stderr = ""
    monkeypatch.setattr(g.subprocess, "run", lambda *a, **k: OK())
    res = g.run_gate(sys.executable, ROOT, "tests/test_x.py")
    assert res["rc"] == 0 and res["failures"] == []
    assert "VERDE" in g._fmt(res)

    def explode(*a, **k):
        raise g.subprocess.TimeoutExpired(cmd="pytest", timeout=1, output="1 passed\n")
    monkeypatch.setattr(g.subprocess, "run", explode)
    res = g.run_gate(sys.executable, ROOT, "tests/test_x.py", timeout_s=1)
    assert res["rc"] == 11
    assert res["timeout_s"] == 1


def test_cli_dry_run_imprime_o_argv(tmp_path, capsys):
    g = _carrega("predeploy_gate")
    assert g.main(["--root", str(ROOT), "--dry-run"]) == 0
    saida = capsys.readouterr().out
    assert "-m pytest" in saida and "-m fast" in saida


def test_cli_root_invalido_sai_com_rc_2(tmp_path):
    g = _carrega("predeploy_gate")
    assert g.main(["--root", str(tmp_path / "nao-e-pool"), "--dry-run"]) == 2
