"""Estrutura da fatia F2+F4+P-09 (t1938) — guarda de regressao barata.

Nao testa fluxo (isso e a suite inteira): fixa **onde as coisas moram** e que a
superficie externa nao mudou.

* F2: `main`/`run_app_kwargs` moram em `pool_proxy/cli.py`; `app.py` fica so com a
  composicao. A linha de comando (`python -m pool_proxy -c <cfg> [--host] [--port]`,
  a da unit systemd) e a mesma.
* F4: o diretorio de estado tem um dono (`paths.py`): nenhum literal de
  `/var/lib/pool-proxy` no resto do pacote, e os dois kill switches de runtime seguem
  `POOL_PROXY_STATE_DIR` — sem mexer no caminho que a config viva declara.
* P-09: `kvtier_import.py`, `patches/` e `real/` sairam do pacote de producao; a
  bancada manual foi preservada em `bench/real/`.
"""
import subprocess
import sys
from pathlib import Path

import pytest

from pool_proxy import cli
from pool_proxy import config as cfgmod
from pool_proxy.app import App

BASE = Path(__file__).resolve().parents[1]


def test_f2_cli_saiu_do_app_e_a_linha_de_comando_e_a_mesma():
    assert hasattr(cli, "main") and hasattr(cli, "run_app_kwargs")
    assert not hasattr(App, "main") and not hasattr(App, "run_app_kwargs")
    corpo = (BASE / "pool_proxy" / "app.py").read_text(encoding="utf-8")
    assert "def main(" not in corpo and "run_app_kwargs" not in corpo
    assert "import argparse" not in corpo
    # `python -m pool_proxy` (ExecStart da unit) continua resolvendo e listando as flags
    out = subprocess.run([sys.executable, "-m", "pool_proxy", "--help"], cwd=str(BASE),
                         capture_output=True, text=True, timeout=180)
    assert out.returncode == 0, out.stderr
    for flag in ("--config", "--host", "--port"):
        assert flag in out.stdout
    # `-c` e obrigatorio (sem ele o argparse sai com 2)
    sem_c = subprocess.run([sys.executable, "-m", "pool_proxy"], cwd=str(BASE),
                           capture_output=True, text=True, timeout=180)
    assert sem_c.returncode == 2


def test_f2_main_liga_run_app_com_host_porta_e_config(tmp_path, monkeypatch):
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(
        "host: 127.0.0.1\n"
        "port: 8123\n"
        "models: [pool]\n"
        "backends:\n"
        "  - name: a\n"
        "    url: http://127.0.0.1:1\n",
        encoding="utf-8")
    visto = {}

    def run_app(app, host=None, port=None, **kw):
        visto.update(host=host, port=port, kw=kw)

    monkeypatch.setattr(cli.web, "run_app", run_app)
    monkeypatch.setattr(sys, "argv", ["pool_proxy", "-c", str(cfg_file)])
    cli.main()
    assert (visto["host"], visto["port"]) == ("127.0.0.1", 8123)   # do YAML
    assert visto["kw"] == {"handler_cancellation": True}
    monkeypatch.setattr(sys, "argv",
                        ["pool_proxy", "-c", str(cfg_file), "--host", "0.0.0.0", "--port", "9000"])
    cli.main()
    assert (visto["host"], visto["port"]) == ("0.0.0.0", 9000)     # da linha de comando


def test_f4_so_paths_py_tem_o_literal_do_diretorio_de_estado():
    achados = []
    for path in sorted((BASE / "pool_proxy").rglob("*.py")):
        if path.name == "paths.py":
            continue
        for n, linha in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if "/var/lib/pool-proxy" in linha:
                achados.append(f"{path.relative_to(BASE)}:{n}")
    assert achados == []


def test_f4_config_viva_mantem_os_mesmos_paths_de_estado():
    """F4 nao muda o que a producao usa: as chaves declaradas no YAML vencem o default."""
    cfg = cfgmod.load(str(BASE / "deploy" / "config-handoff-router.yaml"))
    assert cfg.settings.contention_disable_file == "/var/lib/pool-proxy/contention.disabled"
    assert cfg.settings.testjobs.disable_file == "/var/lib/pool-proxy/testjobs.disable"
    assert cfg.settings.testjobs.job_root == "/var/lib/pool-proxy/testjobs"
    assert cfg.backends[1].slotops_ledger_dir == "/var/lib/pool-proxy/slot-operations"


def test_p09_residuos_fora_do_pacote():
    assert not (BASE / "pool_proxy" / "kvtier_import.py").exists()
    assert not (BASE / "patches").exists()
    assert not (BASE / "real").exists()
    # a bancada manual foi preservada, fora do pacote de producao
    for nome in ("ckpt.sh", "config-3090-router.yaml", "drive-switch.py", "rt3090.sh", "rtmi50.ini"):
        assert (BASE / "bench" / "real" / nome).is_file(), nome
    # o preset das MI50 lido pelo teste de config de producao aponta para o lugar novo
    texto = (BASE / "tests" / "test_mi50_modes.py").read_text(encoding="utf-8")
    assert '"..", "bench", "real", "rtmi50.ini"' in texto
    # nada no runtime referencia a ferramenta offline removida
    for path in sorted((BASE / "pool_proxy").rglob("*.py")):
        assert "kvtier_import" not in path.read_text(encoding="utf-8"), path


def test_p09_runtime_nao_importa_a_bancada():
    """DESENHO §3: `bench/` (e `bench/real/`) e codigo de teste, nunca do caminho de producao."""
    for path in sorted((BASE / "pool_proxy").rglob("*.py")):
        texto = path.read_text(encoding="utf-8")
        for proibido in ("import bench", "from bench", "bench.real"):
            assert proibido not in texto, f"{path.relative_to(BASE)}: {proibido}"
