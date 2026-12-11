"""F-424/t2523 — a linha de boot do guard (`guard: ativo (N dirs)|inativo (motivo)`).

O F-422 (t2522) mostrou que o guard do cofre degradava em silencio no host: a protecao
F-238 ficava inativa justamente onde ela existe e o unico sinal era um WARNING no journal
que ninguem le'. A t2522 ja' publicou o estado no `/stats.scheduler.vault.guard`; esta
tarefa fecha as duas outras metades:

1. **linha de boot** no journal e em `/stats.startup` (`startup.guard` + `startup.guard_line`),
   no formato que o runbook e o portao conseguem grepar;
2. **smoke de pre-deploy** (`tools/guard_smoke.py`, chamado pelo `tools/predeploy_gate.py`)
   que sobe o guard de verdade contra um cofre TEMPORARIO — o `-m fast` roda em `tmp_path`,
   onde tudo e' gravavel, e por isso nunca teria pego o F-422 — e reprova `guard: inativo`
   quando a config exige cofre.

A config avaliada e' a do repo (`deploy/config-t2318-combined.yaml`), lida pelo parser real;
os diretorios do cofre sao remapeados para um `mkdtemp` ANTES do `acquire` (o cofre de
producao pode estar travado pelo pool no ar — o smoke nunca toca nele).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from bench import make_rig
from pool_proxy import vault_guard

ROOT = Path(__file__).resolve().parents[1]


def _carrega(nome: str):
    caminho = ROOT / "tools" / f"{nome}.py"
    spec = importlib.util.spec_from_file_location(nome, caminho)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------- F-424 linha
def test_boot_line_formata_ativo_com_n_dirs_e_inativo_com_motivo():
    ativo = {"state": "ativo", "reason": "", "line": "guard: ativo",
             "dirs": [{"dir": "/a"}, {"dir": "/b"}]}
    assert vault_guard.boot_line(ativo) == "guard: ativo (2 dirs)"
    um = {"state": "ativo", "reason": "", "dirs": [{"dir": "/a"}]}
    assert vault_guard.boot_line(um) == "guard: ativo (1 dirs)"
    inativo = {"state": "inativo", "reason": "sem permissao de escrita (PermissionError)",
               "dirs": [{"dir": "/a"}]}
    assert vault_guard.boot_line(inativo) == \
        "guard: inativo (sem permissao de escrita (PermissionError))"


async def _get(rig, path: str):
    async with rig.http.get(rig.url + path) as resp:
        return resp.status, dict(resp.headers), await resp.text()


async def test_o_boot_declara_a_linha_do_guard_no_journal_e_no_stats(tmp_path, caplog):
    """Sem `cli.main` (o rig monta o `App` direto) o guard nao foi adquirido: e' o que se diz."""
    import logging

    with caplog.at_level(logging.INFO):
        rig = await make_rig(tmp_path, [{"name": "rtx3090-27b", "np": 1}])
    try:
        linha = rig.app.startup.get("guard_line") or ""
        assert linha.startswith("guard: inativo ("), linha
        assert "guard nao adquirido neste processo" in linha
        assert rig.app.startup.get("guard", {}).get("state") == "inativo"
        assert linha in caplog.text          # a MESMA frase no journal
        _st, _h, texto = await _get(rig, "/stats")
        body = json.loads(texto)
        assert body["startup"]["guard_line"] == linha
        assert body["startup"]["guard"]["state"] == "inativo"
    finally:
        await rig.stop()


async def test_o_boot_diz_ativo_quando_o_guard_esta_travado(tmp_path, caplog):
    import logging

    rig = await make_rig(tmp_path, [{"name": "rtx3090-27b", "np": 1}])
    guard = None
    try:
        cofre = tmp_path / "kvslots"
        cfg = rig.app.cfg
        cfg.settings.handoff_source_dir = str(cofre)
        cfg.settings.handoff_target_dir = str(cofre)
        guard = vault_guard.acquire(cfg)
        with caplog.at_level(logging.INFO):
            await rig.app._start_step_guard()
        linha = rig.app.startup["guard_line"]
        assert linha == "guard: ativo (1 dirs)", linha
        assert linha in caplog.text
        _st, _h, texto = await _get(rig, "/stats")
        assert json.loads(texto)["startup"]["guard_line"] == linha
    finally:
        if guard is not None:
            guard.close()
        vault_guard.reset()
        await rig.stop()


# --------------------------------------------------------------------- F-424 smoke
def _config_yaml(tmp_path: Path, *, com_cofre: bool) -> Path:
    import yaml
    settings: dict = {}
    if com_cofre:
        settings = {"handoff_source_dir": str(tmp_path / "kvslots"),
                    "handoff_target_dir": str(tmp_path / "kvslots")}
    caminho = tmp_path / "config.yaml"
    caminho.write_text(yaml.safe_dump({
        "host": "127.0.0.1", "port": 8100, "models": ["pool"],
        "backends": [{"name": "rtx3090-27b", "url": "http://127.0.0.1:9", "np": 1}],
        "settings": settings,
    }, sort_keys=False), encoding="utf-8")
    return caminho


def test_smoke_sobe_o_guard_de_verdade_contra_cofre_temporario(tmp_path):
    g = _carrega("guard_smoke")
    res = g.smoke(_config_yaml(tmp_path, com_cofre=True))
    try:
        assert res["required"] is True
        assert res["state"] == "ativo" and res["ok"] is True
        assert res["line"] == "guard: ativo (1 dirs)"
        # o cofre de verdade NAO foi tocado: tudo que o guard travou e' temporario
        for caminho in res["dirs"]:
            assert "guard-smoke-" in caminho
    finally:
        vault_guard.reset()


def test_smoke_em_config_sem_cofre_nao_exige_nem_reprova(tmp_path):
    g = _carrega("guard_smoke")
    res = g.smoke(_config_yaml(tmp_path, com_cofre=False))
    assert res["required"] is False and res["ok"] is True
    assert res["line"].startswith("guard: inativo (sem cofre configurado")
    assert g.main(["--config", str(_config_yaml(tmp_path, com_cofre=False))]) == 0


def test_smoke_reprova_guard_inativo_com_o_eacces_de_producao(tmp_path, monkeypatch):
    """O EACCES do F-422 injetado: o smoke tem de dizer INATIVO e sair rc 10.

    t2527: o pino tem de ser **no `os` do guard**, nao no `os` global. `vault_guard.os` E' o
    modulo `os` do processo: trocar `os.open` la' quebrava o `tempfile` do pytest E o do
    proprio smoke (que limpa um `mkdtemp` durante a chamada) — no CT isso virava um traceback
    recursivo de 11 mil linhas reprovando o teste; no Windows o caminho de limpeza e' outro e
    o defeito nao aparecia. Aqui o guard enxerga um `os` que so' nega o `open` do lock
    (`os.O_*`, `os.path`, `os.fsync` continuam valendo); o resto do processo fica intacto.
    """
    g = _carrega("guard_smoke")

    class OsSemOpen:
        def __init__(self, real):
            self._real = real          # o `os` de verdade, capturado ANTES do patch

        def __getattr__(self, nome):
            return getattr(self._real, nome)

        def open(self, *_a, **_k):
            raise PermissionError(13, "Permission denied")

    with monkeypatch.context() as ctx:
        ctx.setattr(vault_guard, "os", OsSemOpen(vault_guard.os))
        try:
            res = g.smoke(_config_yaml(tmp_path, com_cofre=True))
            rc = g.main(["--config", str(_config_yaml(tmp_path, com_cofre=True))])
        finally:
            vault_guard.reset()
    assert res["required"] is True
    assert res["state"] == "inativo" and res["ok"] is False
    assert res["line"].startswith("guard: inativo (")
    assert "sem permissao de escrita (PermissionError)" in res["line"]
    assert rc == 10, "a CLI do smoke tem de reprovar (rc 10) o guard inativo"


def test_cli_do_smoke_json(tmp_path, capsys):
    g = _carrega("guard_smoke")
    assert g.main(["--config", str(_config_yaml(tmp_path, com_cofre=True)), "--json"]) == 0
    dados = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert dados["schema"] == "guard-smoke/1"
    assert dados["required"] is True and dados["ok"] is True
    vault_guard.reset()


# --------------------------------------------------------------------- F-424 portao
def test_portao_reprova_guard_inativo_e_verde_quando_ativo(monkeypatch):
    g = _carrega("predeploy_gate")

    def fake(stdout, returncode=0):
        class Fake:
            pass
        f = Fake()
        f.returncode = returncode
        f.stdout = stdout
        f.stderr = ""
        return f

    inativo = json.dumps({"schema": "guard-smoke/1", "required": True, "state": "inativo",
                          "ok": False, "line": "guard: inativo (sem permissao de escrita "
                                               "(PermissionError))", "error": ""})
    monkeypatch.setattr(g.subprocess, "run", lambda *a, **k: fake(inativo))
    res = g.run_guard_smoke(sys.executable, ROOT)
    assert res["rc"] == 10 and res["required"] is True
    assert "sem permissao de escrita" in res["line"]
    texto = g._fmt({"rc": 0, "counts": {"passed": 1}, "seconds": 0.1, "failures": []}, res)
    assert "PREDEPLOY-GATE VERMELHO" in texto
    assert "guard: inativo (sem permissao" in texto

    ativo = json.dumps({"schema": "guard-smoke/1", "required": True, "state": "ativo",
                        "ok": True, "line": "guard: ativo (2 dirs)", "error": ""})
    monkeypatch.setattr(g.subprocess, "run", lambda *a, **k: fake(ativo))
    res = g.run_guard_smoke(sys.executable, ROOT)
    assert res["rc"] == 0 and res["line"] == "guard: ativo (2 dirs)"
    assert "guard: ativo (2 dirs)" in g._fmt({"rc": 0, "counts": {}, "failures": []}, res)

    sem_cofre = json.dumps({"schema": "guard-smoke/1", "required": False, "state": "inativo",
                            "ok": True, "line": "guard: inativo (sem cofre configurado "
                                                 "(nada a travar))", "error": ""})
    monkeypatch.setattr(g.subprocess, "run", lambda *a, **k: fake(sem_cofre))
    assert g.run_guard_smoke(sys.executable, ROOT)["rc"] == 0

    # smoke quebrado NAO e' verde por omissao: 12 = inconclusivo
    monkeypatch.setattr(g.subprocess, "run", lambda *a, **k: fake("lixo", returncode=3))
    res = g.run_guard_smoke(sys.executable, ROOT)
    assert res["rc"] == 12 and res["error"]


def test_cli_do_portao_combina_suite_e_guard(monkeypatch, capsys):
    g = _carrega("predeploy_gate")
    monkeypatch.setattr(g, "run_gate", lambda *a, **k: {
        "rc": 0, "counts": {"passed": 10}, "failures": [], "novas": [], "seconds": 1.0,
        "command": []})
    monkeypatch.setattr(g, "run_guard_smoke", lambda *a, **k: {
        "rc": 10, "line": "guard: inativo (sem permissao de escrita (PermissionError))",
        "required": True, "state": "inativo", "error": ""})
    assert g.main(["--root", str(ROOT)]) == 10
    saida = capsys.readouterr().out
    assert "PREDEPLOY-GATE VERMELHO" in saida and "senha" not in saida

    # suite vermelha manda (o guard nao "conserta" a suite)
    monkeypatch.setattr(g, "run_gate", lambda *a, **k: {
        "rc": 10, "counts": {"failed": 1}, "failures": ["tests/x.py::t"],
        "novas": ["tests/x.py::t"], "seconds": 1.0, "command": []})
    monkeypatch.setattr(g, "run_guard_smoke", lambda *a, **k: {
        "rc": 0, "line": "guard: ativo (1 dirs)", "required": True, "state": "ativo",
        "error": ""})
    assert g.main(["--root", str(ROOT)]) == 10


def test_dry_run_nao_roda_o_smoke(monkeypatch, capsys):
    g = _carrega("predeploy_gate")

    def nao_chame(*_a, **_k):
        raise AssertionError("--dry-run nao pode rodar o smoke")

    monkeypatch.setattr(g, "run_guard_smoke", nao_chame)
    assert g.main(["--root", str(ROOT), "--dry-run"]) == 0
    assert "-m fast" in capsys.readouterr().out


def test_smoke_com_config_inexistente_sai_com_rc_12(tmp_path):
    g = _carrega("guard_smoke")
    assert g.main(["--config", str(tmp_path / "nao-existe.yaml")]) == 12


@pytest.mark.parametrize("viva", ["deploy/config-t2318-combined.yaml"])
def test_o_smoke_fica_verde_na_config_do_repo(viva):
    """Prova de que o smoke roda na config real do repo (nao so' no YAML do teste)."""
    g = _carrega("guard_smoke")
    res = g.smoke(ROOT / viva)
    try:
        assert res["required"] is True     # a config viva tem cofre (/kvslots/handoff)
        assert res["line"].startswith("guard: ativo ("), res
    finally:
        vault_guard.reset()
