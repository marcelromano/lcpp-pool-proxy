"""F-427 e F-428 (t2529) — gauge do guard POR diretorio e auto-monitoracao do `pp_alert`.

**F-427** — o agregado `pool_scheduler_vault_guard_active` so' diz QUE algum diretorio do
cofre ficou sem trava; o operador tinha de abrir o `/stats.scheduler.vault.guard.dirs` para
saber QUAL. `pool_scheduler_vault_guard_dir_active{dir}` e' a mesma verdade, por diretorio
(1 = travado aqui, 0 = sem trava/guard desligado), e o item do alerta passa a nomear os
diretorios degradados. O agregado continua sendo publicado (dashboards e a regra `== 0`).

**F-428** — `rc 3`/`rc 4` do timer eram invisiveis: o service e' oneshot com
`SuccessExitStatus=0 10`, o timer fica "waiting" e o canal do dono nao recebe nada. Cada
execucao grava `<estado>/pp-alert.prom` (textfile do expositor) com `pp_alert_last_ok`,
`pp_alert_last_run`, `pp_alert_last_rc`, `pp_alert_runs_total{result}` e
`pp_alert_items_total{rule}`; `last_ok` so' avanca em execucao que AVALIOU o `/metrics`
(a regra externa `time() - pp_alert_last_ok > 900` e' o que enxerga o vigia morto). O rc 3/4
tambem emite (best-effort, sem recursao) um item `pool:alert:pp_alert` no dropbox.

Sem rede, sem pool de verdade: `Metrics` puro, `pp_alert.main` com `--metrics-file`, e o
`vault_guard` real contra `tmp_path`.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from pool_proxy import vault_guard
from pool_proxy.obs.metrics import Metrics

ROOT = Path(__file__).resolve().parents[1]


def _carrega(nome: str):
    caminho = ROOT / "tools" / f"{nome}.py"
    spec = importlib.util.spec_from_file_location(nome, caminho)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _estado(*dirs, state="ativo", reason="", disabled=False) -> dict:
    return {"state": state, "reason": reason,
            "line": "guard: " + ("ativo" if state == "ativo" else f"inativo ({reason})"),
            "disabled": disabled,
            "dirs": [{"dir": d, "lock": d + "/.pool-owner.lock", "held": held, "error": err}
                     for d, held, err in dirs]}


def _metrics_text(*, switches=0, guard=1, dirs=()) -> str:
    linhas = ["# TYPE pool_setup_switches_15m gauge",
              f"pool_setup_switches_15m {switches}"]
    if guard is not None:
        linhas += ["# TYPE pool_scheduler_vault_guard_active gauge",
                   f"pool_scheduler_vault_guard_active {guard}"]
    for diretorio, valor in dirs:
        linhas += ["# TYPE pool_scheduler_vault_guard_dir_active gauge",
                   f'pool_scheduler_vault_guard_dir_active{{dir="{diretorio}"}} {valor}']
    return "\n".join(linhas) + "\n"


# ------------------------------------------------------------------ F-427: gauge por dir
def test_gauge_por_diretorio_um_por_dir_e_agregado_preservado():
    m = Metrics()
    # sem cofre: NENHUMA das duas series (a regra `== 0` nao pode disparar)
    assert "pool_scheduler_vault_guard_active" not in m.render([])
    m.set_vault_guard(_estado(("/kvslots/handoff", True, "")))
    texto = m.render([])
    assert "pool_scheduler_vault_guard_active 1" in texto
    assert 'pool_scheduler_vault_guard_dir_active{dir="/kvslots/handoff"} 1' in texto

    # um diretorio degrada: o AGREGADO cai para 0 e SO' o dele cai para 0
    m.set_vault_guard(_estado(("/kvslots/handoff", True, ""),
                              ("/kvslots-cold", False, "sem permissao de escrita"),
                              state="inativo", reason="/kvslots-cold: sem permissao"))
    texto = m.render([])
    assert "pool_scheduler_vault_guard_active 0" in texto
    assert 'pool_scheduler_vault_guard_dir_active{dir="/kvslots/handoff"} 1' in texto
    assert 'pool_scheduler_vault_guard_dir_active{dir="/kvslots-cold"} 0' in texto

    # sem cofre de novo: as duas series saem juntas (nunca uma sem a outra)
    m.set_vault_guard({"state": "inativo", "reason": "sem cofre", "dirs": []})
    assert "pool_scheduler_vault_guard_dir_active" not in m.render([])
    assert "pool_scheduler_vault_guard_active" not in m.render([])


def test_guard_desligado_por_env_zera_todos_os_diretorios():
    """`POOL_VAULT_OWNER=0`: o lock pode continuar held e mesmo assim nao proteger nada."""
    m = Metrics()
    m.set_vault_guard(_estado(("/kvslots", True, ""), state="inativo",
                              reason="desligado por POOL_VAULT_OWNER=0", disabled=True))
    texto = m.render([])
    assert "pool_scheduler_vault_guard_active 0" in texto
    assert 'pool_scheduler_vault_guard_dir_active{dir="/kvslots"} 0' in texto


def test_label_dir_escapa_aspas_e_quebra_de_linha():
    """`dir=` e' caminho livre: aspas/`\\`/quebra de linha nao corrompem o expositor."""
    m = Metrics()
    m.set_vault_guard(_estado(('/cofre estranho/a"b', True, ""),
                              ("/cofre\nquebrado", False, "")))
    texto = m.render([])
    assert 'dir="/cofre estranho/a\\"b"} 1' in texto
    # `\n` no caminho vira espaco: nao pode partir a amostra em duas linhas
    assert 'dir="/cofre quebrado"} 0' in texto
    linhas = [ln for ln in texto.splitlines()
              if ln.startswith("pool_scheduler_vault_guard_dir_active{")]
    assert len(linhas) == 2, linhas
    for linha in linhas:
        # a linha termina em `} <valor>`: nada de quebra injetada no label
        assert linha.rsplit("}", 1)[1].strip() in {"0", "1"}, linha


def test_status_do_guard_declara_disabled(tmp_path):
    """O status real (canal do gauge) diz que o guard foi DESLIGADO por env."""
    cofre = tmp_path / "kvslots"
    cfg = SimpleNamespace(settings=SimpleNamespace(handoff_source_dir=str(cofre),
                                                   handoff_target_dir=str(cofre)))
    guard = vault_guard.acquire(cfg)
    try:
        assert vault_guard.status()["disabled"] is False
        assert guard.status()["disabled"] is False
        vault_guard.disable("POOL_VAULT_OWNER=0")
        estado = vault_guard.status()
        assert estado["disabled"] is True and estado["state"] == "inativo"
        assert "desligado por POOL_VAULT_OWNER=0" in estado["reason"]
    finally:
        guard.close()
        vault_guard.reset()


# ------------------------------------------------------------------ F-427: item do alerta
def test_pp_alert_le_os_diretorios_degradados():
    m = _carrega("pp_alert")
    texto = _metrics_text(guard=0, dirs=(("/kvslots", 1), ("/kvslots-cold", 0)))
    assert m.guard_dirs_degradados(texto) == ["/kvslots-cold"]
    # serie ausente (pool antigo): lista vazia, o item cai no texto anterior
    assert m.guard_dirs_degradados(_metrics_text(guard=0)) == []


def test_item_do_guard_nomeia_o_diretorio_degradado():
    m = _carrega("pp_alert")
    veredito = m.avaliar(m.parse_metrics(_metrics_text(guard=0)))
    veredito["guard_dirs"] = ["/kvslots-cold"]
    item = m.montar_item_guard(veredito)
    assert "/kvslots-cold" in item["titulo"] or "/kvslots-cold" in item["contexto"]
    assert "SEM trava: /kvslots-cold" in item["contexto"]
    # sem a serie por diretorio o item continua valido (nada de "sem trava em []")
    veredito["guard_dirs"] = []
    antigo = m.montar_item_guard(veredito)
    assert "SEM trava:" not in antigo["contexto"] and "[ ]" not in antigo["titulo"]


# ------------------------------------------------------- F-428: estado e textfile
def test_last_ok_so_avanca_quando_avaliou(tmp_path):
    m = _carrega("pp_alert")
    assert m.registrar_execucao(tmp_path, resultado="ok", rc=0, agora=1000.0)
    assert (tmp_path / m.SELF_PROM).is_file()
    assert f"pp_alert_last_ok 1000" in (tmp_path / m.SELF_PROM).read_text(encoding="utf-8")
    m.registrar_execucao(tmp_path, resultado="read_error", rc=3, agora=1060.0)
    texto = (tmp_path / m.SELF_PROM).read_text(encoding="utf-8")
    assert "pp_alert_last_ok 1000" in texto            # NAO avancou: a execucao foi cega
    assert "pp_alert_last_run 1060" in texto
    assert "pp_alert_last_rc 3" in texto
    assert 'pp_alert_runs_total{result="ok"} 1' in texto
    assert 'pp_alert_runs_total{result="read_error"} 1' in texto
    estado = m.ler_self(tmp_path)
    assert estado["last_ok"] == 1000.0 and estado["last_rc"] == 3
    # arquivo ilegivel nao derruba: estado vazio normalizado
    (tmp_path / m.SELF_ESTADO).write_text("{lixo", encoding="utf-8")
    assert m.ler_self(tmp_path)["last_ok"] is None


def test_items_total_conta_por_regra():
    m = _carrega("pp_alert")
    texto = m.render_self({"last_ok": 5.0, "last_run": 6.0, "last_rc": 10,
                           "runs": {"ok": 2}, "items": {"flap": 1, "guard": 2, "self": 1}})
    assert 'pp_alert_items_total{rule="flap"} 1' in texto
    assert 'pp_alert_items_total{rule="guard"} 2' in texto
    assert 'pp_alert_items_total{rule="self"} 1' in texto
    assert "pp_alert_last_ok 5" in texto


def test_dry_run_nao_grava_estado_nem_textfile(tmp_path):
    m = _carrega("pp_alert")
    metrica = tmp_path / "m.txt"
    metrica.write_text(_metrics_text(switches=9), encoding="utf-8")
    estado = tmp_path / "estado"
    assert m.main(["--metrics-file", str(metrica), "--estado", str(estado),
                   "--dropbox", str(tmp_path / "dropbox"), "--dry-run", "--json"]) == 0
    assert not estado.exists()


# ------------------------------------------------- F-428: rc 3/4 nao fica invisivel
def test_rc_3_emite_item_proprio_e_registra_read_error(tmp_path):
    m = _carrega("pp_alert")
    estado = tmp_path / "estado"
    dropbox = tmp_path / "dropbox"
    rc = m.main(["--metrics-file", str(tmp_path / "nao-existe.txt"), "--estado", str(estado),
                 "--dropbox", str(dropbox)])
    assert rc == 3
    itens = list(dropbox.glob("*.json"))
    assert len(itens) == 1
    item = json.loads(itens[0].read_text(encoding="utf-8"))
    assert item["chave"] == m.SELF_CHAVE and item["schema"] == "fila-ingest/1"
    assert "CEGO" in item["titulo"]
    texto = (estado / m.SELF_PROM).read_text(encoding="utf-8")
    assert 'pp_alert_runs_total{result="read_error"} 1' in texto
    assert "pp_alert_last_ok" in texto and "\npp_alert_last_ok " not in texto


def test_rc_3_com_outro_processo_e_cooldown_de_um_item(tmp_path):
    """Leu o `/metrics`, mas sem nenhuma serie conhecida: rc 3, `no_metrics`, 1 item so'."""
    m = _carrega("pp_alert")
    metrica = tmp_path / "m.txt"
    metrica.write_text("# nada aqui\noutra_metrica 1\n", encoding="utf-8")
    estado, dropbox = tmp_path / "estado", tmp_path / "dropbox"
    argv = ["--metrics-file", str(metrica), "--estado", str(estado),
            "--dropbox", str(dropbox)]
    assert m.main(argv) == 3
    assert m.main(argv) == 3                       # cooldown: nao duplica o item
    assert len(list(dropbox.glob("*.json"))) == 1
    texto = (estado / m.SELF_PROM).read_text(encoding="utf-8")
    assert 'pp_alert_runs_total{result="no_metrics"} 2' in texto


def test_rc_4_registra_publish_error_sem_recursao(tmp_path):
    m = _carrega("pp_alert")
    metrica = tmp_path / "m.txt"
    metrica.write_text(_metrics_text(guard=0), encoding="utf-8")
    estado = tmp_path / "estado"
    bloqueado = tmp_path / "dropbox"                # arquivo: `mkdir` falha com OSError
    bloqueado.write_text("nao e diretorio", encoding="utf-8")
    assert m.main(["--metrics-file", str(metrica), "--estado", str(estado),
                   "--dropbox", str(bloqueado)]) == 4
    texto = (estado / m.SELF_PROM).read_text(encoding="utf-8")
    assert 'pp_alert_runs_total{result="publish_error"} 1' in texto
    # rc 4 nao e' "ok": o last_ok nao avanca e nao tenta publicar de novo
    assert "\npp_alert_last_ok " not in texto


def test_json_do_pp_alert_expoe_os_diretorios(tmp_path, capsys):
    m = _carrega("pp_alert")
    metrica = tmp_path / "m.txt"
    metrica.write_text(_metrics_text(guard=0, dirs=(("/kvslots", 1), ("/kvslots-cold", 0))),
                       encoding="utf-8")
    rc = m.main(["--metrics-file", str(metrica), "--estado", str(tmp_path / "e"),
                 "--dropbox", str(tmp_path / "d"), "--json"])
    assert rc == 10
    saida = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert saida["guard_dirs"] == ["/kvslots-cold"]
    assert saida["self_metrics"].endswith(m.SELF_PROM)
