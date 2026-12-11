"""F-419 e F-423 (t2523) — as duas regras novas do `tools/pp_alert.py`.

O `pp_alert.py` nasceu (t2514/F-241) com UMA regra: `pool_setup_switches_15m > 2`. O lote
POOL 3 acrescenta duas, com a mesma entrega (item `fila-ingest/1` no dropbox de alertas,
cooldown por chave, nenhum segredo no texto):

* **F-419** — `sum(pool_scheduler_dispatch_failures_total) > 2` em 10 min. O contador e'
  monotonico e o timer roda a cada 2 min: a janela de 10 min vem do historico de amostras
  (`<estado>/dispatch-failures.json`) que o proprio script guarda. Um `> 2` entre duas
  leituras esconderia o conta-gotas (1 falha a cada 2 min tambem passa do limite);
* **F-423** — `pool_scheduler_vault_guard_active == 0` (F-238/F-422). Serie AUSENTE = pool
  sem cofre: nao alerta (nada a proteger).

O que continua igual: a regra do flapping, as chaves/cooldown por regra, o rc (0 avaliado,
10 emitiu, 3 nao leu, 4 nao publicou) e o `--dry-run` sem gravar nada (inclusive o
historico).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _carrega(nome: str):
    caminho = ROOT / "tools" / f"{nome}.py"
    spec = importlib.util.spec_from_file_location(nome, caminho)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _metrics(*, switches: float = 0, despacho_27b: float = 0, despacho_35b: float = 0,
             guard: float | None = 1) -> str:
    linhas = ["# TYPE pool_setup_switches_15m gauge",
              f"pool_setup_switches_15m {switches}"]
    if despacho_27b or despacho_35b:
        linhas += ["# TYPE pool_scheduler_dispatch_failures_total counter",
                   'pool_scheduler_dispatch_failures_total{backend="rtx3090-27b",'
                   f'type="RuntimeError"}} {despacho_27b}',
                   'pool_scheduler_dispatch_failures_total{backend="amd-block-35b",'
                   f'type="OSError"}} {despacho_35b}']
    if guard is not None:
        linhas += ["# TYPE pool_scheduler_vault_guard_active gauge",
                   f"pool_scheduler_vault_guard_active {guard}"]
    return "\n".join(linhas) + "\n"


# --------------------------------------------------------------- leitura e janela
def test_somar_series_soma_os_rotulos_e_parse_metrics_fica_com_a_ultima():
    m = _carrega("pp_alert")
    texto = _metrics(despacho_27b=2, despacho_35b=3)
    assert m.somar_series(texto)["pool_scheduler_dispatch_failures_total"] == 5.0
    # compat: `parse_metrics` continua "ultima amostra" (gauge/serie sem rotulo)
    assert m.parse_metrics(texto)["pool_setup_switches_15m"] == 0.0


def test_delta_da_janela_de_10_min():
    m = _carrega("pp_alert")
    agora = 1_000_000.0
    # primeira execucao: a amostra e' a linha de base (nao alerta)
    assert m.delta_janela([], 7.0, agora=agora) == (0.0, 0.0)
    # amostra de 2 min atras: delta real
    assert m.delta_janela([[agora - 120, 2.0]], 5.0, agora=agora) == (3.0, 120.0)
    # amostra mais velha que a janela: usa a imediatamente anterior ao corte
    amostras = [[agora - 1200, 1.0], [agora - 300, 4.0]]
    assert m.delta_janela(amostras, 5.0, agora=agora) == (1.0, 300.0)
    # contador DIMINUIU = restart sem counters: conta desde zero, sem base
    assert m.delta_janela([[agora - 120, 9.0]], 1.0, agora=agora) == (1.0, 0.0)


def test_historico_grava_poda_e_nao_quebra_com_arquivo_ilegivel(tmp_path):
    m = _carrega("pp_alert")
    agora = 10_000.0
    m.gravar_historico([[agora - 1000, 1.0], [agora - 60, 2.0]], tmp_path,
                       agora=agora)
    lido = m.ler_historico(tmp_path)
    # a amostra imediatamente anterior ao corte fica como BASE do delta da proxima rodada
    assert lido == [[agora - 1000, 1.0], [agora - 60, 2.0]]
    (tmp_path / m.DISPATCH_HISTORICO).write_text("{nao e json", encoding="utf-8")
    assert m.ler_historico(tmp_path) == []


# ------------------------------------------------------------------------- regras
def test_regra_das_falhas_de_despacho_usa_a_soma_e_a_janela():
    m = _carrega("pp_alert")
    agora = 5_000.0
    texto = _metrics(despacho_27b=3, despacho_35b=1)
    v = m.avaliar(m.parse_metrics(texto), series=m.somar_series(texto),
                  historico=[[agora - 120, 1.0]], agora=agora)
    assert v["dispatch_failures"] == 4.0
    assert v["dispatch_delta"] == 3.0 and v["dispatch_alert"] is True
    # exatamente no limite (>2) nao alerta: 2 falhas em 10 min e' o aceitavel
    v2 = m.avaliar(m.parse_metrics(_metrics(despacho_27b=2)),
                   series=m.somar_series(_metrics(despacho_27b=2)),
                   historico=[[agora - 60, 0.0]], agora=agora)
    assert v2["dispatch_delta"] == 2.0 and v2["dispatch_alert"] is False
    # metrica ausente nao vira "0 falhas"
    v3 = m.avaliar({"pool_setup_switches_15m": 0}, series={}, historico=[], agora=agora)
    assert v3["dispatch_failures"] is None and v3["dispatch_alert"] is False
    assert v3["ok"] is True            # o `_15m` presente ja' basta para avaliar


def test_regra_do_guard_do_cofre_alerta_so_com_a_serie_zerada():
    m = _carrega("pp_alert")
    zero = m.avaliar(m.parse_metrics(_metrics(guard=0)))
    assert zero["guard_alert"] is True and zero["guard_active"] == 0
    um = m.avaliar(m.parse_metrics(_metrics(guard=1)))
    assert um["guard_alert"] is False
    # pool sem cofre: a serie NAO existe (no lugar de um 0 que alarmaria)
    sem = m.avaliar(m.parse_metrics(_metrics(guard=None)))
    assert sem["guard_active"] is None and sem["guard_alert"] is False


def test_itens_das_duas_regras_nao_levam_segredo_e_dizem_o_que_fazer():
    m = _carrega("pp_alert")
    agora = 5_000.0
    texto = _metrics(despacho_27b=4, guard=0)
    v = m.avaliar(m.parse_metrics(texto), series=m.somar_series(texto),
                  historico=[[agora - 60, 0.0]], agora=agora)
    for item in (m.montar_item_dispatch(v), m.montar_item_guard(v)):
        assert item["schema"] == "fila-ingest/1"
        assert item["gpu_h"] == 0 and item["placa"] == "—"
        texto_item = json.dumps(item, ensure_ascii=False)
        for proibido in ("Bearer", "POOL_CLIENT_KEY", "Authorization", "sk-"):
            assert proibido not in texto_item
    assert "despacho" in m.montar_item_dispatch(v)["titulo"]
    assert "4" in m.montar_item_dispatch(v)["titulo"]
    assert "/stats.scheduler.vault.guard.line" in m.montar_item_guard(v)["contexto"]


# ---------------------------------------------------------------------------- CLI
def test_cli_emite_os_dois_itens_na_rajada(tmp_path, capsys):
    m = _carrega("pp_alert")
    dropbox = tmp_path / "dropbox"
    estado = tmp_path / "estado"
    base = ["--dropbox", str(dropbox), "--estado", str(estado)]

    # primeira leitura: linha de base (1 falha acumulada)
    um = tmp_path / "m1.txt"
    um.write_text(_metrics(despacho_27b=1, guard=1), encoding="utf-8")
    assert m.main(["--metrics-file", str(um), *base]) == 0
    assert list(dropbox.glob("fila-*.json")) == []          # nada acima do limite ainda
    assert (estado / m.DISPATCH_HISTORICO).exists()

    # segunda leitura: +4 falhas na janela e o guard caiu para 0
    dois = tmp_path / "m2.txt"
    dois.write_text(_metrics(despacho_27b=4, despacho_35b=1, guard=0), encoding="utf-8")
    assert m.main(["--metrics-file", str(dois), *base, "--json"]) == 10
    itens = sorted(dropbox.glob("fila-*.json"))
    assert len(itens) == 2, [i.name for i in itens]
    chaves = {json.loads(i.read_text(encoding="utf-8"))["chave"] for i in itens}
    assert chaves == {m.DISPATCH_CHAVE, m.GUARD_CHAVE}
    saida = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert saida["alert"] is True and saida["emitted"] is True
    assert saida["dispatch_delta"] == 4.0 and saida["guard_active"] == 0.0
    # cooldown por chave: a terceira leitura nao duplica
    assert m.main(["--metrics-file", str(dois), *base]) == 0
    assert len(list(dropbox.glob("fila-*.json"))) == 2
    assert "cooldown" in capsys.readouterr().out


def test_cli_nao_alerta_com_duas_falhas(tmp_path):
    m = _carrega("pp_alert")
    base = ["--dropbox", str(tmp_path / "d"), "--estado", str(tmp_path / "e")]
    m.main(["--metrics-file", str(_escreve(tmp_path, "a.txt",
                                           _metrics(despacho_27b=0))), *base])
    rc = m.main(["--metrics-file", str(_escreve(tmp_path, "b.txt",
                                                _metrics(despacho_27b=2))), *base])
    assert rc == 0
    assert list((tmp_path / "d").glob("fila-*.json")) == []


def test_dry_run_nao_grava_historico_nem_item(tmp_path):
    m = _carrega("pp_alert")
    base = ["--dropbox", str(tmp_path / "d"), "--estado", str(tmp_path / "e")]
    m.main(["--metrics-file", str(_escreve(tmp_path, "a.txt", _metrics(despacho_27b=1))),
            *base])
    historico = (tmp_path / "e" / m.DISPATCH_HISTORICO).read_text(encoding="utf-8")
    assert m.main(["--metrics-file", str(_escreve(tmp_path, "b.txt",
                                                  _metrics(despacho_27b=9, guard=0))),
                   *base, "--dry-run"]) == 0
    assert list((tmp_path / "d").glob("fila-*.json")) == []
    assert (tmp_path / "e" / m.DISPATCH_HISTORICO).read_text(encoding="utf-8") == historico


def test_metrica_ilegivel_continua_rc_3(tmp_path):
    m = _carrega("pp_alert")
    assert m.main(["--metrics-file", str(tmp_path / "nao-existe.txt")]) == 3
    vazio = tmp_path / "vazio.txt"
    vazio.write_text("pool_outra 1\n", encoding="utf-8")
    assert m.main(["--metrics-file", str(vazio)]) == 3


def _escreve(tmp_path: Path, nome: str, texto: str) -> Path:
    caminho = tmp_path / nome
    caminho.write_text(texto, encoding="utf-8")
    return caminho
