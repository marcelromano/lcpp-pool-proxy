#!/usr/bin/env python3
"""t2749 — observacao de producao do cofre frio: `/stats` + journal -> tabela e veredito.

O que este arquivo faz (item 3 do brief `t-cofre-frio-g5fila`): dado um retrato do `/stats`
do pool-proxy e a janela do journal do servico, monta a **tabela de observacao de producao**
(demotes, promotes, `cold_miss`, falhas, `codec_laps`, ocupacao de cada nivel, 503) e o
veredito do gate de fila (`tools/coldgate.py`). Anomalia nao vira silencio: sai na lista
`anomalias` e no codigo de saida.

Por que existe: a observacao do cofre frio era um punhado de `grep` no journal e uma leitura
de `/stats` a mao. O numero que fecha o veredito (p95 do `promote`, pico da fila) nao estava
em lugar nenhum; agora a coleta e' um comando repetivel e o veredito sai do MESMO codigo que
o replay e o painel usam.

Uso (do diretorio `containers/pool-proxy/`):

    # 1) retrato + janela (no control-host)
    curl -s -H "Authorization: Bearer $K" http://127.0.0.1:8100/stats > /tmp/stats.json
    journalctl -u pool-proxy --since "2026-12-06 01:27" --no-pager -o short-iso > /tmp/pp.log

    # 2) tabela
    python tools/cold_observe.py --stats-json /tmp/stats.json --journal /tmp/pp.log \\
        --desde 2026-12-06T01:27:00Z

    # 3) maquina
    python tools/cold_observe.py --stats-json /tmp/stats.json --json

O journal e' opcional (sem ele a tabela sai so' com o `/stats`, e a janela e' declarada como
desconhecida). Nada aqui abre socket: leitura de arquivo, aritmetica e regex.

Codigos de saida: 0 observacao limpa e gate verde · 1 gate reprovado ou anomalia · 3 sem
numero para decidir (janela curta/ledger vazio) · 2 uso/arquivo ilegivel.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path

BIN = Path(__file__).resolve().parent
ROOT = BIN.parent
if str(ROOT) not in sys.path:                   # permite `python tools/cold_observe.py`
    sys.path.insert(0, str(ROOT))

from tools.coldgate import g5_queue_gate        # noqa: E402

#: Marcas do journal que a tabela conta (a mesma leitura de olho, agora em regex).
PADROES = {
    "demote_ok": re.compile(r"vaultcold: .* demovida para "),
    "demote_recusado": re.compile(r"vaultcold: (?:nenhum nivel com espaco|fila de escrita no "
                                  r"teto|nivel \d+ \(.*\) abaixo do piso)"),
    "promote_falha": re.compile(r"vaultcold: (?:geracao .* em QUARENTENA|promocao de .* nao "
                                r"terminou)"),
    "vaultcold_erro": re.compile(r"vaultcold: .* falhou"),
    "orphan_dir": re.compile(r"vaultcold: diretorio .* sem linha no ledger"),
    "http_503": re.compile(r'"\s*503\b'),
}

#: Prefixo do log de acesso do aiohttp (para separar 503 por rota).
ROTA_503 = re.compile(r'"[A-Z]+ (?P<rota>/\S+) HTTP/[\d.]+" 503')


def _num(valor, default=0.0) -> float:
    try:
        return float(valor) if valor is not None else default
    except (TypeError, ValueError):
        return default


def _cold_of(stats: dict) -> dict:
    """`/stats` inteiro, `scheduler.vault` ou `vault.cold` (nesta ordem)."""
    if not isinstance(stats, dict):
        return {}
    if isinstance(stats.get("cold"), dict):
        return stats["cold"]
    sched = stats.get("scheduler")
    if isinstance(sched, dict) and isinstance(sched.get("vault"), dict):
        return _cold_of(sched["vault"])
    return stats


def conta_journal(texto: str) -> dict:
    """Conta as marcas de interesse e separa os 503 por rota (leitura, nunca inferencia)."""
    out = {chave: 0 for chave in PADROES}
    rotas: dict[str, int] = {}
    for linha in texto.splitlines():
        for chave, rx in PADROES.items():
            if rx.search(linha):
                out[chave] += 1
        achado = ROTA_503.search(linha)
        if achado:
            rota = achado.group("rota")
            rotas[rota] = rotas.get(rota, 0) + 1
    out["http_503_por_rota"] = dict(sorted(rotas.items(), key=lambda kv: -kv[1]))
    return out


def _janela_s(desde: str, texto_journal: str) -> float | None:
    """Horas cobertas: de `desde` ate' a ultima marca de tempo do journal (ou None)."""
    try:
        inicio = dt.datetime.fromisoformat(desde.replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if inicio.tzinfo is None:
        inicio = inicio.replace(tzinfo=dt.timezone.utc)
    ultimo = None
    for linha in texto_journal.splitlines():
        achado = re.match(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})", linha.strip())
        if not achado:
            continue
        try:
            marca = dt.datetime.fromisoformat(achado.group(1))
        except ValueError:
            continue
        ultimo = marca if ultimo is None or marca > ultimo else ultimo
    if ultimo is None:
        return None
    if ultimo.tzinfo is None:
        ultimo = ultimo.replace(tzinfo=dt.timezone.utc)
    return round(max(0.0, (ultimo - inicio).total_seconds()) / 3600.0, 2)


def observacao(stats: dict, journal: str = "", *, desde: str = "") -> dict:
    """A tabela + o veredito, como dados (quem imprime e' `render`)."""
    cold = _cold_of(stats)
    marcas = conta_journal(journal) if journal else {}
    horas = _janela_s(desde, journal) if (journal and desde) else None
    niveis = []
    for nivel in cold.get("levels") or []:
        if not isinstance(nivel, dict):
            continue
        niveis.append({
            "nivel": nivel.get("level"),
            "dir": nivel.get("dir", ""),
            "bytes": int(_num(nivel.get("bytes"), 0)),
            "cap_bytes": int(_num(nivel.get("cap_bytes"), 0)),
            "ocupacao_pct": (round(100.0 * _num(nivel.get("bytes"), 0)
                                   / max(1.0, _num(nivel.get("cap_bytes"), 0.0)), 1)
                             if _num(nivel.get("cap_bytes"), 0) > 0 else None),
            "free_bytes": nivel.get("free_bytes"),
            "floor_ok": nivel.get("floor_ok"),
            "generations": int(_num(nivel.get("generations"), 0)),
            "demote_mbps": nivel.get("demote_mbps"),
            "promote_mbps": nivel.get("promote_mbps"),
        })
    gate = g5_queue_gate(cold)
    anomalias: list[str] = []
    if int(_num(cold.get("failures"), 0)) > 0:
        anomalias.append("failures=%d no plugin (last_error=%r)"
                         % (int(_num(cold.get("failures"), 0)), cold.get("last_error") or ""))
    if int(_num(cold.get("quarantined"), 0)) > 0:
        anomalias.append("quarantined=%d (geracao suspeita; ver journal)"
                         % int(_num(cold.get("quarantined"), 0)))
    if int(_num(cold.get("promote_timeouts"), 0)) > 0:
        anomalias.append("promote_timeouts=%d" % int(_num(cold.get("promote_timeouts"), 0)))
    if int(_num(cold.get("codec_laps_over_2"), 0)) > 0:
        anomalias.append("codec_laps_over_2=%d (sessao recompondo erro > 2 voltas)"
                         % int(_num(cold.get("codec_laps_over_2"), 0)))
    for nivel in niveis:
        if nivel["floor_ok"] is False:
            anomalias.append("nivel %s abaixo do piso de espaco livre (%s)"
                             % (nivel["nivel"], nivel["dir"]))
    if marcas:
        if marcas.get("promote_falha"):
            anomalias.append("journal: %d linha(s) de promocao/quarentena" %
                             marcas["promote_falha"])
        if marcas.get("vaultcold_erro"):
            anomalias.append("journal: %d erro(s) do plugin (`vaultcold: ... falhou`)" %
                             marcas["vaultcold_erro"])
        if marcas.get("orphan_dir"):
            anomalias.append("journal: %d diretorio(s) sem linha no ledger (preservado)" %
                             marcas["orphan_dir"])
        if marcas.get("http_503"):
            anomalias.append("journal: %d resposta(s) 503 na janela por rota %s"
                             % (marcas["http_503"], marcas.get("http_503_por_rota") or {}))
    if horas is not None and horas < 12.0:
        anomalias.append("janela de %.2f h < 12 h: a observacao do brief exige >= 12 h" % horas)
    return {
        "janela_h": horas,
        "cold": {
            "enabled": bool(cold.get("enabled")),
            "dir": cold.get("dir", ""),
            "bytes": int(_num(cold.get("bytes"), 0)),
            "generations": int(_num(cold.get("generations"), 0)),
            "demotions": int(_num(cold.get("demotions"), 0)),
            "promotions": int(_num(cold.get("promotions"), 0)),
            "expired": int(_num(cold.get("expired"), 0)),
            "failures": int(_num(cold.get("failures"), 0)),
            "quarantined": int(_num(cold.get("quarantined"), 0)),
            "promote_timeouts": int(_num(cold.get("promote_timeouts"), 0)),
            "pending_bytes": int(_num(cold.get("pending_bytes"), 0)),
            "pending_peak_bytes": int(_num(cold.get("pending_peak_bytes"), 0)),
            "inflight": int(_num(cold.get("inflight"), 0)),
            "inflight_peak": int(_num(cold.get("inflight_peak"), 0)),
            "inflight_refusals": int(_num(cold.get("inflight_refusals"), 0)),
            "max_inflight": int(_num(cold.get("max_inflight"), 0)),
            "prefetch": cold.get("prefetch") or {},
            "prefetch_by_trigger": cold.get("prefetch_by_trigger") or {},
            "codec": cold.get("codec"),
            "codec_laps_max": int(_num(cold.get("codec_laps_max"), 0)),
            "codec_laps_over_2": int(_num(cold.get("codec_laps_over_2"), 0)),
            "promote_wait": cold.get("promote_wait") or {},
            "promote_copy": cold.get("promote_copy") or {},
        },
        "niveis": niveis,
        "journal": marcas,
        "gate": gate,
        "anomalias": anomalias,
    }


def render(obs: dict) -> str:
    """Tabela markdown da observacao (o formato que vai no RESULT/relatorio)."""
    cold, gate = obs["cold"], obs["gate"]
    horas = obs.get("janela_h")
    linhas = ["| item | valor |", "|---|---|"]
    linhas.append("| janela observada | %s |"
                  % ("%.2f h" % horas if horas is not None else "desconhecida (sem journal)"))
    linhas.append("| frio ligado | %s (%s) |" % (cold["enabled"], cold["dir"]))
    linhas.append("| demotes / promotes / expired | %d / %d / %d |"
                  % (cold["demotions"], cold["promotions"], cold["expired"]))
    linhas.append("| geracoes `ready` / bytes | %d / %d |"
                  % (cold["generations"], cold["bytes"]))
    linhas.append("| falhas / quarentena / timeouts | %d / %d / %d |"
                  % (cold["failures"], cold["quarantined"], cold["promote_timeouts"]))
    linhas.append("| fila: inflight (pico) / max_inflight | %d (%d) / %d |"
                  % (cold["inflight"], cold["inflight_peak"], cold["max_inflight"]))
    linhas.append("| fila: pending (pico) bytes | %d (%d) |"
                  % (cold["pending_bytes"], cold["pending_peak_bytes"]))
    linhas.append("| recusas por teto de fila | %d |" % cold["inflight_refusals"])
    espera = cold["promote_wait"] or {}
    copia = cold["promote_copy"] or {}
    linhas.append("| promote p50/p95 (espera+copia) | %s / %s s (n=%s) |"
                  % (espera.get("p50_s"), espera.get("p95_s"), espera.get("n", 0)))
    linhas.append("| promote p50/p95 (copia) | %s / %s s (n=%s) |"
                  % (copia.get("p50_s"), copia.get("p95_s"), copia.get("n", 0)))
    pref = cold["prefetch"] or {}
    linhas.append("| prefetch req/hits/misses (por gatilho) | %s / %s / %s %s |"
                  % (pref.get("requests", 0), pref.get("hits", 0), pref.get("misses", 0),
                     cold["prefetch_by_trigger"] or {}))
    linhas.append("| codec / laps max / over 2 | %s / %d / %d |"
                  % (cold.get("codec"), cold["codec_laps_max"], cold["codec_laps_over_2"]))
    for nivel in obs["niveis"]:
        linhas.append("| nivel %s %s | %d/%d B (%s%%), livre %s, piso_ok=%s, %d ger. |"
                      % (nivel["nivel"], nivel["dir"], nivel["bytes"], nivel["cap_bytes"],
                         nivel["ocupacao_pct"], nivel["free_bytes"], nivel["floor_ok"],
                         nivel["generations"]))
    marcas = obs.get("journal") or {}
    if marcas:
        linhas.append("| journal: demote ok/recusado | %d / %d |"
                      % (marcas.get("demote_ok", 0), marcas.get("demote_recusado", 0)))
        linhas.append("| journal: 503 / rotas | %d %s |"
                      % (marcas.get("http_503", 0), marcas.get("http_503_por_rota") or {}))
    rotulo = {True: "VERDE", False: "REPROVADO", None: "INCONCLUSIVO"}[gate["ok"]]
    linhas.append("| **gate de fila (G5)** | **%s** |" % rotulo)
    for chave, texto in gate["checks"]["detalhe"].items():
        linhas.append("| %s | %s |" % (chave, texto))
    if obs["anomalias"]:
        linhas.append("| **anomalias** | %s |" % "; ".join(obs["anomalias"]))
    return "\n".join(linhas)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="observacao de producao do cofre frio (t2749)")
    ap.add_argument("--stats-json", required=True, help="retrato do /stats (arquivo)")
    ap.add_argument("--journal", default="", help="journal do pool-proxy (-o short-iso)")
    ap.add_argument("--desde", default="", help="ISO do inicio da janela (ex.: 2026-12-06T01:27:00Z)")
    ap.add_argument("--json", action="store_true", help="uma linha (envelope de maquina)")
    args = ap.parse_args(argv)
    try:
        with open(args.stats_json, encoding="utf-8") as fh:
            stats = json.load(fh)
        journal = ""
        if args.journal:
            journal = Path(args.journal).read_text(encoding="utf-8", errors="replace")
    except (OSError, ValueError) as exc:
        print("cold_observe: %s" % exc, file=sys.stderr)
        return 2
    obs = observacao(stats, journal, desde=args.desde)
    if args.json:
        print(json.dumps(obs, sort_keys=True, ensure_ascii=False))
    else:
        print(render(obs))
    rcs = [obs["gate"]["ok"]]
    if obs["gate"]["ok"] is False or obs["anomalias"]:
        return 1
    if rcs[0] is None:
        return 3
    return 0


if __name__ == "__main__":                      # pragma: no cover - CLI
    raise SystemExit(main())
