#!/usr/bin/env python3
"""t2749 — G5 substituido: GATE DE FILA do cofre frio (funcao pura sobre o `/stats`).

O G5 da t2720 era "mediana do `demote` <= 6 s para 3,4 GiB". A t2741 mediu o numero de
verdade no volume de producao: 3,4 GiB levam **16,85 s** no SSD e **23,85 s** no tank com
dados incompressiveis (os "2,4 s" da t2716/t2720 eram page cache) — o criterio nunca fecharia,
e nao deveria: o `demote` e' **assincrono** (o arquivo quente so' sai quando a copia publica
`ready`), entao essa latencia nao chega ao cliente. Quem paga I/O no caminho do cliente e' o
`promote` (restore da sessao), e o numero que o sustenta e' de **fila**.

O portao, entao, tem tres clausulas e todas leem numeros que o plugin publica:

* **F1 fila limitada** — `max_inflight` declarado (> 0) e `inflight_peak <= max_inflight`.
  Acima do teto a eviccao cai no `unlink()` de hoje (`inflight_refusals` conta): a fila nao
  cresce contra o tmpfs;
* **F2 bytes limitados** — `pending_peak_bytes <= max_inflight * maior sessao` (a conta que
  fecha o pior caso: N reservas do maior blob do ledger, ou o teto do nivel se o ledger ainda
  estiver vazio);
* **F3 o cliente nao espera a copia** — `promote_wait_p95_s <= 30 s` (3,4 GiB no piso mais
  frio medido, 23,85 s, com folga de fila) e `promote_timeouts == 0`.

O `demote` continua publicado (`demote_mbps`, p50/p95 no replay) como **custo de I/O do
volume** — informacao para calibrar `max_inflight` e `io_threads`, nao portao.

Uso (biblioteca):

    from tools.coldgate import g5_queue_gate
    veredito = g5_queue_gate(stats["scheduler"]["vault"]["cold"])
    veredito["ok"], veredito["motivos"]

Uso (CLI, leitura):

    python tools/coldgate.py --stats-json /tmp/stats.json          # `curl /stats`
    python tools/coldgate.py --stats-json /tmp/stats.json --json   # envelope de 1 linha
    echo '{"max_inflight": 8, "inflight_peak": 3, ...}' | python tools/coldgate.py -

Codigos de saida: 0 portao verde · 1 portao reprovado · 3 inconclusivo (amostra insuficiente:
fila sem numero de promocao ainda) · 2 uso/arquivo.

Nada aqui abre socket, toca `/kvslots*` ou importa o pacote `pool_proxy`: e' aritmetica sobre
um retrato, o que a torna utilizavel no replay (t2741), no `/stats` vivo e num teste `fast`.
"""
from __future__ import annotations

import argparse
import json
import sys

#: Teto da latencia do restore como o cliente a ve' (submit -> arquivo no tmpfs), em segundos.
#: Base medida (t2741 §4): 3,4 GiB no SSD ~2 s (1,7 GB/s) e no tank 23,85 s (146 MB/s); 30 s
#: e' o pior caso medido do piso mais frio com folga de fila.
G5_PROMOTE_P95_S = 30.0


def _num(valor, default=0.0):
    """Numero tolerante: `None`/lixo viram o default (retrato de painel nao e' confiavel)."""
    try:
        if valor is None:
            return default
        out = float(valor)
    except (TypeError, ValueError):
        return default
    return out if out == out else default          # NaN -> default


def _p95(bloco) -> float | None:
    """`p95_s` de um bloco de percentis (`promote_wait`); `None` = sem amostra."""
    if not isinstance(bloco, dict):
        return None
    if int(_num(bloco.get("n"), 0)) <= 0:
        return None
    valor = bloco.get("p95_s")
    return None if valor is None else _num(valor)


def g5_queue_gate(cold: dict, *, limite_s: float = G5_PROMOTE_P95_S) -> dict:
    """Veredito do gate de fila a partir do bloco `vault.cold` do `/stats`.

    Devolve `{"ok": bool|None, "limite_s": float, "checks": {...}, "numeros": {...},
    "motivos": [...], "inconclusivo": [...]}`. `ok is None` = **nao da' para decidir** (nenhuma promocao
    amostrada ainda) — nunca um verde por ausencia de evidencia.

    Cada check vale `True`/`False`/`None`; `None` significa "sem o numero necessário".
    """
    cold = dict(cold or {})
    max_inflight = int(_num(cold.get("max_inflight"), 0))
    inflight = int(_num(cold.get("inflight"), 0))
    inflight_peak = int(_num(cold.get("inflight_peak"), inflight))
    pending_peak = int(_num(cold.get("pending_peak_bytes"), 0))
    pending_now = int(_num(cold.get("pending_bytes"), 0))
    maior = int(_num(cold.get("max_generation_bytes"), 0))
    if maior <= 0:
        # ledger vazio: o pior caso de UMA sessao e' o teto do nivel mais quente.
        niveis = cold.get("levels") or []
        caps = [int(_num(n.get("cap_bytes"), 0)) for n in niveis if isinstance(n, dict)]
        maior = min([c for c in caps if c > 0], default=0)
    p95 = _p95(cold.get("promote_wait"))
    timeouts = int(_num(cold.get("promote_timeouts"), 0))
    failures = int(_num(cold.get("failures"), 0))

    # -- F1: a fila tem teto e o pico respeitou o teto ----------------------
    if "max_inflight" not in cold:
        # Build anterior ao gate de fila (t2749): o `/stats` nem publica a chave. Nao e'
        # "sem teto declarado", e' codigo velho — inconclusivo, com o motivo escrito.
        f1 = None
        f1_nota = "build sem o gate de fila (chave `max_inflight` ausente do /stats)"
    elif max_inflight <= 0:
        f1 = False
        f1_nota = "max_inflight declarado como 0 (sem teto): a fila pode crescer sem limite"
    else:
        f1 = bool(inflight_peak <= max_inflight)
        f1_nota = ("pico de %d escrita(s) em voo, teto %d" % (inflight_peak, max_inflight))
        if not f1:
            f1_nota += " — a fila passou do teto"

    # -- F2: os bytes reservados cabem na conta do teto ---------------------
    if "max_inflight" not in cold:
        f2 = None
        f2_nota = "build sem o gate de fila: conta de bytes indefinida"
        teto_bytes = 0
    elif max_inflight <= 0 or maior <= 0:
        f2 = None if maior <= 0 else False
        f2_nota = ("sem tamanho de geracao para a conta" if maior <= 0
                   else "max_inflight declarado como 0: conta de bytes indefinida")
        teto_bytes = 0
    else:
        teto_bytes = int(max_inflight) * int(maior)
        f2 = bool(max(pending_peak, pending_now) <= teto_bytes)
        f2_nota = ("pico de %d bytes reservados, teto %d (%d x %d)"
                   % (max(pending_peak, pending_now), teto_bytes, max_inflight, maior))
        if not f2:
            f2_nota += " — a fila de bytes passou do teto"

    # -- F3: o restore cabe no que o cliente tolera -------------------------
    f3 = None if p95 is None else bool(p95 <= float(limite_s) and timeouts == 0)
    if p95 is None:
        f3_nota = "nenhuma promocao amostrada ainda"
    else:
        f3_nota = ("p95 do promote (espera + copia) %.3f s, limite %.1f s, %d timeout(s)"
                   % (p95, float(limite_s), timeouts))
        if timeouts:
            f3 = False
            f3_nota += " — promocao estourada na janela"

    checks = {
        "F1_fila_limitada": f1,
        "F2_bytes_limitados": f2,
        "F3_cliente_nao_espera": f3,
        "detalhe": {"F1": f1_nota, "F2": f2_nota, "F3": f3_nota},
        "numeros": {
            "max_inflight": max_inflight, "inflight": inflight,
            "inflight_peak": inflight_peak,
            "inflight_refusals": int(_num(cold.get("inflight_refusals"), 0)),
            "pending_bytes": pending_now, "pending_peak_bytes": pending_peak,
            "max_generation_bytes": maior, "teto_bytes": teto_bytes,
            "promote_p95_s": p95, "promote_timeouts": timeouts, "failures": failures,
        },
    }
    motivos = [texto for chave, texto in
               (("F1_fila_limitada", f1_nota), ("F2_bytes_limitados", f2_nota),
                ("F3_cliente_nao_espera", f3_nota))
               if checks[chave] is False]
    inconclusivo = [texto for chave, texto in
                    (("F1_fila_limitada", f1_nota), ("F2_bytes_limitados", f2_nota),
                     ("F3_cliente_nao_espera", f3_nota))
                    if checks[chave] is None]
    if any(checks[c] is False for c in ("F1_fila_limitada", "F2_bytes_limitados",
                                        "F3_cliente_nao_espera")):
        ok = False
    elif inconclusivo:
        ok = None
    else:
        ok = True
    return {"ok": ok, "limite_s": float(limite_s), "checks": checks,
            "numeros": checks["numeros"], "motivos": motivos,
            "inconclusivo": inconclusivo}


def _cold_of(stats: dict) -> dict:
    """Aceita o `/stats` inteiro, o bloco `scheduler.vault` ou o `vault.cold` direto."""
    if not isinstance(stats, dict):
        raise ValueError("retrato nao e' um objeto JSON")
    if "cold" in stats and isinstance(stats.get("cold"), dict):
        return stats["cold"]
    sched = stats.get("scheduler")
    if isinstance(sched, dict) and isinstance(sched.get("vault"), dict):
        return _cold_of(sched["vault"])
    if "max_inflight" in stats or "inflight_peak" in stats:
        return stats
    raise ValueError("nao achei o bloco do cofre frio (scheduler.vault.cold) no retrato")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="gate de fila do cofre frio (t2749)")
    ap.add_argument("--stats-json", default="",
                    help="arquivo com o /stats (ou '-' para stdin); '-' tambem aceita o bloco")
    ap.add_argument("--json", action="store_true", help="uma linha (envelope de maquina)")
    ap.add_argument("--limite-s", type=float, default=G5_PROMOTE_P95_S,
                    help="teto do p95 do promote em segundos (default %.0f)" % G5_PROMOTE_P95_S)
    args = ap.parse_args(argv)

    origem = args.stats_json or "-"
    try:
        if origem == "-":
            bruto = json.load(sys.stdin)
        else:
            with open(origem, encoding="utf-8") as fh:
                bruto = json.load(fh)
    except (OSError, ValueError) as exc:
        print("coldgate: nao li o retrato (%s)" % exc, file=sys.stderr)
        return 2
    try:
        cold = _cold_of(bruto)
    except ValueError as exc:
        print("coldgate: %s" % exc, file=sys.stderr)
        return 2
    veredito = g5_queue_gate(cold, limite_s=args.limite_s)
    if args.json:
        print(json.dumps(veredito, sort_keys=True, ensure_ascii=False))
    else:
        rotulo = {True: "OK", False: "REPROVADO", None: "INCONCLUSIVO"}[veredito["ok"]]
        print("== gate de fila do cofre frio (G5 substituido): %s" % rotulo)
        for chave, texto in veredito["checks"]["detalhe"].items():
            marca = {True: "ok  ", False: "FALHA", None: "?   "}[
                veredito["checks"][{"F1": "F1_fila_limitada", "F2": "F2_bytes_limitados",
                                    "F3": "F3_cliente_nao_espera"}[chave]]]
            print("  %s %s: %s" % (marca, chave, texto))
        for motivo in veredito["motivos"]:
            print("  - %s" % motivo)
        for motivo in veredito["inconclusivo"]:
            print("  ~ sem numero: %s" % motivo)
    if veredito["ok"] is True:
        return 0
    return 3 if veredito["ok"] is None else 1


if __name__ == "__main__":                      # pragma: no cover - CLI
    raise SystemExit(main())
