"""Gate de tráfego real sobre o `request-log.jsonl` do pool-proxy (t2369): filtrar por campanha.

Contexto medido (t2368): na janela de 7 dias, 86,5 % dos tokens de prefill do parque vinham de
campanha/sweep e só 13,5 % da classe agente — qualquer ranking de alavanca medido no log inteiro
estava contaminado. Por isso o harness (`parkpipe`) passou a mandar `X-Park-Campaign: <tNNNN>` e o
pool grava `origin.campaign` em cada registro; este gate **separa** os dois lados e calcula o
número só no tráfego real (sem campanha).

A métrica de prefixo usa o campo novo do request-log (`prefix_reusable_tokens`), preenchido pelo
`SlotProbe` (exp24) na admissão:

    melhor   = max(prefix_reusable_tokens.backend, prefix_reusable_tokens.best_other or 0)
    evitável = max(0, min(melhor, prompt_tokens) - cache_n)

`prompt_tokens` é o total do prompt (usage; senão `prompt_n + cache_n`) e `cache_n` o prefixo
realmente reaproveitado. O **denominador** do gate é o prefill real (`Σ timings.prompt_n`), o mesmo
número do t2368 (5 886 909 tokens na janela de 7 dias, conferido no mesmo log); o total do prompt
fica no relatório como contexto. Segundos saem da taxa de prefill **medida no próprio request**
(`timings.prompt_per_second`, ou `prompt_n/prompt_ms`), nunca de constante. Registro sem
`prefix_reusable_tokens` é "não medido": fica fora da conta de evitável e aparece na cobertura,
para que ninguém leia número parcial como total.

Gate (mesmo critério do t2368): verde se `evitável/prefill ≥ 10 %` **ou** `evitável_s/h ≥ 5`.

Uso (0 GPU, 0 rede; só lê o arquivo):

    python -m pool_proxy.request_log_gate "${POOL_REQUEST_LOG:-$POOL_PROXY_STATE_DIR/request-log.jsonl}"
    python -m pool_proxy.request_log_gate log.jsonl --days 0 --json
    python -m pool_proxy.request_log_gate log.jsonl --include-campaign --fail-on-red

Nada aqui olha prompt, hash ou qualquer conteúdo: só os campos numéricos e os dois rótulos de
origem que o próprio log grava.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from collections import defaultdict

GATE_MIN_FRACTION = 0.10
GATE_MIN_S_PER_H = 5.0
REAL = "real"
CAMPAIGN = "campaign"
_KEYS = ("requests", "prompt_tokens", "prefill_tokens", "prefill_s", "measured_requests",
         "measured_prompt_tokens", "avoidable_tokens", "avoidable_s", "errors")


def _num(v):
    """Só int/float finito (bool fora); qualquer outra coisa conta como ausente."""
    if type(v) is int:
        return v
    if type(v) is float and v == v and abs(v) < 1e100:
        return v
    return None


def _ts(rec):
    raw = rec.get("timestamp")
    if not isinstance(raw, str):
        return None
    try:
        ts = dt.datetime.fromisoformat(raw)
    except ValueError:
        return None
    return ts if ts.tzinfo is not None else ts.replace(tzinfo=dt.timezone.utc)


def classify(rec):
    """"campaign" quando o registro declara `origin.campaign`; "real" caso contrário."""
    origin = rec.get("origin")
    if isinstance(origin, dict):
        campaign = origin.get("campaign")
        if isinstance(campaign, str) and campaign:
            return CAMPAIGN
    return REAL


def prompt_tokens(rec):
    """Total do prompt do request (usage quando há; senão `prompt_n + cache_n`)."""
    total = _num(rec.get("prompt_tokens"))
    if total is not None and total >= 0:
        return int(total)
    timings = rec.get("timings") if isinstance(rec.get("timings"), dict) else {}
    prompt_n, cache_n = _num(timings.get("prompt_n")), _num(timings.get("cache_n"))
    if prompt_n is not None and cache_n is not None:
        return int(max(0, prompt_n) + max(0, cache_n))
    return None


def cached_tokens(rec):
    timings = rec.get("timings") if isinstance(rec.get("timings"), dict) else {}
    value = _num(timings.get("cache_n"))
    return int(value) if value is not None and value >= 0 else None


def prefill_seconds(rec):
    timings = rec.get("timings") if isinstance(rec.get("timings"), dict) else {}
    prompt_ms = _num(timings.get("prompt_ms"))
    if prompt_ms is not None and prompt_ms >= 0:
        return float(prompt_ms) / 1000.0
    return None


def prefill_tps(rec):
    """Taxa de prefill medida no request (`prompt_per_second`) ou derivada de prompt_n/prompt_ms."""
    timings = rec.get("timings") if isinstance(rec.get("timings"), dict) else {}
    rate = _num(timings.get("prompt_per_second"))
    if rate is not None and rate > 0:
        return float(rate)
    prompt_n, prompt_ms = _num(timings.get("prompt_n")), _num(timings.get("prompt_ms"))
    if prompt_n and prompt_ms and prompt_ms > 0:
        return float(prompt_n) * 1000.0 / float(prompt_ms)
    return None


def reusable_tokens(rec):
    """Tokens do prompt que já casavam com prefixo residente (melhor slot do produto).

    `None` quando o registro não foi medido (`prefix_reusable_tokens` ausente).
    """
    block = rec.get("prefix_reusable_tokens")
    if not isinstance(block, dict):
        return None
    backend, other = _num(block.get("backend")), _num(block.get("best_other"))
    best = max([v for v in (backend, other) if v is not None], default=None)
    if best is None:
        return None
    total = prompt_tokens(rec)
    if total is None:
        return None
    return max(0, min(int(max(0, best)), total))


def avoidable_tokens(rec):
    """`max(0, prefixo_reaproveitavel - cache_n)`: o prefill que o request pagou sem precisar."""
    reusable, cached = reusable_tokens(rec), cached_tokens(rec)
    if reusable is None:
        return None
    return max(0, reusable - (cached or 0))


def _bucket():
    return {"requests": 0, "prompt_tokens": 0, "prefill_tokens": 0, "prefill_s": 0.0,
            "measured_requests": 0, "measured_prompt_tokens": 0, "avoidable_tokens": 0,
            "avoidable_s": 0.0, "errors": 0}


def prefill_new_tokens(rec):
    """Tokens efetivamente prefillados (`timings.prompt_n`); é o denominador do t2368."""
    timings = rec.get("timings") if isinstance(rec.get("timings"), dict) else {}
    value = _num(timings.get("prompt_n"))
    return int(value) if value is not None and value >= 0 else None


def _add(bucket, rec):
    bucket["requests"] += 1
    status = rec.get("status")
    if type(status) is int and status >= 400:
        bucket["errors"] += 1
    total = prompt_tokens(rec)
    if total is not None:
        bucket["prompt_tokens"] += total
    new = prefill_new_tokens(rec)
    if new is not None:
        bucket["prefill_tokens"] += new
    seconds = prefill_seconds(rec)
    if seconds is not None:
        bucket["prefill_s"] += seconds
    if reusable_tokens(rec) is None:
        return
    bucket["measured_requests"] += 1
    if total is not None:
        bucket["measured_prompt_tokens"] += total
    avoidable = avoidable_tokens(rec)
    if avoidable is None:
        return
    bucket["avoidable_tokens"] += avoidable
    rate = prefill_tps(rec)
    if rate:
        bucket["avoidable_s"] += avoidable / rate


def summarize(records, *, days=None):
    """Agrega por lado (real × campanha) e devolve o número do gate no tráfego real.

    `days` limita a janela ao fim do log (`max(timestamp)` do arquivo), como no t2368; sem
    `days` (0/None) a janela é o intervalo coberto pelo próprio arquivo.
    """
    rows = [(ts, rec) for ts, rec in ((_ts(r), r) for r in records if isinstance(r, dict))]
    stamped = [ts for ts, _rec in rows if ts is not None]
    end = max(stamped) if stamped else None
    if days:
        start = (end - dt.timedelta(days=float(days))) if end is not None else None
    else:
        start = min(stamped) if stamped else None
    groups = defaultdict(_bucket)
    for ts, rec in rows:
        if start is not None:
            # janela do t2368: sem timestamp confiável não dá para atribuir — fica fora.
            if ts is None or ts < start:
                continue
        _add(groups[classify(rec)], rec)
    hours = ((end - start).total_seconds() / 3600.0) if (start is not None and end is not None) else 0.0
    result = {"window": {"days": days, "hours": round(hours, 4),
                         "start": start.isoformat() if start else None,
                         "end": end.isoformat() if end else None},
              "groups": {name: _finish(bucket, hours) for name, bucket in groups.items()}}
    result["gate"] = _verdict(dict(groups.get(REAL) or _bucket()), hours)
    result["gate_all"] = _verdict(_merge(groups), hours)
    return result


def _merge(groups):
    out = _bucket()
    for bucket in groups.values():
        for key in _KEYS:
            out[key] += bucket[key]
    return out


def _finish(bucket, hours):
    """Números derivados de um grupo (fração, s/h, cobertura)."""
    out = {k: bucket.get(k, 0) for k in _KEYS}
    prefill = out["prefill_tokens"] or out["prompt_tokens"]
    requests = out["requests"]
    out["avoidable_fraction"] = round(out["avoidable_tokens"] / prefill, 4) if prefill else None
    out["prefill_s_per_h"] = round(out["prefill_s"] / hours, 2) if hours else None
    out["avoidable_s_per_h"] = round(out["avoidable_s"] / hours, 2) if hours else None
    out["measured_fraction"] = round(out["measured_requests"] / requests, 4) if requests else None
    out["measured_token_fraction"] = (round(out["measured_prompt_tokens"] / prefill, 4)
                                      if prefill else None)
    out["prefill_s"] = round(out["prefill_s"], 2)
    out["avoidable_s"] = round(out["avoidable_s"], 2)
    return out


def _verdict(bucket, hours):
    """Gate do t2368 sobre o tráfego real: ≥10 % dos tokens OU ≥5 s/h de prefill evitáveis."""
    if not bucket.get("requests"):
        return {"ok": False, "reason": "sem registros de tráfego real na janela",
                "avoidable_fraction": None, "avoidable_s_per_h": None,
                "measured_fraction": None}
    numbers = _finish(bucket, hours)
    frac, per_h = numbers["avoidable_fraction"], numbers["avoidable_s_per_h"]
    ok = bool((frac is not None and frac >= GATE_MIN_FRACTION)
              or (per_h is not None and per_h >= GATE_MIN_S_PER_H))
    return {"ok": ok,
            "criteria": {"min_fraction": GATE_MIN_FRACTION, "min_s_per_h": GATE_MIN_S_PER_H},
            "avoidable_fraction": frac, "avoidable_s_per_h": per_h,
            "measured_fraction": numbers["measured_fraction"]}


def load(path):
    """Registros do JSONL (uma linha JSON por request). Linha inválida é ignorada."""
    out = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pool_proxy.request_log_gate",
                                 description="gate de tráfego real do request-log do pool-proxy")
    ap.add_argument("log", help="request-log.jsonl")
    ap.add_argument("--days", type=float, default=7.0,
                    help="janela em dias contada do fim do arquivo (default 7; 0 = tudo)")
    ap.add_argument("--include-campaign", action="store_true",
                    help="publica também o agregado com campanha (o gate real não muda)")
    ap.add_argument("--json", action="store_true", help="saída JSON (default: tabela)")
    ap.add_argument("--fail-on-red", action="store_true",
                    help="rc=1 quando o gate do tráfego real não passa")
    args = ap.parse_args(argv)

    out = summarize(load(args.log), days=args.days or None)
    if not args.include_campaign:
        out.pop("gate_all", None)
    if args.json:
        print(json.dumps(out, indent=2, ensure_ascii=False, sort_keys=True))
    else:
        window = out["window"]
        print(f"janela: {window['start']} -> {window['end']} ({window['hours']:.1f} h)")
        print("%-10s %8s %12s %10s %8s %10s %8s %7s %8s" % (
            "grupo", "req", "prefill_n", "prefill_s", "medidos", "evit_tok", "evit_s",
            "evit%", "evit_s/h"))
        for name, g in sorted(out["groups"].items()):
            print("%-10s %8d %12d %10.1f %8d %10d %8.1f %7s %8s" % (
                name, g["requests"], g["prefill_tokens"], g["prefill_s"], g["measured_requests"],
                g["avoidable_tokens"], g["avoidable_s"],
                "-" if g["avoidable_fraction"] is None else f"{100 * g['avoidable_fraction']:.1f}",
                "-" if g["avoidable_s_per_h"] is None else f"{g['avoidable_s_per_h']:.1f}"))
        gate = out["gate"]
        print(f"gate tráfego real: {'VERDE' if gate['ok'] else 'VERMELHO'} ("
              f"evit%={gate['avoidable_fraction']}, s/h={gate['avoidable_s_per_h']}, "
              f"medido={gate['measured_fraction']})")
    if args.fail_on_red and not out["gate"]["ok"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
