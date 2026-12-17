"""Exportação redigida de janelas de tráfego real para replay agêntico (F-998/F-1000).

Lê somente o `request-log.jsonl` já coletado no control-host (cópia local em `work/`),
sem SSH, rede, GPU ou produção. Nada de prompt, token bruto, chave ou hash de
conteúdo sai daqui: sessão é identificada por `HMAC(seed, sid)` truncado; o
prefixo verificável é um INTERVALO de tokens reaproveitáveis medido pelo probe
exp24 (`prefix_reusable_tokens`) ou, na falta dele, uma estimativa conservadora
por sobreposição entre turnos da mesma sessão — sempre rotulado.

F-1000: quando a fonte registra os campos do F-999, o export publica a cobertura
REAL por campo (request_id, tentativa, epoch/reserva/slot, failed_reason,
prefix_share/cache_reuse). Traço antigo sem esses campos mantém cobertura 0 e
sentinel explícito: nenhum valor é inferido de prompt, reason ou slot observado.

Uso (de `containers/pool-proxy`):

    python -m bench.agentic_export \
      --source D:/work/llama-coordinator/work/t2955/request-log.jsonl \
      --primary '2026-12-09T16:00:00+00:00/2026-12-09T17:00:00+00:00' \
      --validation '2026-12-07T12:00:00+00:00/2026-12-07T13:00:00+00:00' \
      --out D:/work/llama-coordinator/work/t3208/traces --seed 998
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import hmac
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

RETIRED = frozenset((
    "prompt", "messages", "content", "text", "input_tokens_ids", "ids", "token_ids",
    "tokens", "completion", "response", "api_key", "authorization", "password",
    "secret", "key", "prefix_hash", "hash", "signature", "email", "name",
))


def _num(v):
    if type(v) in (int, float) and v == v and abs(v) < 1e100:
        return v
    return None


def _int(v):
    n = _num(v)
    return int(n) if n is not None else None


def _ts(raw):
    if not isinstance(raw, str):
        return None
    try:
        t = dt.datetime.fromisoformat(raw)
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


def pseudonym(seed: bytes, sid: str, length: int = 12) -> str:
    """HMAC com seed local — não reversível sem o seed e nunca gravado no artefato."""
    return hmac.new(seed, str(sid).encode("utf-8"), hashlib.sha256).hexdigest()[:length]


#: rótulos curtos e opacos, com o mesmo alfabeto dos setters do F-999. Nada de
#: prompt, mensagem, token bruto, chave ou hash de conteúdo pode atravessar.
_OPAQUE = re.compile(r"[A-Za-z0-9._/:+-]{1,64}\Z")
_SECRET_PREFIX = re.compile(r"(?i)\A(?:sk|pk|rk)-")
#: campos publicados pelo request-log após o F-999 (todos content-free).
AGENTIC_FIELDS = (
    "request_id", "attempt", "prefix_share_tokens", "cache_reuse_tokens",
    "reserve_tokens_requested", "slot", "slot_epoch", "board_epoch",
    "failed_reason",
)


def opaque(value) -> str | None:
    """Aceita só rótulo opaco curto; recusa inteiro o que não é rótulo."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > 64 or not _OPAQUE.match(text) or _SECRET_PREFIX.match(text):
        return None
    return text


def count(value) -> int | None:
    """Contador medido: inteiro não negativo (0 é zero real) ou None."""
    return value if type(value) is int and 0 <= value <= 2**31 - 1 else None


def reserve_of(rec: dict) -> int | None:
    """Reserva solicitada: somente o campo gravado na fonte (F-999)."""
    return count(rec.get("reserve_tokens_requested"))


def failed_reason_of(rec: dict) -> str | None:
    """Classificação curta da falha; `reason`/`refusal` antigos NÃO são medição."""
    return opaque(rec.get("failed_reason"))


def prefix_interval(rec: dict) -> dict:
    """Intervalo de prefixo verificável: `None` = não medido, nunca zero inventado."""
    block = rec.get("prefix_reusable_tokens")
    if isinstance(block, dict):
        backend, other = _int(block.get("backend")), _int(block.get("best_other"))
        vals = [v for v in (backend, other) if v is not None and v >= 0]
        if vals:
            return {"min": min(vals), "max": max(vals), "source": "probe_exp24",
                    "scope": "chosen_backend+best_other", "measured": True}
    return {"min": None, "max": None, "source": None,
            "scope": "unmeasured", "measured": False}


def overlap_interval(records: list[dict]) -> dict:
    """Overlap conservador entre turnos da mesma sessão (share = min dos prompts)."""
    prompts = [p for p in (_int(r.get("prompt_tokens")) for r in records) if p is not None]
    if len(prompts) < 2:
        return {"min": None, "max": None, "source": None,
                "scope": "no_prior_turn", "measured": False}
    # Limite superior = menor prompt; limite inferior = 0 (o log não traz os ids).
    return {"min": 0, "max": min(prompts), "source": "same_session_prompt_min",
            "scope": "upper_bound_only", "measured": False}


def redact_record(rec: dict, seed: bytes, order: int,
                  *, overlap: dict | None = None) -> dict:
    """Projeta só os campos permitidos. Nunca copia o registro original."""
    t = timings = rec.get("timings") if isinstance(rec.get("timings"), dict) else {}
    origin = rec.get("origin") if isinstance(rec.get("origin"), dict) else {}
    ts = _ts(rec.get("timestamp"))
    prompt = _int(rec.get("prompt_tokens"))
    if prompt is None:
        prompt = (_int(timings.get("prompt_n")) or 0) + (_int(timings.get("cache_n")) or 0)
    fresh = _int(timings.get("prompt_n"))
    cached = _int(timings.get("cache_n"))
    generated = _int(rec.get("generation_tokens"))
    duration_ms = _num(rec.get("duration_ms"))
    rid = opaque(rec.get("request_id"))
    # F-999 publica `slot` e `slot_epoch` juntos; slot antigo sem epoch não é prova
    # de despacho instrumentado e não entra na cobertura nova.
    slot_epoch = opaque(rec.get("slot_epoch"))
    board_epoch = opaque(rec.get("board_epoch"))
    slot = count(rec.get("slot")) if slot_epoch else None
    out = {
        "attempt": count(rec.get("attempt")),
        "arrival_utc": ts.isoformat() if ts else None,
        "arrival_s": ts.timestamp() if ts else None,
        "request_id": rid or "unavailable:request-log-has-no-request-id",
        "session": pseudonym(seed, str(rec.get("sid") or "anonymous")),
        "turn_order": order,
        "model_group": str(origin.get("model_group") or "unlabeled"),
        "backend_observed": rec.get("backend") if isinstance(rec.get("backend"), str) else None,
        "prompt_tokens": prompt,
        "generation_tokens": generated,
        "reserve_tokens_requested": reserve_of(rec),
        "slot": slot,
        "slot_epoch": slot_epoch,
        "board_epoch": board_epoch,
        "failed_reason": failed_reason_of(rec),
        "prefix_share_tokens": count(rec.get("prefix_share_tokens")),
        "cache_reuse_tokens": count(rec.get("cache_reuse_tokens")),
        "prefix_interval": prefix_interval(rec),
        "overlap_interval": overlap or {"min": None, "max": None, "source": None,
                                        "scope": "unmeasurable", "measured": False},
        "start_s": None,
        "end_s": (ts.timestamp() + duration_ms / 1000.0) if (ts and duration_ms is not None) else None,
        "duration_ms": duration_ms,
        "ttft_ms": _num(timings.get("prompt_ms")),
        "decode_ms": _num(timings.get("predicted_ms")),
        "prefill_tps_observed": _num(timings.get("prompt_per_second")),
        "cache_n": cached,
        "prompt_n": fresh,
        "status": _int(rec.get("status")),
        "cancelled": bool(rec.get("cancelled")) or (
            str(rec.get("reason") or "").lower() in {"cancel", "cancelled", "canceled"}),
        "health": (rec.get("slot_state") if rec.get("slot_state") in ("vram", "host", "absent")
                   else None),
        "health_after": (rec.get("slot_state_after")
                         if rec.get("slot_state_after") in ("vram", "host", "absent") else None),
        "engine_epoch": board_epoch or slot_epoch,
        "epoch_source": "unavailable:request-log-has-no-engine-epoch",
        "context_impossible": str(rec.get("reason") or "") == "ctx_insufficient",
    }
    # Defesa em profundidade: nenhuma chave proibida pode atravessar.
    assert not (set(out) & RETIRED), sorted(set(out) & RETIRED)
    return out


#: chave do manifesto -> campo do evento considerado "medido" (None = ausente).
COVERAGE_FIELDS = {
    "request_id": "request_id",
    "attempt": "attempt",
    "epoch": "engine_epoch",
    "slot": "slot",
    "slot_epoch": "slot_epoch",
    "board_epoch": "board_epoch",
    "reserve_requested": "reserve_tokens_requested",
    "failed_reason": "failed_reason",
    "prefix_share_tokens": "prefix_share_tokens",
    "cache_reuse_tokens": "cache_reuse_tokens",
}


def field_coverage(events: list[dict]) -> tuple[dict, dict]:
    """Cobertura real por campo: contagem de eventos com valor medido (não sentinel).

    `0` é medido e conta; `None` não conta. `request_id` sentinel e campos ausentes
    não viram measurement. O valor é uma fração entre 0 e 1, nunca inferida.
    """
    total = len(events)
    counts = Counter()
    for e in events:
        for name, key in COVERAGE_FIELDS.items():
            value = e.get(key)
            if value is not None and not (key == "request_id" and isinstance(value, str)
                                          and value.startswith("unavailable:")):
                counts[name] += 1
    coverage = {name: round(counts[name] / total, 4) if total else 0.0
                for name in COVERAGE_FIELDS}
    # aliases históricos do manifesto F-998, mantidos para consumidores existentes
    coverage["engine_epoch"] = coverage["epoch"]
    probe = sum(1 for e in events if (e.get("prefix_interval") or {}).get("measured"))
    coverage["prefix_probe"] = round(probe / total, 4) if total else 0.0
    for name in ("turn_order", "arrival", "sizes", "status"):
        coverage[name] = 1.0 if total else 0.0
    return coverage, {name: counts[name] for name in COVERAGE_FIELDS} | {"prefix_probe": probe}


def export_window(records: list[dict], seed: bytes, *, window: str, source: str) -> tuple[dict, dict]:
    """Devolve (manifesto, eventos). Somente registros com status e timestamp viram eventos."""
    usable = [r for r in records if _ts(r.get("timestamp")) is not None and _int(r.get("status")) is not None]
    by_sid: dict[str, list[dict]] = defaultdict(list)
    for r in usable:
        by_sid[str(r.get("sid") or "anonymous")].append(r)
    events = []
    counters = Counter()
    for sid, group in by_sid.items():
        group.sort(key=lambda r: _ts(r["timestamp"]))
        for idx, rec in enumerate(group):
            ov = overlap_interval(group[:idx + 1])
            e = redact_record(rec, seed, order=idx, overlap=ov)
            events.append(e)
            counters["events"] += 1
            counters["prefix_measured" if e["prefix_interval"]["measured"] else "prefix_unmeasured"] += 1
            counters["epoch_measured" if e["engine_epoch"] else "epoch_unmeasured"] += 1
            counters["status"] += 1
            if len(group) > 1:
                counters["sessions_multi_turn"] += 1
    events.sort(key=lambda e: e["arrival_s"])
    # A ordem do turno já foi calculada por sessão, antes da ordenação global.
    coverage, measured_counts = field_coverage(events)
    manifest = {
        "schema": "agentic-trace-redacted/2",
        "window": window,
        "source_capture": source,
        "exported_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "rules": ["no_prompt", "no_raw_tokens", "no_keys", "no_content_hash",
                  "session=hmac_truncated", "no_inferred_request_id", "no_inferred_epoch",
                  "failed_reason=classified_label_only"],
        "records_in": len(records),
        "records_usable": len(usable),
        "records_dropped": len(records) - len(usable),
        "unique_sessions": len(by_sid),
        "coverage": coverage,
        "measured_counts": measured_counts,
        "counters": dict(counters),
        "limitations": [
            "F-999 ausente na fonte: request_id/tentativa/epoch/reserva/slot são None, nunca derivados",
            "reason/refusal antigos NÃO são failed_reason: só o rótulo classificado do F-999 conta",
            "epoch é board_epoch ou slot_epoch medidos; nenhum hit é imputado a engine diferente",
            "prefix_share_tokens é o probe do fork com --prefix-share; cache_reuse_tokens é o reuso medido no slot",
            "prefixo sem probe é intervalo 0..min(prompt) — não é hit medido",
        ],
    }
    return manifest, events


def filter_window(records: list[dict], start: dt.datetime, end: dt.datetime) -> list[dict]:
    return [r for r in records if (t := _ts(r.get("timestamp"))) is not None and start <= t < end]


def _parse_window(s: str) -> tuple[dt.datetime, dt.datetime]:
    a, b = s.split("/", 1)
    return dt.datetime.fromisoformat(a), dt.datetime.fromisoformat(b)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--primary", required=True, help="ISO start/ISO end")
    ap.add_argument("--validation", required=True, help="ISO start/ISO end")
    ap.add_argument("--seed", type=int, default=998)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    seed = hashlib.sha256(f"f998-t3208-{args.seed}".encode()).digest()
    records = [json.loads(line) for line in args.source.read_text(encoding="utf-8",
                                                                  errors="replace").splitlines() if line.strip()]
    result = {}
    for name, spec in (("primary", args.primary), ("validation", args.validation)):
        start, end = _parse_window(spec)
        manifest, events = export_window(filter_window(records, start, end), seed,
                                         window=spec, source=str(args.source))
        (args.out / f"{name}.jsonl").write_text(
            "".join(json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n" for e in events),
            encoding="utf-8")
        (args.out / f"{name}.manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8")
        result[name] = manifest
    (args.out / "EXPORT.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: {"events": v["records_usable"], "sessions": v["unique_sessions"],
                          "coverage": v["coverage"]} for k, v in result.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
