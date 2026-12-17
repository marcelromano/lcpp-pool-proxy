"""Capacidade KV admitível por simulação agêntica (F-1003, proposta E da frente F-997).

Liga o replay agêntico (`bench.agentic_replay`, np=4, ctx do setup preservado) à conta de
VRAM já integrada em `parkpipe/capacity.py` (`plan_cell`/`max_streams`/`refuse_unless_fits`)
e publica a capacidade admitível **rotulada como simulação**.

O que isto NÃO é:

* não é medição de VRAM — não há preflight (`mem_info_vram_used`); `kv_per_stream_mib` e
  `model_mib` são **declarados** no spec, e o resultado é estimativa de quem declara;
* não é evidência de paridade — nenhum número aqui entra como paridade com engine real;
* não promete zero OOM — o miss frio **conta OOM simulado** quando `refuse_unless_fits`
  recusa; "zero OOM" continua sendo critério proposto, não resultado medido.

Contrato de ctx: o teto do setup (`ctx_slot` × `np`) é declarado e **preservado**; reduzir o
ctx para caber é recusado (`CtxReductionError`) e, quando um spec vem com ctx reduzido, é
marcado (`ctx_reducao_marcada`). O ctx não é uma alavanca de encaixe.

Uso (de `containers/pool-proxy`):

    python -m bench.capacity_sim --spec <spec.json> --out <capacity.json>
    python -m bench.capacity_sim --spec <spec.json> --cold            # miss frio forçado

Use `python -m`; chamar `bench/capacity_sim.py` direto não suporta o pacote `bench`.

`spec.json` (campos do `max_streams` + contrato do simulador):

    {
      "total_mib": 24576, "used_mib": 1024, "streams_max": 4,
      "model_mib": 19000, "kv_per_stream_mib": 1300,
      "margin_mib": 1024, "arena": "full",
      "ctx_slot": 262144, "np": 4,
      "trace": "caminho/para/primary.jsonl", "model_group": "task/moe",
      "max_sessions": 12, "seed": 998
    }

`ctx_slot` é o ctx **por slot** declarado no spec (padrão: `replay.RESERVE_TOKENS`). O teto do
setup vem de fora do spec (`setup_ctx_per_slot`, padrão `replay.RESERVE_TOKENS`); o artefato
publica o total `ctx_declared = ctx_por_slot × np`. Reduzir abaixo do teto exige
`allow_ctx_reduction: true` e sai marcado — nunca é alavanca silenciosa de encaixe.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from bench import agentic_replay as replay
from bench import capacity_sim_lib

SCHEMA = "llama-coordinator/capacity-sim/1"


def capacity_spec_defaults(spec: dict) -> dict:
    return {
        "total_mib": float(spec.get("total_mib") or 0.0),
        "used_mib": float(spec.get("used_mib") or 0.0),
        "streams_max": int(spec.get("streams_max") or spec.get("np") or 1),
        "model_mib": float(spec.get("model_mib") or 0.0),
        "kv_per_stream_mib": float(spec.get("kv_per_stream_mib") or 0.0),
        "margin_mib": float(spec.get("margin_mib") if spec.get("margin_mib") is not None else 1024.0),
        "arena": str(spec.get("arena") or "full"),
    }


def build(spec: dict) -> dict:
    """Artefato completo: conta de streams + replay sob np do spec + miss frio + rótulos."""
    np = int(spec.get("np") or 1)
    # Teto do setup é verdade externa ao spec (o replay usa RESERVE_TOKENS por slot);
    # derivá-lo do próprio spec tornaria o portão de ctx código morto (achado do gate control-host).
    setup_ctx_per_slot = int(spec.get("setup_ctx_per_slot") or replay.RESERVE_TOKENS)
    ctx_slot = int(spec.get("ctx_slot") or setup_ctx_per_slot)
    cspec = capacity_spec_defaults(spec)
    # Contrato de ctx: o teto do setup nunca é cortado para caber.
    ctx_declared, ctx_reducao = capacity_sim_lib.check_ctx_contract(
        spec, declared_ctx=setup_ctx_per_slot * np, np=np)

    streams = capacity_sim_lib.max_streams(**cspec)
    admitted = int(streams["max_streams"] or 0)

    # Replay sob np=4 (ou o np do spec), ctx preservado: publica ctx usado e ctx_impossible.
    arm = None
    replay_summary = None
    if spec.get("trace"):
        arm = asyncio.run(replay.run_arm(
            str(spec.get("arm") or "aa"), spec["trace"], seed=int(spec.get("seed") or 998),
            closed=bool(spec.get("closed", True)), model_group=str(spec.get("model_group") or ""),
            max_sessions=int(spec.get("max_sessions") or 0), np=np))
        replay_summary = {
            "np": arm["np"], "ctx_slot": arm["ctx_slot"], "ctx_max_per_board": arm["ctx_max_per_board"],
            "turns_expected": arm["turns_expected"], "turns_completed": arm["turns_completed"],
            "cold_turns": arm["cold_turns"], "kv_hits": arm["kv_hits"],
            "status": arm["status"], "ctx_impossible": arm["ctx_impossible"],
            "ttft_p95_ms": arm["ttft_p95_ms"],
        }

    # Miss frio sob np=4: cada slot vive um prompt frio do traço; conta OOM simulado.
    cold = capacity_sim_lib.simulate_cold_miss(
        cspec=cspec, ctx_declared=ctx_declared, np=np,
        kv_per_stream_tokens=int(spec.get("kv_per_stream_tokens") or ctx_slot),
        trace_rows=capacity_sim_lib.trace_rows(spec),
        force_cold=bool(spec.get("force_cold") or spec.get("cold")))
    cold["replay"] = replay_summary

    return {
        "schema": SCHEMA,
        "kind": "simulacao",
        "evidence_parity": False,
        "measured": False,
        "zero_oom_claim": None,
        "gpu_hours": 0,
        "ctx_declared": ctx_declared,
        "ctx_slot": ctx_slot,
        "np": np,
        "ctx_reducao_marcada": ctx_reducao,
        "capacity_streams": streams,
        "admitted_streams": admitted,
        "shortfall_mib": float(streams["rows"][0]["shortfall_mib"]) if streams["rows"] else None,
        "cold_miss": cold,
        "replay": replay_summary,
        "inputs": {k: spec.get(k) for k in
                   ("total_mib", "used_mib", "model_mib", "kv_per_stream_mib", "margin_mib",
                    "arena", "trace", "model_group", "max_sessions", "seed")},
        "limits": capacity_sim_lib.LIMITS,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spec", required=True, help="JSON do spec de capacidade")
    ap.add_argument("--out", required=True, help="JSON de saída (rotulado como simulação)")
    ap.add_argument("--cold", action="store_true", help="força miss frio por slot (cenário determinístico)")
    args = ap.parse_args(argv)
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    if args.cold:
        spec["force_cold"] = True
    art = build(spec)
    Path(args.out).write_text(json.dumps(art, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: art[k] for k in
                      ("schema", "kind", "admitted_streams", "shortfall_mib",
                       "ctx_declared", "ctx_reducao_marcada")}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    sys.exit(main())