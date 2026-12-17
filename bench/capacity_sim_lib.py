"""Núcleo puro do simulador de capacidade KV (F-1003).

`capacity_sim.py` é a CLI; aqui ficam as funções testáveis sem replay completo:

* `check_ctx_contract` — o teto do setup é declarado e preservado; ctx reduzido para caber
  é recusado (`CtxReductionError`) ou marcado, nunca usado silenciosamente como alavanca;
* `max_streams` — delega a `parkpipe.capacity` (conta por stream declarada);
* `simulate_cold_miss` — cenário determinístico que dá um prompt frio a cada slot sob np e
  conta OOM **simulado** via `refuse_unless_fits` (recusa = OOM simulado, não medição);
* `trace_rows` — lê o traço redigido (F-1000) para o miss frio usar prompts reais do traço.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Mapping

# `parkpipe` mora em `scripts/build-registry/`, fora do pacote do pool; o conftest dos
# testes já faz isso, e a CLI precisa do mesmo caminho.
_BUILD_REGISTRY = Path(__file__).resolve().parents[3] / "scripts" / "build-registry"
if _BUILD_REGISTRY.is_dir() and str(_BUILD_REGISTRY) not in sys.path:
    sys.path.insert(0, str(_BUILD_REGISTRY))

from parkpipe import capacity

LIMITS = [
    "simulacao: sem preflight de VRAM (mem_info_vram_used); kv_per_stream_mib e model_mib declarados",
    "nao e evidencia de paridade: nenhum numero deste artefato vale como paridade com engine real",
    "zero OOM nao prometido: e' critério proposto; o miss frio conta OOM simulado quando refuse_unless_fits recusa",
    "ctx do setup preservado: reduzir ctx para caber e recusado ou marcado, nunca silencioso",
]


class CtxReductionError(ValueError):
    """O spec reduz o ctx do setup para caber: recusado (o ctx nao e alavanca de encaixe)."""


def check_ctx_contract(spec: Mapping, *, declared_ctx: int, np: int) -> tuple[int, bool]:
    """Devolve `(ctx_usado_na_conta, reducao_marcada)`.

    `declared_ctx` é o teto TOTAL do setup (`ctx_por_slot * np`), passado por quem conhece
    o setup — nunca derivado do próprio spec. O spec declara `ctx_slot`/`ctx_max` **por slot**;
    um valor menor que o teto do setup é **marcado** quando `allow_ctx_reduction` está ligado
    e recusado sem essa permissão. O total devolvido é sempre `por_slot * np`.
    """
    declared_ctx = int(declared_ctx)
    np = int(np)
    given = spec.get("ctx_slot") or spec.get("ctx_max")
    if given is None:
        return declared_ctx, False
    given = int(given)
    setup_per_slot = declared_ctx // max(1, np) if declared_ctx else given
    if given >= setup_per_slot:
        return declared_ctx, False
    if spec.get("allow_ctx_reduction"):
        return given * max(1, np), True
    raise CtxReductionError(
        f"ctx reduzido para caber ({given}/slot < {setup_per_slot}/slot do setup): recusado; "
        "reduzir ctx nao e alavanca de encaixe")


def max_streams(**kwargs) -> dict:
    """`capacity.max_streams` com o spec de capacidade (conta por stream declarada)."""
    return capacity.max_streams(**kwargs)


def cold_prompts(trace_rows: list[dict], np: int) -> list[int]:
    """Um prompt frio por slot: prompts distintos do traço (0 se o traço não os traz)."""
    prompts = sorted({int(r.get("prompt_tokens") or 0) for r in trace_rows if r.get("prompt_tokens")})
    prompts = [p for p in prompts if p > 0]
    if not prompts:
        return [0] * max(1, int(np))
    return [prompts[i % len(prompts)] for i in range(max(1, int(np)))]


def simulate_cold_miss(*, cspec: Mapping, ctx_declared: int, np: int,
                       kv_per_stream_tokens: int, trace_rows: list[dict] | None = None,
                       force_cold: bool = False) -> dict:
    """Miss frio por slot sob np: cada slot paga KV de um prompt frio; conta OOM simulado.

    Com `force_cold`, o KV por stream é o teto do setup (prompt frio = ctx_slot tokens) —
    o cenário determinístico que força miss frio por slot. Sem `force_cold`, usa os prompts
    reais do traço (redigido, F-1000). `refuse_unless_fits` recusa quando a arena não cabe:
    recusa = OOM **simulado** (contado), nunca uma promessa de zero OOM.
    """
    np = int(np)
    kv_per_stream_tokens = int(kv_per_stream_tokens or ctx_declared // max(1, np))
    rows = cold_prompts(trace_rows or [], np) if force_cold else cold_prompts(trace_rows or [], np)
    if force_cold:
        # Força o pior caso: cada slot vive o teto de ctx (prompt frio = ctx_slot tokens).
        kv_bytes = int(ctx_declared // max(1, np)) * int(cspec.get("kv_bytes_per_token", 1024))
    else:
        kv_bytes = int(rows[0]) * int(cspec.get("kv_bytes_per_token", 1024))
    # O KV por stream do miss frio é o MAIOR entre o declarado no spec e o do cenário:
    # o spec declara o piso, o cenário força o pior caso (miss frio por slot sob np).
    kv_per_stream_mib = max(float(cspec.get("kv_per_stream_mib") or 0.0),
                            round(kv_bytes / 1048576.0, 4))
    cell = {"name": "cold-miss", "model_mib": float(cspec.get("model_mib") or 0.0),
            "kv_per_stream_mib": kv_per_stream_mib,
            "compute_mib": float(cspec.get("compute_mib") or 0.0),
            "host_entries_mib": float(cspec.get("host_entries_mib") or 0.0),
            "draft_mib": float(cspec.get("draft_mib") or 0.0)}
    plan_kwargs = {"total_mib": float(cspec["total_mib"]), "used_mib": float(cspec["used_mib"]),
                   "cells": [cell], "arena": cspec.get("arena", "full"),
                   "margin_mib": float(cspec.get("margin_mib", 1024.0)), "streams": np}
    simulated_oom = 0
    refused = False
    report = None
    try:
        report = capacity.refuse_unless_fits(**plan_kwargs)
    except ValueError:
        refused = True
        simulated_oom = 1
    return {
        "kind": "simulacao",
        "force_cold": bool(force_cold),
        "np": np,
        "ctx_declared": int(ctx_declared),
        "kv_per_stream_tokens": kv_bytes // max(1, int(cspec.get("kv_bytes_per_token", 1024))),
        "cold_prompts": rows,
        "simulated_oom": simulated_oom,
        "refused": refused,
        "plan": report,
        "zero_oom_claim": None,
    }


def trace_rows(spec: Mapping) -> list[dict]:
    """Lê o traço redigido (F-1000) para o miss frio; vazio se não declarado."""
    path = spec.get("trace")
    if not path:
        return []
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    group = spec.get("model_group")
    if group and group != "all":
        rows = [r for r in rows if r.get("model_group") == group]
    return rows