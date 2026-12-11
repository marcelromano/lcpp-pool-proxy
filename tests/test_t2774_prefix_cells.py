"""t2774 — roteamento por prefixo no pool: maior prefixo util e celula compartilhada.

P3 (arvore de prefixos) do lado do pool: quando o engine roda com `--prefix-share`, o mesmo prefixo
pode estar em mais de um slot SEM custar VRAM nova — `/slots` publica `kv_capacity.seq_cells` e
`kv_capacity.seq_exclusive_cells`, e a diferenca e' o que o slot divide com outro
(`llama-kv-cells.h::get_seq_capacity` conta `seq_exclusive_cells` so' para celulas com um dono).

O que esta suite fixa (funcoes puras, sem engine nem aiohttp):

1. `usable_prefix` (t2761) continua sendo a medida do prefixo util — esta tarefa nao muda a regra;
2. `slot_cells` traduz o `/slots` em (exclusivas, compartilhadas) e e' tolerante a engine antigo;
3. `pick_prefix_slot` e' "a celula com MAIOR prefixo util", e nao "o primeiro slot com alguma coisa":
   maior `reuse` primeiro, depois slot livre, depois o prefixo mais barato em VRAM
   (`exclusive_cells / reuse`), e o id como desempate deterministico.
"""
from __future__ import annotations

from pool_proxy.routing.probe import Affinity, slot_cells, usable_prefix
from pool_proxy.routing.slotselect import pick_prefix_slot

BLK = 256


def slot(sid, *, cached=0, excl=None, seq=None, busy=False, n_ckpt=0, ckpt_pos=-1):
    doc = {
        "id": sid,
        "is_processing": busy,
        "n_cached_tokens": cached,
        "n_checkpoints": n_ckpt,
        "ckpt_pos_max": ckpt_pos,
        "prefix_hash": [f"h{i}" for i in range(cached // BLK)],
    }
    if seq is not None:
        doc["kv_capacity"] = {"unit": "cells", "seq_cells": seq,
                              "seq_exclusive_cells": cached if excl is None else excl}
    return doc


def row(sid, reuse, *, busy=False, exc=0, shared=0):
    return {"slot": sid, "reuse": reuse, "busy": busy,
            "exclusive_cells": exc, "shared_cells": shared}


# --------------------------------------------------------------- /slots -> celulas
def test_slot_cells_from_kv_capacity():
    assert slot_cells(slot(0, cached=512, seq=1024, excl=256)) == (256, 768)


def test_slot_cells_without_kv_capacity_is_zero():
    # engine antigo (sem /slots.kv_capacity) nao inventa celula: (0, 0)
    assert slot_cells({"id": 0, "n_cached_tokens": 100}) == (0, 0)
    assert slot_cells({"id": 0, "kv_capacity": {"reason": "unsupported_or_pending_memory_layout"}}) == (0, 0)


def test_slot_cells_clamps_inconsistent_engine():
    # exclusivas > total nao pode virar "compartilhada negativa"
    assert slot_cells({"kv_capacity": {"seq_cells": 100, "seq_exclusive_cells": 400}}) == (100, 0)
    assert slot_cells({"kv_capacity": {"seq_cells": 0, "seq_exclusive_cells": 0}}) == (0, 0)


def test_usable_prefix_unchanged_by_this_task():
    ids = list(range(1024))
    sl = {"prefix_hash": [f"h{i}" for i in range(4)], "n_cached_tokens": 1024,
          "n_checkpoints": 0, "ckpt_pos_max": -1}
    assert usable_prefix(sl, [f"h{i}" for i in range(4)] + ["x"], 1200) == 1024
    assert usable_prefix(sl, ["h0", "DIFF"], 1200) == BLK


# --------------------------------------------------------------- escolha do slot
def test_picks_largest_useful_prefix_not_first():
    rows = [row(0, 256), row(1, 8192), row(2, 1024)]
    assert pick_prefix_slot(rows)["slot"] == 1


def test_no_usable_prefix_returns_none():
    assert pick_prefix_slot([row(0, 0), row(1, 0)]) is None
    assert pick_prefix_slot([]) is None
    assert pick_prefix_slot(None) is None


def test_tie_prefers_free_slot():
    assert pick_prefix_slot([row(0, 4096, busy=True), row(1, 4096)])["slot"] == 1
    # e o ocupado continua ganhando se so' ele tem prefixo
    assert pick_prefix_slot([row(0, 4096, busy=True), row(1, 8192)])["slot"] == 1
    assert pick_prefix_slot([row(0, 4096, busy=True), row(1, 0)])["slot"] == 0


def test_tie_prefers_cheaper_prefix():
    # mesmo prefixo e ambos livres: o que divide celulas (shared) custa menos VRAM nova
    rows = [row(0, 4096, exc=4096, shared=0), row(1, 4096, exc=0, shared=4096)]
    assert pick_prefix_slot(rows)["slot"] == 1
    # ... e o desempate e' proporcional ao prefixo (exclusivas por token), nao o valor absoluto
    rows = [row(0, 1024, exc=1024), row(1, 8192, exc=4096)]
    assert pick_prefix_slot(rows)["slot"] == 1        # 8192 > 1024: maior prefixo manda
    rows = [row(0, 8192, exc=8192), row(1, 8192, exc=2048)]
    assert pick_prefix_slot(rows)["slot"] == 1


def test_tie_is_deterministic_by_id():
    rows = [row(2, 4096), row(0, 4096), row(1, 4096)]
    assert pick_prefix_slot(rows)["slot"] == 0
    assert pick_prefix_slot(list(reversed(rows)))["slot"] == 0


def test_missing_cells_keeps_old_behaviour():
    # sem kv_capacity: (busy) decide, como antes da t2774
    rows = [{"slot": 0, "reuse": 2048, "busy": True},
            {"slot": 1, "reuse": 2048, "busy": False}]
    assert pick_prefix_slot(rows)["slot"] == 1
    assert pick_prefix_slot([{"slot": 0, "reuse": 2048, "busy": True}])["slot"] == 0


def test_affinity_carries_the_cells():
    a = Affinity(8192, 1, 2048, 6144)
    assert (a.reuse, a.slot, a.exclusive_cells, a.shared_cells) == (8192, 1, 2048, 6144)
    assert Affinity() == Affinity(0, None, 0, 0)       # default nao muda contrato de quem nao usa
