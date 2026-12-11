"""t2734 — construtor de estado de sequencia v4 sintetico para os testes do codec do frio.

O codec le' o envelope que o **engine** grava (`llama_state_seq_save_file` +
`llama_kv_cache::state_write`). Rodar uma engine de verdade num teste de unidade nao e' opcao,
entao este modulo reproduz o layout observado num blob real do 35B (t2734 §"layout"):

    magic | version | hash hi,lo | n_tokens | tokens
    n_stream | por stream: cell_count, meta (pos,n_seq,[ext 12B],seq ids), data header,
               10/2/... x (type,row_size,linhas) para K e para V
    estado recorrente opaco (bytes aleatorios deterministicos)

Os valores K/V sao q8_0 "de verdade" (float -> q8_0 pelo mesmo arredondamento do ggml), o que
deixa medir NMSE ponta a ponta, nao so' o codec.
"""
from __future__ import annotations

import random
import struct
from pathlib import Path

MAGIC_REPLAY = 0x67677372
VERSION = 4
GGML_TYPE_Q8_0 = 8


def _q8_0_row(rng: random.Random, values: int) -> bytes:
    out = bytearray()
    for off in range(0, values, 32):
        block = [rng.gauss(0.0, 1.0) for _ in range(32)]
        amax = max(abs(v) for v in block)
        d = amax / 127.0
        inv = (1.0 / d) if d else 0.0
        out += struct.pack("<e", d)
        for v in block:
            q = max(-127, min(127, int(round(v * inv))))
            out += struct.pack("<b", q)
    return bytes(out)


def build(path, *, cells: int = 40, n_layer: int = 2, n_embd: int = 512,
          ext: int = 12, n_stream: int = 1, tail: int = 4096, seed: int = 7,
          positions=None, n_tokens: int = 0, layout_hash: int | None = 0xA21BF685175ACBD4,
          magic: int = MAGIC_REPLAY, tokens=None) -> dict:
    """Escreve um blob v4 sintetico em `path` e devolve o retrato do que foi gravado."""
    rng = random.Random(seed)
    path = Path(path)
    if positions is None:
        positions = list(range(cells))
    assert len(positions) == cells
    rows = {"k": [], "v": []}
    for which in ("k", "v"):
        for layer in range(n_layer):
            rows[which].append(_q8_0_row(rng, n_embd))
    tokens = list(tokens) if tokens is not None else (list(range(n_tokens)) if n_tokens
                                                     else list(range(4)))
    n_tokens = len(tokens)
    offsets = {}
    with open(path, "wb") as fh:
        fh.write(struct.pack("<II", magic, VERSION))
        if layout_hash is not None:
            fh.write(struct.pack("<II", layout_hash >> 32, layout_hash & 0xFFFFFFFF))
        fh.write(struct.pack("<I", n_tokens))
        if tokens:
            fh.write(struct.pack("<%di" % len(tokens), *tokens))
        fh.write(struct.pack("<I", n_stream))
        for s in range(n_stream):
            fh.write(struct.pack("<I", cells if s == 0 else 0))
            if s != 0:
                continue
            for pos in positions:
                fh.write(struct.pack("<iI", pos, 1))
                if ext:
                    fh.write(b"\0" * ext)
                fh.write(struct.pack("<i", 0))
            fh.write(struct.pack("<4I", 0, n_layer, 256, 64))
            for which in ("k", "v"):
                for layer in range(n_layer):
                    row = rows[which][layer]
                    fh.write(struct.pack("<iQ", GGML_TYPE_Q8_0, len(row)))
                    offsets[(which, layer)] = fh.tell()
                    for _ in range(cells):
                        fh.write(row)
        tail_off = fh.tell()
        fh.write(bytes(rng.randrange(256) for _ in range(tail)))
        size = fh.tell()
    return {"path": str(path), "size": size, "cells": cells, "n_layer": n_layer,
            "n_embd": n_embd, "row": n_embd // 32 * 34, "ext": ext, "n_stream": n_stream,
            "offsets": offsets, "tail_off": tail_off, "positions": positions,
            "n_tokens": n_tokens, "layout_hash": layout_hash, "magic": magic,
            "tail": tail, "kv_end": tail_off}
