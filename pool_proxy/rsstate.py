"""t2735 (P2b) — leitor da secao `recurrent` (estado GDN) do estado de sequencia v4.

O cofre move o blob **opaco**; comprimir o estado recorrente exige saber onde estao os
tensores. Este modulo e' o unico lugar que conhece esse envelope, e ele **nunca adivinha**:
procura o arranjo e so' aceita o que fecha (no fim do arquivo ou num magic de apendice
conhecido), com tipos ggml plausiveis. Qualquer duvida vira `RsError` e o chamador cai na
copia crua (o mesmo desenho do `blobv4`/`coldcodec`: nada de "lixo coerente").

Layout (fonte: `the engine source tree` do fork — `llama_memory_recurrent::state_write`,
`state_write_meta` e `state_write_data`; copias em `work/t2735/ctx/`):

    u32 cell_count
    meta por celula:  i32 pos | u32 n_seq_id | n_seq_id x i32 | u32 rs_pend
    u32 s_trans (0) | u32 n_layer (hparams.n_layer(), inclui camadas sem estado)
    secao R: por camada **com** `r_l != null`:  i32 type | u64 row | cell_count x row
    secao S: por camada **com** `s_l != null`:  i32 type | u64 row | cell_count x row
    (se `rs_replay`) por camada e por tensor de `{spk, spv, spgb}` nao nulo:
        u64 row | cell_count x row

O blob **nao declara** quais camadas tem `r_l`/`s_l`, entao a busca e' pelo numero de
camadas presentes `k` (as secoes R e S andam juntas): para cada `k` de 1 a `n_layer`, anda
`k` tensores em R, `k` em S e tenta fechar (com e sem o bloco de pendentes). O arranjo
valido tem de ser **unico**; dois arranjos que fecham viram recusa.

Medido no blob real do 35B (`work/t2735/relatorio.md` §2): 30 camadas com estado,
R = 229 376 B/celula (F32), S = 2 097 152 B/celula (F32), pendentes `spk/spv/spgb`
= 32 768/65 536/1 024 B/celula — **72,8 MB por copia** de estado recorrente, presentes
**4 vezes** no blob (payload principal + 3 checkpoints de contexto).
"""
from __future__ import annotations

import os
import struct

#: `ggml_type` -> bytes por elemento/bloco (para validar `row % size == 0`).
GGML_TYPE_SIZE = {0: 4, 1: 2, 2: 18, 3: 20, 6: 22, 7: 24, 8: 34, 9: 36, 10: 84, 11: 110,
                  12: 144, 13: 176, 14: 210, 15: 292, 16: 66, 17: 74, 18: 34, 19: 40,
                  20: 36, 21: 42, 22: 82, 23: 70, 24: 72, 25: 74, 26: 68, 27: 40,
                  28: 42, 29: 52, 30: 2, 31: 4, 32: 6, 33: 4, 34: 8, 35: 8, 36: 4}
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_BF16 = 30
#: Tipos aceitos no cabecalho de um tensor recorrente.
RECURRENT_TYPES = (GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16)

MAX_LAYERS = 256
MAX_CELLS = 4096
MAX_SEQ_PER_CELL = 16
MAX_ROW = 1 << 26
#: Magic de `llama_state_seq_get_data_ext` (`io_magic` + `seq_id` + secoes) — o que os
#: checkpoints de contexto e o sidecar `.dft` carregam.
IO_MAGIC = 0xAF143CD8
#: Magic das secoes que o servidor anexa depois do payload do estado: e' o que fecha o
#: arranjo sem o chamador saber onde a secao termina.
APPENDIX_MAGIC = (b"SCKP", b"SDFT")


class RsError(Exception):
    """Secao recorrente que o leitor nao reconstroi (o chamador cai na copia crua)."""


# ------------------------------------------------------------------ leitores
def buf_reader(buf):
    """Leitor sobre um buffer ja' carregado."""
    view = memoryview(buf)

    def read(off: int, n: int) -> bytes:
        return bytes(view[off:off + n])

    return read


def file_reader(fh):
    """Leitor sobre um arquivo aberto (so' cabecalhos: 8-12 B por tensor)."""

    def read(off: int, n: int) -> bytes:
        fh.seek(off)
        return fh.read(n)

    return read


def _u32(read, off):
    return struct.unpack("<I", read(off, 4))[0]


def _i32(read, off):
    return struct.unpack("<i", read(off, 4))[0]


def _u64(read, off):
    return struct.unpack("<Q", read(off, 8))[0]


# ------------------------------------------------------------------ caminhada
class _Walk:
    """Anda tensores com validacao estrita (tipo plausivel, `row` coerente, cabe no fim)."""

    def __init__(self, read, end: int, cells: int):
        self.read = read
        self.end = end
        self.cells = cells
        self.tensors = []

    def typed(self, off: int, kind: str, ordinal: int):
        """`i32 type | u64 row | n x row`; devolve o offset seguinte ou None."""
        if off + 12 > self.end:
            return None
        typ = _i32(self.read, off)
        if typ not in RECURRENT_TYPES:
            return None
        row = _u64(self.read, off + 4)
        if row == 0 or row > MAX_ROW or row % GGML_TYPE_SIZE[typ]:
            return None
        total = row * self.cells
        if off + 12 + total > self.end:
            return None
        self.tensors.append({"kind": kind, "ordinal": ordinal, "type": typ,
                             "row": row, "bytes": total, "offset": off + 12})
        return off + 12 + total

    def pending(self, off: int, kind: str, ordinal: int):
        """`u64 row | n x row` (sem tipo); idem."""
        if off + 8 > self.end:
            return None
        row = _u64(self.read, off)
        if row == 0 or row > MAX_ROW or row % 4:
            return None
        total = row * self.cells
        if off + 8 + total > self.end:
            return None
        self.tensors.append({"kind": kind, "ordinal": ordinal, "type": GGML_TYPE_F32,
                             "row": row, "bytes": total, "offset": off + 8})
        return off + 8 + total


def _head(read, start: int, end: int):
    """`cell_count` + meta; devolve `(cells, positions, pend, off)`."""
    if start + 4 > end:
        raise RsError("secao recorrente truncada")
    cells = _u32(read, start)
    if cells > MAX_CELLS:
        raise RsError("cell_count implausivel: %d" % cells)
    off = start + 4
    positions, pend = [], []
    for _ in range(cells):
        if off + 8 > end:
            raise RsError("meta do recorrente truncada")
        positions.append(_i32(read, off))
        n_seq = _u32(read, off + 4)
        if n_seq > MAX_SEQ_PER_CELL:
            raise RsError("n_seq_id implausivel: %d" % n_seq)
        off += 8 + 4 * n_seq
        pend.append(_u32(read, off))
        off += 4
    return cells, positions, pend, off


def _try(read, start: int, end: int, cells: int, present: int, replay: bool):
    """Anda `present` camadas em R, `present` em S e (se `replay`) o bloco de pendentes."""
    walk = _Walk(read, end, cells)
    off = start
    for i in range(present):
        off = walk.typed(off, "r", i)
        if off is None:
            return None
    for i in range(present):
        off = walk.typed(off, "s", i)
        if off is None:
            return None
    if replay:
        # ordem do arquivo: por camada, spk/spv/spgb (nao por tensor)
        for i in range(present):
            for kind in ("spk", "spv", "spgb"):
                off = walk.pending(off, kind, i)
                if off is None:
                    return None
    return walk.tensors, off


def _closes(read, end: int, off: int) -> bool:
    """True quando `off` pode ser o fim da secao recorrente."""
    if off == end:
        return True
    if off + 4 > end:
        return False
    return read(off, 4) in APPENDIX_MAGIC


def parse(read, start: int, end: int, *, exact: bool = False):
    """Parseia a secao recorrente em `[start, end)`; devolve `(info, tensors)`.

    Com `exact=True` o fim tem de ser `end`; sem ele, o fim e' onde a secao fecha e o que
    vem depois e' um magic conhecido (ou o fim do buffer).
    """
    cells, positions, pend, off = _head(read, start, end)
    if off + 8 > end:
        raise RsError("cabecalho do recorrente truncado")
    s_trans = _u32(read, off)
    n_layer = _u32(read, off + 4)
    if s_trans != 0 or not 1 <= n_layer <= MAX_LAYERS:
        raise RsError("s_trans/n_layer implausiveis (%d/%d)" % (s_trans, n_layer))
    start_t = off + 8
    found = []
    for present in range(1, n_layer + 1):
        for replay in (True, False):
            res = _try(read, start_t, end, cells, present, replay)
            if res is None:
                continue
            tensors, stop = res
            if (stop == end) if exact else _closes(read, end, stop):
                found.append((present, replay, tensors, stop))
    if not found:
        raise RsError("nenhum arranjo fecha a secao recorrente")
    if len(found) > 1:
        raise RsError("arranjo ambiguo na secao recorrente (%d arranjos)" % len(found))
    present, replay, tensors, stop = found[0]
    info = {"cells": cells, "positions": positions, "rs_pend": pend,
            "n_layer": n_layer, "present": present, "replay": replay,
            "start": start, "end": stop,
            "bytes": sum(t["bytes"] for t in tensors)}
    return info, tensors


def parse_at(read, start: int = 0, end: int | None = None):
    """Como `parse`, aceitando o prefixo `io_magic | seq_id` (stream de checkpoint/.dft)."""
    end = len(read) if end is None else end
    try:
        return parse(read, start, end)
    except RsError:
        if start + 8 <= end and _u32(read, start) == IO_MAGIC:
            info, tensors = parse(read, start + 8, end)
            return dict(info, io_magic=True, seq_id=_i32(read, start + 4)), tensors
        raise


def spans(info, tensors, start: int, end: int):
    """Ranges `(kind, off, len)` cobrindo `[start, end)`: `raw` fora, `f32` nos tensores.

    So' tensores F32 viram `f32` (4 B/valor, recompressivel); F16/BF16 ficam `raw` (ja'
    comprimidos: recomprimir seria so' perda).
    """
    out = []
    cursor = start
    for t in sorted(tensors, key=lambda t: t["offset"]):
        if t["offset"] < cursor:
            raise RsError("tensores sobrepostos em %d" % t["offset"])
        if t["offset"] > cursor:
            out.append(("raw", cursor, t["offset"] - cursor))
        if t["type"] == GGML_TYPE_F32:
            out.append(("f32", t["offset"], t["bytes"]))
        else:
            out.append(("raw", t["offset"], t["bytes"]))
        cursor = t["offset"] + t["bytes"]
    if cursor < end:
        out.append(("raw", cursor, end - cursor))
    return out


def plan_range(read, start: int, end: int, *, exact: bool = False):
    """Plano `raw|f32` de um range que **deve** ser uma secao recorrente.

    Levanta `RsError` quando o range nao fecha (o chamador cai na copia crua).
    """
    info, tensors = parse_at(read, start, end)
    if exact and info["end"] != end:
        raise RsError("secao recorrente termina em %d; esperado %d" % (info["end"], end))
    return spans(info, tensors, start, info["end"]), info


def parse_file(path, start: int, end: int | None = None):
    """Le' a secao recorrente de um arquivo real (so' cabecalhos; nao carrega payload)."""
    size = os.path.getsize(path)
    end = size if end is None else end
    with open(path, "rb") as fh:
        return parse(file_reader(fh), start, end)
