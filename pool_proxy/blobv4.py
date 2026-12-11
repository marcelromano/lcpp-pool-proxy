"""t2734 (P2 da auditoria TRT-LLM) — leitor do estado de sequencia v4/v5 do engine.

O cofre (`vaultcold.py`) move o arquivo de estado **opaco**: quem escreve e' o engine
(`llama_state_seq_save_file`), quem le' e' o engine (`llama_state_seq_load_file`). O codec do
frio (P2) precisa do contrario: saber **onde** estao as linhas q8_0 do store para comprimi-las
e para deixar tudo o mais byte a byte.

Este modulo e' o unico lugar que conhece esse envelope. Ele **nao** reescreve nada: devolve a
geometria (camadas, tamanho de linha, posicoes, tipos) e os intervalos de arquivo de cada bloco
de linhas. O codec (`coldcodec.py`) e' quem le'/grava bytes.

Layout lido (fonte: `src/llama-context.cpp::state_seq_save_file` + `src/llama-kv-cache.cpp::
state_write{,_meta,_data}` da arvore `t2726`/`t2731` do fork; ver `work/t2734/ctx/`):

    magic u32 | version u32 | [hash de layout: 2 x u32] | n_tokens u32 | tokens i32[n_tokens]
    kv:
      n_stream u32
      por stream: cell_count u32
                  se cell_count > 0:
                    meta: por celula -> pos i32, n_seq_id u32, [ext 12 B], n_seq_id x seq_id i32
                    data: v_trans u32, n_layer u32, n_rot_k u32, n_rot_v u32
                          por camada (K): type i32, row_size u64, cell_count linhas
                          por camada (V): type i32, row_size u64, cell_count linhas
    recurrent (estado GDN) ... ate' o fim do arquivo — **opaco** para este modulo.

O hash de layout e' a discriminacao do t2586: v4 "replay" (`rsgg`) carrega o identificador,
v4 legado (`qsgg`) nao, v5 carrega. Dois blobs com o mesmo magic/version e hashes diferentes
sao layouts incompativeis — o codec guarda o hash no envelope e **recusa** codificar um blob
que ele nao sabe ler em vez de produzir "lixo coerente".

Toda a leitura e' por `seek`/`read` com buffer proprio: um blob de 3,4 GiB nao cabe na memoria
do plugin e o `demote()` roda numa thread so' (264 MB/s medidos, t2503).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

#: Magics do estado de sequencia: `qsgg` (v4 legado / v5) e `rsgg` (v4 replay, t2586).
MAGIC_PLAIN = 0x67677371
MAGIC_REPLAY = 0x67677372
#: Versao do container que este leitor entende (4 = v4, 5 = v5 "layout").
VERSION_LEGACY = 4
VERSION_LAYOUT = 5
#: `ggml_type` das linhas que o codec sabe recomprimir (q8_0 = 8).
GGML_TYPE_Q8_0 = 8
#: blocos q8_0: 32 valores com uma escala fp16 na frente.
Q8_0_BLOCK = 32
Q8_0_BYTES = 34
#: Bytes de `llama_kv_cell_ext` (x, y, tok: 3 x int32) — o ext so' existe quando a engine
#: anuncia `has_cell_ext()` (M-RoPE/multimodal). O leitor **detecta** qual dos dois arranjos
#: fecha a conta, porque o blob nao declara a presenca do ext.
CELL_EXT_BYTES = 12
#: Limites de sanidade do autodetect; um layout fora disto e' recusado, nunca "adivinhado".
MAX_LAYERS = 256
MAX_SEQ_PER_CELL = 16


class BlobError(Exception):
    """Blob que este leitor nao entende — sempre antes de tocar no payload."""


@dataclass
class RowBlock:
    """Um bloco contiguo de linhas de `store data` no arquivo (por camada e por K/V)."""

    which: str          # "k" | "v"
    layer: int          # indice logico da camada (posicao na lista, nao `il`)
    stream: int         # stream (sequencia) a que o bloco pertence
    type: int           # ggml_type das linhas
    row_size: int       # bytes por linha (ggml_row_size(type, n_embd))
    rows: int           # numero de linhas (celulas) do bloco
    offset: int         # offset do primeiro byte da primeira linha

    @property
    def size(self) -> int:
        return self.rows * self.row_size

    def values_per_row(self) -> int:
        """Valores por linha — so' definido para q8_0 (o tipo que o codec trata)."""
        if self.type != GGML_TYPE_Q8_0 or self.row_size % Q8_0_BYTES:
            raise BlobError("linha nao q8_0: type=%d row=%d" % (self.type, self.row_size))
        return (self.row_size // Q8_0_BYTES) * Q8_0_BLOCK


@dataclass
class StreamInfo:
    """Um stream do cache (um por sequencia quando `--no-kv-unified`)."""

    index: int
    cells: int
    positions: list = field(default_factory=list)
    data_offset: int = 0
    v_trans: int = 0
    n_layer: int = 0
    n_rot_k: int = 0
    n_rot_v: int = 0
    blocks: list = field(default_factory=list)     # [RowBlock]


@dataclass
class BlobLayout:
    """Retrato do blob: cabecalho, streams e onde termina a secao KV."""

    path: str
    size: int
    magic: int
    version: int
    layout_hash: int | None
    n_tokens: int
    tokens_offset: int
    streams: list                       # [StreamInfo]
    kv_end: int
    cell_ext: int = CELL_EXT_BYTES

    @property
    def blocks(self) -> list:
        out = []
        for st in self.streams:
            out.extend(st.blocks)
        return out

    def describe(self) -> dict:
        """Geometria no formato que o envelope frio grava (`coldcodec.probe`)."""
        streams = [{"index": s.index, "cells": s.cells, "v_trans": s.v_trans,
                    "n_layer": s.n_layer, "n_rot_k": s.n_rot_k, "n_rot_v": s.n_rot_v,
                    "blocks": [{"which": b.which, "layer": b.layer, "type": b.type,
                                "row_size": b.row_size, "rows": b.rows, "offset": b.offset}
                               for b in s.blocks]} for s in self.streams]
        return {"magic": self.magic, "version": self.version,
                "layout_hash": self.layout_hash, "n_tokens": self.n_tokens,
                "size": self.size, "kv_end": self.kv_end, "cell_ext": self.cell_ext,
                "streams": streams}


class _Reader:
    """Leitor com buffer proprio (o `fh` pode ser um arquivo de GiB; nada e' mapeado)."""

    def __init__(self, fh, size: int, start: int = 0, chunk: int = 1 << 20) -> None:
        self.fh = fh
        self.size = size
        self.chunk = chunk
        self.start = int(start)        # offset absoluto de `buf[0]`
        self.buf = b""

    def pos(self) -> int:
        """Offset logico atual (nao consome nada)."""
        return self.start

    def _need(self, n: int) -> None:
        if len(self.buf) >= n:
            return
        data = self.buf
        while len(data) < n:
            got = self.fh.read(max(self.chunk, n - len(data)))
            if not got:
                raise BlobError("fim de arquivo inesperado (precisa %d B em %d)"
                                % (n, self.start))
            data += got
        self.buf = data

    def read(self, n: int) -> bytes:
        self._need(n)
        out, self.buf = self.buf[:n], self.buf[n:]
        self.start += n
        return out

    def u32(self) -> int:
        return struct.unpack("<I", self.read(4))[0]

    def i32(self) -> int:
        return struct.unpack("<i", self.read(4))[0]

    def skip(self, n: int) -> None:
        if n <= len(self.buf):
            self.buf = self.buf[n:]
            self.start += n
            return
        n -= len(self.buf)
        self.start += len(self.buf) + n
        self.buf = b""
        self.fh.seek(n, 1)


def _parse_streams(rd: _Reader, ext: int, streams: int) -> tuple:
    """Le' `n_stream` streams na hipotese `ext` bytes de `llama_kv_cell_ext`.

    Devolve `(streams, score)`: `score` negativo = o arranjo nao fecha (o chamador tenta o
    outro). O score soma as provas que o layout deu: header de dados valido, posicoes
    monotonas, tipos conhecidos e o bloco de dados cabendo no arquivo.
    """
    out = []
    score = 0
    for s in range(streams):
        cells = rd.u32()
        st = StreamInfo(index=s, cells=cells)
        if cells:
            positions = []
            for _ in range(cells):
                pos = rd.i32()
                n_seq = rd.u32()
                if n_seq > MAX_SEQ_PER_CELL:
                    return out, -1000 - n_seq
                rd.skip(ext + 4 * n_seq)
                positions.append(pos)
            st.positions = positions
            # header do bloco de dados
            st.data_offset = rd.pos()
            v_trans = rd.u32()
            n_layer = rd.u32()
            st.n_rot_k = rd.u32()
            st.n_rot_v = rd.u32()
            if v_trans not in (0, 1):
                return out, -500 + 0
            if not 1 <= n_layer <= MAX_LAYERS:
                return out, -400
            st.v_trans, st.n_layer = v_trans, n_layer
            if v_trans:
                # transposto: a linha nao e' uma celula; o codec recusa (fora do P2).
                st.blocks = []
                score -= 50
                out.append(st)
                # nao da' para pular sem o layout transposto: encerra aqui.
                return out, -999
            layers_ok = 0
            for which in ("k", "v"):
                for layer in range(n_layer):
                    typ = rd.i32()
                    row = struct.unpack("<Q", rd.read(8))[0]
                    if not (0 < row <= 1 << 22) or typ < 0 or typ > 40:
                        return out, -300
                    off = rd.pos()
                    total = row * cells
                    if off + total > rd.size:
                        return out, -200
                    rd.skip(total)
                    st.blocks.append(RowBlock(which=which, layer=layer, stream=s, type=typ,
                                              row_size=row, rows=cells, offset=off))
                    layers_ok += 1
            score += 10 * layers_ok + 5
            if positions:
                # posicoes de uma sessao crescem; um arranjo de meta errado quebra isso
                mono = sum(1 for a, b in zip(positions, positions[1:]) if b >= a)
                score += 20 if mono == len(positions) - 1 else -20
                score += 10 if positions and 0 <= positions[0] < 1 << 31 else -10
        out.append(st)
    return out, score


def parse(path, *, cell_ext: int | None = None) -> BlobLayout:
    """Le' o envelope de `path` e devolve `BlobLayout` (nunca carrega o payload).

    `cell_ext=None` detecta o arranjo do `llama_kv_cell_ext` (12 bytes quando a engine tem
    M-RoPE/multimodal, 0 quando nao tem). Passar um valor forca aquele arranjo.
    """
    p = Path(path)
    size = p.stat().st_size
    if size < 32:
        raise BlobError("arquivo pequeno demais para um estado de sequencia: %d B" % size)
    with open(p, "rb") as fh:
        head = fh.read(32)
        magic, version = struct.unpack_from("<II", head, 0)
        if magic not in (MAGIC_PLAIN, MAGIC_REPLAY):
            raise BlobError("magic desconhecido: 0x%08x" % magic)
        has_layout = version == VERSION_LAYOUT or magic == MAGIC_REPLAY
        if version not in (VERSION_LEGACY, VERSION_LAYOUT):
            raise BlobError("versao de estado %d nao suportada" % version)
        layout_hash = None
        off = 8
        if has_layout:
            hi, lo = struct.unpack_from("<II", head, 8)
            layout_hash = (hi << 32) | lo
            off = 16
        n_tokens = struct.unpack_from("<I", head, off)[0]
        tokens_offset = off + 4
        kv_start = tokens_offset + 4 * n_tokens
        fh.seek(kv_start)

        rd = _Reader(fh, size, kv_start)
        n_stream = rd.u32()
        if not 1 <= n_stream <= 64:
            raise BlobError("n_stream implausivel: %d" % n_stream)
        candidates = [cell_ext] if cell_ext is not None else [CELL_EXT_BYTES, 0]
        best = None
        for ext in candidates:
            fh.seek(kv_start + 4)
            rd = _Reader(fh, size, kv_start + 4)   # `n_stream` ja' consumido
            try:
                streams, score = _parse_streams(rd, ext, n_stream)
            except BlobError:
                continue
            if streams and all(b.type == GGML_TYPE_Q8_0 for st in streams for b in st.blocks):
                score += 5
            if best is None or score > best[1]:
                best = (streams, score, ext, rd.pos())
        if best is None or best[1] < 0:
            raise BlobError("layout do estado nao reconhecido (score=%s)"
                            % (None if best is None else best[1]))
        streams, _score, ext, kv_end = best
    return BlobLayout(path=str(p), size=size, magic=magic, version=version,
                      layout_hash=layout_hash, n_tokens=n_tokens,
                      tokens_offset=tokens_offset, streams=streams, kv_end=kv_end,
                      cell_ext=ext)


def main(argv=None) -> int:
    """`python -m pool_proxy.blobv4 <arquivo>` — retrato do blob para diagnostico."""
    import json
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1:
        print("uso: python -m pool_proxy.blobv4 <estado.bin>", file=sys.stderr)
        return 2
    lay = parse(argv[0])
    out = lay.describe()
    out["kv_bytes"] = sum(b.size for b in lay.blocks)
    out["tail_bytes"] = lay.size - lay.kv_end
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":                      # pragma: no cover
    raise SystemExit(main())
