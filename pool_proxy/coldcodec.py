"""t2734 (P2 da auditoria TRT-LLM) — codec do blob frio: linhas q8_0 do store em TurboQuant.

O tier frio (`vaultcold.py`) copia o estado da sessao byte a byte. O P2 troca **so'** a
representacao das linhas q8_0 do `store data` (Rota A do §4.3 da auditoria): o caminho quente
(o tmpfs e o engine) continua vendo um blob v4 intacto; o que muda e' o byte count do frio.

Regras do desenho (brief `ai_docs/briefs/t-cofre-codec-p2.md`):

* **pontas preservadas** — as linhas cujas posicoes caem em `first_n` (sink) ou nas `last_n`
  ultimas posicoes (recencia) ficam em q8_0, byte a byte; so' o miolo vira codigo. E' a regra
  `mixed_precision_first_n/last_n` do TRT-LLM (§4.4 da auditoria) e protege justamente o rabo
  do prompt, onde o `draft-mtp` do 35B e' sensivel;
* **nada mais e' tocado** — estado recorrente (GDN), posicoes, tabelas do fitter, cabecalho e
  tokens atravessam como segmentos "raw" (copia literal);
* **envelope novo, auto-descritivo** — magic/versao/tag do codec/geometria no cabecalho, de
  modo que leitor sem codec **recusa antes de ler o payload** (a licao do kvq §3.1: nunca
  "lixo coerente") e o `manifest.json` do frio grava o codec da geracao;
* **rollback** — `cold.codec: none` (default) mantem o caminho de hoje: este modulo nem e'
  chamado.

Envelope (`KVQC` v1):

    magic 4 | version u16 | codec u8 | flags u8 | header_len u32 | header JSON
    payload (segmentos na ordem do arquivo de origem)
    sha256(payload) 32 | sha256(origem) 32

`codec`: 1=tq2, 2=tq3, 3=tq4, 4=tq5 (bits por coordenada). O `header` carrega a geometria
(`dim`, `n_kv_head`, camadas, tamanho de linha), a politica de pontas e, por segmento, onde
estao as linhas verbatim; a leitura e' sequencial e sem inferencia.

**t2759 — o envelope cru (codec id 0).** A tag 0 (`none`) sempre existiu no leitor como "nao
ha' envelope"; agora ela tambem **produz** envelope. `codec: none` recomprime zero linhas (as
q8_0 do store atravessam verbatim), e o envelope passa a existir so' para carregar o que
outra parte do estado pede: o **recorrente em bf16** (`codec_recurrent`) e/ou o corte de
checkpoints. E' a combinacao aprovada por margem na t2753 (2,491x no blob do 35B contra
1,664x do corte puro, `Δlp` -0,073 nat, KLD p1 0,012, top-1 8/8 e ponto fixo em 1/4/16
voltas). Sem nenhum dos dois o envelope cru e' recusado: gastaria cabecalho para copiar
bytes, e o caminho de hoje (`trim_checkpoints`/copia crua) continua sendo o certo.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path

from . import blobv4, rsstate
from .turboquant import TurboQuantError, VectorCodec

try:                                                    # pragma: no cover - ambiente
    import numpy as _np                                  # type: ignore
except Exception:                                        # noqa: BLE001 - opcional de proposito
    _np = None

#: Magic do envelope frio.
MAGIC = b"KVQC"
VERSION = 1
#: Tag do codec no envelope. `none` (id 0) = **envelope cru** (t2759): as linhas q8_0 do
#: store atravessam verbatim e o envelope so' existe quando ha' recorrente codado ou corte
#: de checkpoints. `codec: none` sem nenhum dos dois continua sendo copia crua, como hoje.
CODEC_NONE = "none"
#: Id da tag `none` no cabecalho (o envelope cru).
CODEC_ID_NONE = 0
CODEC_BITS = {"tq2": 2, "tq3": 3, "tq4": 4, "tq5": 5}
CODEC_BY_ID = {i + 1: name for i, name in enumerate(CODEC_BITS)}
CODEC_BY_ID[0] = CODEC_NONE
ID_BY_CODEC = {name: i for i, name in CODEC_BY_ID.items()}
#: Bandeira: as pontas foram preservadas por **posicao** (nao por indice de linha).
FLAG_ENDS_BY_POSITION = 1
#: Blocos q8_0 (32 valores = 34 bytes) — o unico tipo que este codec recomprime.
Q8_0_BLOCK = blobv4.Q8_0_BLOCK
Q8_0_BYTES = blobv4.Q8_0_BYTES
#: Codec do **estado recorrente** (GDN). `none` = bytes crus (padrao, rollback = hoje);
#: `bf16` = metade dos bytes no F32 do estado (NMSE ~1e-7: e' arredondamento de mantissa).
#: t2735: no blob do 35B o recorrente e' 72,8 MB **por copia** e viaja 4 vezes (payload +
#: 3 checkpoints), ou seja 60% do arquivo — e' a maior alavanca isolada depois do kernel.
RECURRENT_NONE = "none"
RECURRENT_CODECS = {"none": 0, "bf16": 1}
RECURRENT_BY_ID = {v: k for k, v in RECURRENT_CODECS.items()}
#: t2738: quantos checkpoints de contexto (`SCKP`) do apendice o frio **retem**. O estado
#: recorrente e' 72,8 MB por copia e viaja uma vez por checkpoint: no blob real do 35B sao
#: 3 x 72,8 MB = 218,4 MB (45 % do arquivo) so' de epochs proximos do mesmo prompt.
#: `all` (default) = comportamento de hoje; `last` = retem so' o checkpoint de maior
#: `pos_max` (o unico que um rollback de verdade usa) e reescreve o `count` do apendice.
#: O blob reconstruido e' um estado v4 valido e **menor** — o corte e' a unica mudanca.
CKPT_KEEP_ALL = "all"
CKPT_KEEP_LAST = "last"
CHECKPOINT_KEEP = {"all": 0, "last": 1}
CHECKPOINT_BY_ID = {v: k for k, v in CHECKPOINT_KEEP.items()}

#: `magic|version|codec|flags|header_len` (12 B, sem padding).
_HDR = struct.Struct("<4sHBBI")
_DIGEST = 32
#: Linhas por lote no encode/decode (memoria constante; nao muda o resultado).
#: t2735: 128 -> 2048 linhas (1,1 MB por lote) para amortizar a chamada do kernel e
#: deixar o encode/decode em lote; o resultado e' byte a byte o mesmo.
_CHUNK_ROWS = 2048


class CodecRefused(Exception):
    """Envelope/geometria que o leitor nao pode aceitar — sempre antes do payload."""


class CodecNoBackend(CodecRefused):
    """t2786: a chave de codec esta' ligada e este host nao tem backend (nativo nem numpy).

    Antes era um `CodecRefused` generico: o `encode_file` o engolia, rebaixava `recurrent`
    para `none` e gravava um WARNING — o envelope saia do tamanho da copia crua e o `/stats`
    continuava publicando `codec_recurrent: bf16` (o no-op mudo da t2785 §2.4). Com a classe
    propria o chamador distingue "este host nao consegue" de "este blob nao serve":
    `ColdVault.codec_no_backend` conta, o journal recebe ERROR e `codec_backend.preflight`
    recusa a subida de uma config que pede o que o host nao tem.
    """


# ------------------------------------------------------------------ q8_0
def q8_0_decode_row(row: bytes) -> list:
    """Linha q8_0 -> lista de floats (uma escala fp16 por bloco de 32)."""
    if len(row) % Q8_0_BYTES:
        raise CodecRefused("linha q8_0 com %d bytes (multiplo de %d)"
                           % (len(row), Q8_0_BYTES))
    out = []
    for off in range(0, len(row), Q8_0_BYTES):
        scale = struct.unpack_from("<e", row, off)[0]
        quants = struct.unpack_from("<32b", row, off + 2)
        out.extend([q * scale for q in quants])
    return out


def q8_0_encode_row(values) -> bytes:
    """Lista de floats -> linha q8_0 (a mesma regra do `quantize_row_q8_0` do ggml)."""
    if len(values) % Q8_0_BLOCK:
        raise CodecRefused("%d valores nao fecham blocos de %d" % (len(values), Q8_0_BLOCK))
    out = bytearray()
    for off in range(0, len(values), Q8_0_BLOCK):
        block = values[off:off + Q8_0_BLOCK]
        amax = 0.0
        for v in block:
            av = -v if v < 0.0 else v
            if av > amax:
                amax = av
        d = amax / 127.0
        inv = (1.0 / d) if d else 0.0
        out += struct.pack("<e", d)
        for v in block:
            q = _round_half_away(v * inv)
            q = -127 if q < -127 else (127 if q > 127 else q)
            out += struct.pack("<b", q)
    return bytes(out)


def _round_half_away(x: float) -> int:
    """`roundf` do C (metade para longe do zero) — deterministico nos dois caminhos."""
    return int(math.floor(x + 0.5)) if x >= 0.0 else int(math.ceil(x - 0.5))


# -- caminho em lote (numpy) ------------------------------------------
def rows_decode(buf: bytes, row_size: int) -> list:
    """Decodifica `len(buf) // row_size` linhas q8_0 de uma vez (lista de listas de float)."""
    if _np is None or len(buf) // row_size < 2:
        return [q8_0_decode_row(buf[i:i + row_size])
                for i in range(0, len(buf), row_size)]
    n = len(buf) // row_size
    arr = _np.frombuffer(buf, dtype=_np.uint8, count=n * row_size).reshape(n, row_size)
    nblk = row_size // Q8_0_BYTES
    blocks = arr.reshape(n, nblk, Q8_0_BYTES)
    scales = _np.ascontiguousarray(blocks[:, :, :2]).view("<f2").reshape(n, nblk).astype(_np.float64)
    quants = _np.ascontiguousarray(blocks[:, :, 2:]).view(_np.int8).reshape(n, nblk, Q8_0_BLOCK)
    return (quants * scales[:, :, None]).reshape(n, -1)


def rows_encode(values) -> bytes:
    """Codifica uma matriz `(n, valores)` de floats em `n` linhas q8_0."""
    if _np is None or len(values) < 2:
        return b"".join(q8_0_encode_row(v) for v in values)
    mat = _np.asarray(values, dtype=_np.float64)
    n, wide = mat.shape
    nblk = wide // Q8_0_BLOCK
    blocks = mat.reshape(n, nblk, Q8_0_BLOCK)
    amax = _np.abs(blocks).max(axis=2)
    d = amax / 127.0
    inv = _np.where(d > 0.0, 1.0 / _np.where(d > 0.0, d, 1.0), 0.0)
    z = blocks * inv[:, :, None]
    q = _np.where(z >= 0.0, _np.floor(z + 0.5), _np.ceil(z - 0.5))
    q = _np.clip(q, -127, 127).astype(_np.int8)
    out = _np.empty((n, nblk, Q8_0_BYTES), dtype=_np.uint8)
    out[:, :, :2] = d.astype("<f2").view(_np.uint8).reshape(n, nblk, 2)
    out[:, :, 2:] = q.view(_np.uint8).reshape(n, nblk, Q8_0_BLOCK)
    return out.reshape(n, wide // Q8_0_BLOCK * Q8_0_BYTES).tobytes()


# ------------------------------------------------------------------ plano de linhas
def parse_verbatim_blocks(items) -> set:
    """Normaliza `codec_verbatim_blocks` em `{(stream, layer, which)}`.

    Aceita `"layer:which"` (`"9:k"`), `"stream:layer:which"` (`"0:9:v"`) e `"layer"` (as duas
    pontas da camada). Usado para proteger **blocos inteiros** de ficarem em q8_0 — o caso
    do KV do draft MTP quando ele viaja nas linhas do store: o rabo do prompt ja' e' coberto
    por posicao, o draft nao (as linhas do draft nao tem posicao propria no stream).
    """
    out = set()
    for raw in items or []:
        text = str(raw).strip().lower()
        if not text:
            continue
        parts = text.split(":")
        try:
            if len(parts) == 3:
                out.add((int(parts[0]), int(parts[1]), parts[2]))
            elif len(parts) == 2 and parts[1] in ("k", "v"):
                out.add((None, int(parts[0]), parts[1]))
            elif len(parts) == 1:
                out.add((None, int(parts[0]), "k"))
                out.add((None, int(parts[0]), "v"))
            else:
                raise ValueError(text)
        except ValueError:
            raise CodecRefused("codec_verbatim_blocks invalido: %r (use 'layer:which' ou "
                               "'stream:layer:which')" % raw) from None
    return out


def _block_verbatim(blocks: set, block) -> bool:
    return ((block.stream, block.layer, block.which) in blocks
            or (None, block.layer, block.which) in blocks)


def row_plan(layout, first_n: int, last_n: int, blocks: set | None = None) -> tuple:
    """Ranges de linhas verbatim **por bloco** (stream/camada/k|v) — e a regra usada.

    Politica de posicao (t2734): preserva as linhas cuja `pos` cai em `[0, first_n)` ou em
    `(pos_max - last_n, pos_max]`. Quando o stream nao tem posicoes coerentes (vazio ou nao
    monotonico), cai para indice de linha e o envelope grava `index`: a leitura nao adivinha.

    t2735: um bloco listado em `blocks` (ver `parse_verbatim_blocks`) fica **inteiro** em
    q8_0, independente da posicao — e' a ponta "por bloco" (KV do draft MTP).
    """
    blocks = blocks or set()
    plans = {}
    by_position = True
    total_stream = 0
    for st in layout.streams:
        cells = st.cells
        if cells <= 0:
            continue
        positions = list(st.positions)
        monotonic = all(b >= a for a, b in zip(positions, positions[1:]))
        if not positions or not monotonic:
            by_position = False
            ranges = []
            if first_n > 0:
                ranges.append([0, min(first_n, cells)])
            if last_n > 0 and cells > last_n:
                ranges.append([max(cells - last_n, 0), cells])
        else:
            top = positions[-1]
            indices = [i for i, p in enumerate(positions) if p < first_n]
            indices += [i for i, p in enumerate(positions) if p > top - last_n]
            indices = sorted(set(indices))
            ranges = []
            for i in indices:
                if ranges and i == ranges[-1][1]:
                    ranges[-1][1] = i + 1
                else:
                    ranges.append([i, i + 1])
        stream_total = 0
        for block in st.blocks:
            if _block_verbatim(blocks, block):
                plans[(block.stream, block.layer, block.which)] = [[0, cells]]
                stream_total = cells
            else:
                plans[(block.stream, block.layer, block.which)] = [list(r) for r in ranges]
                if any(_block_verbatim(blocks, b) for b in st.blocks):
                    stream_total = cells
                else:
                    stream_total = sum(end - start for start, end in ranges)
        total_stream += stream_total
    return plans, by_position, total_stream


def _is_verbatim(ranges, row: int) -> bool:
    for start, end in ranges:
        if start <= row < end:
            return True
    return False


# ------------------------------------------------------------------ cabecalho
@dataclass
class EnvelopeInfo:
    """O que o leitor do frio precisa saber **antes** de abrir o payload."""

    path: str
    size: int
    version: int
    codec: str
    flags: int
    header: dict = field(default_factory=dict)

    @property
    def bits(self) -> int:
        return int(self.header.get("codec", {}).get("bits", 0))

    def describe(self) -> dict:
        return {"path": self.path, "size": self.size, "version": self.version,
                "codec": self.codec, "bits": self.bits,
                "source_size": self.header.get("source", {}).get("size", 0),
                "geometry": self.header.get("geometry", {}),
                "ends": self.header.get("ends", {}),
                "codec_params": self.header.get("codec", {})}


def _read_header(path) -> tuple:
    p = Path(path)
    with open(p, "rb") as fh:
        head = fh.read(_HDR.size)
        if len(head) != _HDR.size:
            raise CodecRefused("arquivo curto demais para um envelope %s" % MAGIC.decode())
        magic, version, codec_id, flags, header_len = _HDR.unpack(head)
        if magic != MAGIC:
            raise CodecRefused("magic %r: nao e' um envelope %s" % (magic, MAGIC.decode()))
        if version != VERSION:
            raise CodecRefused("versao de envelope %d (este leitor entende %d)"
                               % (version, VERSION))
        codec = CODEC_BY_ID.get(codec_id)
        if codec is None:
            raise CodecRefused("tag de codec %d desconhecida" % codec_id)
        raw = fh.read(header_len)
        if len(raw) != header_len:
            raise CodecRefused("cabecalho truncado")
        try:
            header = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CodecRefused("cabecalho ilegivel: %s" % exc) from None
        size = p.stat().st_size
        payload_off = _HDR.size + header_len
        if size < payload_off + 2 * _DIGEST:
            raise CodecRefused("envelope truncado: %d B" % size)
    return header, codec, flags, payload_off


def probe(path) -> EnvelopeInfo:
    """Le' so' o cabecalho; recusa envelope/codec desconhecido antes do payload."""
    header, codec, flags, _payload_off = _read_header(path)
    return EnvelopeInfo(path=str(path), size=Path(path).stat().st_size, version=VERSION,
                        codec=codec, flags=flags, header=header)


def is_envelope(path) -> bool:
    """True se o arquivo comeca com o magic do envelope (sem confiar no nome)."""
    try:
        with open(path, "rb") as fh:
            return fh.read(len(MAGIC)) == MAGIC
    except OSError:
        return False


# ------------------------------------------------------------------ segmentos
def _segments(layout, plans: dict, dim: int) -> list:
    """Cobre o arquivo inteiro, em ordem: `raw` (copia literal) e `rows` (por bloco)."""
    out = []
    cursor = 0
    for block in layout.blocks:
        if block.offset > cursor:
            out.append({"kind": "raw", "off": cursor, "len": block.offset - cursor})
        elif block.offset < cursor:
            raise CodecRefused("blocos sobrepostos em %d" % block.offset)
        out.append({"kind": "rows", "off": block.offset, "which": block.which,
                    "layer": block.layer, "stream": block.stream,
                    "row": block.row_size, "rows": block.rows,
                    "n_vec": block.values_per_row() // dim,
                    "verbatim": plans.get((block.stream, block.layer, block.which), [])})
        cursor = block.offset + block.size
    if cursor < layout.size:
        out.append({"kind": "raw", "off": cursor, "len": layout.size - cursor})
    return out


def _raw_segments(layout) -> list:
    """Cobre o arquivo inteiro com segmentos `raw` — o envelope **cru** (t2759).

    Nenhuma linha e' recomprimida, entao o plano de pontas e a geometria do vetor (que so'
    existem para o TurboQuant) nao entram: cada bloco do store e' um trecho literal. O
    envelope cru existe para carregar o recorrente em bf16 e/ou o corte de checkpoints.
    """
    out = []
    cursor = 0
    for block in layout.blocks:
        if block.offset > cursor:
            out.append({"kind": "raw", "off": cursor, "len": block.offset - cursor})
        elif block.offset < cursor:
            raise CodecRefused("blocos sobrepostos em %d" % block.offset)
        out.append({"kind": "raw", "off": block.offset, "len": block.size})
        cursor = block.offset + block.size
    if cursor < layout.size:
        out.append({"kind": "raw", "off": cursor, "len": layout.size - cursor})
    return out


# ------------------------------------------------------------------ estado recorrente
def _f32_to_bf16(buf: bytes) -> bytes:
    """F32 -> BF16 pelo kernel nativo, pelo numpy ou `CodecNoBackend` (t2786)."""
    from .turboquant import _native_kernel
    native = _native_kernel()
    if native is not None:
        return native.f32_to_bf16(buf)
    if _np is None:
        raise CodecNoBackend("codec do recorrente (bf16) exige kernel nativo ou numpy")
    from .tqfast import f32_to_bf16
    return f32_to_bf16(buf)


def _bf16_to_f32(buf: bytes) -> bytes:
    """BF16 -> F32 pelo kernel nativo ou pelo numpy (exato nos dois)."""
    from .turboquant import _native_kernel
    native = _native_kernel()
    if native is not None:
        return native.bf16_to_f32(buf)
    if _np is None:
        raise CodecNoBackend("codec do recorrente (bf16) exige kernel nativo ou numpy")
    from .tqfast import bf16_to_f32
    return bf16_to_f32(buf)


def _tail_plan(read, layout, size: int, keep_checkpoints: str = CKPT_KEEP_ALL):
    """Plano `raw|f32|lit` de `[fim das linhas, size)` — payload, checkpoints e draft.

    Devolve `(spans, info)` com `spans` = lista `(kind, off, len)` e `info` com o que o
    cabecalho grava (recorrente por copia, checkpoints, sidecar). Levanta `CodecRefused`
    quando algo nao fecha: o chamador mantem a cauda inteira crua (copia de hoje).

    `keep_checkpoints='last'` (t2738) retem **um** checkpoint do apendice `SCKP` — o de
    maior `pos_max` (no blob real do 35B isso coincide com o ultimo do arquivo) — e grava
    o `count` reescrito num span `lit`; as entradas descartadas **nao entram nos spans**, ou
    seja, o estado reconstruido e' menor (o `source.size` do cabecalho acompanha).
    """
    if keep_checkpoints not in CHECKPOINT_KEEP:
        raise CodecRefused("keep_checkpoints %r desconhecido (validos: %s)"
                           % (keep_checkpoints, ", ".join(CHECKPOINT_KEEP)))
    last = max((b.offset + b.size for b in layout.blocks), default=0)
    if layout.kv_end < last:
        raise CodecRefused("kv_end (%d) antes do fim das linhas (%d)"
                           % (layout.kv_end, last))
    spans = []
    if layout.kv_end > last:
        spans.append(("raw", last, layout.kv_end - last))
    info = {"copies": [], "checkpoints": 0, "draft": 0, "bytes_in": 0,
            "checkpoints_source": 0, "checkpoints_dropped": 0,
            "checkpoint_bytes_dropped": 0, "literals": {}}
    try:
        rec_spans, rec = rsstate.plan_range(read, layout.kv_end, size)
    except rsstate.RsError as exc:
        raise CodecRefused("estado recorrente nao reconhecido: %s" % exc) from None
    spans += rec_spans
    info["copies"].append({"where": "payload", "present": rec["present"],
                           "cells": rec["cells"], "replay": rec["replay"],
                           "bytes": rec["bytes"]})
    off = rec["end"]
    # -- apendice de checkpoints de contexto (`SCKP`) e sidecar do draft (`SDFT`)
    while off < size:
        head = read(off, 4)
        if head == b"SCKP":
            magic_off = off
            version = struct.unpack("<I", read(off + 4, 4))[0]
            count = int(struct.unpack("<I", read(off + 8, 4))[0])
            off += 12
            entries = []
            for index in range(count):
                start = off
                # `ckpt_write(&cur.n_tokens)` (int64) + `pos_min`/`pos_max` (int32) = 16 B
                # (conferido no blob real: `dd340000 00000000 dc340000 dc340000`).
                n_tokens, pos_min, pos_max = struct.unpack("<qii", read(off, 16))
                off += 16
                parts = {}
                for name in ("tgt", "dft", "spec"):
                    length = struct.unpack("<Q", read(off, 8))[0]
                    parts[name] = (off, int(length))
                    off += 8 + int(length)
                entries.append({"index": index, "start": start, "end": off,
                                "n_tokens": int(n_tokens), "pos_min": int(pos_min),
                                "pos_max": int(pos_max), "parts": parts})
            info["checkpoints"] = count
            info["checkpoints_source"] = count
            trimmed = None
            if keep_checkpoints == CKPT_KEEP_LAST and entries:
                # o de maior `pos_max` (empate -> o ultimo do arquivo): e' o unico ponto de
                # rollback que um restore de verdade alcanca; os anteriores sao epochs
                # proximos do mesmo prompt (o engine nao reconstroi o recorrente para tras).
                trimmed = max(range(len(entries)),
                              key=lambda i: (entries[i]["pos_max"], i))
                mantido = entries[trimmed]
                descartados = [e for e in entries if e is not mantido]
                info["checkpoints"] = 1
                info["checkpoints_kept_index"] = trimmed
                info["checkpoint_pos_max"] = mantido["pos_max"]
                info["checkpoints_dropped"] = len(descartados)
                info["checkpoint_bytes_dropped"] = sum(e["end"] - e["start"]
                                                       for e in descartados)
                info["literals"][magic_off] = (b"SCKP" + struct.pack("<II", version, 1))
                spans.append(("lit", magic_off, 12))
                escolhidas = [mantido]
            else:
                spans.append(("raw", magic_off, 12))
                escolhidas = entries
            for entry in escolhidas:
                spans.append(("raw", entry["start"], 16))
                for name in ("tgt", "dft", "spec"):
                    poff, length = entry["parts"][name]
                    spans.append(("raw", poff, 8))
                    body = poff + 8
                    sub = []
                    if name in ("tgt", "dft") and length > 64:
                        try:
                            sub, sub_info = rsstate.plan_range(read, body, body + length,
                                                              exact=True)
                            info["copies"].append({"where": "ckpt-%s" % name,
                                                   "present": sub_info["present"],
                                                   "cells": sub_info["cells"],
                                                   "replay": sub_info["replay"],
                                                   "bytes": sub_info["bytes"]})
                        except rsstate.RsError:
                            sub = []
                    if sub:
                        spans += sub
                    else:
                        spans.append(("raw", body, length))
            continue
        if head == b"SDFT":
            spans.append(("raw", off, 8))          # magic + versao (lidos pelo engine)
            off += 8
            for name in ("dft", "spec"):
                length = struct.unpack("<Q", read(off, 8))[0]
                spans.append(("raw", off, 8))
                off += 8
                sub = []
                if name == "dft" and length > 64:
                    try:
                        sub, sub_info = rsstate.plan_range(read, off, off + length,
                                                          exact=True)
                        info["draft"] = int(sub_info["bytes"])
                        info["copies"].append({"where": "draft", "present":
                                               sub_info["present"],
                                               "cells": sub_info["cells"],
                                               "replay": sub_info["replay"],
                                               "bytes": sub_info["bytes"]})
                    except rsstate.RsError:
                        sub = []
                if sub:
                    spans += sub
                else:
                    spans.append(("raw", off, length))
                    if name == "dft":
                        info["draft_raw"] = int(length)
                off += length
            continue
        raise CodecRefused("secao desconhecida em %d (magic %r); cauda fica crua"
                           % (off, head))
    total_f32 = sum(length for kind, _o, length in spans if kind == "f32")
    info["bytes_in"] = total_f32
    info["bytes_out"] = total_f32 // 2
    return spans, info


# ------------------------------------------------------------------ retencao de checkpoints
def trim_checkpoints(src, dst, *, keep: str = CKPT_KEEP_LAST) -> dict:
    """Reescreve `src` em `dst` retendo so' os checkpoints de contexto pedidos.

    `keep='last'` corta as entradas `SCKP` descartadas e reescreve o `count` do apendice; o
    resto do arquivo (payload, estado recorrente e sidecar `SDFT`) atravessa byte a byte. E'
    o caminho "sem codec novo" do t2738: no 35B sao 2 x 72,8 MB a menos e nenhum byte do
    estado muda. `keep='all'` e' uma copia identica (util para medir o corte isolado).

    Devolve o retrato do corte (tamanhos, bytes descartados, sha256 do resultado). Recusa
    (`CodecRefused`) quando a cauda nao fecha: quem chama decide entre copiar cru ou parar.
    """
    keep = str(keep or CKPT_KEEP_ALL).strip().lower()
    if keep not in CHECKPOINT_KEEP:
        raise CodecRefused("keep_checkpoints %r desconhecido (validos: %s)"
                           % (keep, ", ".join(CHECKPOINT_KEEP)))
    layout = blobv4.parse(src)
    with open(src, "rb") as fh:
        spans, info = _tail_plan(rsstate.file_reader(fh), layout, layout.size, keep)
    literals = info.get("literals") or {}
    last = _last_row_end(layout)
    digest = hashlib.sha256()

    def copy(fin, fout, off: int, length: int) -> None:
        fin.seek(off)
        left = length
        while left:
            data = fin.read(min(left, 1 << 22))
            if not data:
                raise CodecRefused("origem truncada em %d" % off)
            digest.update(data)
            fout.write(data)
            left -= len(data)

    written = 0
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        copy(fin, fout, 0, last)
        written += last
        for kind, off, length in spans:
            if kind == "lit":
                data = literals[off]
                digest.update(data)
                fout.write(data)
                written += len(data)
            else:
                copy(fin, fout, off, length)
                written += length
        fout.flush()
        os.fsync(fout.fileno())
    return {"keep": keep, "src_size": int(layout.size), "dst_size": int(written),
            "checkpoints": int(info.get("checkpoints", 0)),
            "checkpoints_source": int(info.get("checkpoints_source", 0)),
            "checkpoints_dropped": int(info.get("checkpoints_dropped", 0)),
            "checkpoint_bytes_dropped": int(info.get("checkpoint_bytes_dropped", 0)),
            "checkpoint_pos_max": int(info.get("checkpoint_pos_max", -1)),
            "sha256": digest.hexdigest()}


# ------------------------------------------------------------------ encode
def _coalesce_raw(segments: list) -> list:
    """Junta segmentos `raw` **adjacentes** num so' (t2738).

    O plano da cauda sai por tensor (centenas de trechos de 12 B entre os tensores), e cada
    segmento vira uma entrada no `header` JSON: no caso `keep_checkpoints=last` sem o codec
    do recorrente a cauda inteira e' crua e o cabecalho crescia ~25 KB sem codificar nada.
    Dois `raw` vizinhos sao a mesma copia literal, entao juntar nao muda um byte do payload.
    """
    out = []
    for seg in segments:
        if (out and seg["kind"] == "raw" and out[-1]["kind"] == "raw"
                and int(out[-1]["off"]) + int(out[-1]["len"]) == int(seg["off"])):
            out[-1] = {"kind": "raw", "off": int(out[-1]["off"]),
                       "len": int(out[-1]["len"]) + int(seg["len"])}
            continue
        out.append(seg)
    return out


def _last_row_end(layout) -> int:
    """Offset do fim da ultima linha q8_0 do store (o que o codec recomprime)."""
    return max((b.offset + b.size for b in layout.blocks), default=0)


def encode_file(src, dst, *, codec: str = "tq4", dim: int = 128, seed: int = 0,
                purpose: int = 0, first_n: int = 256, last_n: int = 512,
                recurrent: str = RECURRENT_NONE, verbatim_blocks=(),
                keep_checkpoints: str = CKPT_KEEP_ALL, log=None) -> dict:
    """Codifica `src` (estado v4) em `dst` (envelope `KVQC`). Devolve o retrato da geracao.

    O envelope e' auto-descritivo e **fechado**: `magic|version|codec|flags|header_len|header`,
    payload e um trailer de 64 B (`sha256` do payload e `sha256` da origem).

    `codec='none'` (t2759) gera o **envelope cru** (tag 0): as linhas q8_0 do store
    atravessam verbatim e o envelope so' carrega o recorrente (`recurrent='bf16'`) e/ou o
    corte de checkpoints (`keep_checkpoints='last'`). Sem nenhum dos dois e' recusa.
    """
    if codec not in CODEC_BITS and codec != CODEC_NONE:
        raise CodecRefused("codec %r desconhecido (validos: %s e none)"
                           % (codec, ", ".join(CODEC_BITS)))
    dim = int(dim)
    bits = CODEC_BITS.get(codec, 0)
    layout = blobv4.parse(src)
    blocks = layout.blocks
    if not blocks:
        raise CodecRefused("blob sem linhas de store (nada a comprimir)")
    per_row = None
    row_bytes = None
    if codec != CODEC_NONE:
        # t2759: o envelope cru nao recomprime linha nenhuma, entao nem o tipo nem a
        # geometria do vetor entram na conta — so' o recorrente e o corte de checkpoints.
        for block in blocks:
            if block.type != blobv4.GGML_TYPE_Q8_0:
                raise CodecRefused("linha type=%d (o codec so' trata q8_0)" % block.type)
            values = block.values_per_row()
            if values % dim:
                raise CodecRefused("linha de %d valores nao fecha vetores de dim=%d"
                                   % (values, dim))
            if per_row is None:
                per_row, row_bytes = values, block.row_size
            elif values != per_row:
                raise CodecRefused("linhas com tamanhos diferentes (%d != %d)"
                                   % (values, per_row))
    recurrent = str(recurrent or RECURRENT_NONE).strip().lower()
    if recurrent not in RECURRENT_CODECS:
        raise CodecRefused("codec do recorrente %r desconhecido (validos: %s)"
                           % (recurrent, ", ".join(RECURRENT_CODECS)))
    keep_checkpoints = str(keep_checkpoints or CKPT_KEEP_ALL).strip().lower()
    if keep_checkpoints not in CHECKPOINT_KEEP:
        raise CodecRefused("keep_checkpoints %r desconhecido (validos: %s)"
                           % (keep_checkpoints, ", ".join(CHECKPOINT_KEEP)))
    blocks_verbatim = parse_verbatim_blocks(verbatim_blocks)
    if codec == CODEC_NONE:
        # t2759: envelope cru — as linhas do store atravessam verbatim e o plano de pontas
        # (que existe para decidir o que fica em q8_0) nao se aplica.
        vec = None
        by_position = True
        verbatim_stream = 0
        verbatim_total = 0
        segments = _raw_segments(layout)
    else:
        plans, by_position, verbatim_stream = row_plan(layout, first_n, last_n,
                                                      blocks_verbatim)
        verbatim_total = sum(end - start for ranges in plans.values()
                             for start, end in ranges)
        vec = VectorCodec(dim, bits, seed=seed, purpose=purpose)
        segments = _segments(layout, plans, dim)
    ends_rule = ("verbatim" if codec == CODEC_NONE
                 else ("position" if by_position else "index"))
    n_vec_row = (per_row // dim) if per_row else 0
    rec_info = None
    trim = keep_checkpoints != CKPT_KEEP_ALL
    last = _last_row_end(layout)
    if recurrent != RECURRENT_NONE or trim:
        # a conversao pode nao existir neste host (sem kernel nativo e sem numpy): checar
        # ANTES de escrever o cabecalho, senao o envelope nasceria com uma promessa que o
        # payload nao cumpre.
        # t2786: aqui o `recurrent` era **rebaixado para `none` com WARNING** — o envelope
        # saia do tamanho da copia crua e o `/stats` continuava dizendo `bf16` (t2785 §2.4).
        # Agora propaga `CodecNoBackend`: o chamador cai na copia crua CONTANDO o motivo
        # (`ColdVault.codec_no_backend`), e a config que pede bf16 nem sobe sem backend
        # (`codec_backend.preflight`).
        if recurrent != RECURRENT_NONE:
            # sem `log`/rebaixamento: quem conta e loga o motivo e' o `ColdVault`
            # (`codec_no_backend`), e a subida ja' recusou a config (`codec_backend`).
            _f32_to_bf16(b"")
        tail_spans = []
        with open(src, "rb") as fh_tail:
            try:
                tail_spans, rec_info = _tail_plan(rsstate.file_reader(fh_tail), layout,
                                                 layout.size, keep_checkpoints)
            except CodecRefused as exc:
                rec_info = None
                if log is not None:
                    log.warning("coldcodec: recorrente fica cru (%s)", exc)
        if rec_info is None:
            recurrent = RECURRENT_NONE
            if trim:
                # reter checkpoints sem saber onde eles estao seria meia promessa: recusa e
                # o chamador decide (o cofre cai na copia crua).
                raise CodecRefused("keep_checkpoints exige a cauda reconhecida: %s"
                                   % ("apendice SCKP nao reconhecido"))
        else:
            segments = [seg for seg in segments
                        if not (seg["kind"] == "raw" and seg["off"] >= last)]
            literals = rec_info.get("literals") or {}
            for kind, off, length in tail_spans:
                if kind == "raw" or (kind == "f32" and recurrent == RECURRENT_NONE):
                    # sem o codec do recorrente o F32 atravessa cru (como antes da t2735)
                    segments.append({"kind": "raw", "off": off, "len": length})
                elif kind == "lit":
                    segments.append({"kind": "lit", "off": off, "len": length,
                                     "data": literals[off].hex()})
                else:
                    segments.append({"kind": "f32", "off": off, "len": length,
                                     "values": length // 4, "codec": "bf16"})
            segments = _coalesce_raw(segments)
            if recurrent == RECURRENT_NONE:
                rec_info["bytes_in"] = 0
                rec_info["bytes_out"] = 0

    if codec == CODEC_NONE and recurrent == RECURRENT_NONE and not trim:
        # t2759: o envelope cru existe para carregar o recorrente em bf16 e/ou o corte de
        # checkpoints. Sem nenhum dos dois ele so' gastaria cabecalho: recusa, e o chamador
        # fica com a copia crua de sempre (rollback).
        raise CodecRefused("envelope cru (codec: none) exige codec_recurrent != none ou "
                           "codec_checkpoints != all")
    dropped = int((rec_info or {}).get("checkpoint_bytes_dropped", 0))
    restore_size = int(layout.size) - dropped

    header = {
        "source": {"magic": layout.magic, "version": layout.version,
                   "layout_hash": layout.layout_hash, "n_tokens": layout.n_tokens,
                   "cell_ext": layout.cell_ext, "kv_end": layout.kv_end,
                   "size": restore_size},
        "codec": (dict(vec.describe(), name=codec) if vec is not None else
                  {"name": CODEC_NONE, "id": CODEC_ID_NONE, "bits": 0, "dim": dim,
                   "seed": int(seed), "purpose": int(purpose), "stride": 0,
                   "rotation": "none", "scale": "none"}),
        "geometry": {"dim": dim, "n_vec_row": n_vec_row, "n_kv_head": n_vec_row,
                     "n_layer": max(b.layer for b in blocks) + 1,
                     "row_bytes": row_bytes, "row_values": per_row,
                     "n_rot_k": layout.streams[0].n_rot_k if layout.streams else 0,
                     "n_rot_v": layout.streams[0].n_rot_v if layout.streams else 0,
                     "n_stream": len(layout.streams),
                     "cells": sum(st.cells for st in layout.streams)},
        "ends": dict({"rule": ends_rule,
                      "first_n": int(first_n), "last_n": int(last_n)},
                     **({"blocks": sorted("%s:%d:%s" % (s, l, w) for s, l, w in
                                          blocks_verbatim)} if blocks_verbatim else {})),
        # a chave so' aparece quando o codec do recorrente esta' ligado: com ele desligado
        # o envelope e' byte a byte o da t2734 (rollback = o arquivo antigo continua lido)
        **({"recurrent": {"codec": recurrent, **{
            k: rec_info[k] for k in ("copies", "checkpoints", "draft", "bytes_in",
                                     "bytes_out", "draft_raw") if k in rec_info}}}
           if rec_info is not None and recurrent != RECURRENT_NONE else {}),
        # t2738: retencao de checkpoints. A chave so' aparece quando se retem: sem ela o
        # envelope e' byte a byte o de antes (rollback = o arquivo antigo continua lido).
        **({"checkpoints": {"keep": keep_checkpoints,
                             "kept": int(rec_info.get("checkpoints", 0)),
                             "source": int(rec_info.get("checkpoints_source", 0)),
                             "dropped": int(rec_info.get("checkpoints_dropped", 0)),
                             "dropped_bytes": dropped,
                             "pos_max": int(rec_info.get("checkpoint_pos_max", -1)),
                             "restore_size": restore_size}} if trim else {}),
        "segments": segments,
    }
    raw_header = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    header_len = len(raw_header)
    digest_src = hashlib.sha256()
    digest_payload = hashlib.sha256()
    coded_vectors = 0
    total_vectors = 0
    payload_bytes = 0
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        fout.write(_HDR.pack(MAGIC, VERSION, ID_BY_CODEC[codec],
                             FLAG_ENDS_BY_POSITION
                             if (codec != CODEC_NONE and by_position) else 0, header_len))
        fout.write(raw_header)

        def emit(data: bytes) -> None:
            nonlocal payload_bytes
            fout.write(data)
            digest_payload.update(data)
            payload_bytes += len(data)

        for seg in segments:
            if seg["kind"] == "lit":
                # bytes reescritos pelo codec (o `count` do apendice `SCKP`): nao vem da
                # origem, mas **fazem parte** do estado reconstruido (entram no digest).
                data = bytes.fromhex(seg["data"])
                digest_src.update(data)
                emit(data)
                continue
            if seg["kind"] in ("raw", "f32"):
                fin.seek(seg["off"])
                left = int(seg["len"])
                while left:
                    data = fin.read(min(left, 1 << 22))
                    if not data:
                        raise CodecRefused("origem truncada no segmento %s" % seg["kind"])
                    digest_src.update(data)
                    emit(data if seg["kind"] == "raw" else _f32_to_bf16(data))
                    left -= len(data)
                continue
            fin.seek(seg["off"])
            row_size = int(seg["row"])
            rows = int(seg["rows"])
            pending = bytearray()
            pending_rows = 0

            def flush() -> None:
                nonlocal coded_vectors, total_vectors, pending_rows
                if not pending_rows:
                    return
                emit(vec.encode_rows(bytes(pending), row_size))
                coded_vectors += pending_rows * n_vec_row
                total_vectors += pending_rows * n_vec_row
                pending.clear()
                pending_rows = 0

            for chunk_start in range(0, rows, _CHUNK_ROWS):
                take_rows = min(_CHUNK_ROWS, rows - chunk_start)
                buf = fin.read(take_rows * row_size)
                if len(buf) != take_rows * row_size:
                    raise CodecRefused("origem truncada na linha %d" % chunk_start)
                digest_src.update(buf)
                for i in range(take_rows):
                    row = chunk_start + i
                    if _is_verbatim(seg["verbatim"], row):
                        flush()
                        emit(buf[i * row_size:(i + 1) * row_size])
                    else:
                        pending += buf[i * row_size:(i + 1) * row_size]
                        pending_rows += 1
                flush()
        payload_digest = digest_payload.digest()
        source_digest = digest_src.digest()
        fout.write(payload_digest + source_digest)
    out_size = _HDR.size + header_len + payload_bytes + 2 * _DIGEST
    return {"codec": codec, "bits": bits, "dim": dim, "seed": int(seed),
            "purpose": int(purpose), "first_n": int(first_n), "last_n": int(last_n),
            "recurrent": recurrent,
            # t2759: `raw` = envelope cru (codec id 0, linhas verbatim)
            "raw": codec == CODEC_NONE,
            "recurrent_bytes_in": int((rec_info or {}).get("bytes_in", 0)),
            "recurrent_bytes_out": int((rec_info or {}).get("bytes_out", 0)),
            "recurrent_copies": len((rec_info or {}).get("copies", [])),
            "checkpoints": int((rec_info or {}).get("checkpoints", 0)),
            "checkpoints_source": int((rec_info or {}).get("checkpoints_source", 0)),
            "checkpoints_dropped": int((rec_info or {}).get("checkpoints_dropped", 0)),
            "checkpoint_bytes_dropped": dropped,
            "keep_checkpoints": keep_checkpoints,
            "draft_bytes": int((rec_info or {}).get("draft_raw", 0)),
            "ends_rule": ends_rule,
            "verbatim_blocks": len(blocks_verbatim),
            "src_size": restore_size, "dst_size": out_size,
            "layout_size": int(layout.size), "restore_size": restore_size,
            "src_sha256": source_digest.hex(),
            "coded_vectors": coded_vectors, "vectors": total_vectors,
            # `verbatim_rows` e' POR STREAM (contrato do t2734: multiplica pelo numero de
            # blocos); `verbatim_rows_total` e' o que de fato atravessa cru no arquivo.
            "verbatim_rows": int(verbatim_stream),
            "verbatim_rows_total": int(verbatim_total),
            "ratio": round(layout.size / out_size, 4) if out_size else 0.0,
            "layout_hash": layout.layout_hash, "n_layer": header["geometry"]["n_layer"],
            "envelope_version": VERSION, "envelope_magic": MAGIC.decode()}


# ------------------------------------------------------------------ decode
def decode_file(src, dst, *, expect_codec: str | None = None, verify: bool = True) -> dict:
    """Materializa o estado v4 de `src` (envelope) em `dst`.

    Recusa **antes do payload** se o codec/tag nao for o esperado. Com `verify=True`, confere o
    `sha256` do payload contra o trailer e o `sha256` do arquivo reconstruido contra o da
    origem — divergencia nunca vira restore silencioso (regra do cofre).
    """
    header, codec, _flags, payload_off = _read_header(src)
    if expect_codec is not None and codec != expect_codec:
        raise CodecRefused("envelope com codec %r onde se esperava %r" % (codec, expect_codec))
    bits = CODEC_BITS.get(codec)
    if bits is None and codec != CODEC_NONE:
        raise CodecRefused("codec %r nao pode ser decodificado por este leitor" % codec)
    cdc = header.get("codec", {})
    dim = int(cdc.get("dim", 0))
    vec = None
    if codec != CODEC_NONE:
        try:
            vec = VectorCodec(dim, bits, seed=int(cdc.get("seed", 0)),
                              purpose=int(cdc.get("purpose", 0)))
        except TurboQuantError as exc:
            raise CodecRefused("codec do envelope nao reconstruivel: %s" % exc) from None
    segments = header.get("segments") or []
    if not segments:
        raise CodecRefused("envelope sem segmentos")
    source = header.get("source", {})
    src_size = int(source.get("size", -1))
    if src_size < 0:
        raise CodecRefused("envelope sem tamanho de origem")
    end = Path(src).stat().st_size
    expected_payload = expected_source = None
    if verify:
        with open(src, "rb") as fh:
            fh.seek(end - 2 * _DIGEST)
            trailer = fh.read(2 * _DIGEST)
        if len(trailer) != 2 * _DIGEST:
            raise CodecRefused("trailer truncado")
        expected_payload, expected_source = trailer[:_DIGEST], trailer[_DIGEST:]
    left = end - payload_off - 2 * _DIGEST
    digest_payload = hashlib.sha256()
    digest_out = hashlib.sha256()
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        fin.seek(payload_off)

        def take(n: int) -> bytes:
            nonlocal left
            if n > left:
                raise CodecRefused("payload curto: pedido %d, restam %d" % (n, left))
            data = fin.read(n)
            if len(data) != n:
                raise CodecRefused("payload truncado (faltam %d B)" % (n - len(data)))
            left -= n
            digest_payload.update(data)
            return data

        for seg in segments:
            if seg["kind"] == "lit":
                esperado = bytes.fromhex(seg["data"])
                data = take(len(esperado))
                if data != esperado:
                    raise CodecRefused("segmento `lit` diverge do cabecalho")
                digest_out.update(data)
                fout.write(data)
                continue
            if seg["kind"] == "raw":
                todo = int(seg["len"])
                while todo:
                    data = take(min(todo, 1 << 22))
                    digest_out.update(data)
                    fout.write(data)
                    todo -= len(data)
                continue
            if seg["kind"] == "f32":
                todo = int(seg["len"]) // 2
                while todo:
                    data = take(min(todo, 1 << 22))
                    rebuilt = _bf16_to_f32(data)
                    digest_out.update(rebuilt)
                    fout.write(rebuilt)
                    todo -= len(data)
                continue
            if seg["kind"] == "rows" and vec is None:
                # defensivo: o envelope cru nao tem linhas codadas (t2759)
                raise CodecRefused("envelope cru (codec: none) com segmento `rows`")
            row_size = int(seg["row"])
            n_vec = int(seg["n_vec"])
            stride = vec.stride
            verbatim = seg.get("verbatim") or []
            coded_buf = bytearray()
            coded_rows = 0

            def flush() -> None:
                nonlocal coded_rows
                if not coded_rows:
                    return
                rebuilt = vec.decode_rows(bytes(coded_buf), coded_rows, row_size)
                digest_out.update(rebuilt)
                fout.write(rebuilt)
                coded_buf.clear()
                coded_rows = 0

            for row in range(int(seg["rows"])):
                if _is_verbatim(verbatim, row):
                    flush()
                    data = take(row_size)
                    digest_out.update(data)
                    fout.write(data)
                    continue
                coded_buf += take(n_vec * stride)
                coded_rows += 1
                if coded_rows >= _CHUNK_ROWS:
                    flush()
            flush()
        if left:
            raise CodecRefused("payload com %d bytes sobrando" % left)
        fout.flush()
    if verify and expected_payload is not None and digest_payload.digest() != expected_payload:
        raise CodecRefused("sha256 do payload diverge do trailer")
    out_size = Path(dst).stat().st_size
    if out_size != src_size:
        raise CodecRefused("estado reconstruido com %d B; a origem tinha %d"
                           % (out_size, src_size))
    out_sha = digest_out.hexdigest()
    # o codec e' **lossy** no miolo: o sha da origem nunca e' invariante de leitura (ele serve
    # ao `manifest.json`/ledger e a detectar troca de geracao). O invariante duro e' o digest
    # do payload (feito acima) e o tamanho do estado reconstruido.
    return {"codec": codec, "bytes": out_size, "segments": len(segments),
            "src_sha256": expected_source.hex() if expected_source else "",
            "out_sha256": out_sha,
            "same_bytes": bool(source.get("sha256")) and out_sha == source.get("sha256")}


def main(argv=None) -> int:
    """`python -m pool_proxy.coldcodec {probe|encode|decode|trim} ...` — bancada do codec."""
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print("uso: {probe <envelope> | encode <src> <dst> [codec] | decode <src> <dst> | "
              "trim <src> <dst> [all|last]}", file=sys.stderr)
        return 2
    cmd = argv[0]
    try:
        if cmd == "probe" and len(argv) == 2:
            print(json.dumps(probe(argv[1]).describe(), indent=2, sort_keys=True))
            return 0
        if cmd == "encode" and len(argv) in (3, 4):
            codec = argv[3] if len(argv) == 4 else "tq4"
            print(json.dumps(encode_file(argv[1], argv[2], codec=codec), indent=2,
                             sort_keys=True))
            return 0
        if cmd == "decode" and len(argv) == 3:
            print(json.dumps(decode_file(argv[1], argv[2]), indent=2, sort_keys=True))
            return 0
        if cmd == "trim" and len(argv) in (3, 4):
            keep = argv[3] if len(argv) == 4 else CKPT_KEEP_LAST
            print(json.dumps(trim_checkpoints(argv[1], argv[2], keep=keep), indent=2,
                             sort_keys=True))
            return 0
    except (CodecRefused, blobv4.BlobError) as exc:
        print("recusado: %s" % exc, file=sys.stderr)
        return 1
    print("argumentos invalidos", file=sys.stderr)
    return 2


if __name__ == "__main__":                      # pragma: no cover
    raise SystemExit(main())
