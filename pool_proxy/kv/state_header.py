"""t2597 — identidade do layout de um blob v4 lida do PROPRIO cabecalho.

O metadado que o pool grava junto do blob (`state_layout`) prova o layout de quem salvou;
quando ele falta (linhas antigas, blob de uma build anterior ao discriminante, copia que
so' o cabecalho conhece) a unica prova restante sao os primeiros bytes do arquivo. O
fork F-512 (t2595) define:

* v4 legado  -> palavras ``[0x67677371, 4, n_token_words, ...]`` — **sem** discriminante;
* v4 replay  -> palavras ``[0x67677372, 4, hash_hi, hash_lo, n_token_words, ...]``, com o
  hash FNV-1a 64 do descritor de layout nas palavras 3 e 4 (o mesmo que o engine publica
  como ``state_layout`` = ``ss-<16 hex>``);
* v5         -> mesmo envelope com identificador a partir da palavra 3 (o `version` do
  cabecalho, nao o magic, e' o que o identifica).

Este modulo **so' le** (`open`+`read`) e nunca levanta: arquivo ausente, curto ou de formato
desconhecido vira ``kind="unknown"`` — proveniencia que o pool nao pode provar, e que a
comparacao simetrica trata como cold miss (`state_contract.compare_layout`).

Regra de manutencao: qualquer mudanca de envelope em `state_seq_write_data`
(`src/llama-context.cpp`) tem de aparecer aqui **antes** de o pool voltar a confiar em
blobs sem metadado.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: v4 legado: sem discriminante de layout (lado "sem tag" da comparacao)
MAGIC_LEGACY = 0x67677371
#: v4 replay (F-512/t2595): identificador do layout nas palavras 3/4
MAGIC_REPLAY = 0x67677372
#: os dois unicos magics do estado de sequencia ('ggsq'/'ggsr', `LLAMA_STATE_SEQ_MAGIC*`);
#: a versao do container e' a palavra seguinte, nao o magic. Qualquer outro valor e'
#: "nao e' um blob de estado" -- e o que impede lixo (`b"xxxx"`) de parecer cabecalho.
MAGICS = (MAGIC_LEGACY, MAGIC_REPLAY)

#: tipo de identidade (mesmo vocabulario de `pool_proxy.state_contract`)
TAG = "tag"
LEGACY = "legacy"
UNKNOWN = "unknown"

#: bytes necessarios para decidir entre legado e replay (magic+version+hash)
HEAD_BYTES = 16


@dataclass(frozen=True)
class BlobHeader:
    """Retrato do cabecalho: o que da' para provar sobre os bytes do blob."""
    kind: str = UNKNOWN
    layout: str = ""
    magic: int = 0
    version: int = 0

    @property
    def known(self) -> bool:
        return self.kind != UNKNOWN

    def as_dict(self) -> dict:
        return {"kind": self.kind, "layout": self.layout,
                "magic": f"{self.magic:#010x}", "version": int(self.version)}


def _layout_id(hi: int, lo: int) -> str:
    """``ss-<16 hex>`` das duas palavras (a mesma string que o engine anuncia)."""
    if not hi and not lo:
        return ""
    return "ss-%08x%08x" % (hi & 0xFFFFFFFF, lo & 0xFFFFFFFF)


def parse(head: bytes) -> BlobHeader:
    """Classifica os primeiros bytes do blob. Nunca levanta."""
    if len(head) < 8:
        return BlobHeader()
    try:
        magic, version = struct.unpack_from("<II", head, 0)
    except struct.error:                     # pragma: no cover - `len` ja' garante 8
        return BlobHeader()
    if magic not in MAGICS or version < 4:
        return BlobHeader(UNKNOWN, "", magic, version)
    if version == 4 and magic == MAGIC_LEGACY:
        return BlobHeader(LEGACY, "", magic, version)
    # v4 replay e v5 carregam o identificador nas palavras 3/4.
    if len(head) >= HEAD_BYTES:
        hi, lo = struct.unpack_from("<II", head, 8)
        layout = _layout_id(hi, lo)
        if not layout:
            # magic de replay com hash zero nao identifica geometria nenhuma: provar
            # igualdade com um engine que publica id seria chute.
            return BlobHeader(UNKNOWN, "", magic, version)
        return BlobHeader(TAG, layout, magic, version)
    return BlobHeader(UNKNOWN, "", magic, version)   # cabecalho truncado


def probe(path: Any) -> BlobHeader:
    """Cabecalho do arquivo do blob (``BlobHeader()`` = proveniencia desconhecida).

    Qualquer falha de I/O vira ``unknown``: o chamador decide (cold miss), nunca uma
    restore de bytes que ninguem provou.
    """
    if path is None:
        return BlobHeader()
    try:
        with Path(path).open("rb") as f:
            head = f.read(HEAD_BYTES)
    except OSError:
        return BlobHeader()
    return parse(head)
