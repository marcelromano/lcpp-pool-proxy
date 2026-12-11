"""t2734 (P2 da auditoria TRT-LLM) — TurboQuant em Python puro: rotacao de Haar + Lloyd-Max.

Port de `tensorrt_llm/_torch/kv_cache_compression/quantization_for_cold_page/turboquant_math.py`
(Apache-2.0, commit `2846327dc`, sha256 `f824d878...709`; copia versionada em
`work/t2734/codec/ref/turboquant_math.py`). A matematica e' a do artigo TurboQuant
(arXiv 2504.19874): cada vetor unitario e' girado por uma matriz ortogonal de Haar e, depois do
giro, **toda** coordenada segue a mesma densidade conhecida `(1-u^2)^((n-3)/2)`, qualquer que
fosse a entrada. Isso mata o outlier de canal sem calibracao e sem olhar para os dados: cada
coordenada e' quantizada com o codebook de Lloyd-Max daquela densidade, e o vetor inteiro leva
**uma** escala BF16.

Tres piezas, cada uma com o seu teste:

* `haar_rotation(dim, seed, purpose)` — ortogonal, deterministica por `(seed, dim, purpose)`;
* `codebook(dim, bits)` — tabela congelada (`turboquant_tables.py`), gerada pelo mesmo algoritmo
  do original e conferida contra ele (`work/t2734/codec/ref/reference.json`);
* `VectorCodec` — `encode`/`decode` por vetor, mais os caminhos em lote.

**Desvio declarado em relacao ao original:** o gerador pseudoaleatorio. O original usa
`torch.Generator` (mt19937 do CPU) para a matriz gaussiana; aqui e' SplitMix64 + Box-Muller em
float64, sem estado global e sem dependencia. O requisito do brief e' *determinismo entre
processos do pool-proxy* (dois processos gravam os mesmos bytes frios), nao identidade byte a
byte com o torch — a matriz de Haar e' uma entre infinitas. O que o teste de referencia cobra
e' a **distribuicao** (ortogonalidade, `det = +-1`) e o **NMSE** nos vetores reais, comparado
com o do original (`tests/test_t2734_turboquant.py`, `work/t2734/relatorio.md` §2).

Sem dependencia: o modulo roda no venv do repo (so' stdlib). Quando `numpy` existe — no
container de medicao, nunca no pool-proxy de producao — `encode_many`/`decode_many` usam o
caminho vetorizado; os dois caminhos devolvem os mesmos codigos (teste
`test_t2734_turboquant.py::test_numpy_e_python_concordam`).
"""
from __future__ import annotations

import bisect
import math
import struct
from functools import lru_cache

from .turboquant_tables import CODEBOOKS, FROZEN_DIMS

try:                                                    # pragma: no cover - ambiente
    import numpy as _np                                  # type: ignore
except Exception:                                        # noqa: BLE001 - opcional de proposito
    _np = None


def _native_kernel():
    """Driver do kernel nativo (C), ou None quando nao ha biblioteca compilada."""
    from . import tqkern_native
    try:
        return tqkern_native.kernel()
    except tqkern_native.KernelUnavailable:
        return None


def _q8_0_decode_row(row):
    from .coldcodec import q8_0_decode_row
    return q8_0_decode_row(row)

#: Finalidades de rotacao (o original so' define uma; o campo existe para o envelope).
PURPOSE_ROTATION = 0
#: Bits por coordenada que este codec sabe gravar (2 = "TurboQuant-2", etc.).
SUPPORTED_BITS = (2, 3, 4, 5)
#: `dim` (head_dim) para os quais ha' codebook congelado.
DIMS = FROZEN_DIMS

_MASK64 = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15
_MIX_DIM = 0xBF58476D1CE4E5B9
_MIX_PURPOSE = 0x94D049BB133111EB


class TurboQuantError(Exception):
    """Pedido que o codec nao atende (dim sem codebook, bits invalido, buffer curto)."""


# ------------------------------------------------------------------ BF16
def bf16_bits(value: float) -> int:
    """Arredonda `value` para BF16 (round-to-nearest-even) e devolve os 16 bits."""
    raw = struct.unpack("<I", struct.pack("<f", float(value)))[0]
    if (raw & 0x7F800000) == 0x7F800000:                 # inf/nan: passa como esta'
        return (raw >> 16) & 0xFFFF
    lsb = (raw >> 16) & 1
    return ((raw + 0x7FFF + lsb) >> 16) & 0xFFFF


def bf16_value(bits: int) -> float:
    """Os 16 bits de volta para float (double exato: BF16 e' um float32 truncado)."""
    raw = (int(bits) & 0xFFFF) << 16
    return struct.unpack("<f", struct.pack("<I", raw))[0]


def bf16_round(value: float) -> float:
    return bf16_value(bf16_bits(value))


# ------------------------------------------------------------------ PRNG determinista
def _mix(seed: int, dim: int, purpose: int) -> int:
    """Mistura `(seed, dim, purpose)` como o `_generator` do original (modulo 2^63)."""
    mixed = (int(seed) * _GOLDEN + int(dim) * _MIX_DIM + int(purpose) * _MIX_PURPOSE)
    return mixed % (1 << 63)


def _splitmix64(state: int):
    """Gerador SplitMix64: 64 bits, periodo 2^64, sem estado global."""
    while True:
        state = (state + _GOLDEN) & _MASK64
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
        yield z ^ (z >> 31)


def _uniform(gen) -> float:
    """Uniforme em (0, 1) com 53 bits de mantissa (nunca 0, para o `log` do Box-Muller)."""
    return ((next(gen) >> 11) + 0.5) / float(1 << 53)


def _gaussian_matrix(dim: int, seed: int, purpose: int) -> list:
    """Matriz `dim x dim` de normais padrao, deterministica por `(seed, dim, purpose)`."""
    gen = _splitmix64(_mix(seed, dim, purpose) ^ _GOLDEN)
    rows = []
    for _ in range(dim):
        row = []
        while len(row) < dim:
            u1 = _uniform(gen)
            u2 = _uniform(gen)
            radius = math.sqrt(-2.0 * math.log(u1))
            theta = 2.0 * math.pi * u2
            row.append(radius * math.cos(theta))
            if len(row) < dim:
                row.append(radius * math.sin(theta))
        rows.append(row)
    return rows


# ------------------------------------------------------------------ QR / Haar
def _qr_householder(a: list) -> tuple:
    """QR por Householder em float64: devolve `(q, diag_r)`.

    `q` sai como lista de **colunas** (cada uma `dim` floats); `diag_r` e' a diagonal de R,
    que carrega o sinal usado pela correcao que torna Q exatamente Haar.
    """
    n = len(a)
    r = [list(map(float, row)) for row in a]
    q = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for k in range(n):
        norm = 0.0
        for i in range(k, n):
            norm += r[i][k] * r[i][k]
        norm = math.sqrt(norm)
        if norm == 0.0:
            continue
        alpha = -norm if r[k][k] >= 0 else norm
        v = [0.0] * n
        v[k] = r[k][k] - alpha
        for i in range(k + 1, n):
            v[i] = r[i][k]
        vnorm = 0.0
        for i in range(k, n):
            vnorm += v[i] * v[i]
        if vnorm == 0.0:
            continue
        beta = 2.0 / vnorm
        # R <- H R, Q <- Q H  (H = I - beta v v^T)
        for j in range(k, n):
            dot = 0.0
            for i in range(k, n):
                dot += v[i] * r[i][j]
            if dot:
                f = beta * dot
                for i in range(k, n):
                    r[i][j] -= f * v[i]
        for j in range(n):
            dot = 0.0
            for i in range(k, n):
                dot += q[j][i] * v[i]
            if dot:
                f = beta * dot
                for i in range(k, n):
                    q[j][i] -= f * v[i]
    cols = [[q[i][j] for i in range(n)] for j in range(n)]
    return cols, [r[i][i] for i in range(n)]


@lru_cache(maxsize=None)
def haar_rotation(dim: int, seed: int = 0, purpose: int = PURPOSE_ROTATION) -> tuple:
    """Matriz ortogonal de Haar `dim x dim` em float64, deterministica por `(seed,dim,purpose)`.

    Gira **colunas** de Q pelo sinal da diagonal de R (o passo que faz Q ser Haar, igual ao do
    original). Devolve tupla de tuplas para o `lru_cache` nao entregar objeto mutavel.
    """
    if dim < 4:
        raise TurboQuantError("dim=%d: rotacao de Haar exige dim >= 4" % dim)
    gaussian = _gaussian_matrix(dim, seed, purpose)
    cols, diag = _qr_householder(gaussian)
    out = []
    for j in range(dim):
        sign = -1.0 if diag[j] < 0 else 1.0
        out.append(tuple(sign * x for x in cols[j]))
    return tuple(out)


def rotate(vec, rot) -> list:
    """`rot @ vec` (colunas de `rot` como lista de tuplas)."""
    n = len(vec)
    return [sum(rot[j][i] * vec[i] for i in range(n)) for j in range(n)]


def unrotate(vec, rot) -> list:
    """`rot.T @ vec` — o inverso exato, porque `rot` e' ortogonal."""
    n = len(vec)
    return [sum(rot[j][i] * vec[j] for j in range(n)) for i in range(n)]


# ------------------------------------------------------------------ codebook
@lru_cache(maxsize=None)
def codebook(dim: int, bits: int) -> tuple:
    """`(centroides, limiares)` de Lloyd-Max simetrico para `dim` e `bits` (congelado)."""
    try:
        return CODEBOOKS[(int(dim), int(bits))]
    except KeyError:
        raise TurboQuantError(
            "codebook congelado nao existe para dim=%d bits=%d (dims: %s; bits: %s); gere com "
            "work/t2734/tools/gen_tq_artifacts.py" % (dim, bits, DIMS, SUPPORTED_BITS)) from None


def quantize_index(centroids: tuple, thresholds: tuple, value: float) -> int:
    """Indice do centroide mais proximo (a tabela e' simetrica e ordenada)."""
    return bisect.bisect_right(thresholds, value)


# ------------------------------------------------------------------ codec por vetor
class VectorCodec:
    """Codifica um vetor de `dim` floats em `2 + ceil(dim*bits/8)` bytes.

    Formato por vetor: `u16` com a escala BF16 (a norma do vetor) seguida pelos indices
    empacotados, `bits` por coordenada, em ordem crescente do indice. Vetor nulo grava
    escala 0 e indices 0 (decodifica em zeros, sem caso especial na leitura).
    """

    __slots__ = ("dim", "bits", "seed", "purpose", "_rot", "_cent", "_thr", "_bytes", "_sqrt",
                 "_kern", "_native_tables")

    def __init__(self, dim: int, bits: int, seed: int = 0,
                 purpose: int = PURPOSE_ROTATION) -> None:
        if bits not in SUPPORTED_BITS:
            raise TurboQuantError("bits=%r fora de %s" % (bits, SUPPORTED_BITS))
        self.dim = int(dim)
        self.bits = int(bits)
        self.seed = int(seed)
        self.purpose = int(purpose)
        self._cent, self._thr = codebook(self.dim, self.bits)
        self._rot = haar_rotation(self.dim, self.seed, self.purpose)
        self._bytes = (self.dim * self.bits + 7) // 8
        self._sqrt = math.sqrt(self.dim)
        self._kern = None
        self._native_tables = None

    # -- kernel vetorizado (t2735) --------------------------------------
    def kernel(self):
        """Kernel numpy com as tabelas deste codec, ou None sem numpy.

        O kernel nao tem qualidade propria: usa a **mesma** rotacao e o **mesmo** codebook
        congelado, e grava os mesmos bytes do caminho puro. Ele existe so' pela velocidade
        (t2735: 8,2 -> >= 100 MB/s de linhas, ver `pool_proxy/tqfast.py`).
        """
        if _np is None:
            return None
        if self._kern is None:
            from .tqfast import Kernel                     # import tardio: numpy opcional
            self._kern = Kernel(self._rot, self._thr, self._cent, self.bits)
        return self._kern

    @property
    def fast(self) -> bool:
        """True quando o caminho em lote (numpy) pode ser usado neste `(dim, bits)`."""
        kern = self.kernel()
        return kern is not None and kern.packable

    # -- tamanho ------------------------------------------------------
    @property
    def stride(self) -> int:
        """Bytes por vetor codificado (escala + codigos)."""
        return 2 + self._bytes

    def describe(self) -> dict:
        return {"dim": self.dim, "bits": self.bits, "seed": self.seed,
                "purpose": self.purpose, "stride": self.stride,
                "rotation": "haar-splitmix64-householder", "scale": "bf16-norm"}

    # -- nucleo -------------------------------------------------------
    def _encode_indices(self, values) -> list:
        norm = math.sqrt(sum(float(v) * float(v) for v in values))
        if norm == 0.0:
            return [0] * self.dim, 0.0
        inv = self._sqrt / norm
        rotated = rotate([float(v) * inv for v in values], self._rot)
        return [quantize_index(self._cent, self._thr, x) for x in rotated], norm

    def _pack(self, indices) -> bytes:
        acc = 0
        nbits = 0
        out = bytearray()
        mask = (1 << self.bits) - 1
        for idx in indices:
            acc |= (idx & mask) << nbits
            nbits += self.bits
            while nbits >= 8:
                out.append(acc & 0xFF)
                acc >>= 8
                nbits -= 8
        if nbits:
            out.append(acc & 0xFF)
        return bytes(out)

    def _unpack(self, buf, start: int = 0) -> list:
        acc = 0
        nbits = 0
        pos = start
        mask = (1 << self.bits) - 1
        out = []
        for _ in range(self.dim):
            while nbits < self.bits:
                acc |= buf[pos] << nbits
                pos += 1
                nbits += 8
            out.append(acc & mask)
            acc >>= self.bits
            nbits -= self.bits
        return out

    def encode(self, values) -> bytes:
        if len(values) != self.dim:
            raise TurboQuantError("vetor de %d valores; esperado %d" % (len(values), self.dim))
        indices, norm = self._encode_indices(values)
        return struct.pack("<H", bf16_bits(norm)) + self._pack(indices)

    def decode(self, buf, offset: int = 0) -> list:
        if len(buf) - offset < self.stride:
            raise TurboQuantError("buffer curto: %d B em offset %d; vetor pede %d"
                                  % (len(buf), offset, self.stride))
        scale = bf16_value(struct.unpack_from("<H", buf, offset)[0])
        indices = self._unpack(buf, offset + 2)
        if scale == 0.0:
            return [0.0] * self.dim
        recon = unrotate([self._cent[i] for i in indices], self._rot)
        factor = scale / self._sqrt
        return [x * factor for x in recon]

    # -- lote (numpy quando existe) ------------------------------------
    def encode_matrix(self, mat):
        """`(n, dim)` -> bytes concatenados; usa o kernel vetorizado quando possivel."""
        if _np is None or not self.fast:
            return b"".join(self.encode(v) for v in mat)
        array = _np.asarray(mat)
        if array.ndim != 2 or array.shape[1] != self.dim:
            raise TurboQuantError("lote com forma %r; esperado (n, %d)"
                                  % (array.shape, self.dim))
        return self.kernel().encode(array)

    def decode_matrix(self, buf, count: int):
        """Bytes do codec -> `(count, dim)` float64 (ou lista de listas sem numpy)."""
        if _np is None or not self.fast:
            return [self.decode(buf, i * self.stride) for i in range(count)]
        return self.kernel().decode(buf, count)

    def encode_many(self, vectors) -> bytes:
        """Codifica uma lista de vetores e concatena (mesmos bytes do `encode` um a um)."""
        if _np is None or len(vectors) < 2:
            return b"".join(self.encode(v) for v in vectors)
        mat = _np.asarray(vectors, dtype=_np.float64)
        if mat.ndim != 2 or mat.shape[1] != self.dim:
            raise TurboQuantError("lote com forma %r; esperado (n, %d)" % (mat.shape, self.dim))
        if not self.fast:
            return b"".join(self.encode(v) for v in mat)
        return self.kernel().encode(mat)

    def decode_many(self, buf, count: int) -> list:
        """Decodifica `count` vetores consecutivos de `buf` (escala + codigos)."""
        if _np is None or count < 1 or not self.fast:
            return [self.decode(buf, i * self.stride) for i in range(count)]
        return self.kernel().decode(buf, count).tolist()

    # -- linhas q8_0 (o caminho do arquivo frio) -------------------------
    def encode_rows(self, buf, row_bytes: int, *, threads: int | None = None) -> bytes:
        """Linhas q8_0 de `buf` -> bytes do codec (n_vec_row vetores por linha).

        Prefere o kernel nativo (C): alem de ~1 ordem de grandeza acima do numpy, ele
        dispensa numpy no pool-proxy. O resultado e' **o mesmo** dos outros caminhos.
        """
        n_rows = len(buf) // row_bytes
        if n_rows < 1:
            return b""
        native = _native_kernel()
        if native is not None:
            return native.encode_rows(self, buf, row_bytes, threads=threads)
        if _np is None or not self.fast:
            n_vec_row = (row_bytes // 34) * 32 // self.dim
            return b"".join(self.encode(_q8_0_decode_row(buf[r * row_bytes:(r + 1) * row_bytes])[v * self.dim:(v + 1) * self.dim])
                            for r in range(n_rows) for v in range(n_vec_row))
        from .coldcodec import rows_decode
        mat = _np.asarray(rows_decode(buf, row_bytes)).reshape(-1, self.dim)
        return self.kernel().encode(mat)

    def decode_rows(self, buf, n_rows: int, row_bytes: int, *,
                    threads: int | None = None) -> bytes:
        """Bytes do codec -> `n_rows` linhas q8_0 requantizadas (o inverso de `encode_rows`)."""
        if n_rows < 1:
            return b""
        native = _native_kernel()
        if native is not None:
            return native.decode_rows(self, buf, n_rows, row_bytes, threads=threads)
        n_vec_row = (row_bytes // 34) * 32 // self.dim
        count = n_rows * n_vec_row
        if _np is None or not self.fast:
            from .coldcodec import q8_0_encode_row
            out = bytearray()
            for r in range(n_rows):
                row = []
                for v in range(n_vec_row):
                    row.extend(self.decode(buf, (r * n_vec_row + v) * self.stride))
                out += q8_0_encode_row(row)
            return bytes(out)
        from .coldcodec import rows_encode
        mat = self.kernel().decode(buf, count)
        return rows_encode(mat.reshape(n_rows, n_vec_row * self.dim))
