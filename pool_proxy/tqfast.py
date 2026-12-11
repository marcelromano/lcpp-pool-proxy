"""t2735 (P2b do codec do frio) -- kernel vetorizado (numpy) do TurboQuant.

O codec da t2734 funciona e e' deterministico, mas roda a 8,2 MB/s de linhas: o brief da
t2735 cobra **>= 100 MB/s** para o encode caber no `write_through` do tier frio (3,3 GiB
em ~35 s, contra 7 min hoje). Este modulo e' o kernel que faz essa conta fechar, sem
mudar um byte do formato:

* **mesma matematica, mesma ordem de operacoes do caminho puro** (`turboquant.py`):
  norma -> escala `sqrt(dim)/norm` -> `@ rot.T` -> `searchsorted` nos limiares ->
  empacotamento; o caminho puro continua sendo a referencia e o fallback (pool-proxy sem
  numpy). Os dois gravam os **mesmos bytes** (teste `test_t2735_kernel.py`; a comparacao
  com a bancada de 40 000 vetores reais esta no `work/t2735/relatorio.md`);
* **empacotamento por grupo de 8 codigos** em vez de expansao de bits: 8 codigos de `b`
  bits formam `b` bytes, que e' exatamente o fluxo little-endian continuo do `_pack` do
  caminho puro (por isso os bytes batem);
* **tudo em lote**: uma passada de `searchsorted` sobre `(n, dim)` em vez de um
  `bisect` por coordenada, e uma `matmul` para o lote inteiro em vez de um produto
  escalar por vetor;
* **lotes independentes** (`CHUNK_VECTORS`) para a memoria ficar limitada e caber no
  cache; como cada lote e' funcionalmente independente, o resultado e' identico com
  qualquer numero de threads -- o paralelismo (opcional) nao muda o byte gravado.

Sem numpy este modulo nao e' importado (o codec cai no caminho puro).
"""
from __future__ import annotations

import numpy as np

#: Vetores por lote no encode/decode (memoria ~ dim*8 B por vetor; 32k x 128 x 8 = 32 MB).
CHUNK_VECTORS = 32768
#: Acima disto o `searchsorted` por lote fica menor que o custo de refazer os arrays.
MIN_CHUNK = 4096


def _bf16_bits(norms: np.ndarray) -> np.ndarray:
    """Norma (float64) -> bits BF16 (`<u2`), round-to-nearest-even, igual ao `bf16_bits`."""
    f32 = norms.astype(np.float32)
    raw = f32.view(np.uint32)
    lsb = (raw >> np.uint32(16)) & np.uint32(1)
    rounded = (raw + np.uint32(0x7FFF) + lsb) >> np.uint32(16)
    # inf/nan passam como estao (mesma regra do caminho puro)
    special = (raw & np.uint32(0x7F800000)) == np.uint32(0x7F800000)
    if special.any():
        rounded = np.where(special, raw >> np.uint32(16), rounded)
    return rounded.astype(np.uint16)


def _bf16_to_f64(bits: np.ndarray) -> np.ndarray:
    """Bits BF16 (`<u2`) -> float64."""
    raw = bits.astype(np.uint32) << np.uint32(16)
    return raw.view(np.float32).astype(np.float64)


class Kernel:
    """Kernel de um `(dim, bits, rotacao, codebook)`.

    Os arrays de tabela vem do `VectorCodec` (mesma rotacao e mesmo codebook
    congelado), entao o kernel nao tem parametro de qualidade proprio.
    """

    __slots__ = ("dim", "bits", "mask", "group_bytes", "groups", "stride",
                 "_rot", "_thr", "_cent", "_sqrt", "_weights", "_acc_dtype",
                 "_shifts")

    def __init__(self, rot, thresholds, centroids, bits: int):
        if np is None:                                   # pragma: no cover - defensivo
            raise RuntimeError("kernel vetorizado sem numpy")
        self._rot = np.ascontiguousarray(np.asarray(rot, dtype=np.float64))
        self.dim = int(self._rot.shape[0])
        if self._rot.shape != (self.dim, self.dim):
            raise ValueError("rotacao nao quadrada: %r" % (self._rot.shape,))
        self.bits = int(bits)
        self._thr = np.ascontiguousarray(np.asarray(thresholds, dtype=np.float64))
        self._cent = np.ascontiguousarray(np.asarray(centroids, dtype=np.float64))
        self._sqrt = float(np.sqrt(self.dim))
        self.mask = np.uint64((1 << self.bits) - 1)
        self.groups = self.dim // 8
        self.group_bytes = self.bits                     # 8 codigos de `bits` bits = bits bytes
        self.stride = 2 + self.groups * self.group_bytes
        #: pesos do acumulador de 8 codigos (little-endian dentro do grupo)
        w = (1 << (self.bits * np.arange(8))).astype(np.uint64)
        self._weights = w
        if self.bits * 8 <= 32:                          # bits 2..4 cabem em uint32
            self._acc_dtype = np.uint32
            self._weights = w.astype(np.uint32)
        else:
            self._acc_dtype = np.uint64
        self._shifts = np.array([8 * j for j in range(self.group_bytes)], dtype=np.uint64)

    # -- geometria -----------------------------------------------------
    @property
    def packable(self) -> bool:
        """O empacotamento por grupo de 8 exige `dim` multiplo de 8."""
        return self.dim % 8 == 0 and self.dim >= 8

    # -- encode --------------------------------------------------------
    def encode(self, mat: np.ndarray) -> bytes:
        """`(n, dim)` float -> bytes concatenados (stride por vetor)."""
        n = mat.shape[0]
        scales = np.empty((n, 1), dtype=np.uint16)
        packed = np.empty((n, self.groups * self.group_bytes), dtype=np.uint8)
        step = max(MIN_CHUNK, min(CHUNK_VECTORS, n))
        for start in range(0, n, step):
            stop = min(start + step, n)
            block = np.asarray(mat[start:stop], dtype=np.float64)
            norms = np.sqrt((block * block).sum(axis=1))
            scales[start:stop, 0] = _bf16_bits(norms)
            safe = np.where(norms > 0.0, norms, 1.0)
            scaled = block * (self._sqrt / safe)[:, None]
            rotated = scaled @ self._rot.T
            codes = np.searchsorted(self._thr, rotated, side="right")
            if (norms == 0.0).any():
                codes[norms == 0.0] = 0
            packed[start:stop] = self._pack(codes)
        out = np.empty((n, self.stride), dtype=np.uint8)
        out[:, :2] = scales.view(np.uint8).reshape(n, 2)
        out[:, 2:] = packed
        return out.tobytes()

    def _pack(self, codes: np.ndarray) -> np.ndarray:
        n = codes.shape[0]
        acc = codes.reshape(n, self.groups, 8).astype(self._acc_dtype)
        acc = (acc * self._weights).sum(axis=2, dtype=self._acc_dtype)
        out = np.empty((n, self.groups, self.group_bytes), dtype=np.uint8)
        for j in range(self.group_bytes):
            out[:, :, j] = ((acc >> np.uint64(8 * j)) & np.uint64(0xFF)).astype(np.uint8)
        return out.reshape(n, self.groups * self.group_bytes)

    # -- decode --------------------------------------------------------
    def decode(self, buf, count: int) -> np.ndarray:
        """Bytes do codec -> `(count, dim)` float64 (o inverso de `encode`)."""
        raw = np.frombuffer(buf, dtype=np.uint8, count=count * self.stride)
        raw = raw.reshape(count, self.stride)
        out = np.empty((count, self.dim), dtype=np.float64)
        step = max(MIN_CHUNK, min(CHUNK_VECTORS, count))
        for start in range(0, count, step):
            stop = min(start + step, count)
            block = raw[start:stop]
            scale = _bf16_to_f64(block[:, :2].copy().view(np.uint16).reshape(-1))
            codes = self._unpack(block[:, 2:])
            recon = self._cent[codes] @ self._rot
            recon *= (scale / self._sqrt)[:, None]
            if (scale == 0.0).any():
                recon[scale == 0.0] = 0.0
            out[start:stop] = recon
        return out

    def _unpack(self, packed: np.ndarray) -> np.ndarray:
        n = packed.shape[0]
        groups = packed.reshape(n, self.groups, self.group_bytes).astype(self._acc_dtype)
        acc = np.zeros((n, self.groups), dtype=self._acc_dtype)
        for j in range(self.group_bytes):
            acc |= groups[:, :, j] << (self._acc_dtype(8 * j) if self._acc_dtype is np.uint32
                                       else np.uint64(8 * j))
        out = np.empty((n, self.groups, 8), dtype=np.int64)
        for i in range(8):
            shift = self.bits * i
            out[:, :, i] = ((acc >> (self._acc_dtype(shift) if self._acc_dtype is np.uint32
                                     else np.uint64(shift))) & self._acc_dtype(self.mask)).astype(np.int64)
        return out.reshape(n, self.dim)


# ------------------------------------------------------------------ BF16 do recorrente
def f32_to_bf16(buf) -> bytes:
    """F32 -> BF16 (metade dos bytes), round-to-nearest-even, igual ao `bf16_bits`."""
    arr = np.frombuffer(buf, dtype=np.uint8)
    n = arr.size // 4
    raw = np.ascontiguousarray(arr[:n * 4]).view(np.uint32)
    lsb = (raw >> np.uint32(16)) & np.uint32(1)
    rounded = (raw + np.uint32(0x7FFF) + lsb) >> np.uint32(16)
    special = (raw & np.uint32(0x7F800000)) == np.uint32(0x7F800000)
    if special.any():
        rounded = np.where(special, raw >> np.uint32(16), rounded)
    return rounded.astype(np.uint16).tobytes()


def bf16_to_f32(buf) -> bytes:
    """BF16 -> F32 (dobra os bytes), exato: e' so' deslocar 16 bits."""
    arr = np.frombuffer(buf, dtype=np.uint8)
    n = arr.size // 2
    bits = np.ascontiguousarray(arr[:n * 2]).view(np.uint16)
    return (bits.astype(np.uint32) << np.uint32(16)).tobytes()
