"""t2735 (P2b) — carregador do kernel nativo (`tqkern.c`) via `ctypes`.

Tres caminhos, do mais rapido ao mais portavel:

1. **nativo** (`tqkern.c` compilado): ~2 ordens de grandeza acima do caminho puro; e' o que
   faz o encode de um slot de 3,3 GiB caber em ~30 s. O byte gravado e' **identico** ao do
   caminho puro (mesma aritmetica double sequencial; ver `tests/test_t2735_kernel.py`);
2. **numpy** (`tqfast.py`): sem compilador no host, ~25-55 MB/s;
3. **puro** (`turboquant.py`): ~0,1 MB/s, so' para teste/emergencia.

A biblioteca e' opcional e **nunca** e' obrigatoria: `load()` devolve None quando nao ha
arquivo compilado, e o codec cai no caminho numpy/puro. Nada e' compilado em runtime no
caminho de producao (um `gcc` surpresa dentro do pool-proxy seria pior que a lentidao) — a
compilacao e' um passo explicito de bancada/build (`build()`).
"""
from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path

#: Nome do arquivo por plataforma.
LIB_NAME = "libtqkern.so" if os.name != "nt" else "tqkern.dll"
_HERE = Path(__file__).resolve().parent
#: Lugares onde a biblioteca pode estar, em ordem.
SEARCH_DIRS = (_HERE, _HERE.parent / "lib", Path("/opt/pool-proxy/lib"))
#: Env que aponta a biblioteca explicitamente (bancada/deploy).
ENV_PATH = "POOL_PROXY_TQ_KERNEL"

_cache: dict = {"lib": None, "path": None, "tried": False}


class KernelUnavailable(RuntimeError):
    """Biblioteca nativa ausente ou incompativel (o chamador cai no caminho numpy/puro)."""


def find_library(explicit: str | None = None) -> Path | None:
    """Localiza a biblioteca nativa (env > diretorios do pacote)."""
    cand = explicit or os.environ.get(ENV_PATH) or None
    if cand:
        path = Path(cand)
        return path if path.is_file() else None
    for base in SEARCH_DIRS:
        path = base / LIB_NAME
        if path.is_file():
            return path
    return None


def build(dest: str | Path | None = None, *, source: str | Path | None = None,
          cc: str | None = None, openmp: bool = True) -> Path:
    """Compila `tqkern.c` para `dest` (passo explicito de bancada/build, nunca em runtime)."""
    src = Path(source) if source else _HERE / "tqkern.c"
    out = Path(dest) if dest else _HERE / LIB_NAME
    compiler = cc or os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc")
    if not compiler:
        raise KernelUnavailable("sem compilador C (gcc/cc) no host")
    cmd = [compiler, "-O3", "-std=c11", "-fPIC", "-shared",
           "-ffp-contract=off", "-fno-fast-math", "-Wall", "-Wextra",
           str(src), "-o", str(out)]
    if openmp:
        cmd.insert(1, "-fopenmp")
    cmd += ["-lm"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise KernelUnavailable("falha ao compilar o kernel:\n%s\n%s" % (res.stdout, res.stderr))
    return out


def load(path: str | Path | None = None, *, rebuild: bool = False):
    """Carrega (e memoiza) a biblioteca; None quando nao ha kernel nativo."""
    if _cache["tried"] and path is None and not rebuild:
        return _cache["lib"]
    _cache["tried"] = True
    lib_path = find_library(None if path is None else str(path))
    if lib_path is None:
        _cache["lib"], _cache["path"] = None, None
        return None
    try:
        lib = ctypes.CDLL(str(lib_path))
    except OSError as exc:                                  # pragma: no cover - ambiente
        raise KernelUnavailable("nao carregou %s: %s" % (lib_path, exc)) from None
    dp = ctypes.POINTER(ctypes.c_double)
    ucp = ctypes.POINTER(ctypes.c_ubyte)
    lib.tq_kernel_version.restype = ctypes.c_int
    lib.tq_kernel_version.argtypes = []
    lib.tq_encode_rows.restype = ctypes.c_int
    lib.tq_encode_rows.argtypes = [ctypes.c_int, ctypes.c_int, dp, dp, ctypes.c_int, dp,
                                   ctypes.c_longlong, ctypes.c_longlong, ucp, ucp]
    lib.tq_f32_to_bf16.restype = ctypes.c_int
    lib.tq_f32_to_bf16.argtypes = [ucp, ctypes.c_longlong, ucp]
    lib.tq_bf16_to_f32.restype = ctypes.c_int
    lib.tq_bf16_to_f32.argtypes = [ucp, ctypes.c_longlong, ucp]
    lib.tq_decode_rows.restype = ctypes.c_int
    lib.tq_decode_rows.argtypes = [ctypes.c_int, ctypes.c_int, dp, dp, ctypes.c_int, dp,
                                   ctypes.c_longlong, ctypes.c_longlong, ucp, ucp]
    if lib.tq_kernel_version() != 1:
        raise KernelUnavailable("versao de kernel inesperada em %s" % lib_path)
    _cache["lib"], _cache["path"] = lib, lib_path
    return lib


def describe() -> dict:
    """Retrato do que esta' ativo (usado por `/stats`, testes e pelo relatorio)."""
    lib = load()
    return {"native": lib is not None,
            "path": str(_cache["path"]) if _cache["path"] else "",
            "version": lib.tq_kernel_version() if lib is not None else 0,
            "search": [str(p / LIB_NAME) for p in SEARCH_DIRS],
            "env": ENV_PATH}


def main(argv=None) -> int:
    import json
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "build":
        dest = argv[1] if len(argv) > 1 else None
        print(json.dumps({"built": str(build(dest))}, indent=2))
        return 0
    print(json.dumps(describe(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":                                  # pragma: no cover
    raise SystemExit(main())


# ------------------------------------------------------------------ driver por linha
#: Linhas por bloco entregue a uma thread (memoria ~ 2 MB por bloco no encode).
ROWS_PER_BLOCK = 1024


class NativeKernel:
    """Adaptador `ctypes` do kernel nativo com o mesmo contrato do caminho numpy.

    Sem dependencia de numpy: os buffers sao `bytes`/`ctypes` (o pool-proxy de producao
    nao tem numpy — era o bloqueio do t2734). O paralelismo e' por **linha** (cada linha e'
    independente e o kernel nao guarda estado): o byte gravado nao depende do numero de
    threads, e `ctypes` libera o GIL na chamada, entao threads do Python bastam (nao
    dependemos de OpenMP no host de producao).
    """

    def __init__(self, lib, path: Path) -> None:
        self._lib = lib
        self.path = path
        self._dp = ctypes.POINTER(ctypes.c_double)
        self._ucp = ctypes.POINTER(ctypes.c_ubyte)

    def _src(self, data: bytes):
        """Ponteiro `unsigned char *` para um `bytes` (o objeto tem de viver na chamada)."""
        return ctypes.cast(ctypes.c_char_p(data), self._ucp)

    # -- tabelas ---------------------------------------------------------
    def _tables(self, codec):
        """Rotacao/limiares/centroides como buffers `double[]` (uma vez por codec)."""
        cached = getattr(codec, "_native_tables", None)
        if cached is not None and cached[0] is self._lib:
            return cached[1], cached[2], cached[3], cached[4]
        rot = (ctypes.c_double * (codec.dim * codec.dim))()
        for j, col in enumerate(codec._rot):
            base = j * codec.dim
            for i, value in enumerate(col):
                rot[base + i] = float(value)
        thr = (ctypes.c_double * len(codec._thr))(*[float(x) for x in codec._thr])
        cent = (ctypes.c_double * len(codec._cent))(*[float(x) for x in codec._cent])
        codec._native_tables = (self._lib, rot, thr, cent, len(codec._thr))
        return codec._native_tables[1], codec._native_tables[2], codec._native_tables[3],             codec._native_tables[4]

    # -- encode/decode ---------------------------------------------------
    def encode_rows(self, codec, buf, row_bytes: int, *, threads: int | None = None) -> bytes:
        n_rows = len(buf) // row_bytes
        n_vec_row = (row_bytes // 34) * 32 // codec.dim
        stride = codec.stride
        rot, thr, cent, n_thr = self._tables(codec)
        rot_p = ctypes.cast(rot, self._dp)
        thr_p = ctypes.cast(thr, self._dp)
        cent_p = ctypes.cast(cent, self._dp)

        def run(start: int, stop: int) -> bytes:
            rows = stop - start
            out = ctypes.create_string_buffer(rows * n_vec_row * stride)
            rc = self._lib.tq_encode_rows(
                codec.dim, codec.bits, rot_p, thr_p, n_thr, cent_p, rows, row_bytes,
                self._src(buf[start * row_bytes:stop * row_bytes]),
                ctypes.cast(out, self._ucp))
            if rc != 0:
                raise MemoryError("kernel nativo sem memoria no encode")
            return out.raw

        return self._run_blocks(run, n_rows, threads)

    def decode_rows(self, codec, buf, n_rows: int, row_bytes: int, *,
                    threads: int | None = None) -> bytes:
        n_vec_row = (row_bytes // 34) * 32 // codec.dim
        stride = codec.stride
        rot, thr, cent, n_thr = self._tables(codec)
        rot_p = ctypes.cast(rot, self._dp)
        thr_p = ctypes.cast(thr, self._dp)
        cent_p = ctypes.cast(cent, self._dp)

        def run(start: int, stop: int) -> bytes:
            rows = stop - start
            out = ctypes.create_string_buffer(rows * row_bytes)
            rc = self._lib.tq_decode_rows(
                codec.dim, codec.bits, rot_p, thr_p, n_thr, cent_p, rows, row_bytes,
                self._src(buf[start * n_vec_row * stride:stop * n_vec_row * stride]),
                ctypes.cast(out, self._ucp))
            if rc != 0:
                raise MemoryError("kernel nativo sem memoria no decode")
            return out.raw

        return self._run_blocks(run, n_rows, threads)

    # -- BF16 do estado recorrente ---------------------------------------
    def f32_to_bf16(self, buf: bytes) -> bytes:
        """F32 -> BF16 (metade dos bytes), RNE; identico ao caminho puro."""
        n = len(buf) // 4
        out = ctypes.create_string_buffer(n * 2)
        if self._lib.tq_f32_to_bf16(self._src(buf), n, ctypes.cast(out, self._ucp)) != 0:
            raise MemoryError("kernel nativo: falha na conversao bf16")
        return out.raw

    def bf16_to_f32(self, buf: bytes) -> bytes:
        """BF16 -> F32 (dobra os bytes), exato."""
        n = len(buf) // 2
        out = ctypes.create_string_buffer(n * 4)
        if self._lib.tq_bf16_to_f32(self._src(buf), n, ctypes.cast(out, self._ucp)) != 0:
            raise MemoryError("kernel nativo: falha na conversao bf16")
        return out.raw

    @staticmethod
    def _run_blocks(run, n_rows: int, threads: int | None) -> bytes:
        """Divide as linhas em blocos e roda em `threads` (deterministico: linha-a-linha)."""
        from concurrent.futures import ThreadPoolExecutor

        blocks = [(start, min(start + ROWS_PER_BLOCK, n_rows))
                  for start in range(0, n_rows, ROWS_PER_BLOCK)]
        nthreads = max(1, int(threads if threads is not None else default_threads()))
        if nthreads == 1 or len(blocks) <= 1:
            return b"".join(run(a, b) for a, b in blocks)
        with ThreadPoolExecutor(max_workers=nthreads) as pool:
            parts = list(pool.map(lambda ab: run(ab[0], ab[1]), blocks))
        return b"".join(parts)


#: Env que fixa o numero de threads do kernel (default: CPUs disponiveis, teto 8).
ENV_THREADS = "POOL_PROXY_TQ_THREADS"


def default_threads() -> int:
    """Threads do kernel: `POOL_PROXY_TQ_THREADS` ou min(8, CPUs)."""
    raw = os.environ.get(ENV_THREADS)
    if raw:
        try:
            return max(1, min(32, int(raw)))
        except ValueError:
            pass
    return max(1, min(8, os.cpu_count() or 1))


_owner: dict = {"kernel": None, "lib": None}


def kernel() -> NativeKernel | None:
    """`NativeKernel` memoizado (None quando nao ha biblioteca nativa)."""
    if _owner["kernel"] is None:
        lib = load()
        if lib is None:
            return None
        if _owner["lib"] is not lib:
            _owner["kernel"] = NativeKernel(lib, _cache["path"])
            _owner["lib"] = lib
    return _owner["kernel"]
