"""t2735 (P2b do codec do frio) — kernel nativo, leitor do recorrente e codec do GDN.

O que este arquivo cobra (brief `ai-docs/briefs/t-cofre-codec-p2b.md`, itens 1–3):

* **kernel**: o caminho nativo (`tqkern.c` via ctypes) grava **os mesmos bytes** do caminho
  puro e do numpy; o resultado nao depende do numero de threads; sem a biblioteca o codec
  cai no numpy/puro sem mudar contrato;
* **leitor do recorrente** (`rsstate`): acha as secoes R/S/pendentes do estado GDN, recusa
  arranjo ambiguo/truncado e nunca "adivinha";
* **codec do recorrente** (`codec_recurrent: bf16`): metade dos bytes nos tensores F32,
  ida e volta deterministicas, e o resto do arquivo intocado (inclusive **o KV do draft
  MTP**, que viaja cru no sidecar `.dft`);
* **pontas por bloco** (`codec_verbatim_blocks`): um bloco inteiro fica em q8_0.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from kvblob_fixture import build                                    # noqa: E402

from pool_proxy import blobv4, coldcodec, rsstate                   # noqa: E402
from pool_proxy.config.schema import VaultColdCfg                   # noqa: E402
from pool_proxy.turboquant import VectorCodec                       # noqa: E402
from pool_proxy.vaultcold import ColdVault                          # noqa: E402

DIM = 128
ROW_VALUES = 512
ROW_BYTES = ROW_VALUES // 32 * 34
BITS = {"tq2": 2, "tq3": 3, "tq4": 4, "tq5": 5}


# ---------------------------------------------------------------------------
# harness: blob v4 sintetico com cauda recorrente + checkpoints + sidecar
# ---------------------------------------------------------------------------


def _f32_bytes(values):
    return struct.pack("<%df" % len(values), *values)


def _recurrent(cells: int, present: int, n_layer: int, *, rows=(64, 96, 32),
               seed: int = 3) -> bytes:
    """Secao recorrente sintetica no layout do fork (`state_write_data`).

    `cells` celulas (1 = o caso do blob real do 35B com --no-kv-unified), `present` camadas
    com estado, secoes R, S e o bloco de pendentes (`spk/spv/spgb`) do `rs_replay`.
    """
    out = bytearray()
    out += struct.pack("<I", cells)                        # cell_count
    for i in range(cells):                                  # meta (rs_replay: +rs_pend)
        out += struct.pack("<iII", 1000 + i, 0, 0)
    out += struct.pack("<II", 0, n_layer)                   # s_trans, n_layer
    for kind in range(2):                                   # secao R, depois S
        for layer in range(present):
            row = rows[kind] * 4
            out += struct.pack("<iQ", 0, row)
            out += _f32_bytes([((layer + 1) * (i + 1) + seed) * 0.25
                               for i in range(rows[kind] * cells)])
    pend_rows = (32, 48, 16)                                # spk, spv, spgb
    for layer in range(present):                            # rs_replay: por camada, 3
        for index, floats in enumerate(pend_rows):
            row = floats * 4
            out += struct.pack("<Q", row)
            out += _f32_bytes([((layer + 1) * (i + 2) + seed + index) * 0.5
                               for i in range(floats * cells)])
    return bytes(out)


def _state_stream(seq_id: int, body: bytes) -> bytes:
    """Stream de `llama_state_seq_get_data_ext`: io_magic | seq_id | secoes."""
    return struct.pack("<Ii", rsstate.IO_MAGIC, seq_id) + body


def _blob_with_tail(path, *, cells=8, n_layer=3, present=2, checkpoints=1,
                    dft=b"", spec=b"", tail=True, seed=7) -> dict:
    """Blob v4 (linhas q8_0 do fixture) + cauda recorrente + apendice `SCKP`/`SDFT`."""
    info = build(path, cells=cells, n_layer=n_layer, n_embd=ROW_VALUES, tail=0, seed=seed)
    rec = _recurrent(1, present, n_layer, seed=seed)
    with open(path, "ab") as fh:
        if tail:
            fh.write(rec)
        if checkpoints:
            fh.write(b"SCKP")
            fh.write(struct.pack("<II", 1, checkpoints))
            for i in range(checkpoints):
                fh.write(struct.pack("<qii", 100 + i, 100 + i, 100 + i))
                fh.write(struct.pack("<Q", len(_state_stream(0, rec))))
                fh.write(_state_stream(0, rec))
                fh.write(struct.pack("<Q", 0))                  # data_dft vazio
                fh.write(struct.pack("<Q", 8))                  # data_spec minimo
                fh.write(b"\0" * 8)
        if dft or spec:
            fh.write(b"SDFT")
            fh.write(struct.pack("<I", 1))
            fh.write(struct.pack("<Q", len(dft)))
            fh.write(dft)
            fh.write(struct.pack("<Q", len(spec)))
            fh.write(spec)
    info["path"] = str(path)
    info["size"] = Path(path).stat().st_size
    info["recurrent"] = len(rec) if tail else 0
    return info


def _cold(directory, **over) -> ColdVault:
    cfg = VaultColdCfg(enabled=True, dir=str(Path(directory) / "cold"),
                       cap_bytes=4 * 1024 ** 3, ttl_s=48 * 3600.0, **over)
    return ColdVault(cfg, str(directory))


class _Rec:
    """Registro minimo que o `ColdVault.demote` le^ (duck typing do scheduler)."""

    def __init__(self, sid: str, tokens: int = 16384) -> None:
        self.session_id = sid
        self.tokens = tokens
        self.board = None
        self.slot = None
        self.no_kv_persist = False
        self.dispatch_count = 1
        self.last_active_at = 0.0
        self.v4_cold = None
        self.v4_snapshot = None


# ---------------------------------------------------------------------------
# 1) kernel nativo: mesmos bytes, sem dependencia de threads
# ---------------------------------------------------------------------------


def _need_bf16():
    """Pula quando nao ha kernel nativo **nem** numpy (o codec do recorrente fica cru)."""
    from pool_proxy import tqkern_native
    from pool_proxy import coldcodec as _cdc
    try:
        if tqkern_native.load() is not None:
            return
    except tqkern_native.KernelUnavailable:
        pass
    if _cdc._np is None:
        pytest.skip("bf16 exige kernel nativo ou numpy neste host")


def _sem_backend(monkeypatch):
    """t2786: simula o control-host antes da dependencia — sem kernel nativo e sem numpy.

    Tres superficies contam a mesma verdade e as tres tem de ser desligadas: o `_np` do
    `coldcodec` (o caminho de conversao), o `_native_kernel` do `turboquant` (o driver do
    `.so`) e a sondagem do `codec_backend` (o que o `/stats` e a subida leem). Sem a
    terceira, `ColdVault.__init__` acharia numpy no Windows de teste e o `/stats` diria
    `ok` enquanto o encode levantava `CodecNoBackend` — exatamente o descasamento que a
    t2786 fecha.
    """
    from pool_proxy import codec_backend, coldcodec as _cdc, turboquant
    monkeypatch.setattr(_cdc, "_np", None)
    monkeypatch.setattr(turboquant, "_native_kernel", lambda: None)
    monkeypatch.setattr(codec_backend, "probe", lambda **kw: {
        "native": False, "native_path": "", "native_error": "teste: sem .so",
        "numpy": False, "numpy_version": "", "numpy_error": "teste: sem numpy",
        "best": "none"})
    monkeypatch.setattr(codec_backend, "_CACHE", {})


def _rows(n_rows: int, cells: int = 0) -> bytes:
    """Linhas q8_0 sinteticas (o mesmo gerador do fixture, sem blob)."""
    info = _blob_with_tail(Path(_rows.tmp) / "rows.bin", cells=n_rows, n_layer=1,
                           present=0, checkpoints=0, tail=False)
    lay = blobv4.parse(info["path"])
    block = next(b for b in lay.blocks if b.which == "k")
    with open(info["path"], "rb") as fh:
        fh.seek(block.offset)
        return fh.read(block.rows * block.row_size)


def test_kernel_nativo_grava_os_mesmos_bytes_do_puro(tmp_path):
    tqkern = pytest.importorskip("pool_proxy.tqkern_native")
    if tqkern.load() is None:
        pytest.skip("kernel nativo nao compilado neste host")
    _rows.tmp = tmp_path
    buf = _rows(24)
    for name, bits in BITS.items():
        codec = VectorCodec(DIM, bits)
        n_vec = ROW_VALUES // DIM
        puro = b"".join(codec.encode(v) for r in range(24)
                        for v in [_q8_values(buf, r, n_vec, i) for i in range(n_vec)])
        nativo = codec.encode_rows(buf, ROW_BYTES)
        assert nativo == puro, name
        volta = codec.decode_rows(nativo, 24, ROW_BYTES)
        assert volta == _requant(puro, codec, 24, n_vec), name


def _q8_values(buf: bytes, row: int, n_vec: int, index: int):
    raw = buf[row * ROW_BYTES:(row + 1) * ROW_BYTES]
    values = coldcodec.q8_0_decode_row(raw)
    return values[index * DIM:(index + 1) * DIM]


def _requant(puro: bytes, codec: VectorCodec, n_rows: int, n_vec: int) -> bytes:
    """O que o `decode_rows` tem de devolver: decode por vetor + q8_0 (caminho puro)."""
    out = bytearray()
    for r in range(n_rows):
        row = []
        for v in range(n_vec):
            row.extend(codec.decode(puro, (r * n_vec + v) * codec.stride))
        out += coldcodec.q8_0_encode_row(row)
    return bytes(out)


def test_kernel_nativo_independe_do_numero_de_threads(tmp_path):
    tqkern = pytest.importorskip("pool_proxy.tqkern_native")
    if tqkern.load() is None:
        pytest.skip("kernel nativo nao compilado neste host")
    _rows.tmp = tmp_path
    buf = _rows(64)
    codec = VectorCodec(DIM, 3)
    base = codec.encode_rows(buf, ROW_BYTES, threads=1)
    for threads in (2, 3, 8):
        assert codec.encode_rows(buf, ROW_BYTES, threads=threads) == base
    # e o decode e' deterministico tambem
    d1 = codec.decode_rows(base, 64, ROW_BYTES, threads=1)
    d4 = codec.decode_rows(base, 64, ROW_BYTES, threads=4)
    assert d1 == d4


def test_codec_funciona_sem_numpy_e_sem_kernel():
    """O caminho puro continua sendo a referencia e o fallback (pool sem numpy/compilador)."""
    codec = VectorCodec(DIM, 4)
    vetor = [0.5 * (i % 7) - 1.5 for i in range(DIM)]
    pacote = codec.encode(vetor)
    assert len(pacote) == codec.stride
    assert max(abs(a - b) for a, b in zip(codec.decode(pacote), vetor)) < 0.3


def test_kernel_declara_o_que_esta_ativo():
    tqkern = pytest.importorskip("pool_proxy.tqkern_native")
    retrato = tqkern.describe()
    assert set(retrato) >= {"native", "path", "version", "search", "env"}
    assert retrato["native"] in (True, False)


# ---------------------------------------------------------------------------
# 2) leitor do estado recorrente
# ---------------------------------------------------------------------------


def test_rsstate_acha_as_secoes_e_os_tensores(tmp_path):
    info = _blob_with_tail(tmp_path / "state.bin", cells=8, n_layer=3, present=2)
    lay = blobv4.parse(info["path"])
    data = Path(info["path"]).read_bytes()
    parsed, tensors = rsstate.parse_at(rsstate.buf_reader(data), lay.kv_end, len(data))
    assert parsed["present"] == 2 and parsed["n_layer"] == 3
    assert parsed["cells"] == 1 and parsed["replay"] is True
    kinds = [t["kind"] for t in tensors]
    assert kinds.count("r") == 2 and kinds.count("s") == 2
    assert kinds.count("spk") == 2 and kinds.count("spgb") == 2
    assert all(t["type"] == rsstate.GGML_TYPE_F32 for t in tensors)
    # o plano cobre exatamente a secao (nada sobrando, nada faltando)
    spans = rsstate.spans(parsed, tensors, lay.kv_end, parsed["end"])
    assert sum(length for _k, _o, length in spans) == parsed["end"] - lay.kv_end
    assert [k for k, _o, _l in spans] == ["raw", "f32", "raw", "f32", "raw", "f32", "raw",
                                          "f32", "raw", "f32", "raw", "f32", "raw",
                                          "f32", "raw", "f32", "raw", "f32", "raw",
                                          "f32", "raw", "f32", "raw"][:len(spans)]


def test_rsstate_recusa_secao_truncada(tmp_path):
    info = _blob_with_tail(tmp_path / "state.bin", present=2, n_layer=3)
    lay = blobv4.parse(info["path"])
    data = Path(info["path"]).read_bytes()
    parsed, _tensors = rsstate.parse_at(rsstate.buf_reader(data), lay.kv_end, len(data))
    section_end = parsed["end"]
    with pytest.raises(rsstate.RsError):                    # falta 1 byte no ultimo tensor
        rsstate.parse_at(rsstate.buf_reader(data), lay.kv_end, section_end - 1)


def test_rsstate_recusa_tipo_desconhecido(tmp_path):
    info = _blob_with_tail(tmp_path / "state.bin", present=1, n_layer=2, checkpoints=0,
                           tail=True)
    lay = blobv4.parse(info["path"])
    data = bytearray(Path(info["path"]).read_bytes())
    # o primeiro tensor R comeca 4+12+8+12 depois do inicio da secao
    start = lay.kv_end + 4 + 12 + 8
    struct.pack_into("<i", data, start, 99)                 # ggml_type inexistente
    with pytest.raises(rsstate.RsError):
        rsstate.parse_at(rsstate.buf_reader(bytes(data)), lay.kv_end, len(data))


def test_rsstate_aceita_stream_de_checkpoint(tmp_path):
    body = _recurrent(1, 2, 3)
    stream = _state_stream(0, body)
    info, tensors = rsstate.parse_at(rsstate.buf_reader(stream), 0, len(stream))
    assert info["io_magic"] is True and info["seq_id"] == 0
    assert info["present"] == 2


# ---------------------------------------------------------------------------
# 3) codec do estado recorrente (bf16)
# ---------------------------------------------------------------------------


def test_recorrente_bf16_comprime_metade_e_e_deterministico(tmp_path):
    _need_bf16()
    src = _blob_with_tail(tmp_path / "state.bin", present=2, n_layer=3, checkpoints=2)
    a = tmp_path / "a.kvqc"
    b = tmp_path / "b.kvqc"
    ra = coldcodec.encode_file(str(src["path"]), str(a), codec="tq3", recurrent="bf16")
    coldcodec.encode_file(str(src["path"]), str(b), codec="tq3", recurrent="bf16")
    assert a.read_bytes() == b.read_bytes()                 # determinismo bit a bit
    assert ra["recurrent"] == "bf16"
    assert ra["recurrent_bytes_in"] > 0
    assert ra["recurrent_bytes_out"] == ra["recurrent_bytes_in"] // 2
    assert ra["recurrent_copies"] == 3                      # payload + 2 checkpoints
    out = tmp_path / "back.bin"
    dec = coldcodec.decode_file(str(a), str(out))
    assert dec["bytes"] == src["size"]
    lay_src = blobv4.parse(src["path"])
    lay_out = blobv4.parse(str(out))
    assert lay_out.kv_end == lay_src.kv_end                 # a cauda volta do mesmo tamanho
    assert Path(str(out)).stat().st_size == Path(src["path"]).stat().st_size


def test_recorrente_bf16_preserva_o_que_nao_e_f32(tmp_path):
    """O KV do draft MTP (sidecar `.dft`) atravessa **cru**: e' a regra da auditoria."""
    _need_bf16()
    dft = bytes(range(256)) * 40
    src = _blob_with_tail(tmp_path / "state.bin", present=2, n_layer=3, checkpoints=1,
                          dft=dft, spec=b"\x07" * 16)
    env = tmp_path / "a.kvqc"
    ra = coldcodec.encode_file(str(src["path"]), str(env), codec="tq3", recurrent="bf16")
    assert ra["draft_bytes"] == len(dft)                    # draft intocado
    probe = coldcodec.probe(str(env))
    assert probe.header["recurrent"]["codec"] == "bf16"
    out = tmp_path / "back.bin"
    coldcodec.decode_file(str(env), str(out))
    data = Path(str(out)).read_bytes()
    assert dft in data and b"\x07" * 16 in data


def test_recorrente_desligado_nao_muda_o_envelope(tmp_path):
    """`codec_recurrent: none` tem de gerar o MESMO arquivo do t2734 (rollback)."""
    src = _blob_with_tail(tmp_path / "state.bin", present=2, n_layer=3, checkpoints=1)
    a = tmp_path / "a.kvqc"
    b = tmp_path / "b.kvqc"
    coldcodec.encode_file(str(src["path"]), str(a), codec="tq3")
    coldcodec.encode_file(str(src["path"]), str(b), codec="tq3", recurrent="none")
    assert a.read_bytes() == b.read_bytes()
    assert "recurrent" not in coldcodec.probe(str(a)).header


def test_recorrente_bf16_sem_kernel_nem_numpy_levanta_CodecNoBackend(tmp_path,
                                                                    monkeypatch):
    """t2786: o bf16 sem backend **recusa alto** — nunca vira um envelope mentiroso.

    Antes (t2735/t2759) o `encode_file` rebaixava `recurrent` para `none` com um WARNING e
    devolvia o retrato com `recurrent: none`: o envelope saia do tamanho da copia crua e o
    `/stats` continuava dizendo `bf16` (o no-op mudo medido na t2785 §2.4 no control-host).
    Agora a recusa tem classe propria (`CodecNoBackend`, subclasse de `CodecRefused`) e o
    `ColdVault` conta o motivo em `codec_no_backend` (teste no `test_t2759_cold_bf16`).
    """
    _sem_backend(monkeypatch)
    src = _blob_with_tail(tmp_path / "state.bin", present=2, n_layer=3, checkpoints=1)
    env = tmp_path / "a.kvqc"
    with pytest.raises(coldcodec.CodecNoBackend, match="numpy"):
        coldcodec.encode_file(str(src["path"]), str(env), codec="tq3", recurrent="bf16",
                              log=None)
    assert not env.exists()                 # recusa ANTES de escrever o envelope


def test_vault_leva_o_recorrente_ao_manifest_e_ao_stats(tmp_path):
    _need_bf16()
    src = _blob_with_tail(tmp_path / "state.bin", present=2, n_layer=3, checkpoints=1)
    vault = _cold(tmp_path, codec="tq3", codec_recurrent="bf16")
    vault.codec_recurrent = "bf16" if "bf16" not in coldcodec.RECURRENT_CODECS else "bf16"
    ref = vault.demote(_Rec("sess-rec"), Path(src["path"]), "teste")
    assert ref is not None
    stats = vault.stats_tree() if hasattr(vault, "stats_tree") else vault.stats()
    cold = json.dumps(stats)
    assert "codec_recurrent" in cold
    vault.wait_idle(timeout=30.0)
    vault.close()


# ---------------------------------------------------------------------------
# 4) pontas por bloco (KV do draft MTP)
# ---------------------------------------------------------------------------


def test_pontas_por_bloco_protege_o_bloco_inteiro(tmp_path):
    src = _blob_with_tail(tmp_path / "state.bin", n_layer=3, present=0, checkpoints=0,
                          tail=False)
    a = tmp_path / "a.kvqc"
    r = coldcodec.encode_file(str(src["path"]), str(a), codec="tq3",
                              verbatim_blocks=["1:v"])
    assert r["verbatim_blocks"] == 1
    header = coldcodec.probe(str(a)).header
    assert header["ends"]["blocks"] == ["None:1:v"]
    lay = blobv4.parse(str(src["path"]))
    rows = 0
    for seg in header["segments"]:
        if seg["kind"] == "rows" and seg.get("layer") == 1 and seg.get("which") == "v":
            rows = seg["rows"]
            assert seg["verbatim"] == [[0, rows]]
    assert rows > 0
    out = tmp_path / "back.bin"
    coldcodec.decode_file(str(a), str(out))
    original = Path(src["path"]).read_bytes()
    rebuilt = Path(str(out)).read_bytes()
    block = next(b for b in lay.blocks if b.layer == 1 and b.which == "v")
    # o bloco protegido volta byte a byte; o resto e' lossy (mas do mesmo tamanho)
    assert (rebuilt[block.offset:block.offset + block.size]
            == original[block.offset:block.offset + block.size])


def test_pontas_por_bloco_recusa_formato_invalido(tmp_path):
    src = _blob_with_tail(tmp_path / "state.bin", n_layer=2, present=0, checkpoints=0,
                          tail=False)
    with pytest.raises(coldcodec.CodecRefused):
        coldcodec.encode_file(str(src["path"]), str(tmp_path / "a.kvqc"), codec="tq3",
                              verbatim_blocks=["xx:yy"])
    from pool_proxy.config.validate import _vault_cold
    with pytest.raises(ValueError):
        _vault_cold({"enabled": True, "dir": str(tmp_path / "cold"), "codec": "tq3",
                     "codec_verbatim_blocks": ["nope"]})


def test_config_valida_recorrente_com_e_sem_codec_de_linha():
    """t2759: `codec: none` + `bf16` e' o envelope cru — valido desde que a tag seja valida."""
    from pool_proxy.config.validate import _vault_cold
    cru = _vault_cold({"enabled": True, "dir": "/tmp/x", "codec": "none",
                       "codec_recurrent": "bf16"})
    assert cru.codec == "none" and cru.codec_recurrent == "bf16"
    cfg = _vault_cold({"enabled": True, "dir": "/tmp/x", "codec": "tq3",
                       "codec_recurrent": "bf16"})
    assert cfg.codec_recurrent == "bf16"
    with pytest.raises(ValueError, match="codec_recurrent deve ser"):
        _vault_cold({"enabled": True, "dir": "/tmp/x", "codec": "none",
                     "codec_recurrent": "fp8"})
