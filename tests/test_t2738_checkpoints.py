"""t2738 (P2c) — retencao de checkpoints de contexto no blob frio.

O que este arquivo cobra (brief `ai-docs/briefs/t-cofre-codec-gpu.md`, item 1):

* `trim_checkpoints(keep='last')` corta as entradas `SCKP` descartadas, reescreve o `count` e
  **nao toca** em nenhum byte do payload, do estado recorrente, do checkpoint mantido nem do
  sidecar `SDFT` — o estado reconstruido e' um blob v4 valido e menor;
* `keep='all'` e' uma copia identica (rollback: o arquivo de hoje continua sendo o default);
* no envelope (`codec_checkpoints: last`) o corte viaja como segmento `lit` + a ausencia dos
  spans descartados: o `source.size` do cabecalho acompanha, o `decode_file` reconstroi o
  blob **cortado** e nenhuma chave nova aparece quando a flag esta' no default (envelope
  byte a byte igual ao de antes);
* o cofre registra o tamanho **logico** (o que a promocao reconstroi) separado do `stored`
  (bytes no disco) — sem isso o `promote` recusaria por tamanho e mandaria a geracao para
  quarentena;
* config: `codec_checkpoints` so' aceita `all|last` e exige o codec do envelope ligado.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from kvblob_fixture import build                                    # noqa: E402

from pool_proxy import blobv4, coldcodec, rsstate                   # noqa: E402
from pool_proxy.config import schema                                # noqa: E402
from pool_proxy.config.schema import VaultColdCfg                   # noqa: E402
from pool_proxy.vaultcold import ColdVault                          # noqa: E402

ROW_VALUES = 512


# ---------------------------------------------------------------------------
# harness: blob v4 sintetico com N checkpoints de contexto (pos crescente)
# ---------------------------------------------------------------------------


def _f32_bytes(values):
    return struct.pack("<%df" % len(values), *values)


def _recurrent(cells: int, present: int, n_layer: int, *, rows=(64, 96, 32),
               seed: int = 3) -> bytes:
    out = bytearray()
    out += struct.pack("<I", cells)
    for i in range(cells):
        out += struct.pack("<iII", 1000 + i, 0, 0)
    out += struct.pack("<II", 0, n_layer)
    for kind in range(2):
        for layer in range(present):
            row = rows[kind] * 4
            out += struct.pack("<iQ", 0, row)
            out += _f32_bytes([((layer + 1) * (i + 1) + seed) * 0.25
                               for i in range(rows[kind] * cells)])
    for layer in range(present):
        for index, floats in enumerate((32, 48, 16)):
            row = floats * 4
            out += struct.pack("<Q", row)
            out += _f32_bytes([((layer + 1) * (i + 2) + seed + index) * 0.5
                               for i in range(floats * cells)])
    return bytes(out)


def _blob(path, *, present=2, n_layer=3, checkpoints=3, dft=b"", spec=b"\x07" * 16,
          tail=True, seed=5) -> dict:
    """Blob v4 + cauda recorrente + apendice `SCKP` com `checkpoints` entradas."""
    info = build(path, cells=4, n_layer=n_layer, n_embd=ROW_VALUES, tail=0, seed=seed)
    rec = _recurrent(1, present, n_layer, seed=seed)
    stream = struct.pack("<Ii", rsstate.IO_MAGIC, 0) + rec
    with open(path, "ab") as fh:
        if tail:
            fh.write(rec)
        if checkpoints:
            fh.write(b"SCKP")
            fh.write(struct.pack("<II", 1, checkpoints))
            for i in range(checkpoints):
                pos = 100 + 37 * i                      # `n_tokens` int64 | pos_min | pos_max
                fh.write(struct.pack("<qii", pos + 1, pos - 1, pos))
                fh.write(struct.pack("<Q", len(stream)))
                fh.write(stream)
                fh.write(struct.pack("<Q", 0))            # data_dft vazio
                fh.write(struct.pack("<Q", 8))            # data_spec minimo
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


def _scan(path):
    """`(layout, regioes, checkpoints, sdft)` — offsets crus do blob (sem codec)."""
    layout = blobv4.parse(path)
    last = max(b.offset + b.size for b in layout.blocks)
    with open(path, "rb") as fh:
        read = rsstate.file_reader(fh)
        rec, _t = rsstate.parse(read, layout.kv_end, layout.size)
        off = rec["end"]
        ckpts = []
        sdft = None
        while off < layout.size:
            head = read(off, 4)
            if head == b"SCKP":
                count = struct.unpack("<I", read(off + 8, 4))[0]
                off += 12
                for _ in range(count):
                    start = off
                    n_tokens, pos_min, pos_max = struct.unpack("<qii", read(off, 16))
                    off += 16
                    for _name in ("tgt", "dft", "spec"):
                        length = struct.unpack("<Q", read(off, 8))[0]
                        off += 8 + int(length)
                    ckpts.append({"start": start, "end": off, "n_tokens": n_tokens,
                                  "pos_min": pos_min, "pos_max": pos_max})
                continue
            if head == b"SDFT":
                sdft = off
                body = off + 8
                for _name in ("dft", "spec"):
                    length = struct.unpack("<Q", read(body, 8))[0]
                    body += 8 + int(length)
                off = body
                continue
            raise AssertionError("secao desconhecida %r em %d" % (head, off))
    return layout, {"payload": (0, last), "recurrent": (rec["start"], rec["end"]),
                    "sdft": (sdft, layout.size) if sdft is not None else None}, ckpts


def _cold(directory, **over) -> ColdVault:
    cfg = VaultColdCfg(enabled=True, dir=str(Path(directory) / "cold"),
                       cap_bytes=4 * 1024 ** 3, ttl_s=48 * 3600.0, **over)
    return ColdVault(cfg, str(directory))


class _Rec:
    def __init__(self, sid: str, tokens: int = 4096) -> None:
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
# 1) corte do apendice (`trim_checkpoints`)
# ---------------------------------------------------------------------------


def test_trim_last_corta_as_entradas_e_preserva_o_resto(tmp_path):
    src = _blob(tmp_path / "state.bin", checkpoints=3)
    dst = tmp_path / "trim.bin"
    retrato = coldcodec.trim_checkpoints(str(src["path"]), str(dst), keep="last")
    assert retrato["checkpoints_source"] == 3 and retrato["checkpoints"] == 1
    assert retrato["checkpoints_dropped"] == 2
    assert retrato["dst_size"] == src["size"] - retrato["checkpoint_bytes_dropped"]
    assert retrato["checkpoint_pos_max"] == 100 + 37 * 2       # o de maior `pos_max`

    lay_o, reg_o, ck_o = _scan(str(src["path"]))
    lay_k, reg_k, ck_k = _scan(str(dst))
    assert lay_k.size == lay_o.size - (ck_o[0]["end"] - ck_o[0]["start"]) * 2
    assert [c["pos_max"] for c in ck_k] == [ck_o[-1]["pos_max"]]
    # payload, recorrente e sidecar: byte a byte
    for nome in ("payload", "recurrent", "sdft"):
        a, b = reg_o[nome], reg_k[nome]
        assert a[1] - a[0] == b[1] - b[0], nome
        orig = Path(str(src["path"])).read_bytes()[a[0]:a[1]]
        novo = Path(str(dst)).read_bytes()[b[0]:b[1]]
        assert orig == novo, nome
    # o checkpoint mantido e' o ultimo do original, byte a byte (cabecalho incluso)
    mantido_o = ck_o[-1]
    mantido_k = ck_k[-1]
    n = mantido_o["end"] - mantido_o["start"]
    assert mantido_k["end"] - mantido_k["start"] == n
    assert (Path(str(src["path"])).read_bytes()[mantido_o["start"]:mantido_o["end"]]
            == Path(str(dst)).read_bytes()[mantido_k["start"]:mantido_k["end"]])
    # e o blob cortado continua legivel como estado v4 (rsstate fecha de novo)
    lay = blobv4.parse(str(dst))
    dados = Path(str(dst)).read_bytes()
    parsed, _t = rsstate.parse_at(rsstate.buf_reader(dados), lay.kv_end, lay.size)
    assert parsed["end"] < lay.size                       # o apendice com 1 entrada veio


def test_trim_all_e_copia_identica(tmp_path):
    src = _blob(tmp_path / "state.bin", checkpoints=2)
    dst = tmp_path / "copy.bin"
    retrato = coldcodec.trim_checkpoints(str(src["path"]), str(dst), keep="all")
    assert retrato["dst_size"] == src["size"]
    assert Path(str(src["path"])).read_bytes() == Path(str(dst)).read_bytes()


def test_trim_recusa_apendice_desconhecido(tmp_path):
    src = _blob(tmp_path / "state.bin", checkpoints=0, dft=b"", spec=b"")
    with open(src["path"], "ab") as fh:
        fh.write(b"ZZZZ" + b"\0" * 32)
    with pytest.raises(coldcodec.CodecRefused):
        coldcodec.trim_checkpoints(str(src["path"]), str(tmp_path / "x.bin"))


# ---------------------------------------------------------------------------
# 2) envelope: o corte viaja e a flag desligada nao muda nada
# ---------------------------------------------------------------------------


def test_envelope_last_reconstroi_o_blob_cortado(tmp_path):
    src = _blob(tmp_path / "state.bin", checkpoints=3)
    env = tmp_path / "a.kvqc"
    corte = tmp_path / "trim.bin"
    esperado = coldcodec.trim_checkpoints(str(src["path"]), str(corte), keep="last")
    info = coldcodec.encode_file(str(src["path"]), str(env), codec="tq3",
                                 keep_checkpoints="last")
    assert info["checkpoints_dropped"] == 2
    assert info["src_size"] == esperado["dst_size"]           # tamanho logico do restore
    header = coldcodec.probe(str(env)).header
    assert header["checkpoints"]["keep"] == "last"
    assert header["checkpoints"]["dropped"] == 2
    assert header["source"]["size"] == esperado["dst_size"]
    out = tmp_path / "back.bin"
    relato = coldcodec.decode_file(str(env), str(out))
    assert relato["bytes"] == esperado["dst_size"]            # decode aceita o menor
    # a cauda (recorrente + checkpoint + SDFT) volta byte a byte; as linhas sao lossy
    lay = blobv4.parse(str(out))
    lay_c = blobv4.parse(str(corte))
    assert lay.kv_end == lay_c.kv_end
    novo = Path(str(out)).read_bytes()
    ref = Path(str(corte)).read_bytes()
    assert novo[lay.kv_end:] == ref[lay.kv_end:]


def test_envelope_last_sem_codec_do_recorrente_nao_escreve_chave_recurrent(tmp_path):
    src = _blob(tmp_path / "state.bin", checkpoints=2)
    env = tmp_path / "a.kvqc"
    coldcodec.encode_file(str(src["path"]), str(env), codec="tq3", recurrent="none",
                          keep_checkpoints="last")
    header = coldcodec.probe(str(env)).header
    assert "recurrent" not in header                          # F32 atravessou cru
    assert header["checkpoints"]["keep"] == "last"


def test_envelope_default_nao_muda_um_byte(tmp_path):
    """`keep=all` (default) tem de gerar o MESMO arquivo de antes da t2738."""
    src = _blob(tmp_path / "state.bin", checkpoints=2)
    a, b = tmp_path / "a.kvqc", tmp_path / "b.kvqc"
    coldcodec.encode_file(str(src["path"]), str(a), codec="tq4")
    coldcodec.encode_file(str(src["path"]), str(b), codec="tq4",
                          keep_checkpoints="all")
    assert a.read_bytes() == b.read_bytes()
    header = coldcodec.probe(str(a)).header
    assert "checkpoints" not in header


def test_keep_checkpoints_invalido_recusa(tmp_path):
    src = _blob(tmp_path / "state.bin", checkpoints=1)
    with pytest.raises(coldcodec.CodecRefused):
        coldcodec.encode_file(str(src["path"]), str(tmp_path / "x.kvqc"), codec="tq3",
                              keep_checkpoints="ultimo")
    with pytest.raises(coldcodec.CodecRefused):
        coldcodec.trim_checkpoints(str(src["path"]), str(tmp_path / "y.bin"),
                                   keep="todos")


# ---------------------------------------------------------------------------
# 3) cofre: tamanho logico x stored, promote e stats
# ---------------------------------------------------------------------------


def test_vault_demote_e_promote_com_corte(tmp_path):
    src = _blob(tmp_path / "state.bin", checkpoints=3)
    vault = _cold(tmp_path, codec="tq3", codec_checkpoints="last")
    try:
        ref = vault.demote(_Rec("sess-ckpt"), Path(src["path"]), "teste")
        if not isinstance(ref, dict):                 # DEFERRED: espera a copia terminar
            vault.wait_idle(timeout=60.0)
            row = vault._row_for_hot(Path(src["path"]).name)
            ref = vault._ref(row) if row else None
        assert isinstance(ref, dict)
        assert ref["codec"] == "tq3"
        # o tamanho logico e' o do estado reconstruido (menor que a origem); `stored` e' o
        # envelope de fato (neste fixture minusculo ele fica maior: o corte e' o que importa)
        assert ref["size"] < src["size"]
        assert ref["stored"] > 0 and ref["stored"] != ref["size"]
        stats = vault.stats_tree() if hasattr(vault, "stats_tree") else vault.stats()
        cold = stats.get("cold", stats) if isinstance(stats, dict) else {}
        blob = json.dumps(stats)
        assert "codec_checkpoints" in blob
        assert cold.get("codec_checkpoints_dropped") == 2
        assert cold.get("codec_checkpoint_bytes_dropped", 0) > 0
    finally:
        vault.wait_idle(timeout=60.0)
        vault.close()


def test_config_checkpoints_so_aceita_all_ou_last():
    from pool_proxy.config import validate
    base = {"enabled": True, "codec": "tq3",
            "units": {"scheduler": {"vault": {"cold": {"enabled": True, "codec": "tq3",
                                                       "codec_checkpoints": "last"}}}}}
    cfg = validate._vault_cold(base["units"]["scheduler"]["vault"]["cold"])
    assert cfg.codec_checkpoints == "last"
    ruim = dict(base["units"]["scheduler"]["vault"]["cold"])
    ruim["codec_checkpoints"] = "penultimo"
    with pytest.raises(ValueError):
        validate._vault_cold(ruim)
    # t2741: `last` com `codec: none` deixou de ser recusado — o corte do apendice `SCKP`
    # e' copia de bytes (`trim_checkpoints`), nao um segmento do envelope `KVQC`.
    sem_codec = {"enabled": True, "codec": "none", "codec_checkpoints": "last",
                 "codec_recurrent": "none"}
    assert validate._vault_cold(sem_codec).codec_checkpoints == "last"


def test_schema_tem_o_default_all():
    campos = {f.name: f for f in __import__("dataclasses").fields(VaultColdCfg)}
    assert "codec_checkpoints" in campos
    assert campos["codec_checkpoints"].default == "all"
    assert getattr(schema.VaultColdCfg(), "codec_checkpoints") == "all"
