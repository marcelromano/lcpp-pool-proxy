"""t2734/P2 — codec do blob frio: envelope `KVQC`, recusa cruzada e o plugin do cofre.

O que estes testes fixam:

* o leitor do estado v4 (`blobv4`) acha a geometria e **recusa** lixo antes de olhar payload;
* o envelope preserva byte a byte tudo o que nao e' linha q8_0 do store e as **pontas**
  (`first_n`/`last_n` em q8_0), e o miolo volta com o tamanho exato da origem;
* a **recusa cruzada** funciona: envelope de `tq4` nao e' lido como `tq3`, tag desconhecida
  nao e' lida, arquivo que nao e' envelope nao e' lido como envelope — sempre antes do payload;
* o determinismo entre **processos** (duas execucoes independentes gravam os mesmos bytes);
* `cold.codec: none` mantem o caminho de hoje (copia crua) e uma recusa do codec cai na copia
  crua sem perder a sessao.

Sem GPU e sem `/kvslots*`: tudo em `tmp_path`, com um estado v4 sintetico
(`tests/kvblob_fixture.py`) que reproduz o layout observado num blob real do 35B.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from kvblob_fixture import build                                    # noqa: E402

from pool_proxy import blobv4, coldcodec                            # noqa: E402
from pool_proxy.config.schema import VaultColdCfg                   # noqa: E402
from pool_proxy.vaultcold import DEFERRED, ColdVault                # noqa: E402

BITS = {"tq2": 2, "tq3": 3, "tq4": 4, "tq5": 5}
ROW_VALUES = 512
ROW_BYTES = ROW_VALUES // 32 * 34


# ---------------------------------------------------------------------------
# harness
# ---------------------------------------------------------------------------


class _Rec:
    """Registro minimo que o `ColdVault.demote`/`promote` leem (duck typing do scheduler)."""

    def __init__(self, sid: str, *, tokens: int = 16384, board=None, slot=None,
                 no_kv_persist: bool = False) -> None:
        self.session_id = sid
        self.tokens = int(tokens)
        self.board = board
        self.slot = slot
        self.no_kv_persist = no_kv_persist
        self.dispatch_count = 1
        self.last_active_at = 0.0
        self.v4_cold = None
        self.v4_snapshot = None


def _cold(directory, *, codec="tq3", **over) -> ColdVault:
    cfg = VaultColdCfg(enabled=True, dir=str(Path(directory) / "cold"),
                       cap_bytes=10 * 1024 ** 3, ttl_s=48 * 3600.0, codec=codec, **over)
    return ColdVault(cfg, str(directory))


def _blob(path, **kw) -> dict:
    """Estado v4 sintetico: 40 celulas, 2 camadas, 512 valores por linha (4 vetores)."""
    return build(path, cells=kw.pop("cells", 40), n_layer=kw.pop("n_layer", 2),
                 n_embd=kw.pop("n_embd", ROW_VALUES), **kw)


# ---------------------------------------------------------------------------
# 1) leitor do estado v4
# ---------------------------------------------------------------------------


def test_blobv4_acha_a_geometria(tmp_path):
    info = _blob(tmp_path / "state.bin")
    lay = blobv4.parse(info["path"])
    assert lay.magic == info["magic"] and lay.version == 4
    assert lay.layout_hash == info["layout_hash"]
    assert lay.cell_ext == 12                     # M-RoPE: ext de 3 int32 por celula
    assert len([b for b in lay.blocks if b.which == "k"]) == info["n_layer"]
    assert len(lay.blocks) == 2 * info["n_layer"]
    for block in lay.blocks:
        assert block.type == blobv4.GGML_TYPE_Q8_0
        assert block.row_size == ROW_BYTES
        assert block.rows == info["cells"]
        assert block.values_per_row() == ROW_VALUES
        assert block.offset == info["offsets"][(block.which, block.layer)]
    assert lay.kv_end == info["kv_end"]


def test_blobv4_sem_ext_tambem_e_detectado(tmp_path):
    """Sem `has_cell_ext` a meta tem 8 B por celula; o leitor descobre qual arranjo fecha."""
    info = _blob(tmp_path / "state.bin", ext=0)
    lay = blobv4.parse(info["path"])
    assert lay.cell_ext == 0
    assert lay.kv_end == info["kv_end"]


def test_blobv4_recusa_magic_desconhecido(tmp_path):
    path = tmp_path / "lixo.bin"
    path.write_bytes(b"XXXX" + b"\0" * 128)
    with pytest.raises(blobv4.BlobError, match="magic"):
        blobv4.parse(path)


def test_blobv4_recusa_versao_desconhecida(tmp_path):
    info = _blob(tmp_path / "state.bin")
    dados = bytearray(Path(info["path"]).read_bytes())
    dados[4:8] = (99).to_bytes(4, "little")
    Path(info["path"]).write_bytes(dados)
    with pytest.raises(blobv4.BlobError, match="versao"):
        blobv4.parse(info["path"])


# ---------------------------------------------------------------------------
# 2) envelope: ida e volta
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("codec", sorted(BITS))
def test_envelope_ida_e_volta_preserva_tudo_menos_o_miolo(tmp_path, codec):
    info = _blob(tmp_path / "state.bin")
    enc = tmp_path / ("state.%s" % codec)
    hdr = coldcodec.encode_file(info["path"], enc, codec=codec, dim=128, seed=0,
                                first_n=8, last_n=8)
    # taxa: as pontas ficam em q8_0, o miolo vira codigo
    assert 1.0 < hdr["ratio"] < 4.0
    # `verbatim_rows` e' o plano POR STREAM; cada stream tem 2 blocos por camada (K e V)
    n_blocos = 2 * info["n_layer"] * info["n_stream"]
    assert hdr["coded_vectors"] == (info["cells"] - hdr["verbatim_rows"]) * 4 * n_blocos
    assert hdr["ends_rule"] == "position"

    env = coldcodec.probe(enc)
    assert env.codec == codec and env.bits == BITS[codec]
    assert env.header["geometry"]["n_kv_head"] == 4
    assert env.header["geometry"]["n_layer"] == info["n_layer"]
    assert env.header["source"]["layout_hash"] == info["layout_hash"]

    out = tmp_path / "state.out"
    dec = coldcodec.decode_file(enc, out)
    assert dec["bytes"] == info["size"]
    assert dec["same_bytes"] is False             # o miolo e' lossy (era o ponto)
    a = Path(info["path"]).read_bytes()
    b = out.read_bytes()
    assert len(a) == len(b)
    # estado recorrente/fitter (a cauda) e o cabecalho atravessam byte a byte
    assert a[info["tail_off"]:] == b[info["tail_off"]:]
    assert a[:info["offsets"][("k", 0)]] == b[:info["offsets"][("k", 0)]]
    # pontas: as 8 primeiras e as 8 ultimas linhas de cada bloco ficam em q8_0
    for (which, layer), off in info["offsets"].items():
        cabeca = a[off:off + 8 * ROW_BYTES]
        cauda = a[off + (info["cells"] - 8) * ROW_BYTES:off + info["cells"] * ROW_BYTES]
        assert cabeca == b[off:off + 8 * ROW_BYTES]
        assert cauda == b[off + (info["cells"] - 8) * ROW_BYTES:
                          off + info["cells"] * ROW_BYTES]
    # miolo: mudou (foi recomprimido) mas com o tamanho exato da origem
        assert a[off + 20 * ROW_BYTES:off + 21 * ROW_BYTES] != \
            b[off + 20 * ROW_BYTES:off + 21 * ROW_BYTES]


def test_envelope_mais_bits_comprime_menos(tmp_path):
    info = _blob(tmp_path / "state.bin", cells=200, n_layer=4)
    tamanhos = {}
    for codec in ("tq2", "tq3", "tq4", "tq5"):
        enc = tmp_path / ("s.%s" % codec)
        hdr = coldcodec.encode_file(info["path"], enc, codec=codec, dim=128,
                                    first_n=8, last_n=8)
        tamanhos[codec] = hdr["dst_size"]
    assert tamanhos["tq2"] < tamanhos["tq3"] < tamanhos["tq4"] < tamanhos["tq5"]


def test_envelope_sem_pontas_comprime_mais(tmp_path):
    info = _blob(tmp_path / "state.bin", cells=200, n_layer=2)
    sem = coldcodec.encode_file(info["path"], tmp_path / "sem.kvqc", codec="tq4", dim=128,
                                first_n=0, last_n=0)
    com = coldcodec.encode_file(info["path"], tmp_path / "com.kvqc", codec="tq4", dim=128,
                                first_n=64, last_n=64)
    assert sem["dst_size"] < com["dst_size"]
    assert sem["verbatim_rows"] == 0 and com["verbatim_rows"] == 2 * 64


# ---------------------------------------------------------------------------
# 3) recusa cruzada (sempre antes do payload)
# ---------------------------------------------------------------------------


def test_decode_recusa_codec_diferente_do_esperado(tmp_path):
    info = _blob(tmp_path / "state.bin")
    enc = tmp_path / "state.kvqc"
    coldcodec.encode_file(info["path"], enc, codec="tq4", dim=128, first_n=8, last_n=8)
    with pytest.raises(coldcodec.CodecRefused, match="esperava"):
        coldcodec.decode_file(enc, tmp_path / "out.bin", expect_codec="tq3")


def test_decode_recusa_tag_de_codec_desconhecida(tmp_path):
    info = _blob(tmp_path / "state.bin")
    enc = tmp_path / "state.kvqc"
    coldcodec.encode_file(info["path"], enc, codec="tq4", dim=128, first_n=8, last_n=8)
    dados = bytearray(enc.read_bytes())
    dados[6] = 99                                 # tag do codec
    enc.write_bytes(dados)
    with pytest.raises(coldcodec.CodecRefused, match="tag de codec"):
        coldcodec.probe(enc)


def test_decode_recusa_arquivo_que_nao_e_envelope(tmp_path):
    info = _blob(tmp_path / "state.bin")
    with pytest.raises(coldcodec.CodecRefused, match="nao e' um envelope"):
        coldcodec.decode_file(info["path"], tmp_path / "out.bin")


def test_decode_recusa_versao_de_envelope_futura(tmp_path):
    info = _blob(tmp_path / "state.bin")
    enc = tmp_path / "state.kvqc"
    coldcodec.encode_file(info["path"], enc, codec="tq3", dim=128, first_n=8, last_n=8)
    dados = bytearray(enc.read_bytes())
    dados[4:6] = (2).to_bytes(2, "little")
    enc.write_bytes(dados)
    with pytest.raises(coldcodec.CodecRefused, match="versao de envelope"):
        coldcodec.probe(enc)


def test_decode_recusa_payload_corrompido(tmp_path):
    info = _blob(tmp_path / "state.bin")
    enc = tmp_path / "state.kvqc"
    coldcodec.encode_file(info["path"], enc, codec="tq4", dim=128, first_n=8, last_n=8)
    dados = bytearray(enc.read_bytes())
    meio = len(dados) // 2
    dados[meio] ^= 0xFF
    enc.write_bytes(dados)
    with pytest.raises(coldcodec.CodecRefused):
        coldcodec.decode_file(enc, tmp_path / "out.bin")


def test_probe_nao_le_o_payload(tmp_path):
    """`probe` responde so' com o cabecalho: payload truncado nao impede o diagnostico."""
    info = _blob(tmp_path / "state.bin")
    enc = tmp_path / "state.kvqc"
    coldcodec.encode_file(info["path"], enc, codec="tq3", dim=128, first_n=8, last_n=8)
    dados = enc.read_bytes()
    header_len = int.from_bytes(dados[8:12], "little")
    truncado = tmp_path / "cortado.kvqc"
    # cabecalho inteiro + 100 B de payload: o `probe` responde, o `decode` recusa
    truncado.write_bytes(dados[:12 + header_len + 100])
    assert coldcodec.probe(truncado).codec == "tq3"
    with pytest.raises(coldcodec.CodecRefused):
        coldcodec.decode_file(truncado, tmp_path / "out.bin")


def test_encode_recusa_codec_invalido(tmp_path):
    info = _blob(tmp_path / "state.bin")
    with pytest.raises(coldcodec.CodecRefused, match="codec"):
        coldcodec.encode_file(info["path"], tmp_path / "x.kvqc", codec="tq9")
    # t2759: `none` passou a ser um codec VALIDO (envelope cru), mas exige companhia —
    # recorrente codado ou corte de checkpoints; sem ela e' recusa, nao envelope inutil.
    with pytest.raises(coldcodec.CodecRefused, match="envelope cru"):
        coldcodec.encode_file(info["path"], tmp_path / "y.kvqc", codec="none")


def test_encode_recusa_geometria_que_nao_fecha(tmp_path):
    """`dim` que nao divide a linha do store e' recusa, nunca "quase certo"."""
    info = _blob(tmp_path / "state.bin")
    with pytest.raises(coldcodec.CodecRefused, match="nao fecha vetores"):
        coldcodec.encode_file(info["path"], tmp_path / "x.kvqc", codec="tq4", dim=48)


# ---------------------------------------------------------------------------
# 4) determinismo entre processos
# ---------------------------------------------------------------------------


def _encode_em_subprocesso(src: Path, dst: Path) -> str:
    """Roda o encode num interpretador novo (o determinismo do brief e' entre processos)."""
    raiz = Path(__file__).resolve().parents[1]
    codigo = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "from pool_proxy import coldcodec\n"
        "coldcodec.encode_file(%r, %r, codec='tq4', dim=128, seed=0, first_n=8, last_n=8)\n"
        % (str(raiz), str(src), str(dst))
    )
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "0"
    subprocess.run([sys.executable, "-c", codigo], check=True, capture_output=True,
                   env=env, timeout=600)
    return hashlib.sha256(dst.read_bytes()).hexdigest()


def test_determinismo_entre_processos(tmp_path):
    info = _blob(tmp_path / "state.bin", cells=64)
    a = _encode_em_subprocesso(Path(info["path"]), tmp_path / "a.kvqc")
    b = _encode_em_subprocesso(Path(info["path"]), tmp_path / "b.kvqc")
    assert a == b


# ---------------------------------------------------------------------------
# 5) o plugin do cofre (demote/promote)
# ---------------------------------------------------------------------------


def test_cofre_com_codec_demove_e_promove(tmp_path):
    hot = tmp_path / "hot"
    hot.mkdir()
    info = _blob(hot / "unit-rtx3090-27b-0-abc.bin", cells=64, ext=0)
    cold = _cold(hot, codec="tq3", codec_first_n=8, codec_last_n=8)
    cold.start()
    try:
        rec = _Rec("sess-1", board="rtx3090-27b", slot=0)
        assert cold.demote(rec, Path(info["path"]), "lru") == DEFERRED
        assert cold.wait_idle(30.0)
        done = cold.drain()
        assert done and done[0]["ok"], done
        ref = done[0]["ref"]
        assert ref["codec"] == "tq3"
        assert ref["stored"] < ref["size"]          # o frio ocupa menos que o quente
        assert cold.stats()["codec_writes"] == 1
        assert cold.stats()["codec_bytes_out"] < cold.stats()["codec_bytes_in"]

        # o manifest da geracao grava o codec (e' o que o leitor usa para escolher)
        gen = Path(cold.levels[0].dir) / ref["generation"]
        manifest = json.loads((gen / "manifest.json").read_text())
        assert manifest["codec"] == "tq3"
        assert manifest["codec_info"]["bits"] == 3
        assert manifest["codec_info"]["first_n"] == 8
        assert (gen / "state.bin").read_bytes()[:4] == coldcodec.MAGIC

        # o quente sai (o KV vive num lugar so') e a promocao devolve um blob valido
        Path(info["path"]).unlink()
        rec.v4_cold = ref
        out = cold.promote(rec)
        assert out is not None, cold.last_error
        novo = Path(hot.name) if False else Path(cold.hot_dir) / out["filename"]
        assert novo.stat().st_size == info["size"]
        assert blobv4.parse(novo).kv_end == info["kv_end"]
        assert cold.stats()["codec_promotes"] == 1
    finally:
        cold.close()


def test_cofre_sem_codec_mantem_a_copia_crua(tmp_path):
    hot = tmp_path / "hot"
    hot.mkdir()
    info = _blob(hot / "unit-x-0-1.bin", cells=16, n_layer=1)
    cold = _cold(hot, codec="none")
    cold.start()
    try:
        rec = _Rec("sess-2")
        assert cold.demote(rec, Path(info["path"]), "lru") == DEFERRED
        assert cold.wait_idle(30.0)
        ref = cold.drain()[0]["ref"]
        assert ref["codec"] == "none"
        assert ref["stored"] == ref["size"]
        gen = Path(cold.levels[0].dir) / ref["generation"]
        assert json.loads((gen / "manifest.json").read_text())["codec"] == "none"
        # copia crua = bytes identicos a origem
        assert (gen / "state.bin").read_bytes() == Path(info["path"]).read_bytes()
    finally:
        cold.close()


def test_cofre_cai_na_copia_crua_quando_o_codec_recusa(tmp_path):
    """Blob que nao e' estado v4 (lixo) nao pode fazer a sessao ser perdida."""
    hot = tmp_path / "hot"
    hot.mkdir()
    lixo = hot / "unit-x-0-2.bin"
    lixo.write_bytes(b"nao-e-um-estado-v4" + bytes(range(256)) * 8)
    cold = _cold(hot, codec="tq3")
    cold.start()
    try:
        rec = _Rec("sess-3")
        assert cold.demote(rec, lixo, "lru") == DEFERRED
        assert cold.wait_idle(30.0)
        done = cold.drain()
        assert done and done[0]["ok"], done
        ref = done[0]["ref"]
        assert ref["codec"] == "none"               # fallback: copia crua
        assert ref["stored"] == ref["size"]
        stats = cold.stats()
        assert stats["codec_fallbacks"] == 1
        assert stats["codec_writes"] == 0
        gen = Path(cold.levels[0].dir) / ref["generation"]
        assert (gen / "state.bin").read_bytes() == lixo.read_bytes()
    finally:
        cold.close()


def test_stats_publica_o_codec(tmp_path):
    cold = _cold(tmp_path, codec="tq4")
    stats = cold.stats()
    assert stats["codec"] == "tq4"
    for chave in ("codec_writes", "codec_promotes", "codec_refusals", "codec_fallbacks",
                  "codec_bytes_in", "codec_bytes_out"):
        assert chave in stats


def test_config_valida_a_tag_do_codec():
    from pool_proxy import config as cfgmod

    def raw(**cold):
        return {"models": ["local/pool"],
                "backends": [{"name": "rtx3090-27b", "url": "http://127.0.0.1:8001",
                              "np": 1, "ctx_max": 131072}],
                "settings": {"units": {"scheduler": {"vault": {"cold": cold}}}}}

    cfg = cfgmod.from_dict(raw(codec="tq3", codec_dim=128, codec_first_n=256,
                              codec_last_n=512))
    cold = cfg.settings.units.scheduler.vault.cold
    assert cold.codec == "tq3" and cold.codec_dim == 128
    with pytest.raises(ValueError, match="codec deve ser"):
        cfgmod.from_dict(raw(codec="tq9"))
    with pytest.raises(ValueError, match="codec_dim"):
        cfgmod.from_dict(raw(codec="tq3", codec_dim=96))
    with pytest.raises(ValueError, match="codec_seed"):
        cfgmod.from_dict(raw(codec="tq3", codec_seed=-1))
    with pytest.raises(ValueError, match="codec_first_n"):
        cfgmod.from_dict(raw(codec="tq3", codec_first_n=-5))
    # default continua `none` (rollback = caminho de hoje)
    default = cfgmod.from_dict(raw())
    assert default.settings.units.scheduler.vault.cold.codec == "none"
