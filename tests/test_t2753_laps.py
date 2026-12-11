"""t2753 — bracos do codec do cofre por volta (`tools/coldlaps.py`).

O que esta suite tranca, no blob v4 sintetico do `kvblob_fixture` (com apendice `SCKP` real):

* o braco `bf16` e' **in place** no estado recorrente F32: mesmo tamanho do corte, **zero**
  mudanca nas linhas q8_0 do store, NMSE do recorrente na casa de 1e-6 e **ponto fixo**
  (quantizar de novo nao muda um byte) — e' o que faz 1, 4 e 16 voltas darem o mesmo numero
  (o t2738 mediu 2,696e-06 em todas as voltas);
* o braco `tq3` toca **so'** as linhas: recorrente intacto e NMSE das linhas crescendo com a
  volta (e' a composicao que o t2741 usou para deixar o `tq3` fora do ligado);
* o braco combinado (`tq3` + `bf16`) soma os dois efeitos, cada um na sua regiao.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

import coldlaps  # noqa: E402

from pool_proxy import coldcodec  # noqa: E402

from test_t2738_checkpoints import _blob  # noqa: E402


def _bf16_disponivel() -> bool:
    try:
        coldcodec._f32_to_bf16(b"\x00\x00\x80\x3f")
    except Exception:                                     # noqa: BLE001 - host sem kernel
        return False
    return True


needs_bf16 = pytest.mark.skipif(
    not _bf16_disponivel(),
    reason="host sem kernel nativo/numpy para bf16 (o rx-host da janela tem)")


@needs_bf16
def test_bracos_isolam_bf16_nas_linhas_e_tq3_no_recorrente(tmp_path):
    src = _blob(tmp_path / "state.bin", checkpoints=3)
    rc = coldlaps.main(["--src", src["path"], "--out-dir", str(tmp_path),
                        "--voltas", "1,4", "--first-n", "0", "--last-n", "0"])
    assert rc == 0
    res = json.loads((tmp_path / "laps.json").read_text(encoding="utf-8"))
    trim = res["casos"]["trim"]
    bf16 = res["casos"]["bf16"]
    l1, l4 = res["casos"]["tq3_l1"], res["casos"]["tq3_l4"]
    c1, c4 = res["casos"]["tq3bf16_l1"], res["casos"]["tq3bf16_l4"]

    # corte: 3 -> 1 checkpoint, e o resto nao muda
    assert trim["checkpoints"] == 1 and trim["checkpoints_dropped"] == 2
    assert (tmp_path / "b-trim.bin").exists()

    # bf16 in place: mesmo tamanho, linhas intactas, recorrente ~1e-6 e ponto fixo
    assert bf16["size"] == trim["size"]
    assert bf16["linhas_nmse"] == 0.0
    # o fixture do repo usa multiplos de 0,25/0,5 — exatos em bf16; o que se cobra aqui e'
    # que o `bf16` nao piore o recorrente (o numero real do 35B e' 2,7e-06, medido na janela)
    assert 0.0 <= bf16["recorrente_nmse"] <= 1e-4
    assert bf16["ponto_fixo"] is True

    # tq3: as linhas compoem; o recorrente nao e' tocado
    assert l1["recorrente_nmse"] == 0.0 and l4["recorrente_nmse"] == 0.0
    assert 0.0 < l1["linhas_nmse"] < l4["linhas_nmse"]

    # combinado: as duas regioes, cada uma com o seu numero
    assert c1["linhas_nmse"] == pytest.approx(l1["linhas_nmse"], rel=0.01)
    assert 0.0 <= c1["recorrente_nmse"] <= 1e-4
    assert c4["recorrente_nmse"] == pytest.approx(c1["recorrente_nmse"], rel=0.05)


@needs_bf16
def test_bracos_gerados_sao_estados_v4_validos(tmp_path):
    """Todo braco tem de restaurar no engine: e' um estado v4 que reparseia."""
    src = _blob(tmp_path / "state.bin", checkpoints=3)
    coldlaps.main(["--src", src["path"], "--out-dir", str(tmp_path), "--voltas", "1,4",
                   "--first-n", "0", "--last-n", "0"])
    from pool_proxy import blobv4
    for nome in ("b-trim.bin", "b-bf16.bin", "b-tq3-l1.bin", "b-tq3-l4.bin",
                 "b-tq3bf16-l1.bin", "b-tq3bf16-l4.bin"):
        lay = blobv4.parse(str(tmp_path / nome))
        assert lay.version == 4
        assert lay.blocks, nome
