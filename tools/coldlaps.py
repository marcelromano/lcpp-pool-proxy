#!/usr/bin/env python3
"""t2753 — preparo de CPU da janela: bracos do codec por volta, isolando o `bf16`.

O brief manda medir `codec_recurrent: bf16` em 1, 4 e 16 voltas de demote/promote julgado por
**margem**, e manter o `tq3` das linhas fora se ele compuser erro a partir da 4a volta. Para
o veredito ser atribuivel, os dois codecs vao em bracos SEPARADOS:

    b-trim.bin          corte dos checkpoints, sem codec       (controle do corte)
    b-bf16.bin          corte + `bf16` **in place** no recorrente (o bf16 sozinho)
    b-tq3-l{k}.bin      corte + `tq3` nas linhas, recorrente cru (`keep=last`)
    b-tq3bf16-l{k}.bin  corte + `tq3` nas linhas + `bf16` no recorrente (o envelope da proposta)

`bf16` in place = arredondar os tensores F32 do recorrente para bf16 e gravar de volta como
F32. E' **byte a byte o que o engine recebe** depois de `decode` de um envelope com o
recorrente em bf16 (a promocao le o F32 reconstruido), sem precisar de envelope: o arquivo
continua um estado v4 valido do mesmo tamanho, entao a atribuicao e' limpa (nao ha corte nem
recompressao de linhas no mesmo braco).

Tambem mede, **sem engine**, o NMSE por volta nas duas regioes:

* linhas q8_0 do store (o que o `tq3` toca) -> compoe;
* estado recorrente F32 (o que o `bf16` toca) -> e' ponto fixo (o t2738 mediu 2,696e-06 em
  1/2/4/8/16 voltas); aqui a medida e' refeita e o ponto fixo e' **testado** (duas passadas).

Roda dentro da janela (o blob A so' existe depois do `save` do engine), em CPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
from pathlib import Path

from pool_proxy import blobv4, coldcodec, rsstate


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def nmse_rows(orig: bytes, novo: bytes) -> float:
    """NMSE dos valores q8_0 (escala fp16 + 32 int8), bloco a bloco."""
    if len(orig) != len(novo):
        return float("nan")
    num = den = 0.0
    for off in range(0, len(orig), 34):
        d1, d2 = struct.unpack_from("<e", orig, off)[0], struct.unpack_from("<e", novo, off)[0]
        q1 = struct.unpack_from("<32b", orig, off + 2)
        q2 = struct.unpack_from("<32b", novo, off + 2)
        for a, b in zip(q1, q2):
            va, vb = a * d1, b * d2
            num += (va - vb) ** 2
            den += va * va
    return num / den if den else float("nan")


def nmse_f32(orig: bytes, novo: bytes) -> float:
    if len(orig) != len(novo):
        return float("nan")
    pa = struct.unpack("<%df" % (len(orig) // 4), orig)
    pb = struct.unpack("<%df" % (len(novo) // 4), novo)
    num = den = 0.0
    for a, b in zip(pa, pb):
        num += (a - b) ** 2
        den += a * a
    return num / den if den else float("nan")


def ler(path: Path, inicio: int, fim: int) -> bytes:
    with open(path, "rb") as fh:
        fh.seek(inicio)
        return fh.read(fim - inicio)


#: Teto da amostra de linhas q8_0 (4 MB ja' tem 123 mil blocos no blob real do 35B).
AMOSTRA_LINHAS = (2 << 20) // 34 * 34
#: Teto da amostra do estado recorrente F32.
AMOSTRA_REC = (4 << 20) // 4 * 4


def regioes(path: Path) -> dict:
    """Onde estao as linhas q8_0 do store e a cauda recorrente (payload + checkpoints).

    A amostra das linhas sai dos **blocos** do layout (`blobv4`), nao de um range continuo:
    entre dois blocos ha cabecalho/posicoes, e medir NMSE neles seria ruido de bytes que o
    codec nao toca (com o range continuo o denominador podia zerar e o NMSE virar NaN).
    """
    lay = blobv4.parse(path)
    with open(path, "rb") as fh:
        spans, _info = coldcodec._tail_plan(rsstate.file_reader(fh), lay,
                                            lay.size, coldcodec.CKPT_KEEP_ALL)
    f32 = [(off, length) for kind, off, length in spans if kind == "f32"]
    partes, total = [], 0
    for block in lay.blocks:
        if total >= AMOSTRA_LINHAS:
            break
        # `take` fecha em bloco q8_0 (34 B): o NMSE le 34 bytes por bloco e um pedaco
        # desalinhado estourava `struct.unpack_from` (foi o erro da 1a janela, t2753)
        take = min(block.size, AMOSTRA_LINHAS - total) // 34 * 34
        if take <= 0:
            break
        partes.append((block.offset, take))
        total += take
    return {"layout": lay, "linhas": partes, "linhas_bytes": total,
            "linhas_fim": max(b.offset + b.size for b in lay.blocks),
            "f32": f32,
            "rec_bytes": sum(length for _off, length in f32)}


def amostra_linhas(path: Path, partes) -> bytes:
    return b"".join(ler(path, off, off + take) for off, take in partes)


def amostra_rec(path: Path, f32, limite: int = AMOSTRA_REC) -> bytes:
    """Bytes F32 do recorrente, span a span (entre eles ha `raw` que o codec nao toca)."""
    partes, total = [], 0
    for off, length in f32:
        if total >= limite:
            break
        take = min(length, limite - total)
        partes.append(ler(path, off, off + take))
        total += take
    return b"".join(partes)


def quantiza_bf16_inplace(src: Path, dst: Path) -> dict:
    """Arredonda cada tensor F32 do recorrente para bf16 e grava o estado v4 de volta."""
    info = regioes(src)
    buf = bytearray(src.read_bytes())
    convertidos = 0
    for off, length in info["f32"]:
        pedaco = bytes(buf[off:off + length])
        buf[off:off + length] = coldcodec._bf16_to_f32(coldcodec._f32_to_bf16(pedaco))
        convertidos += length
    dst.write_bytes(bytes(buf))
    return {"f32_bytes": convertidos, "spans": len(info["f32"])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="blob A salvo pelo engine (estado vivo)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--voltas", default="1,4,16")
    ap.add_argument("--codec", default="tq3")
    ap.add_argument("--first-n", type=int, default=256)
    ap.add_argument("--last-n", type=int, default=512)
    args = ap.parse_args(argv)
    alvos = sorted({int(v) for v in args.voltas.split(",") if v.strip()})
    src = Path(args.src)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res: dict = {"src": str(src), "src_size": src.stat().st_size, "voltas": alvos,
                 "casos": {}, "t0": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    # ---------------------------------------------------------------- 1. corte puro
    t = time.monotonic()
    trim = out / "b-trim.bin"
    corte = coldcodec.trim_checkpoints(str(src), str(trim), keep="last")
    res["casos"]["trim"] = {"file": trim.name, "size": trim.stat().st_size,
                            "s": round(time.monotonic() - t, 2), "sha256": sha(trim),
                            **{k: corte[k] for k in ("checkpoints", "checkpoints_source",
                                                     "checkpoints_dropped",
                                                     "checkpoint_bytes_dropped",
                                                     "checkpoint_pos_max")}}

    reg = regioes(trim)
    amostra = reg["linhas_bytes"]
    linhas0 = amostra_linhas(trim, reg["linhas"])
    rec0 = amostra_rec(trim, reg["f32"])
    rec_len = len(rec0) // 4 * 4
    res["amostras"] = {"linhas": amostra, "blocos": len(reg["linhas"]), "recorrente": rec_len,
                       "recorrente_f32_bytes": reg["rec_bytes"], "regioes_f32": len(reg["f32"])}

    # ---------------------------------------------------------------- 2. bf16 sozinho
    t = time.monotonic()
    bf16 = out / "b-bf16.bin"
    q = quantiza_bf16_inplace(trim, bf16)
    # ponto fixo: quantizar de novo NAO pode mudar um byte (bf16 -> f32 -> bf16 e' identidade)
    bf16b = out / ".b-bf16-2.bin"
    quantiza_bf16_inplace(bf16, bf16b)
    fixo = sha(bf16b) == sha(bf16)
    bf16b.unlink()
    res["casos"]["bf16"] = {"file": bf16.name, "size": bf16.stat().st_size,
                            "s": round(time.monotonic() - t, 3),
                            "linhas_nmse": nmse_rows(linhas0,
                                                     amostra_linhas(bf16, reg["linhas"])),
                            "recorrente_nmse": nmse_f32(rec0, amostra_rec(bf16, reg["f32"]))
                            if reg["f32"] else None,
                            "ponto_fixo": bool(fixo), "sha256": sha(bf16), **q}
    # o `bf16` e' in place (o arquivo tem o mesmo tamanho do corte, de proposito: e' o estado
    # que o engine recebe). O que o cofre GRAVARIA e' o tamanho menos metade do recorrente.
    res["casos"]["bf16"]["size_codec_estimado"] = int(
        bf16.stat().st_size - res["casos"]["bf16"]["f32_bytes"] // 2)
    res["casos"]["bf16"]["ratio_estimado"] = round(
        src.stat().st_size / res["casos"]["bf16"]["size_codec_estimado"], 4)

    # ---------------------------------------------------------------- 3. voltas tq3 / tq3+bf16
    # `trim` e' um braco: as voltas trabalham numa copia de trabalho e nunca o sobrescrevem
    # (a versao anterior fazia `nxt.replace(atual)` com `atual == trim` na 1a volta e apagava
    # o proprio corte, que e' o controle do teste).
    for familia, recorrente in (("tq3", "none"), ("tq3bf16", "bf16")):
        atual = trim
        salvos: list = []
        for volta in range(1, (max(alvos) if alvos else 1) + 1):
            env = out / (".%s-l%d.kvqc" % (familia, volta))
            nxt = out / (".%s-l%d.bin" % (familia, volta))
            t = time.monotonic()
            enc = coldcodec.encode_file(str(atual), str(env), codec=args.codec, dim=128,
                                        first_n=args.first_n, last_n=args.last_n,
                                        recurrent=recorrente, keep_checkpoints="last")
            dec = coldcodec.decode_file(str(env), str(nxt), expect_codec=args.codec,
                                        verify=True)
            env.unlink()
            if atual != trim and atual not in salvos:
                atual.unlink()          # copia de trabalho intermediaria, nao e' braco
            if volta in alvos:
                final = out / ("b-%s-l%d.bin" % (familia, volta))
                nxt.replace(final)
                salvos.append(final)
                atual = final
                entrar = {"file": final.name, "size": final.stat().st_size,
                          "s": round(time.monotonic() - t, 2), "sha256": sha(final),
                          "linhas_nmse": nmse_rows(linhas0,
                                                   amostra_linhas(final, reg["linhas"])),
                          # `size`/`ratio` do braco sao os do ENVELOPE (o que o cofre grava);
                          # o arquivo decodificado tem sempre o tamanho do corte.
                          "size": int(enc["dst_size"]),
                          "state_size": int(final.stat().st_size),
                          "sha256_state": sha(final),
                          "ratio": round(src.stat().st_size / int(enc["dst_size"]), 4)}
                # o recorrente e' medido em TODO braco: e' o que prova que o `tq3` so' toca
                # nas linhas (nmse 0) e que o `bf16` so' toca no recorrente (linhas 0)
                if reg["f32"]:
                    entrar["recorrente_nmse"] = nmse_f32(rec0, amostra_rec(final, reg["f32"]))
                entrar["decode"] = {k: dec[k] for k in ("codec", "bytes", "same_bytes")}
                res["casos"]["%s_l%d" % (familia, volta)] = entrar
            else:
                atual = nxt
        if atual != trim and atual not in salvos:
            atual.unlink()
        atual = trim

    res["casos"]["orig"] = {"file": "b-orig.bin", "size": src.stat().st_size,
                            "sha256": sha(src), "linhas_nmse": 0.0,
                            "recorrente_nmse": 0.0}
    res["s"] = round(time.monotonic() - t, 2)
    (out / "laps.json").write_text(json.dumps(res, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
