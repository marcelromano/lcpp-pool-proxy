#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""codec_smoke.py — t2786: prova, ANTES do deploy, que uma chave de codec tem backend.

A t2785 §2.4 mediu a classe de defeito: no control-host (`/opt/pool-proxy/.venv` sem numpy, host sem
`libtqkern*.so`) ligar `codec_recurrent: bf16` **nao mudava um byte** do envelope. O
`coldcodec.encode_file` rebaixava o codec para `none` com um WARNING, o cofre copiava cru e o
`/stats` continuava dizendo `bf16` — nenhum alerta olhava para `codec_fallbacks`. A suite
rapida nao pega isso: no Windows de desenvolvimento o numpy existe, e o gate roda em
`tmp_path`; o defeito mora no **host**.

Este smoke fecha o buraco rodando a conversao de VERDADE, no interpretador e na arvore do
deploy, no mesmo host onde o pool vai subir:

  1. carrega a config real com o parser real (`config.load`) e pergunta quais chaves de codec
     estao ligadas em `units.scheduler.vault.cold` (`codec`, `codec_recurrent`);
  2. se nenhuma esta' ligada (ou a flag `enabled` esta' off), nao ha' o que exigir: verde —
     `codec_checkpoints: last` sem codec e' `trim_checkpoints`, copia literal de bytes;
  3. se alguma esta' ligada, sonda o backend do host (`codec_backend.probe`) **e** exercita o
     caminho real do codec: F32 -> BF16 -> F32 pelo mesmo `coldcodec` que o cofre usa. Um
     `.so` presente mas quebrado, ou um numpy que importa e nao converte, reprovam;
  4. imprime a linha de veredito (`codec_backend: ...`), que e' o que o portao le'.

Rc: 0 backend presente (ou nenhuma chave ligada) · 10 chave ligada SEM backend na config que
exige (VERMELHO) · 12 nao consegui rodar (config/arvore/interpretador) · 2 uso.

Quem consome: `tools/predeploy_gate.py` (`PREDEPLOY-GATE VERMELHO` antes do deploy) e o
operador, que pode rodar a mao para diagnosticar (`python tools/codec_smoke.py --config
deploy/cold-bf16.snippet.yaml` com a chave ligada simula o caso do CT sem numpy).

O que NAO faz: deploy, restart, rede, git; nao instala dependencia (a declaracao esta' em
`requirements.txt` e o kernel em `tools/build_tqkern.sh`), nao escreve config, nao toca no
cofre de producao (a conversao e' em memoria, 8 bytes de F32).

Uso (do diretorio `containers/pool-proxy/`):

    python tools/codec_smoke.py                    # config viva apontada pelo repo
    python tools/codec_smoke.py --config deploy/config-t2318-combined.yaml
    python tools/codec_smoke.py --json             # 1 linha, schema codec-smoke/1
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

POOL = Path(__file__).resolve().parents[1]
if str(POOL) not in sys.path:                       # roda pelo CLI, fora do pacote instalado
    sys.path.insert(0, str(POOL))

#: Config do repositorio que o control-host usa como referencia da viva (t2503/t2318).
CONFIG_PADRAO = "deploy/config-t2318-combined.yaml"


def roundtrip(*, dim_bytes: int = 8) -> dict:
    """Exercita o caminho REAL do codec: F32 -> BF16 -> F32 pelo `coldcodec`.

    Devolve `{ok, backend, values, error}`. Nao depende de blob: o que a chave pede e' a
    conversao do estado recorrente, e ela e' a mesma em qualquer tamanho (`dim_bytes` = 2
    floats). O backend efetivo vem do proprio `coldcodec` (kernel nativo primeiro, numpy
    depois) — a mesma escolha que o `encode_file` faz em producao.
    """
    try:
        from pool_proxy import codec_backend, coldcodec, tqkern_native
    except Exception as exc:                    # noqa: BLE001 - CLI: rc, nao traceback
        return {"ok": False, "backend": "none", "values": 0,
                "error": "%s: %s" % (type(exc).__name__, exc)}
    info = codec_backend.probe()
    # Valores EXATOS em bf16 (1,0 / -2,5 / 0,0): a conversao tem de devolver os mesmos bits, e
    # os tamanhos tem de ser metade no encode e o dobro no decode (o invariante do envelope).
    # Escolher valores que nao arredondam e' de proposito: o smoke prova o CAMINHO, nao a
    # qualidade do arredondamento (essa e' a suite da t2735, com referencia propria).
    valores = [1.0, -2.5, 0.0]
    origem = b"".join(struct.pack("<f", v) for v in valores)
    try:
        codado = coldcodec._f32_to_bf16(origem)
        voltou = coldcodec._bf16_to_f32(codado)
    except Exception as exc:                    # noqa: BLE001 - sem backend = recusa
        return {"ok": False, "backend": info["best"], "values": len(valores),
                "error": "%s: %s" % (type(exc).__name__, exc)}
    esperado = valores
    largura = 4 * len(valores)
    if len(codado) != largura // 2 or len(voltou) != largura:
        return {"ok": False, "backend": info["best"], "values": len(valores),
                "error": "tamanhos inesperados (%d -> %d -> %d)"
                         % (len(origem), len(codado), len(voltou))}
    obtido = [struct.unpack_from("<f", voltou, i * 4)[0] for i in range(len(valores))]
    if obtido != esperado:
        return {"ok": False, "backend": info["best"], "values": len(valores),
                "error": "conversao divergiu (%r != %r)" % (obtido, esperado)}
    try:
        kernel = tqkern_native.find_library()
    except Exception:                           # noqa: BLE001 - so' rotulo
        kernel = None
    return {"ok": True, "backend": info["best"], "values": len(valores), "error": "",
            "native_path": str(kernel) if kernel else "",
            "numpy_version": info["numpy_version"]}


def smoke(config: str | Path = CONFIG_PADRAO) -> dict:
    """Veredito do codec para uma config (puro o bastante para teste).

    `{required, state, ok, backend, keys, missing, line, error}`. `required` = a config liga
    alguma chave de codec com `vault.cold.enabled: true` (o unico caso em que o host precisa de
    backend). `ok` e' `True` quando nada e' exigido OU quando o backend existe **e** converte.
    """
    from pool_proxy import codec_backend

    from pool_proxy import config as cfgmod

    real = cfgmod.load(str(config))              # parser real: chave desconhecida reprova
    cold = codec_backend.cold_of(real)
    chaves = codec_backend.requested(cold)
    ligado = bool(getattr(cold, "enabled", False)) if cold is not None else False
    requer = bool(chaves) and ligado
    base = {"required": requer, "state": codec_backend.STATE_NONE, "ok": True,
            "backend": None, "keys": chaves, "missing": [], "line": "", "error": ""}
    if not chaves:
        base.update(state=codec_backend.STATE_NONE,
                    line="codec_backend: nao exigido (nenhuma chave de codec ligada)",
                    error="")
        return base
    if not ligado:
        base.update(state=codec_backend.STATE_OFF,
                    line="codec_backend: nao exigido (chave na config, `vault.cold.enabled: "
                         "false`)")
        return base
    veredito = codec_backend.check(cold, refresh=True)
    base.update(state=veredito["state"], ok=veredito["ok"], backend=veredito["backend"],
                missing=veredito["missing"])
    # o que a config pede, na ordem em que ela pede (vale nos dois ramos: ok e falta-backend)
    alvo = ", ".join("%s=%s" % (c["key"], c["value"]) for c in veredito["keys"])
    if not veredito["ok"]:
        base.update(line="codec_backend: ausente (%s; falta %s)"
                         % (alvo, veredito["requirement"]),
                    error=veredito["detail"])
        return base
    # Backend presente nao e' prova: o caminho real tem de converter (um `.so` quebrado passa
    # pelo `find_library` e falha no `CDLL`; um numpy parcial quebra no primeiro `astype`).
    prova = roundtrip()
    base["proof"] = prova
    if not prova["ok"]:
        base.update(state=codec_backend.STATE_MISSING, ok=False,
                    missing=veredito["missing"],
                    line="codec_backend: backend %s NAO converteu" % veredito["backend"],
                    error=prova["error"])
        return base
    onde = prova.get("native_path") or ("numpy %s" % (prova.get("numpy_version") or "?"))
    base.update(state=codec_backend.STATE_OK, ok=True,
                line="codec_backend: %s (%s) para %s" % (veredito["backend"], onde, alvo),
                error="")
    return base


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="smoke do backend do codec do frio (t2786)")
    ap.add_argument("--config", default=str(POOL / CONFIG_PADRAO),
                    help=f"config a validar (default: {CONFIG_PADRAO})")
    ap.add_argument("--json", action="store_true", help="1 linha, schema codec-smoke/1")
    a = ap.parse_args(argv)
    try:
        res = smoke(a.config)
    except Exception as exc:                     # noqa: BLE001 - CLI: rc, nao traceback
        print(f"codec_smoke: nao rodei ({type(exc).__name__}: {exc})", file=sys.stderr)
        return 12
    if a.json:
        print(json.dumps({"schema": "codec-smoke/1", "config": str(a.config), **res},
                         ensure_ascii=False, sort_keys=True))
    else:
        print(res["line"])
        if res["error"]:
            print(f"  motivo: {res['error']}")
        if res["required"]:
            print("  exige backend neste host: kernel nativo (tools/build_tqkern.sh) ou numpy")
        else:
            print("  nada a exigir: nenhuma chave de codec ligada (copia crua/trim)")
    return 0 if res["ok"] else 10


if __name__ == "__main__":                       # pragma: no cover - entrada do CLI
    raise SystemExit(main())
