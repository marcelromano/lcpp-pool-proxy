"""t2786 — backend do codec do frio: declarado, verificado na subida e publicado no `/stats`.

O que aconteceu (t2785 §2.4 e §3): a chave `codec_recurrent: bf16` no control-host era um **no-op
silencioso**. O venv de producao (`/opt/pool-proxy/.venv`) nao tem numpy e o host nao tem o
kernel nativo (`libtqkern*.so`); o `coldcodec.encode_file` detectava a ausencia, rebaixava
`recurrent` para `none` **com um WARNING** e o cofre caia na copia crua. O `/stats` continuava
publicando `codec_recurrent: bf16`, a taxa de `stored` nao mudava um byte (301 370 919 B, o
tamanho de hoje) e nenhum alerta olhava para `codec_fallbacks`. Ligar a chave naquele host era
indistinguivel de nao ligar.

A regra que este modulo faz valer: **chave de codec ligada exige backend NESTE host** —
`native` (`libtqkern`, preferido: ~139 MB/s, `tools/build_tqkern.sh`) ou `numpy` (`tqfast.py`,
25-55 MB/s, declarado em `requirements.txt`). O caminho **puro** (0,1 MB/s) continua sendo a
referencia de correcao dos testes, mas nao e' backend de producao: nao cabe no `demote` de um
slot de 3,3 GiB. Sem `native` e sem `numpy`:

* `preflight()` **recusa a subida** do pool (`cli.main` -> `EXIT_CODEC_NO_BACKEND`), com a
  mensagem que diz qual chave esta' ligada, o que falta e como consertar;
* `/stats.scheduler.vault.cold.codec_backend` publica o veredito **sempre** (ligado ou nao),
  para o painel/alerta ler `ok: false` em vez de `codec_recurrent: bf16` mentindo;
* o `ColdVault` continua **nunca perdendo sessao**: a recusa do encode cai na copia crua, mas
  agora contada em `codec_no_backend` e logada em ERROR (antes: WARNING e `codec_fallbacks`
  generico).

Rollback sem trocar o binario: `POOL_CODEC_PREFLIGHT=0` — o pool sobe, o journal ganha um
ERROR e o `/stats` publica `enforced: false` + `ok: false`. Degradar continua possivel, mas
nunca **mudo**.

Quem consome: `pool_proxy/cli.py` (subida), `vaultcold.ColdVault`/`kvtier_api.NullColdVault`
(`/stats`) e `tools/codec_smoke.py` (portao de pre-deploy). Nada aqui instala dependencia nem
compila nada: a declaracao esta' em `requirements.txt` e o kernel e' um passo explicito de
build (`docs/codec-backend.md`).
"""
from __future__ import annotations

import logging
import os
from typing import Any

log = logging.getLogger("pool_proxy.codec_backend")

#: Env de rollback: `0` faz o pool subir mesmo com chave de codec sem backend (degrada de
#: forma VISIVEL: ERROR no journal + `ok: false`/`enforced: false` no `/stats`).
ENV = "POOL_CODEC_PREFLIGHT"

#: rc da `cli.main` quando uma chave de codec ligada nao tem backend (3 = guard do cofre).
EXIT_CODEC_NO_BACKEND = 4

#: O que a chave exige, em uma linha (vai para a mensagem e para o `/stats`).
REQUIREMENT = "kernel nativo (tools/build_tqkern.sh) ou numpy"

#: Chaves de `units.scheduler.vault.cold` que exigem backend neste host. `codec_checkpoints`
#: **nao** entra: `last` sem codec e' o `trim_checkpoints`, copia literal de bytes.
KEY_LINE = "codec"
KEY_RECURRENT = "codec_recurrent"
NONE = "none"

#: Estados do veredito (`/stats.scheduler.vault.cold.codec_backend.state`).
STATE_OK = "ok"
STATE_MISSING = "falta-backend"
STATE_NONE = "sem-codec"
STATE_OFF = "desligado"
STATE_UNKNOWN = "nao-verificado"

#: Cache da sondagem (`probe`): importar numpy/kernel a cada `/stats` seria desperdicio, e a
#: lista de arquivos do host nao muda sem um restart (o deploy reinicia a unit).
_CACHE: dict[str, Any] = {}


class CodecNoBackend(RuntimeError):
    """Chave de codec ligada sem backend neste host (nativo nem numpy)."""


# ------------------------------------------------------------------ config
def enforced() -> bool:
    """`POOL_CODEC_PREFLIGHT=0` desliga a recusa da subida (o `/stats` continua honesto)."""
    return os.environ.get(ENV, "1").strip() != "0"


def cold_of(cfg: Any = None) -> Any:
    """Bloco `units.scheduler.vault.cold` — aceita a `Config` inteira ou o proprio bloco."""
    if cfg is None:
        return None
    if hasattr(cfg, "codec") or hasattr(cfg, "codec_recurrent"):
        return cfg
    settings = getattr(cfg, "settings", cfg)
    units = getattr(settings, "units", None)
    scheduler = getattr(units, "scheduler", None)
    vault = getattr(scheduler, "vault", None)
    return getattr(vault, "cold", None)


def requested(cold_cfg: Any) -> list[dict]:
    """Chaves de codec ligadas na config, na forma do `/stats` (`[]` = nenhuma)."""
    if cold_cfg is None:
        return []
    out: list[dict] = []
    for key, needs in ((KEY_LINE, "kernel vetorial do TurboQuant"), (KEY_RECURRENT, "bf16")):
        valor = str(getattr(cold_cfg, key, NONE) or NONE).strip().lower()
        if valor and valor != NONE:
            out.append({"key": key, "value": valor, "needs": needs})
    return out


# ------------------------------------------------------------------ sondagem
def probe(*, refresh: bool = False) -> dict:
    """O que ESTE host tem: `{'native': bool, 'numpy': bool, 'best': 'native'|'numpy'|'none'}`.

    Importa `tqkern_native` (ctypes, stdlib) e — so' aqui, nunca no import do modulo — o numpy.
    Um `.so` presente mas quebrado nao vira backend: `load()` levanta `KernelUnavailable` e o
    motivo fica em `native_error` (o codigo do codec faria o mesmo, em silencio).
    """
    if _CACHE.get("probe") is not None and not refresh:
        return dict(_CACHE["probe"])
    native, native_path, native_error = False, "", ""
    try:
        from . import tqkern_native
    except Exception as exc:                      # noqa: BLE001 - ambiente
        native_error = "%s: %s" % (type(exc).__name__, exc)
    else:
        try:
            lib = tqkern_native.load()
        except Exception as exc:                  # noqa: BLE001 - .so quebrado
            native_error = "%s: %s" % (type(exc).__name__, exc)
        else:
            native = lib is not None
            if native:
                caminho = tqkern_native.find_library()
                native_path = str(caminho) if caminho else ""
    numpy_ok, numpy_version, numpy_error = False, "", ""
    try:
        import numpy as _np                        # noqa: PLC0415 - opcional de proposito
    except Exception as exc:                      # noqa: BLE001 - ambiente
        numpy_error = "%s: %s" % (type(exc).__name__, exc)
    else:
        numpy_ok = True
        numpy_version = str(getattr(_np, "__version__", ""))
    info = {
        "native": native,
        "native_path": native_path,
        "native_error": native_error,
        "numpy": numpy_ok,
        "numpy_version": numpy_version,
        "numpy_error": numpy_error,
        "best": "native" if native else ("numpy" if numpy_ok else "none"),
    }
    _CACHE["probe"] = info
    return dict(info)


def available() -> bool:
    """Atalho: ha' backend (`native` ou `numpy`) neste host?"""
    return probe()["best"] != "none"


# ------------------------------------------------------------------ veredito
def check(cold_cfg: Any = None, *, refresh: bool = False) -> dict:
    """Veredito do codec para um bloco `vault.cold` — **nunca levanta** (vai para o `/stats`).

    Estados: `desligado` (flag off: nada demove, a chave e' inerte), `sem-codec` (nenhuma
    chave ligada — copia crua/trim, que nao precisa de backend), `ok` e `falta-backend`.
    `ok` e' a verdade do host independente de `enforced`; `enforced` diz se a subida recusaria.
    """
    report: dict[str, Any] = {
        "state": STATE_NONE,
        "ok": True,
        "enforced": enforced(),
        "backend": None,
        "native": False,
        "native_path": "",
        "native_error": "",
        "numpy": False,
        "numpy_version": "",
        "requirement": REQUIREMENT,
        "keys": [],
        "missing": [],
        "detail": "",
        "env": ENV,
    }
    if cold_cfg is None:
        report.update(state=STATE_OFF,
                      detail="sem bloco `units.scheduler.vault.cold` (nada a verificar)")
        return report
    chaves = requested(cold_cfg)
    report["keys"] = chaves
    if not chaves:
        report["detail"] = "nenhuma chave de codec ligada (copia crua/trim: sem backend)"
        return report
    if not bool(getattr(cold_cfg, "enabled", False)):
        report.update(state=STATE_OFF,
                      detail="chave de codec na config, mas `vault.cold.enabled: false` "
                             "(nada demove — o backend so' sera' exigido quando ligar)")
        return report
    info = probe(refresh=refresh)
    report.update(backend=info["best"], native=info["native"], native_path=info["native_path"],
                  native_error=info.get("native_error", ""),
                  numpy=info["numpy"], numpy_version=info["numpy_version"])
    missing = [f"{c['key']}={c['value']}" for c in chaves]
    if info["best"] == "none":
        report.update(state=STATE_MISSING, ok=False, missing=missing,
                      detail="chave de codec ligada SEM backend: %s (falta %s)"
                             % (", ".join(missing), REQUIREMENT))
        if info.get("native_error"):
            report["detail"] += "; kernel: %s" % info["native_error"]
        if info.get("numpy_error"):
            report["detail"] += "; numpy: %s" % info["numpy_error"]
    else:
        onde = ("kernel nativo em %s" % info["native_path"] if info["best"] == "native"
                else "numpy %s" % (info["numpy_version"] or "?"))
        report.update(state=STATE_OK, ok=True,
                      detail="backend %s (%s) para %s"
                             % (info["best"], onde, ", ".join(missing)))
    return report


def fix_hint(cold_cfg: Any = None) -> str:
    """Como consertar (mensagem de erro da subida) — depende do que a config pede."""
    chaves = ", ".join(c["key"] for c in requested(cold_cfg)) or "-"
    return ("instale o numpy no venv do pool "
            "(`/opt/pool-proxy/.venv/bin/pip install 'numpy>=1.26,<3'`, wheel de 15,7 MB, sem "
            "compilador) OU leve o kernel nativo (`bash tools/build_tqkern.sh --host <host>` e "
            "`/opt/pool-proxy/lib/libtqkern.so` + `.sha256` no deploy); para subir sem backend, "
            "desligue a chave (%s: none) ou use %s=0 (o /stats passa a publicar ok: false)"
            % (chaves, ENV))


def preflight(cfg: Any = None, *, refresh: bool = True) -> dict:
    """Guarda de subida: recusa o boot quando uma chave de codec ligada nao tem backend.

    Devolve o veredito (o mesmo do `/stats`) e guarda o ultimo em `last()`; levanta
    `CodecNoBackend` quando `enforced()` e o estado e' `falta-backend`.
    """
    cold_cfg = cold_of(cfg)
    report = check(cold_cfg, refresh=refresh)
    _CACHE["last"] = report
    if report["state"] == STATE_MISSING:
        msg = ("codec do frio: %s. O pool NAO sobe com uma chave de codec ligada sem backend "
               "(era o no-op silencioso da t2785 §2.4: o envelope saia do tamanho da copia "
               "crua e o /stats continuava dizendo bf16). %s." % (report["detail"],
                                                                  fix_hint(cold_cfg)))
        if report["enforced"]:
            log.error("codec_backend: %s", msg)
            raise CodecNoBackend(msg)
        log.error("codec_backend: %s=0 — subindo SEM backend; %s", ENV, msg)
    elif report["state"] == STATE_OK:
        log.info("codec_backend: %s", report["detail"])
    else:
        log.info("codec_backend: %s (%s)", report["state"], report["detail"])
    return report


def last() -> dict:
    """Ultimo veredito publicado (`{}` antes da subida) — diagnostico/teste."""
    return dict(_CACHE.get("last") or {})


def reset() -> None:
    """Esquece a sondagem e o ultimo veredito (testes; nada em producao chama isto)."""
    _CACHE.clear()
