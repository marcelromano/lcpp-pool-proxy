#!/usr/bin/env python3
"""revisar_lentos.py — mede a frente lenta do pool e revisa `tests/cortados.json` (F-401).

POR QUE EXISTE
`tests/cortados.json` guarda o motivo e os segundos de cada arquivo que saiu do caminho
rapido (`-m fast`). O guarda estatico (`tests/test_cortados.py`) reprova quando a lista
envelhece (data de revisao vencida) — mas ele **nao mede**. Este runner e' a metade que mede:

  1. roda a FRENTE LENTA (`-m slow`) com `--junitxml` e soma o tempo por ARQUIVO;
  2. roda o CAMINHO RAPIDO (`-m fast`) e compara o wall com os `limiares` do JSON
     (`fast_ct` no CT/Linux; `fast_windows` onde o spawn de processo infla tudo);
  3. imprime a tabela e sinaliza *drift* (medido > max(1,5x declarado, declarado+5 s)).
     Drift nao e' falha de teste: e' o aviso de que o corte mudou de custo e o JSON esta'
     velho.

`--atualizar` regrava `segundos`/`medido_em`/`onde`/`revisao` (so' no CT/Linux: a medicao
oficial e' la'; no Windows o spawn de processo domina e o numero e' fumaca, t2496/F-268).
Recusa atualizar com suite vermelha (fora das `falhas_base` declaradas): numero de execucao
quebrada nao entra na tabela.

GENERICO: `--raiz` e `--ledger` permitem apontar outra suite que use o mesmo schema
`testes-cortados/1` (o pool e' o primeiro consumidor; `scripts/coord/tests/` tem o seu).

USO (do diretorio `containers/pool-proxy/`, Python do `.venv`)

    python tools/revisar_lentos.py                      # mede e confere (rc 1 em drift)
    python tools/revisar_lentos.py --atualizar           # regrava tests/cortados.json
    python tools/revisar_lentos.py --json                # 1 linha, schema revisar-lentos/1
    python tools/revisar_lentos.py --so-lento            # mede so' a frente lenta

Codigos: 0 ok · 1 drift/limiar/suite vermelha · 2 uso/ambiente.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

AQUI = Path(__file__).resolve().parent
POOL = AQUI.parent                                  # containers/pool-proxy/
LEDGER_PADRAO = POOL / "tests" / "cortados.json"
RAIZ_PADRAO = POOL / "tests"
SCHEMA = "testes-cortados/1"


def rel(path: Path, raiz_mae: Path) -> str:
    """Caminho do arquivo relativo a' raiz do pool (`tests/test_x.py`), como no JSON."""
    try:
        return path.resolve().relative_to(raiz_mae.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def testes_do_diretorio(diretorio: Path, raiz_mae: Path) -> dict[str, str]:
    """`classname` do junit (modulo com pontos) -> caminho relativo a' raiz do pool."""
    indice: dict[str, str] = {}
    for path in sorted(diretorio.rglob("test_*.py")):
        if "__pycache__" in path.parts:
            continue
        indice[rel(path, raiz_mae)[:-3].replace("/", ".")] = rel(path, raiz_mae)
    return indice


def _dono(classname: str, indice: dict[str, str]) -> str | None:
    for modulo in sorted(indice, key=len, reverse=True):
        if classname == modulo or classname.startswith(modulo + "."):
            return indice[modulo]
    return None


def tempos_por_arquivo(xml: Path, diretorio: Path, raiz_mae: Path) -> dict[str, float]:
    """Soma o tempo dos casos do junit por ARQUIVO de teste (o numero declarado no JSON)."""
    indice = testes_do_diretorio(diretorio, raiz_mae)
    tempos: dict[str, float] = {}
    for caso in ET.parse(xml).iter("testcase"):
        dono = _dono(caso.get("classname") or "", indice)
        if dono is None:
            continue
        tempos[dono] = tempos.get(dono, 0.0) + float(caso.get("time") or 0.0)
    return tempos


def falhas_do_xml(xml: Path, diretorio: Path, raiz_mae: Path) -> set[str]:
    """Nodeids `arquivo::Classe::teste` das falhas/erros do junit (separar falha de BASE)."""
    indice = testes_do_diretorio(diretorio, raiz_mae)
    saida: set[str] = set()
    for caso in ET.parse(xml).iter("testcase"):
        if caso.find("failure") is None and caso.find("error") is None:
            continue
        classname = caso.get("classname") or ""
        dono = _dono(classname, indice) or classname
        modulo = next((m for m in sorted(indice, key=len, reverse=True)
                       if classname == m or classname.startswith(m + ".")), "")
        classe = classname[len(modulo) + 1:] if modulo else ""
        partes = [dono] + ([classe] if classe else []) + [caso.get("name") or ""]
        saida.add("::".join(partes))
    return saida


def drift(base: float | None, visto: float | None, *, fator: float = 1.5,
           tolerancia_s: float = 5.0, oficial: bool = True) -> str:
    """`ok`/`DRIFT`/`—` para um arquivo (funcao pura: o JSON e' dado, a regra e' testavel)."""
    if base is None or visto is None:
        return "—"
    if oficial and visto > max(fator * base, base + tolerancia_s):
        return "DRIFT"
    return "ok"


def revisao_vencida(revisao: str, validade_dias: int, hoje: dt.date) -> bool:
    """A revisao vale `validade_dias`; passou disso, a lista esta' velha (F-401)."""
    return (hoje - dt.date.fromisoformat(revisao)).days > int(validade_dias)


def xdist_disponivel() -> bool:
    """`pytest-xdist` instalado NESTE interpretador (o mesmo que roda a suite por default)."""
    try:
        import importlib.util

        return importlib.util.find_spec("xdist") is not None
    except (ImportError, ValueError):      # pragma: no cover - ambiente esquisito
        return False


def workers_padrao() -> int:
    """Workers do caminho rapido (t2527). `POOL_PYTEST_WORKERS` vence; `0` = sequencial.

    Em paralelo o custo de PAREDE do `-m fast` cai ~3x no CT e ~2,5x no Windows (medido na
    t2527). O default `min(4, cpu)` deixa folga para a producao que divide o CT com a suite
    (LiteLLM/whisper/pool no ar) — o portao roda a cada `apply`.
    """
    bruto = os.environ.get("POOL_PYTEST_WORKERS")
    if bruto is not None:
        try:
            return max(0, int(bruto))
        except ValueError:
            pass
    if not xdist_disponivel():
        return 0
    return max(1, min(4, os.cpu_count() or 1))


def loadavg() -> tuple[float, float, float] | None:
    """`loadavg` do host (no LXC e' o do the lab host): a suite nao mede nada util sob carga."""
    try:
        return tuple(round(v, 2) for v in os.getloadavg())      # type: ignore[return-value]
    except (AttributeError, OSError):        # pragma: no cover - plataforma sem loadavg
        return None


def rodar(selecao: str, diretorio: Path, raiz_mae: Path, timeout: int,
          python: str, *, workers: int | None = None) -> dict:
    """Roda `pytest <selecao>` no diretorio e devolve rc, wall, tempos e falhas.

    t2527: a frente rapida vai em PARALELO (`-n`, `--dist loadfile`) quando o `pytest-xdist`
    esta' instalado — e' o mesmo argv que o `tools/predeploy_gate.py` usa, para o numero deste
    runner ser o numero do portao. A frente LENTA continua sequencial de proposito: ela mede
    ESPERA DE RELOGIO real (retry, dreno, subprocesso) e o paralelo mudaria o que ela mede.
    `--dist loadfile` (e nao `load`) porque varias fixtures de `scope="module"` custam caro e
    nao podem rodar uma vez por worker (ex.: `test_t2514_export_gate` exporta a arvore).
    """
    fd, nome = tempfile.mkstemp(prefix="revisar-lentos-", suffix=".xml")
    os.close(fd)                     # no Windows o fd aberto impede o unlink abaixo
    xml = Path(nome)
    argv = [python, "-m", "pytest", str(diretorio), "-q", "-m", selecao,
            "--junitxml", str(xml), "-p", "no:cacheprovider"]
    if selecao == "fast":
        nproc = workers_padrao() if workers is None else max(0, int(workers))
        if nproc:
            argv += ["-n", str(nproc), "--dist", "loadfile"]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(argv, cwd=str(raiz_mae), capture_output=True, text=True,
                              timeout=timeout)
        rc = proc.returncode
        resumo = (proc.stdout.strip().splitlines() or [""])[-1]
    except subprocess.TimeoutExpired:
        rc, resumo = 124, f"TIMEOUT em {timeout} s"
    wall = time.perf_counter() - t0
    tempos = tempos_por_arquivo(xml, diretorio, raiz_mae) if xml.is_file() else {}
    falhas = falhas_do_xml(xml, diretorio, raiz_mae) if xml.is_file() else set()
    xml.unlink(missing_ok=True)
    return {"rc": rc, "wall": round(wall, 2), "resumo": resumo, "tempos": tempos,
            "falhas": falhas}


def limiar_do_ambiente(cfg: dict, sistema: str) -> float | None:
    """Limiar do caminho rapido que vale nesta plataforma (o CT e' a medicao oficial)."""
    limiares = cfg.get("limiares") or {}
    if sistema == "Linux":
        return limiares.get("fast_ct")
    if sistema == "Windows":
        return limiares.get("fast_windows")
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="mede a frente lenta e revisa cortados.json (F-401)")
    ap.add_argument("--raiz", default=str(RAIZ_PADRAO), help="diretorio da suite")
    ap.add_argument("--ledger", default=str(LEDGER_PADRAO), help="cortados.json da suite")
    ap.add_argument("--atualizar", action="store_true",
                    help="regrava segundos/medido_em/revisao (so' no CT/Linux)")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--so-lento", action="store_true", help="nao mede o caminho rapido")
    ap.add_argument("--fator-drift", type=float, default=1.5)
    ap.add_argument("--tolerancia-s", type=float, default=5.0)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--workers", type=int, default=None,
                    help="workers do caminho rapido (`-n`); 0 = sequencial, default: "
                         "POOL_PYTEST_WORKERS ou min(4, cpu) quando ha' pytest-xdist")
    ap.add_argument("--max-load", type=float, default=None,
                    help="loadavg(1min) acima do qual a medicao NAO e' oficial (default: "
                         "cpu/2); nesse caso --atualizar recusa e o limiar vira aviso")
    a = ap.parse_args(argv)

    raiz = Path(a.raiz).resolve()
    ledger = Path(a.ledger).resolve()
    if not raiz.is_dir():
        print(f"revisar_lentos: {raiz} nao e' um diretorio de suite", file=sys.stderr)
        return 2
    if not ledger.is_file():
        print(f"revisar_lentos: {ledger} nao existe", file=sys.stderr)
        return 2
    cfg = json.loads(ledger.read_text(encoding="utf-8"))
    if cfg.get("schema") != SCHEMA:
        print(f"revisar_lentos: schema {cfg.get('schema')!r} (esperado {SCHEMA})",
              file=sys.stderr)
        return 2
    oficial = platform.system() == "Linux"
    base_cfg = cfg.get("falhas_base") or {}
    hoje = dt.date.today()
    carga = loadavg()
    teto_carga = a.max_load if a.max_load is not None else max(1.0, (os.cpu_count() or 1) / 2)
    carregado = bool(carga and carga[0] > teto_carga)
    if carga:
        print(f"== carga do host: {carga[0]:g} {carga[1]:g} {carga[2]:g} "
              f"(teto {teto_carga:g}{' — CARREGADO' if carregado else ''})")

    print(f"== frente lenta (-m slow) em {raiz}")
    lento = rodar("slow", raiz, raiz.parent, a.timeout, a.python)
    print(f"    {lento['resumo'][:110]}")
    novas_lento = lento["falhas"] - set(base_cfg.get("lento") or ())
    if lento["rc"] != 0 and novas_lento:
        for nodeid in sorted(novas_lento):
            print(f"    NOVA falha: {nodeid}")

    rapido = {"wall": None, "rc": 0, "falhas": set()}
    if not a.so_lento:
        print(f"== caminho rapido (-m fast) em {raiz}")
        rapido = rodar("fast", raiz, raiz.parent, a.timeout, a.python, workers=a.workers)
        print(f"    {rapido['resumo'][:110]}")
        novas_rapido = rapido["falhas"] - set(base_cfg.get("fast") or ())
        if rapido["rc"] != 0 and novas_rapido:
            for nodeid in sorted(novas_rapido):
                print(f"    NOVA falha (rapido): {nodeid}")
        rapido["novas"] = sorted(novas_rapido)
    lento["novas"] = sorted(novas_lento)

    declarados: dict[str, dict] = cfg.get("arquivos") or {}
    problemas: list[str] = []
    linhas: list[tuple[str, str, str, str]] = []
    for caminho, entrada in sorted(declarados.items()):
        base = entrada.get("segundos")
        visto = lento["tempos"].get(caminho)
        situacao = drift(base, visto, fator=a.fator_drift, tolerancia_s=a.tolerancia_s,
                         oficial=oficial)
        if visto is None:
            problemas.append(f"{caminho}: declarado mas nao rodou (marca removida?)")
            situacao = "nao apareceu"
        elif situacao == "DRIFT":
            problemas.append(f"{caminho}: {base:.2f} s -> {visto:.2f} s "
                             f"(> max({a.fator_drift}x, +{a.tolerancia_s:g} s))")
        base_s = f"{base:.2f}" if isinstance(base, (int, float)) else "—"
        delta = (f"{(visto - base) / base * 100:+.0f}%" if isinstance(base, (int, float))
                 and base and visto is not None else "—")
        linhas.append((caminho, base_s, f"{visto:.2f}" if visto is not None else "—", delta,
                       situacao))

    print("\n%-60s %9s %9s %7s %s" % ("arquivo", "declarado", "medido", "delta", "situacao"))
    for caminho, base_s, visto_s, delta, situacao in linhas:
        print("%-60s %9s %9s %7s %s" % (caminho, base_s, visto_s, delta, situacao))

    limiar = limiar_do_ambiente(cfg, platform.system())
    wall = rapido.get("wall")
    limiar_ok = True
    if limiar is not None and wall is not None:
        limiar_ok = wall <= limiar
        nota = "" if not carregado else " (host carregado: numero NAO oficial)"
        print(f"\ncaminho rapido: {wall:.1f} s (limiar {platform.system()} = {limiar:g} s) "
              f"{'ok' if limiar_ok else 'ESTOUROU'}{nota}")
        if not limiar_ok:
            mensagem = f"caminho rapido {wall:.1f} s > limiar {limiar:g} s"
            if carregado and carga:
                print(f"    aviso (nao reprova): {mensagem} com loadavg {carga[0]:g} — "
                      f"a suite nao mede nada util sob carga; repita com o host vazio")
            else:
                problemas.append(mensagem)

    vermelho = ((lento["rc"] != 0 and lento.get("novas")) or
                (rapido.get("rc") not in (0, None) and rapido.get("novas")))
    if a.atualizar:
        if not oficial:
            print("\n--atualizar: recusado fora do CT/Linux (a medicao oficial e' la'; "
                  "no Windows o spawn infla os numeros)", file=sys.stderr)
            return 2
        if carregado and carga:
            print(f"\n--atualizar: recusado com o host carregado (loadavg {carga[0]:g} > "
                  f"teto {teto_carga:g}): numero de execucao contaminada nao entra na "
                  "tabela; repita com o CT vazio (ou --max-load N para assumir a carga)",
                  file=sys.stderr)
            return 1
        if vermelho:
            print("\n--atualizar: recusado com suite vermelha (falha fora da base declarada)",
                  file=sys.stderr)
            return 1
        for caminho, entrada in declarados.items():
            visto = lento["tempos"].get(caminho)
            if visto is None:
                continue
            entrada["segundos"] = round(float(visto), 2)
            entrada["medido_em"] = hoje.isoformat()
            entrada["onde"] = "ct"
        cfg["revisao"] = hoje.isoformat()
        medicao = cfg.setdefault("medicao", {})
        medicao["janela"] = f"{hoje.isoformat()}T{time.strftime('%H:%M')}Z"
        if carga:
            medicao["loadavg"] = list(carga)
        medicao["rapido_s"] = wall
        medicao["workers"] = workers_padrao() if a.workers is None else max(0, a.workers)
        ledger.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n",
                          encoding="utf-8")
        print(f"\n{ledger.name} regravado (revisao {cfg['revisao']})")

    res = {"schema": "revisar-lentos/1", "ok": not problemas and not vermelho,
           "drift": [p for p in problemas if "->" in p], "problemas": problemas,
           "vermelho": bool(vermelho), "limiar": limiar,
           "rapido_s": wall, "lento_s": lento["wall"], "loadavg": list(carga) if carga else None,
           "medidos": {k: round(v, 2) for k, v in sorted(lento["tempos"].items())},
           "atualizado": bool(a.atualizar)}
    if a.json:
        print(json.dumps(res, ensure_ascii=False))
    return 0 if res["ok"] else 1


if __name__ == "__main__":                          # pragma: no cover - entrada do CLI
    raise SystemExit(main())
