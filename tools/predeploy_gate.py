#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""predeploy_gate.py — a suite RAPIDA (`-m fast`) como portao de pre-deploy do pool.

F-275/t2514 (sugestao #1 da t2494). Hoje o unico portao antes do CT e' a suite inteira
(5-6 min), o que na pratica empurra para "rodo so' o arquivo que mexi": o movimento quebrado
chega no deploy. A suite rapida (RESTRUCTURE N2: `slow` fora, ~42 s no CT e ~78 s no Windows)
cabe num hook.

O que este script NAO faz: deploy, restart, git, rede. Ele roda o `pytest -m fast` da arvore
do pool (ou de `--root`), imprime o veredito e sai com um codigo que o `apply` pode usar:

    0  suite rapida verde
   10  suite rapida VERMELHA (lista das falhas na saida; nada de deploy)
   11  estourou o `--timeout`
   12  nao consegui rodar (sem pytest/arvore invalida)
    2  uso errado

Uso (do diretorio `containers/pool-proxy/`):

    python tools/predeploy_gate.py                 # roda e devolve rc
    python tools/predeploy_gate.py --json          # 1 linha, schema predeploy-gate/1
    python tools/predeploy_gate.py --dry-run       # so' imprime o comando (sem rodar)
    python tools/predeploy_gate.py --fatia tests/test_t2155_vault.py   # repetivel

Por que um script e nao um `pytest` solto no `apply`: as 4 diferencas de ambiente que a
arvore ja' documentou (`coord/reestruturacao/TESTES.md` §"o que nao coleta no Windows")
viram `--ignore` detectado, e o `-p no:cacheprovider` evita cache em arvore compartilhada.
Sem isso, o portao reprovaria por ambiente em vez de por codigo — e portao que mente e'
desligado na terceira vez.

Windows: o plugin de KV em tiers so' roda no CT — ver `tests/conftest.py::PLUGIN_FILES`; os
quatro arquivos que importam `kvtiers` (`fcntl`) usam `pytest.importorskip` e aparecem como
`skipped`, nao como erro de coleta (`--ignore` automatico fica para arquivo que não possa
fazer isso: `POSIX_ONLY`). As falhas POSIX de `test_testjobs_*`/`test_state_dir`/... sao falhas
PRE-EXISTENTES do Windows, nao codigo novo: o gate compara o resultado com a **baseline
versionada** (`tests/baseline-windows.txt` / `tests/baseline-posix.txt`, uma por linha, com
comentario) e so' reprova pelo que NAO esta' na lista. A lista deixou de ser um tuple embutido
neste arquivo (F-398): baseline que muda e' dado do repositorio, com data e motivo — e o
teste `tests/test_t2518_predeploy_baseline.py` cobra a existencia das linhas.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
POOL = AQUI.parent                                  # containers/pool-proxy/
#: Raiz do repo (onde `scripts/build-registry/parkpipe` vive). No CT o pool pode ser um tarball
#: sem `scripts/`: aí o import do parkpipe falha e a coluna da cerimônia vira `inconclusivo`
#: (rc 12), nunca verde silencioso.
REPO = POOL.parent.parent

#: F-424/t2523: smoke do guard do cofre (`guard: ativo (N dirs)` / `inativo (motivo)`). O
#: defeito do F-422 so' apareceu NO HOST: a suite rapida roda em `tmp_path`, onde tudo e'
#: gravavel. O smoke roda a subida real do guard contra um cofre temporario, na mesma arvore
#: e no mesmo interpretador — e o portao reprova `guard: inativo` quando a config exige
#: cofre. Desligar (`--sem-guard`) e' explicitamente pior, nao um default silencioso.
GUARD_SMOKE = AQUI / "guard_smoke.py"

#: t2786: smoke do backend do codec do frio (`tools/codec_smoke.py`). A t2785 §2.4 mostrou
#: que a suite rapida nao pega o caso: no Windows de desenvolvimento o numpy existe e o gate
#: roda em `tmp_path`; o defeito (chave `codec_recurrent`/`codec` ligada no control-host, sem numpy e
#: sem kernel nativo) mora no HOST. O smoke pergunta a config REAL e exercita a conversao de
#: verdade no interpretador do deploy — `chave ligada sem backend` e' VERMELHO antes do restart.
CODEC_SMOKE = AQUI / "codec_smoke.py"

#: Arquivos que NAO coletam onde `fcntl` nao existe (POSIX-only) e que por isso precisam de
#: `--ignore` em vez de skip. Hoje **vazio**: os quatro arquivos do plugin de KV em tiers
#: (t1690/t1780/t1782/t1784) passaram a usar `pytest.importorskip("fcntl")` (t2518/F-274),
#: entao eles COLETAM em qualquer plataforma e o proprio pytest os marca `skipped` com o
#: motivo — melhor que sumir do portao sem aparecer na contagem.
#:
#: O mecanismo fica (ele e' barato e o teste `tests/test_t2514_tools.py` cobre o argv): um
#: arquivo futuro que importe `fcntl` no topo e nao possa usar `importorskip` entra aqui.
POSIX_ONLY: tuple[str, ...] = ()

#: Baselines de ambiente **versionadas** por plataforma (F-398/t2518). Antes era um tuple
#: embutido aqui: mudar a baseline exigia editar codigo, sem data nem motivo. Agora e' dado
#: do repositorio (`tests/baseline-<plataforma>.txt`), com comentario e um teste que cobra a
#: existencia das linhas.
BASELINE_NOME = {"Windows": "baseline-windows.txt", "Linux": "baseline-posix.txt",
                 "Darwin": "baseline-posix.txt",
                 # t2885: o control-host e' o ambiente OFICIAL do deploy (host com loadavg ~3,5,
                 # `flock` real, sem `--ignore` de Windows) e tem lista propria: misturar as
                 # duas faria a baseline do Windows esconder regressao no CT.
                 "CT-ID": "baseline-CT-ID.txt"}


def platform_baseline(root: Path, system: str | None = None) -> Path:
    """Arquivo de baseline desta plataforma (default: `tests/baseline-posix.txt`).

    A chave do control-host e' MINUSCULA (`CT-ID`) de proposito: a sanitizacao do espelho publico troca
    `control-host` por `control-host` e a chave deixaria de casar no repositorio publicado.
    """
    nome = BASELINE_NOME.get((system or platform.system()), "baseline-posix.txt")
    return Path(root) / "tests" / nome


def load_baseline(path: str | Path) -> tuple[str, ...]:
    """Uma falha conhecida por linha; `#` comenta ate' o fim; arquivo ausente = lista vazia."""
    try:
        texto = Path(path).read_text(encoding="utf-8")
    except OSError:
        return ()
    linhas = []
    for bruta in texto.splitlines():
        linha = bruta.split("#", 1)[0].strip()
        if linha:
            linhas.append(linha)
    return tuple(linhas)

def has_fcntl() -> bool:
    try:
        import fcntl  # noqa: F401
        return True
    except ImportError:
        return False


def xdist_disponivel() -> bool:
    """`pytest-xdist` instalado NESTE interpretador (default do `--python`)."""
    try:
        import importlib.util

        return importlib.util.find_spec("xdist") is not None
    except (ImportError, ValueError):      # pragma: no cover - ambiente esquisito
        return False


def workers_padrao() -> int:
    """Workers do caminho rapido (t2527): `POOL_PYTEST_WORKERS` vence; `0` = sequencial.

    Medido na t2527 (control-host, host com loadavg ~3,5): `-m fast` sequencial 197-242 s;
    `-n 4 --dist loadfile` 65-67 s. No Windows: 92 s -> ~36 s com `-n 4`.
    O default `min(4, cpu)` deixa folga para a producao que divide o CT com a suite.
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


def fast_command(python: str, root: Path, *fatias: str, timeout_s: float | None = None,
                 posix_only: bool | None = None, workers: int | None = None,
                 durations: int = 0) -> list[str]:
    """argv do `pytest -m fast` com os `--ignore` de ambiente (deterministico em teste).

    t2527: `-n N --dist loadfile` quando ha' `pytest-xdist` (`workers=0` desliga). `loadfile`
    e nao `load` porque as fixtures `scope="module"` caras (`test_t2514_export_gate` exporta a
    arvore, `test_contract_surface` monta o App da config viva) rodariam uma vez por worker.

    F-940: `durations>0` acrescenta `--durations=N` ao pytest (a suite passa a imprimir a
    secao `slowest N durations`, que `parse_durations` le' para o `slowest` do `--json`);
    `0` (default) nao muda o argv de hoje.
    """
    if posix_only is None:
        posix_only = not has_fcntl()
    nproc = workers_padrao() if workers is None else max(0, int(workers))
    cmd = [python, "-m", "pytest", "-q", "-m", "fast", "-p", "no:cacheprovider"]
    if nproc:
        cmd += ["-n", str(nproc), "--dist", "loadfile"]
    if durations and int(durations) > 0:
        cmd += ["--durations", str(int(durations))]
    if posix_only:
        for rel in POSIX_ONLY:
            cmd += ["--ignore", rel]
    cmd += list(fatias) or ["tests"]
    return cmd


def parse_durations(saida: str) -> list[dict]:
    """Secao `slowest ... durations` do pytest -> `[{test, seconds}]` (vazio se ausente).

    F-940: cada linha da secao tem o formato `{seg}s {fase:8} {nodeid}` (fase = `setup`,
    `call`, `teardown`). O parser pega a PRIMEIRA fase (a do `call`, que e' o tempo do teste)
    por nodeid, soma setup+call+teardown quando ha' mais de uma fase e devolve os N mais
    lentos, ordenados por segundos decrescentes. Linhas fora da secao (dots, resumo) nao
    casam: o nodeid exige `::`.
    """
    linhas = saida.splitlines()
    inicio = next((i for i, ln in enumerate(linhas)
                   if re.match(r"=+ slowest( \d+)? durations =+", ln)), None)
    if inicio is None:
        return []
    por_test: dict[str, list[float]] = {}
    for ln in linhas[inicio + 1:]:
        m = re.match(r"\s*([\d.]+)s\s+(\S+)\s+(\S+::\S+)", ln)
        if not m:
            break                      # fim da secao (linha em branco, resumo, etc.)
        segundos, nodeid = float(m.group(1)), m.group(3)
        por_test.setdefault(nodeid, []).append(segundos)
    totais = {nid: sum(fases) for nid, fases in por_test.items()}
    ordenados = sorted(totais.items(), key=lambda kv: kv[1], reverse=True)
    return [{"test": nodeid, "seconds": round(seg, 2)} for nodeid, seg in ordenados]


def parse_summary(saida: str) -> dict:
    """Ultima linha de resumo do pytest -> contagens ({} se nao houver resumo)."""
    linhas = [ln for ln in saida.splitlines()
              if re.search(r"\b\d+ (passed|failed|error|errors)\b", ln)]
    if not linhas:
        return {}
    linha = linhas[-1]
    out = {}
    for chave in ("passed", "failed", "error", "errors", "skipped", "deselected",
                  "warning", "warnings"):
        m = re.search(rf"(\d+) {chave}\b", linha)
        if m:
            out["error" if chave == "errors" else chave] = int(m.group(1))
    m = re.search(r"in ([\d.]+)s", linha)
    if m:
        out["seconds"] = float(m.group(1))
    return out


def failures(saida: str) -> list[str]:
    """Ids `FAILED`/`ERROR` da saida do pytest (a lista que o operador le)."""
    return sorted({ln.split(maxsplit=1)[1].strip()
                   for ln in saida.splitlines()
                   if ln.startswith(("FAILED ", "ERROR "))})


def _baseline(path: str | None, root: Path, system: str | None = None) -> tuple[str, ...]:
    """Explicito (`--baseline`) vence; senao a baseline versionada da plataforma."""
    return load_baseline(path or platform_baseline(root, system))


def run_gate(python: str, root: Path, *fatias: str, timeout_s: float = 900.0,
             baseline: tuple[str, ...] = (), env: dict | None = None,
             workers: int | None = None, durations: int = 0) -> dict:
    """Roda a suite rapida; devolve `{rc, counts, failures, novas, seconds, command}`.

    F-940: `durations>0` acrescenta `--durations=N` ao pytest e devolve `slowest` (até N
    itens) lido da saida com `parse_durations`.
    """
    cmd = fast_command(python, root, *fatias, workers=workers, durations=durations)
    t0 = time.monotonic()
    try:
        proc = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True,
                              timeout=timeout_s, env=env)
    except subprocess.TimeoutExpired as exc:
        saida = (exc.stdout or "") + (exc.stderr or "")
        if isinstance(saida, bytes):              # pragma: no cover - timeout binario
            saida = saida.decode("utf-8", "replace")
        return {"rc": 11, "counts": parse_summary(saida), "failures": failures(saida),
                "novas": [], "seconds": round(time.monotonic() - t0, 2), "command": cmd,
                "timeout_s": timeout_s,
                **({"slowest": parse_durations(saida)[:max(0, int(durations))]}
                   if durations and int(durations) > 0 else {})}
    except FileNotFoundError:
        return {"rc": 12, "counts": {}, "failures": [], "novas": [], "seconds": 0.0,
                "command": cmd, "error": f"python nao encontrado: {python}"}
    saida = (proc.stdout or "") + (proc.stderr or "")
    novas = [f for f in failures(saida)
             if not any(f.startswith(base) for base in baseline)]
    # Verde tambem quando a unica coisa vermelha e' a baseline de AMBIENTE (Windows sem
    # fcntl/POSIX): o gate existe para pegar o movimento quebrado, nao a plataforma.
    rc = 0 if proc.returncode == 0 or not novas else 10
    out = {"rc": rc, "counts": parse_summary(saida), "failures": failures(saida),
           "novas": novas, "seconds": round(time.monotonic() - t0, 2),
           "command": cmd, "returncode": proc.returncode}
    if durations and int(durations) > 0:
        out["slowest"] = parse_durations(saida)[:int(durations)]
    return out


def run_guard_smoke(python: str, root: Path, config: str = "",
                    timeout_s: float = 120.0) -> dict:
    """F-424/t2523: roda `tools/guard_smoke.py` e traduz o veredito para o portao.

    Devolve `{rc, line, required, state, error}`. `rc`: 0 = guard ativo (ou config sem
    cofre), 10 = `guard: inativo` numa config que exige cofre (VERMELHO), 12 = o smoke nao
    rodou (config/arvore/interpretador) — inconclusivo, nunca verde por omissao.
    """
    smoker = Path(root) / "tools" / GUARD_SMOKE.name
    if not smoker.is_file():
        return {"rc": 12, "line": "", "required": False, "state": "",
                "error": f"guard_smoke ausente em {smoker}"}
    cmd = [python, str(smoker), "--json"]
    if config:
        cmd += ["--config", str(config)]
    try:
        proc = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True,
                              timeout=timeout_s)
    except (subprocess.TimeoutExpired, FileNotFoundError) as exc:
        return {"rc": 12, "line": "", "required": False, "state": "",
                "error": f"smoke do guard nao rodou ({type(exc).__name__})"}
    saida = (proc.stdout or "").strip()
    linha = saida.splitlines()[-1] if saida else ""
    try:
        dados = json.loads(linha)
    except ValueError:
        dados = {}
    line = str(dados.get("line") or "")
    required = bool(dados.get("required"))
    erro = str(dados.get("error") or (proc.stderr or "").strip()[:200])
    if proc.returncode != 0 or not dados:
        return {"rc": 12, "line": line, "required": required,
                "state": str(dados.get("state") or ""),
                "error": erro or f"guard_smoke rc {proc.returncode}"}
    if required and not line.startswith("guard: ativo"):
        return {"rc": 10, "line": line, "required": required,
                "state": str(dados.get("state") or ""), 
                "error": "config exige cofre e o guard subiu inativo"}
    return {"rc": 0, "line": line, "required": required,
            "state": str(dados.get("state") or ""), "error": ""}


def run_codec_smoke(python: str, root: Path, config: str = "",
                    timeout_s: float = 120.0) -> dict:
    """t2786: roda `tools/codec_smoke.py` e traduz o veredito para o portao.

    Devolve `{rc, line, required, state, error}`. `rc`: 0 = backend presente (ou nenhuma
    chave de codec ligada), 10 = chave ligada SEM backend na config que exige (VERMELHO),
    12 = o smoke nao rodou (config/arvore/interpretador) — inconclusivo, nunca verde por
    omissao.
    """
    smoker = Path(root) / "tools" / CODEC_SMOKE.name
    if not smoker.is_file():
        return {"rc": 12, "line": "", "required": False, "state": "",
                "error": f"codec_smoke ausente em {smoker}"}
    cmd = [python, str(smoker), "--json"]
    if config:
        cmd += ["--config", str(config)]
    try:
        proc = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True,
                              timeout=timeout_s)
    except (subprocess.TimeoutExpired, FileNotFoundError) as exc:
        return {"rc": 12, "line": "", "required": False, "state": "",
                "error": f"smoke do codec nao rodou ({type(exc).__name__})"}
    saida = (proc.stdout or "").strip()
    linha = saida.splitlines()[-1] if saida else ""
    try:
        dados = json.loads(linha)
    except ValueError:
        dados = {}
    line = str(dados.get("line") or "")
    required = bool(dados.get("required"))
    erro = str(dados.get("error") or (proc.stderr or "").strip()[:200])
    if proc.returncode != 0 or not dados:
        return {"rc": 12, "line": line, "required": required,
                "state": str(dados.get("state") or ""),
                "error": erro or f"codec_smoke rc {proc.returncode}"}
    if not bool(dados.get("ok")):
        return {"rc": 10, "line": line, "required": required,
                "state": str(dados.get("state") or ""),
                "error": erro or "backend do codec ausente numa config que exige"}
    return {"rc": 0, "line": line, "required": required,
            "state": str(dados.get("state") or ""), "error": ""}


def run_cerimonia_gate(summary: str, *, strict: bool = False,
                       timeout_s: float = 60.0) -> dict:
    """t2882: colunas do `summary.json` da cerimônia (cadeia por sessão + λ) no portão.

    Devolve `{rc, line, columns, insufficient, error}`. `rc`: 0 = verde (ou consultivo, sem
    `--strict-cadeia`), 10 = cadeia mudada/sem medição com `--strict-cadeia` (VERMELHO), 12 = não
    deu para avaliar (summary ausente/ilegível, parkpipe indisponível) — inconclusivo, nunca verde
    por omissão.
    """
    try:
        caminho = str(Path(REPO) / "scripts" / "build-registry")
        if caminho not in sys.path:
            sys.path.insert(0, caminho)
        from parkpipe import cerimonia as cer          # noqa: PLC0415 - import opcional do repo
    except Exception as exc:                            # noqa: BLE001 - arvore sem parkpipe
        return {"rc": 12, "line": "", "columns": [], "insufficient": [],
                "error": f"parkpipe.cerimonia indisponivel ({type(exc).__name__})"}
    path = Path(summary)
    if not path.is_file():
        return {"rc": 12, "line": "", "columns": [], "insufficient": [],
                "error": f"summary ausente: {path}"}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return {"rc": 12, "line": "", "columns": [], "insufficient": [],
                "error": "summary ilegivel (JSON)"}
    got = cer.gate_columns(doc)
    cadeia = next((c for c in got.get("columns") or []
                   if c.get("name") == "cerimonia:cadeia_por_sessao"), None)
    rc = 0
    if strict and (cadeia is None or cadeia.get("ok") is not True):
        rc = 10
    return {"rc": rc, "line": got.get("verdict"), "columns": got.get("columns") or [],
            "insufficient": got.get("insufficient") or [], "error": "",
            "aa_floor": got.get("aa_floor") or {},
            "mean_draft_len": got.get("mean_draft_len") or {}}


# =============================================================================
# modo REMOTO (t2885/F-714): a suite rapida rodando no control-host, de verdade
# =============================================================================
# Por que existe: no Windows o `-m fast` roda com ~25 falhas de baseline de AMBIENTE (sem
# `fcntl`, sem `/proc`, spawn caro) e um teste intermitente passou batido no Windows em 08/12
# e so' caiu no control-host (t2879). O gate oficial e' o do CT: a mesma suite, com o interpretador do
# `/opt/pool-proxy/.venv` e a mesma plataforma do deploy — mais as suites dos PACOTES que citam
# o pool (`containers/amd/*/tests` e `containers/amd/health-bridge/tests`), que mudam junto com
# ele e nao entram na suite do pool.
#
# A arvore vem de `git archive` do REF (nao da arvore de trabalho: o buraco da t2674 foi verde
# para codigo que nunca tinha sido commitado), extraida num diretorio temporario do CT. Nada e'
# escrito em `/opt/pool-proxy`: o CT so' hospeda o processo.
REMOTO = {
    "CT-ID": {"host": "control-host", "python": "/opt/pool-proxy/.venv/bin/python",
              # F-1034: venv de TESTE do control-host (pytest 9.2.0, pytest-timeout 2.4.0, xdist,
              # aiohttp, PyYAML). As suites de pacote e as fatias fora do pool rodam com ele e
              # o `pytest.ini` da raiz vale inteiro — o venv de PRODUCAO nao tem
              # `pytest-timeout` e nao deve ganhar plugin. `python` acima continua sendo o
              # interpretador oficial da suite `pool:fast`.
              "python_teste": "/work/t2527/venv/bin/python",
              "bind": "control-host"},
}

#: Diretorios que NAO vao no `git archive` (pesados; nada da suite os le^). O deploy usa a MESMA
#: variavel (`PREDEPLOY_GATE_EXCLUDE` em `scripts/deploy/lib.sh`).
EXCLUIR_PADRAO = ("ai_docs", "work", "runs")


def ator_remoto(nome: str, host: str = "", python: str = "",
                python_teste: str = "") -> dict:
    """Config do alvo remoto (`CT-ID`), com override por argv/ambiente.

    `POOL_GATE_REMOTE_HOST` / `POOL_GATE_REMOTE_PYTHON` /
    `POOL_GATE_REMOTE_TEST_PYTHON` existem para o ensaio com outro CT sem editar codigo; o
    `-o BindAddress` acompanha TODO `ssh` do repositorio (regra R-002).

    F-1034: `python_teste` e' o interpretador das suites de pacote e das fatias fora do pool
    (precisa ter `pytest-timeout` porque o `pytest.ini` da raiz o exige). Sem override, usa o
    venv de teste do alvo; alvo sem esse campo cai no `python` oficial.
    """
    if nome not in REMOTO:
        raise SystemExit(f"predeploy_gate: alvo remoto desconhecido: {nome!r} "
                         f"(conhecidos: {', '.join(sorted(REMOTO))})")
    base = dict(REMOTO[nome])
    base["nome"] = nome
    base["host"] = (host or os.environ.get("POOL_GATE_REMOTE_HOST") or base["host"]).strip()
    base["python"] = (python or os.environ.get("POOL_GATE_REMOTE_PYTHON")
                      or base["python"]).strip()
    base["python_teste"] = (python_teste
                            or os.environ.get("POOL_GATE_REMOTE_TEST_PYTHON")
                            or base.get("python_teste") or base["python"]).strip()
    return base


def ssh_argv(ator: dict, comando: str) -> list[str]:
    """argv do `ssh` para UM comando (nunca `bash -s`: nada de script por stdin)."""
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
            "-o", f"BindAddress={ator['bind']}", ator["host"], comando]


def repo_top(root: Path) -> Path:
    """Raiz do repositorio (`git rev-parse --show-toplevel`); `root` se nao for git.

    `git archive` roda SEMPRE da raiz: dentro de `containers/pool-proxy` os caminhos saem
    achatados (sem o prefixo), e o `tar -x` no CT produzia uma arvore sem `containers/pool-proxy`
    — a suite nao rodava e o gate dava verde sem resumo. Custo de um `git rev-parse` local.
    """
    try:
        saida = subprocess.run(["git", "-C", str(root), "rev-parse", "--show-toplevel"],
                               capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):        # pragma: no cover - sem git
        return Path(root)
    if saida.returncode == 0 and saida.stdout.strip():
        return Path(saida.stdout.strip())
    return Path(root)


def archive_argv(root: Path, ref: str, excluir: tuple[str, ...] = EXCLUIR_PADRAO) -> list[str]:
    """argv do `git archive` do REF (raiz do repo) sem os diretorios pesados."""
    cmd = ["git", "-C", str(repo_top(root)), "archive", "--format=tar", ref, "--", "."]
    cmd += [f":(exclude){d}" for d in excluir]
    return cmd


def pacotes_do_pool(root: Path, ref: str = "HEAD") -> list[str]:
    """Diretorios `tests` dos pacotes que citam o pool, lidos do REF (`git ls-tree`)."""
    try:
        saida = subprocess.run(["git", "-C", str(root), "ls-tree", "-r", "--name-only",
                                "--full-name", ref, "--", ":(top)containers/amd"],
                               capture_output=True, text=True, timeout=120).stdout
    except (OSError, subprocess.SubprocessError):        # pragma: no cover - git ausente
        return []
    dirs: set[str] = set()
    for linha in saida.splitlines():
        partes = linha.split("/")
        for pos, pedaco in enumerate(partes):
            if pedaco != "tests" or len(partes) <= pos + 1:
                continue
            dirs.add("/".join(partes[:pos + 1]))
    return sorted(dirs)


def separar_fatias(fatias: tuple[str, ...]) -> tuple[list[str], list[str]]:
    """Divide as fatias entre o pool (relativas a `containers/pool-proxy`) e a raiz do repo.

    F-1034: os briefs passam `park/tests/test_comfy_gateway.py` na MESMA chamada do gate que
    `tests/test_*.py`. `tests/...` e' relativo ao pool (como sempre); `containers/pool-proxy/...`
    perde o prefixo; qualquer outro caminho (ex.: `park/tests/...`) vira suite da raiz, com cwd
    na raiz da arvore extraida (onde o `pytest.ini` da raiz vale e o `park/tests/conftest.py`
    poe o pacote `park` no `sys.path`).
    """
    pool: list[str] = []
    raiz: list[str] = []
    for bruta in fatias:
        f = bruta.replace("\\", "/").strip()
        if not f:
            continue
        if f.startswith("containers/pool-proxy/"):
            pool.append(f[len("containers/pool-proxy/"):])
        elif f == "tests" or f.startswith("tests/"):
            pool.append(f)
        else:
            raiz.append(f)
    return pool, raiz


def suites_remotas(ator: dict, tree: str, pacotes: list[str], *fatias: str,
                   workers: int | None = None, durations: int = 0) -> list[dict]:
    """``[{rotulo, cwd, argv}]`` das suites que rodam no CT, na ordem.

    A suite do pool roda ``-m fast`` (o mesmo alvo do gate), com o interpretador oficial do
    pool; as dos pacotes e a extra da raiz rodam SEM ``-m fast`` — elas nao marcam nada e
    ``-m fast`` deselecionaria tudo (verde falso). ``workers=None`` = sequencial: o control-host
    hospeda a producao e a medicao do ``-n`` foi feita no Windows (t2527).

    F-1034: pacotes/extra rodam com o venv de teste (`ator["python_teste"]`), que tem
    `pytest-timeout`: o `pytest.ini` da raiz vale inteiro, sem `-o required_plugins=` nem
    `-o addopts=`. Nao mudar o criterio: `-o` nenhum e' passado.
    """
    pool_rel = "containers/pool-proxy"
    python_teste = ator.get("python_teste") or ator["python"]
    fatias_pool, fatias_raiz = separar_fatias(fatias)
    argv = [ator["python"], "-m", "pytest", "-q", "-m", "fast", "-p", "no:cacheprovider"]
    if workers:
        argv += ["-n", str(int(workers)), "--dist", "loadfile"]
    if durations and int(durations) > 0:      # F-940: so' na suite do pool (`pool:fast`)
        argv += ["--durations", str(int(durations))]
    argv += fatias_pool or ["tests"]
    out = [{"rotulo": "pool:fast", "cwd": f"{tree}/{pool_rel}", "argv": argv}]
    for pacote in pacotes:
        # cwd = diretorio do PACOTE (nao a raiz): o teste da ponte faz `import health_bridge` e o
        # pacote so' e' importavel quando o cwd dele esta' no `sys.path` (o `python -m` insere o
        # cwd). Rodando da raiz, a ponte morria no import e a suite inteira virava inconclusiva
        # (medido no control-host em 08/12: as outras tres ja' passavam).
        pacote_dir = pacote.rsplit("/tests", 1)[0]
        out.append({"rotulo": f"pacote:{pacote_dir.split('/')[-1]}",
                    "cwd": f"{tree}/{pacote_dir}",
                    # F-1034: sem `-o required_plugins= -o addopts=`. O diretorio do pacote nao
                    # tem ini proprio, entao o `pytest.ini` da RAIZ vira rootdir e exige
                    # `pytest-timeout`; o venv de teste o tem. O de producao nao recebe plugin.
                    "argv": [python_teste, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                             "tests"]})
    if fatias_raiz:
        # cwd = raiz do repo: o pytest acha o `pytest.ini` da raiz (inclui `required_plugins =
        # pytest-timeout`, `--strict-markers` e `timeout = 300`) e o conftest de `park/tests` cuida
        # do import; sem filtro `-m fast` (os testes fora do pool nao marcam).
        out.append({"rotulo": "extra:raiz", "cwd": tree,
                    "argv": [python_teste, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                             *fatias_raiz]})
    return out


def merge_gate(resultados: list[dict], baseline: tuple[str, ...] = (),
               durations: int = 0) -> dict:
    """Une varias suites no MESMO formato do `run_gate`.

    Contagens somam, falhas concatenam (sem repetir), segundos somam e o rc e' o PIOR:
    12 (nao rodou) > 11 (timeout) > 10 (falha nova) > 0. Uma suite que nao rodou nunca vira
    verde — foi o que o teste intermitente do Windows (t2879) ensinou a nao aceitar.

    F-940: com `durations>0`, a lista `slowest` (ate' N itens) vem das suites que a trouxeram,
    mesclada por test e reordenada por segundos decrescentes.
    """
    counts: dict = {}
    falhas: list[str] = []
    segundos = 0.0
    rcs: list[int] = []
    for res in resultados:
        for chave, valor in (res.get("counts") or {}).items():
            if chave == "seconds":
                continue
            counts[chave] = counts.get(chave, 0) + int(valor)
        segundos += float(res.get("seconds") or 0.0)
        falhas.extend(res.get("failures") or [])
        rcs.append(int(res.get("rc")))
    falhas = sorted(set(falhas))
    novas = [f for f in falhas if not any(f.startswith(base) for base in baseline)]
    if any(rc == 12 for rc in rcs):
        rc = 12
    elif any(rc == 11 for rc in rcs):
        rc = 11
    elif novas or any(rc == 10 for rc in rcs):
        rc = 10
    else:
        rc = 0
    counts["seconds"] = round(segundos, 2)
    out = {"rc": rc, "counts": counts, "failures": falhas, "novas": novas,
           "seconds": round(segundos, 2),
           "command": [r.get("argv") or r.get("rotulo") for r in resultados]}
    if durations and int(durations) > 0:
        por_test: dict[str, float] = {}
        for res in resultados:
            for item in res.get("slowest") or []:
                por_test[item["test"]] = max(por_test.get(item["test"], 0.0),
                                             float(item.get("seconds") or 0.0))
        ordenados = sorted(por_test.items(), key=lambda kv: kv[1], reverse=True)
        out["slowest"] = [{"test": nid, "seconds": round(seg, 2)}
                          for nid, seg in ordenados[:int(durations)]]
    return out


def rodar_remoto(ator: dict, root: Path, ref: str = "HEAD",
                 excluir: tuple[str, ...] = EXCLUIR_PADRAO, fatias: tuple[str, ...] = (),
                 timeout_s: float = 900.0, baseline: tuple[str, ...] = (),
                 workers: int | None = None, manter: bool = False,
                 runner=None, arquivador=None, durations: int = 0) -> dict:
    """Extrai o REF no CT, roda as suites de la' e devolve o veredito + a procedencia.

    Passos (cada um UM `ssh`; o archive vai por stdin do `tar`, nunca `bash -s`):
    1. `mktemp -d /tmp/predeploy-ctXXXXXX` no CT;
    2. `git archive <ref>` local | `tar -x -C <dir>` remoto;
    3. um `pytest` por suite (pool `-m fast` + pacotes), com o interpretador do venv do CT;
    4. `rm -rf <dir>` (a menos que `--keep-remote`).

    `runner`/`arquivador` existem para o teste provar a MECANICA (argv, merge, baseline) sem
    rede.
    """
    exec_ = runner or (lambda cmd, **kw: subprocess.run(cmd, **kw))
    arquiva = arquivador or (lambda cmd: subprocess.run(cmd, capture_output=True))
    pacotes = pacotes_do_pool(root, ref)
    t0 = time.monotonic()

    def _roda(cmd: list[str], *, entrada: bytes | None = None) -> tuple[int, bytes, bytes]:
        try:
            proc = exec_(cmd, capture_output=True, input=entrada,
                         timeout=max(1.0, timeout_s))
        except (OSError, subprocess.SubprocessError) as exc:
            return 12, b"", f"{type(exc).__name__}: {exc}".encode()
        saida = proc.stdout if proc.stdout is not None else b""
        erro = getattr(proc, "stderr", b"") or b""
        if isinstance(saida, str):
            saida = saida.encode()
        if isinstance(erro, str):
            erro = erro.encode()
        return int(proc.returncode), saida, erro

    def _texto(dados: bytes) -> str:
        return dados.decode("utf-8", "replace")

    python_teste = ator.get("python_teste") or ator["python"]

    def _inconclusivo(motivo: str, tree: str = "") -> dict:
        return {"rc": 12, "counts": {}, "failures": [], "novas": [], "seconds": 0.0,
                "error": motivo,
                "remote": {"ator": ator["nome"], "host": ator["host"], "ref": ref,
                           "tree": tree, "excluir": list(excluir), "python": ator["python"],
                           "python_teste": python_teste, "pacotes": pacotes}}

    rc, saida, erro = _roda(ssh_argv(ator, "mktemp -d /tmp/predeploy-ctXXXXXX"))
    tree = _texto(saida).strip().splitlines()[-1].strip() if saida.strip() else ""
    if rc != 0 or not tree.startswith("/tmp/"):
        return _inconclusivo(f"nao consegui criar o diretorio temporario no CT "
                             f"({ator['host']}): rc={rc} {_texto(erro or saida).strip()[:200]}")
    try:
        try:
            arquivo = arquiva(archive_argv(root, ref, excluir))
        except (OSError, subprocess.SubprocessError) as exc:
            return _inconclusivo(f"git archive falhou: {type(exc).__name__}: {exc}", tree)
        if int(arquivo.returncode) != 0:
            return _inconclusivo(f"git archive {ref} falhou: "
                                 f"{_texto(arquivo.stderr or b'').strip()[:200]}", tree)
        rc, saida, erro = _roda(ssh_argv(ator, f"tar -x -C {tree}"), entrada=arquivo.stdout)
        if rc != 0:
            return _inconclusivo(f"extracao no CT falhou (rc={rc}): "
                                 f"{_texto(erro or saida).strip()[:200]}", tree)
        rc, _, _ = _roda(ssh_argv(ator, f"test -d {tree}/containers/pool-proxy/tests"))
        if rc != 0:
            return _inconclusivo(f"a arvore extraida nao tem containers/pool-proxy/tests "
                                 f"(git archive achatado? rc={rc})", tree)

        resultados = []
        for suite in suites_remotas(ator, tree, pacotes, *fatias, workers=workers,
                                    durations=durations):
            comando = f"cd {suite['cwd']} && " + " ".join(suite["argv"])
            rc, dados, erro = _roda(ssh_argv(ator, comando))
            texto = _texto(dados)
            contagens = parse_summary(texto)
            falhas_suite = failures(texto)
            novas = [f for f in falhas_suite
                     if not any(f.startswith(base) for base in baseline)]
            total_falhas = int(contagens.get("failed", 0)) + int(contagens.get("error", 0))
            erro_consistencia = ""
            if rc in (0, 1) and novas:
                est = 10
            elif rc == 0 and (total_falhas or falhas_suite):
                est = 12
                erro_consistencia = "rc 0 contradiz evidência de falha no pytest remoto"
            elif rc == 1 and falhas_suite and total_falhas > len(set(falhas_suite)):
                est = 12
                erro_consistencia = "resumo do pytest remoto tem falhas não identificadas pela baseline"
            elif rc == 0 or (rc == 1 and falhas_suite):
                est = 0
            else:
                # rc 2/3/4 (erro de uso/interno), 5 (nada coletado), 1 SEM linha `FAILED`,
                # ssh que nao conectou: a suite NAO rodou — inconclusivo, nunca verde.
                est = 12
            resultados.append({
                "rotulo": suite["rotulo"],
                "rc": est,
                "counts": contagens,
                "failures": falhas_suite,
                "novas": novas,
                "seconds": round(float(contagens.get("seconds") or 0.0), 2),
                "returncode": rc,
                "slowest": parse_durations(texto),
                "error": (erro_consistencia or ((_texto(erro) or texto).strip().splitlines() or [""])[-1][:200])
                         if est == 12 else "",
            })
        res = merge_gate(resultados, baseline, durations)
        res["suites"] = resultados
        res["remote"] = {"ator": ator["nome"], "host": ator["host"], "ref": ref,
                         "tree": tree, "excluir": list(excluir),
                         "python": ator["python"], "python_teste": python_teste,
                         "pacotes": pacotes,
                         "seconds": round(time.monotonic() - t0, 2)}
        return res
    finally:
        if not manter:
            _roda(ssh_argv(ator, f"rm -rf {tree}"))


def _fmt_remoto(res: dict) -> str:
    """Veredito do modo remoto: o mesmo texto do gate + a procedencia (host, ref, suites)."""
    rem = res.get("remote") or {}
    conta = ", ".join(f"{k}={v}" for k, v in sorted((res.get("counts") or {}).items())
                      if k != "seconds") or "sem resumo"
    linhas = [f"pre-deploy pool (REMOTO {rem.get('ator')} em {rem.get('host')}): "
              f"{conta} em {res.get('seconds')}s"]
    if rem.get("ref"):
        linhas.append(f"  arvore: git archive de {rem.get('ref')} em {rem.get('tree')} "
                      f"(sem {', '.join(rem.get('excluir') or [])})")
    if rem.get("python") or rem.get("python_teste"):
        linhas.append(f"  interpretadores: pool={rem.get('python')} "
                      f"pacotes/extras={rem.get('python_teste') or rem.get('python')}")
    for suite in res.get("suites") or []:
        estado = {0: "verde", 10: "VERMELHO", 11: "timeout", 12: "nao rodou"}.get(
            int(suite.get("rc")), "?")
        contagem = ", ".join(f"{k}={v}" for k, v in sorted((suite.get("counts") or {}).items())
                             if k != "seconds") or "sem resumo"
        detalhe = f" — {suite['error']}" if suite.get('error') else ""
        linhas.append(f"  - {suite.get('rotulo')}: {estado} ({contagem}){detalhe}")
    if res["rc"] == 10:
        linhas.append("PREDEPLOY-GATE VERMELHO — falha NOVA numa suite do CT:")
        linhas += [f"  - {f}" for f in res["novas"]]
    elif res["rc"] == 0:
        linhas.append("PREDEPLOY-GATE VERDE (control-host)"
                      + (f" — {len(res['failures'])} falha(s) da baseline do CT"
                         if res.get("failures") else ""))
    elif res["rc"] == 11:
        linhas.append(f"PREDEPLOY-GATE INCONCLUSIVO: timeout de {res.get('timeout_s')}s")
    else:
        linhas.append(f"PREDEPLOY-GATE INCONCLUSIVO: "
                      f"{res.get('error') or 'nao deu para rodar'}")
    # declarado, nunca silencioso: o guard do cofre e o codec sao do HOST do pool (a estacao),
    # e o modo remoto nao os avalia.
    linhas.append("guard/codec: nao avaliados no modo remoto (rode o portao local --json para "
                  "o guard do cofre e o backend do codec)")
    return "\n".join(linhas)


def _fmt(res: dict, guard: dict | None = None, codec: dict | None = None,
         cerimonia: dict | None = None, module_size: dict | None = None) -> str:
    counts = res.get("counts") or {}
    resumo = ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "sem resumo"
    linhas = [f"pre-deploy pool: {resumo} em {res.get('seconds')}s"]
    if res["rc"] == 10:
        linhas.append("PREDEPLOY-GATE VERMELHO — a suite rapida tem falha NOVA:")
        linhas += [f"  - {f}" for f in res["novas"]]
        if res["failures"]:
            linhas.append(f"  ({len(res['failures'])} falha(s) na saida; "
                          f"{len(res['failures']) - len(res['novas'])} da baseline)")
    elif res["rc"] == 0:
        if res["failures"]:
            linhas.append(f"verde para o gate: {len(res['failures'])} falha(s) da baseline "
                          f"de ambiente (nao reprovam o deploy)")
        else:
            linhas.append("PREDEPLOY-GATE VERDE")
    elif res["rc"] == 11:
        linhas.append(f"PREDEPLOY-GATE INCONCLUSIVO: timeout de {res.get('timeout_s')}s")
    else:
        linhas.append(f"PREDEPLOY-GATE INCONCLUSIVO: {res.get('error', 'nao deu para rodar')}")
    if module_size is not None:
        from module_size_gate import format_result
        linhas.append(format_result(module_size))
    if guard is not None:
        # F-424/t2523: a linha do guard e' o que o gate reprova. `guard: ativo (N dirs)` e'
        # verde; `guard: inativo (motivo)` numa config que exige cofre e' VERMELHO, com o
        # motivo do cofre na propria linha (o operador nao precisa abrir o journal).
        if guard.get("rc") == 0:
            linhas.append((guard.get("line") or "guard: nao avaliado")
                          + ("" if guard.get("required") else " [config sem cofre]"))
        elif guard.get("rc") == 10:
            linhas.append("PREDEPLOY-GATE VERMELHO — o guard do cofre subiu INATIVO "
                          "numa config que exige cofre (F-238 sem protecao):")
            linhas.append(f"  - {guard.get('line')}")
            linhas.append("  dê à unit escrita no diretorio do cofre (ReadWritePaths/dono do "
                          "grupo); o F-422 mostrou que isso so' aparecia no host.")
        else:
            linhas.append(f"guard: inconclusivo ({guard.get('error') or 'smoke nao rodou'})")
    if codec is not None:
        # t2786: `chave de codec ligada sem backend` e' VERMELHO — ligar o bf16 num host sem
        # numpy/kernel era no-op silencioso (t2785 §2.4) e nenhum alerta olhava para isso.
        if codec.get("rc") == 0:
            linhas.append(codec.get("line") or "codec_backend: nao avaliado")
        elif codec.get("rc") == 10:
            linhas.append("PREDEPLOY-GATE VERMELHO — chave de codec do frio SEM backend "
                          "neste host (o envelope sairia do tamanho da copia crua):")
            linhas.append(f"  - {codec.get('line')}")
            linhas.append("  instale numpy no venv do pool ou leve o kernel nativo "
                          "(`tools/build_tqkern.sh`); ver docs/codec-backend.md.")
        else:
            linhas.append(f"codec_backend: inconclusivo "
                          f"({codec.get('error') or 'smoke nao rodou'})")
    if cerimonia is not None:
        # t2882/F-739 (sug. 2 da t2872): cadeia por sessao e lambda como COLUNAS. O portao
        # continua verde por padrao (cadeia e' sinal, nao veredito de deploy);
        # `--strict-cadeia` torna "mudou a cadeia em N de M sessoes" VERMELHO.
        if cerimonia.get("rc") == 0:
            linhas.append(f"cerimonia: {cerimonia.get('line') or 'sem summary avaliado'}")
            for col in (cerimonia.get("columns") or []):
                estado = "ok" if col.get("ok") is True else ("sem-medicao"
                                                             if col.get("ok") is None
                                                             else "reprovado")
                linhas.append(f"  - {col.get('name')}: {estado}")
        elif cerimonia.get("rc") == 10:
            linhas.append("PREDEPLOY-GATE VERMELHO — a cadeia da cerimonia MUDOU "
                          "(--strict-cadeia):")
            linhas.append(f"  - {cerimonia.get('line')}")
        else:
            linhas.append(f"cerimonia: inconclusivo ({cerimonia.get('error') or 'nao avaliado'})")
    return "\n".join(linhas)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="portao de pre-deploy do pool (-m fast)")
    ap.add_argument("--root", default=str(POOL), help="arvore do pool (default: esta)")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--baseline", default="",
                    help="arquivo de falhas de ambiente (default: tests/baseline-<plataforma>.txt)")
    ap.add_argument("--json", action="store_true", help="1 linha, schema predeploy-gate/1")
    ap.add_argument("--dry-run", action="store_true", help="imprime o argv e sai (rc 0)")
    ap.add_argument("--workers", type=int, default=None,
                    help="workers do pytest-xdist (`-n`); 0 = sequencial. Default: "
                         "POOL_PYTEST_WORKERS ou min(4, cpu) quando xdist existe")
    # F-940: `--durations=N` repassado ao pytest da suíte `pool:fast` (local e remoto); a
    # lista `slowest` (até N itens) entra no `--json`. 0 (default) = desligado.
    ap.add_argument("--durations", type=int, default=0, metavar="N",
                    help="pytest `--durations=N` na suíte pool:fast e lista `slowest` no "
                         "`--json` (0 = desligado, default)")
    # F-424/t2523: smoke do guard do cofre. `--sem-guard` existe para um host sem cofre
    # (`config` sem `handoff_*_dir`), nao para pular a checagem: o smoke ja' trata a config
    # sem cofre como verde.
    ap.add_argument("--sem-guard", action="store_true",
                    help="nao roda o smoke do guard (F-424); use so' em arvore sem cofre")
    # t2786: smoke do backend do codec. `--sem-codec` existe para uma arvore que nao tem o
    # interpretador do pool (o smoke ja' trata "nenhuma chave ligada" como verde).
    ap.add_argument("--sem-codec", action="store_true",
                    help="nao roda o smoke do backend do codec (t2786)")
    ap.add_argument("--codec-timeout", type=float, default=120.0)
    ap.add_argument("--config", default="",
                    help="config avaliada pelo smoke do guard (default: a do repo)")
    ap.add_argument("--guard-timeout", type=float, default=120.0)
    # t2882/F-739 (sug. 2 da t2872): colunas de cadeia/lambda do summary.json da cerimonia.
    ap.add_argument("--cerimonia-summary", default="",
                    help="summary.json da cerimonia: publica tokens_sha por sessao e "
                         "mean_draft_len no laudo (predeploy-gate/1)")
    ap.add_argument("--strict-cadeia", action="store_true",
                    help="cadeia mudada/sem medicao REPROVA o portao (default: consultivo)")
    # t2885/F-714: o portao do CT (ambiente OFICIAL do deploy), com a arvore do REF extraida
    # num diretorio temporario de la' e o interpretador do venv do pool do CT.
    ap.add_argument("--remoto", default="", metavar="ALVO",
                    help="roda as suites no CT em vez de local (alvo: CT-ID). A arvore vem de "
                         "`git archive --ref` e a baseline e' `tests/baseline-CT-ID.txt`")
    ap.add_argument("--ref", default="HEAD",
                    help="commit/ref que vai para o CT no modo remoto (default: HEAD)")
    ap.add_argument("--excluir", default=",".join(EXCLUIR_PADRAO),
                    help="diretorios fora do git archive (virgula; default: "
                         "PREDEPLOY_GATE_EXCLUDE do deploy)")
    ap.add_argument("--remote-host", default="", help="override do host do CT (modo remoto)")
    ap.add_argument("--remote-python", default="",
                    help="override do interpretador remoto (default: o venv do pool no CT)")
    ap.add_argument("--remote-test-python", default="",
                    help="override do interpretador das suites de pacote/extras no CT "
                         "(default: venv de teste com pytest-timeout)")
    ap.add_argument("--keep-remote", action="store_true",
                    help="nao apaga o diretorio temporario do CT (diagnostico)")
    ap.add_argument("fatias", nargs="*", metavar="FATIA",
                    help="caminhos de teste (default: tests)")
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()
    if a.remoto:
        return _main_remoto(a, root)
    if not (root / "tests").is_dir():
        print(f"predeploy_gate: {root} nao parece a arvore do pool", file=sys.stderr)
        return 2
    cmd = fast_command(a.python, root, *a.fatias, workers=a.workers, durations=a.durations)
    if a.dry_run:
        print(" ".join(cmd))
        return 0
    arquivo_baseline = Path(a.baseline) if a.baseline else platform_baseline(root)
    baseline = _baseline(str(arquivo_baseline), root)
    if not arquivo_baseline.is_file():
        print(f"predeploy_gate: baseline {arquivo_baseline} ausente; o portao compara com "
              f"lista vazia (qualquer falha reprova)", file=sys.stderr)
    res = run_gate(a.python, root, *a.fatias, timeout_s=a.timeout, baseline=baseline,
                   workers=a.workers, durations=a.durations)
    from module_size_gate import check_module_sizes
    module_size = check_module_sizes(root)
    guard = None
    if not a.sem_guard:
        guard = run_guard_smoke(a.python, root, a.config, timeout_s=a.guard_timeout)
    codec = None
    if not a.sem_codec:
        codec = run_codec_smoke(a.python, root, a.config, timeout_s=a.codec_timeout)
    cerimonia = None
    if a.cerimonia_summary:
        cerimonia = run_cerimonia_gate(a.cerimonia_summary, strict=a.strict_cadeia)
    rc = int(res["rc"])
    if rc == 0 and module_size["rc"] != 0:
        rc = int(module_size["rc"])
    if rc == 0 and guard is not None and guard["rc"] != 0:
        rc = int(guard["rc"])
    if rc == 0 and codec is not None and codec["rc"] != 0:
        rc = int(codec["rc"])
    if rc == 0 and cerimonia is not None and cerimonia["rc"] == 10:
        rc = 10
    if a.json:
        print(json.dumps({"schema": "predeploy-gate/1", "ok": rc == 0,
                          "rc": rc, "suite_rc": res["rc"],
                          "counts": res.get("counts") or {},
                          "seconds": res.get("seconds"),
                          "novas": res.get("novas") or [],
                          "falhas": res.get("failures") or [],
                          "baseline": list(baseline),
                          "module_size": module_size,
                          "guard": guard or {},
                          "codec": codec or {},
                          "cerimonia": cerimonia or {},
                          **({"slowest": res.get("slowest") or []}
                             if a.durations and int(a.durations) > 0 else {})},
                         ensure_ascii=False))
    else:
        print(_fmt(res, guard, codec, cerimonia, module_size))
    return rc


def _main_remoto(a, root: Path) -> int:
    """`main()` do modo `--remoto`: veredito no MESMO formato (rc + `--json` predeploy-gate/1)."""
    ator = ator_remoto(a.remoto, a.remote_host, a.remote_python, a.remote_test_python)
    excluir = tuple(x.strip() for x in (a.excluir or "").split(",") if x.strip())
    if a.dry_run:
        pacotes = pacotes_do_pool(root, a.ref)
        for suite in suites_remotas(ator, "<tree>", pacotes, *a.fatias, workers=a.workers,
                                    durations=a.durations):
            print(" ".join(ssh_argv(ator, f"cd {suite['cwd']} && " + " ".join(suite["argv"]))))
        print(" ".join(archive_argv(root, a.ref, excluir)), "|",
              " ".join(ssh_argv(ator, "tar -x -C <tree>")))
        return 0
    arquivo_baseline = Path(a.baseline) if a.baseline else platform_baseline(root, "CT-ID")
    baseline = load_baseline(arquivo_baseline)
    if not arquivo_baseline.is_file():
        print(f"predeploy_gate: baseline {arquivo_baseline} ausente; o portao compara com "
              f"lista vazia (qualquer falha reprova)", file=sys.stderr)
    res = rodar_remoto(ator, root, a.ref, excluir, tuple(a.fatias), timeout_s=a.timeout,
                       baseline=baseline, workers=a.workers, manter=a.keep_remote,
                       durations=a.durations)
    from module_size_gate import check_module_sizes
    module_size = check_module_sizes(root)
    # Testes no CT, mas os smoke checks caracterizam o host que executa o deploy.
    # O modo remoto preserva essas guardas: mudar de plataforma nao reduz o gate.
    guard = None if a.sem_guard else run_guard_smoke(a.python, root, a.config,
                                                       timeout_s=a.guard_timeout)
    codec = None if a.sem_codec else run_codec_smoke(a.python, root, a.config,
                                                       timeout_s=a.codec_timeout)
    rc = int(res["rc"])
    if rc == 0 and module_size["rc"] != 0:
        rc = int(module_size["rc"])
    if rc == 0 and guard is not None and guard["rc"] != 0:
        rc = int(guard["rc"])
    if rc == 0 and codec is not None and codec["rc"] != 0:
        rc = int(codec["rc"])
    if a.json:
        print(json.dumps({"schema": "predeploy-gate/1", "ok": rc == 0, "rc": rc,
                          "suite_rc": res["rc"],
                          "counts": res.get("counts") or {},
                          "seconds": res.get("seconds"),
                          "novas": res.get("novas") or [],
                          "falhas": res.get("failures") or [],
                          "baseline": list(baseline), "module_size": module_size,
                          "guard": guard or {}, "codec": codec or {}, "cerimonia": {},
                          "remote": res.get("remote") or {},
                          "suites": res.get("suites") or [],
                          **({"slowest": res.get("slowest") or []}
                             if a.durations and int(a.durations) > 0 else {})},
                         ensure_ascii=False))
    else:
        print(_fmt_remoto(res))
        from module_size_gate import format_result
        print(format_result(module_size))
        if guard is not None:
            print((guard.get("line") or "guard: inconclusivo") if guard["rc"] == 0
                  else f"guard: inconclusivo/vermelho ({guard.get('error') or guard.get('line')})")
        if codec is not None:
            print((codec.get("line") or "codec: inconclusivo") if codec["rc"] == 0
                  else f"codec: inconclusivo/vermelho ({codec.get('error') or codec.get('line')})")
    return rc


if __name__ == "__main__":                       # pragma: no cover - entrada do CLI
    raise SystemExit(main())
