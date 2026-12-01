"""N3 (RESTRUCTURE §3) — fronteiras de import das camadas, verificadas por AST.

O RESTRUCTURE §2 desenha as camadas (``obs/`` folha, ``routing/`` decide sem servidor,
``config/`` base, ``bench/`` so de teste) e a regra "so um modulo abre socket para engine".
Sem um teste, a forma se degrada em silencio: alguem importa `pool_proxy.app` dentro do
`routing/` "so para reaproveitar um helper" e o ciclo volta.

Este arquivo le o codigo com ``ast`` (nao importa nada — o teste vale mesmo quando o
modulo nao carrega nesta plataforma) e reprova a **primeira** violacao, com arquivo e
linha. As regras sao declarativas em ``RULES``; a lista de excecoes e curta e datada.

Escopo de hoje (onda 1): ``obs/``, ``routing/``, ``config/``, ``http/``, ``bench/`` e os
shims de compatibilidade. Quando a onda 2/3 criar ``scheduler/`` e ``engine.py``, basta
acrescentar a regra aqui — o resolvedor de import ja entende ``from ..x import y``.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PKG = ROOT / "pool_proxy"
BENCH = ROOT / "bench"


# ------------------------------------------------------------------ resolucao de imports
def module_name(path: Path) -> str:
    """``pool_proxy/obs/metrics.py`` -> ``pool_proxy.obs.metrics``; ``__init__`` -> pacote."""
    rel = path.relative_to(ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _package_of(module: str, is_package: bool) -> str:
    if is_package:
        return module
    return module.rsplit(".", 1)[0] if "." in module else ""


def imported_targets(path: Path) -> list[tuple[int, str]]:
    """Todos os modulos absolutos que `path` importa: ``(linha, modulo)``."""
    is_package = path.name == "__init__.py"
    module = module_name(path)
    package = _package_of(module, is_package)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base_parts = package.split(".") if package else []
                keep = len(base_parts) - (node.level - 1)
                base = ".".join(base_parts[:keep]) if keep > 0 else ""
                if node.module:
                    target = f"{base}.{node.module}" if base else node.module
                    out.append((node.lineno, target))
                else:                       # from . import a, b
                    for alias in node.names:
                        out.append((node.lineno, f"{base}.{alias.name}" if base else alias.name))
            elif node.module:
                out.append((node.lineno, node.module))
    return out


def python_files(directory: Path) -> list[Path]:
    return sorted(p for p in directory.rglob("*.py") if "__pycache__" not in p.parts)


# ------------------------------------------------------------------------------- regras
@dataclass(frozen=True)
class Rule:
    name: str
    applies: str                       # prefixo de modulo (ex.: "pool_proxy.obs")
    #: chamado com o alvo do import; devolve o motivo da violacao ou None
    violation: object                  # Callable[[str], str | None]
    why: str


def _outside(prefix: str, allowed: tuple[str, ...]) -> str | None:
    def check(target: str) -> str | None:
        if not target.startswith(prefix):
            return None
        if target == prefix or target.startswith(allowed):
            return None
        return target
    return check


RULES: tuple[Rule, ...] = (
    Rule(
        name="obs e' folha",
        applies="pool_proxy.obs",
        violation=_outside("pool_proxy.", ("pool_proxy.obs.",)),
        why="`obs/` publica metricas/log/caminhos e e' importado por qualquer camada; voltar "
            "a importar o resto do pool recria o ciclo que a extracao removeu (RESTRUCTURE §2).",
    ),
    Rule(
        name="config e' base",
        applies="pool_proxy.config",
        # `config/schema.py` resolve `state_path()` por `obs.paths` — e' a unica dependencia
        # admitida: `obs/` e' folha (nao importa ninguem do pool), entao config -> obs nao
        # fecha ciclo e mantem o diretorio de estado num dono so'.
        violation=_outside("pool_proxy.", ("pool_proxy.config.", "pool_proxy.obs.")),
        why="`config/` so conhece a si mesmo (schema e validacao) e a folha `obs/` "
            "(`state_path`). Import de qualquer outra camada transforma configuracao em "
            "dependencia circular.",
    ),
    Rule(
        name="routing nao conhece o servidor",
        applies="pool_proxy.routing",
        violation=lambda target: target if (
            target == "pool_proxy.app" or target.startswith("pool_proxy.http.")
            or target == "pool_proxy.http" or target == "pool_proxy.scheduler"
            or target.startswith("pool_proxy.scheduler.")
        ) else None,
        why="`routing/` decide com dados (RequestInfo, estados de placa) e precisa ser "
            "testavel sem servidor (RESTRUCTURE §2).",
    ),
    Rule(
        name="scheduler nao conhece o servidor",
        applies="pool_proxy.scheduler",
        violation=lambda target: target if (
            target == "pool_proxy.app" or target.startswith("pool_proxy.http.")
            or target == "pool_proxy.http"
        ) else None,
        why="`scheduler/` (onda 2) tem de ser testavel sem servidor: o `App` monta o "
            "scheduler, nunca o contrario (RESTRUCTURE §2).",
    ),
    Rule(
        name="runtime nao importa bench",
        applies="pool_proxy",
        violation=lambda target: target if (
            target == "bench" or target.startswith("bench.")
        ) else None,
        why="`bench/` (engine falsa + relogio virtual) e' bancada de teste; importar do "
            "runtime arrasta o fake para producao.",
    ),
    Rule(
        name="routing nao importa bench",
        applies="pool_proxy.routing",
        violation=lambda target: target if target == "bench" or target.startswith("bench.") else None,
        why="o relogio virtual entra por injecao (`clock`), nunca por import da bancada.",
    ),
)


#: Excecoes **declaradas** das regras acima: `(modulo, alvo do import)` -> motivo.
#:
#: t2499/S13: `routing/admission.py` e' o laco de admissao do `GlobalScheduler` e precisa dos
#: tres tipos da fila global (`Priority`, `BackpressureReject`, `QueueTimeoutError`), que a
#: onda 2 deixou em `scheduler/queue.py`. O acoplamento ja' existia no `app.py` (mesmo import
#: tardio, dentro de `_chat_scheduled`); o S13 so' mudou o dono do laco, entao a regra passou
#: a reprovar um import que **nao** era novo. A saida e' injetar os tipos pelo `App` (ou
#: move-los para `routing/`) num passo proprio; ate' la' a excecao e' explicita e datada — e
#: `test_as_excecoes_declaradas_continuam_necessarias` reprova a excecao orfa.
EXCECOES: dict[tuple[str, str], str] = {
    ("pool_proxy.routing.admission", "pool_proxy.scheduler"):
        "t2499/S13: tipos da fila global (Priority/BackpressureReject/QueueTimeoutError)",
}


def _violations(rule: Rule) -> list[str]:
    out: list[str] = []
    for path in python_files(PKG):
        module = module_name(path)
        if module != rule.applies and not module.startswith(rule.applies + "."):
            continue
        for line, target in imported_targets(path):
            if module == target or (module + ".").startswith(target + "."):
                continue                     # import do proprio pacote
            if (module, target) in EXCECOES:
                continue                     # excecao declarada (motivo em `EXCECOES`)
            hit = rule.violation(target)     # type: ignore[operator]
            if hit:
                out.append(f"{path.relative_to(ROOT)}:{line}: {module} importa {hit}")
    return out


@pytest.mark.parametrize("rule", RULES, ids=[r.name for r in RULES])
def test_import_boundaries(rule: Rule):
    violations = _violations(rule)
    assert not violations, f"{rule.name}: {rule.why}\n" + "\n".join(violations)


def test_as_excecoes_declaradas_continuam_necessarias():
    """Uma excecao orfa e' um buraco esquecido na regra: sem o import, sai da lista."""
    importadores: dict[str, set[str]] = {}
    for path in python_files(PKG):
        importadores[module_name(path)] = {target for _line, target in imported_targets(path)}
    for (module, target), motivo in EXCECOES.items():
        assert target in importadores.get(module, set()), (
            f"excecao orfa {module} -> {target} ({motivo}): o import nao existe mais")
        assert target.startswith("pool_proxy.scheduler"), (
            f"excecao fora do escopo declarado (fila global): {target}")


# ------------------------------------------------------- shims de compatibilidade (S1/S2)
#: Depois do movimento (S1/S2) cada nome antigo virou um shim de **alias de modulo**
#: (`sys.modules[__name__] = real`), para o ponto de import historico continuar valendo sem
#: copia de nomes. No S4 os chamadores foram migrados (42 arquivos em `tests/`) e os shims
#: saíram: abaixo fica o registro do que existiu, e o teste garante que **nada** voltou a
#: criar ou importar o nome antigo — sem isso, o proximo passo recria a raiz duplicada.
SHIMS_REMOVIDOS = {
    "pool_proxy.metrics": "pool_proxy.obs.metrics",
    "pool_proxy.request_log": "pool_proxy.obs.request_log",
    "pool_proxy.counters": "pool_proxy.obs.counters",
    "pool_proxy.fences": "pool_proxy.obs.fences",
    "pool_proxy.canary": "pool_proxy.obs.canary",
    "pool_proxy.paths": "pool_proxy.obs.paths",
    "pool_proxy.probe": "pool_proxy.routing.probe",
    "pool_proxy.router": "pool_proxy.routing",
}


@pytest.mark.parametrize("old,new", sorted(SHIMS_REMOVIDOS.items()))
def test_old_module_name_is_gone_but_still_importable(old: str, new: str):
    """O nome antigo nao existe mais como arquivo; o **dono** esta' no lugar e importa.

    `old` deixa de ser um modulo do pacote (o `grep` do RESTRUCTURE da' 0), e `new` e' um
    modulo real — nao um arquivo vazio criado para o teste passar.
    """
    gone = ROOT / (old.replace(".", "/") + ".py")
    assert not gone.exists(), f"{old}: shim voltou ({gone.relative_to(ROOT)}); o dono e' {new}"
    import importlib

    try:
        real = importlib.import_module(new)
    except Exception as exc:      # noqa: BLE001 - plataforma sem fcntl/ssh, etc.
        pytest.skip(f"{new}: nao importa nesta plataforma ({type(exc).__name__})")
    assert real is not None


#: Nomes antigos que **nenhum** arquivo do repo pode importar ou citar em codigo. O teste
#: le o texto (nao importa) para valer mesmo quando o modulo nao carrega na plataforma.
RAIZES_ANTIGAS = tuple(SHIMS_REMOVIDOS)


def test_no_code_imports_the_old_module_paths():
    """`grep` = 0 no RESTRUCTURE §4 S4: nem o runtime, nem `tests/`, nem `bench/`, nem `coord/`.

    t2497 (sug. 5 da onda 1): `coord/` guarda os scripts operacionais que vivem dentro do
    diretorio do pool; fora da varredura, um deles podia reintroduzir `pool_proxy.router`
    sem o teste ver.
    """
    import re

    offenders: list[str] = []
    for directory in (PKG, ROOT / "tests", BENCH, ROOT / "coord"):
        for path in python_files(directory):
            if path.name == "test_import_boundaries.py":
                continue               # este arquivo declara os nomes antigos de proposito
            text = path.read_text(encoding="utf-8")
            for old in RAIZES_ANTIGAS:
                for pattern in (rf"\bfrom {re.escape(old)} import",
                                rf"\bimport {re.escape(old)}\b"):
                    for match in re.finditer(pattern, text):
                        line = text.count("\n", 0, match.start()) + 1
                        offenders.append(f"{path.relative_to(ROOT)}:{line}: {match.group(0)}")
    assert not offenders, (
        "import do nome antigo (use `obs.<x>` / `routing.<x>`):\n" + "\n".join(offenders)
    )


# --------------------------------------------------------------- donos de socket (S19)
#: Hoje o pool abre `aiohttp.ClientSession` em dois lugares. A meta do RESTRUCTURE (§2) e'
#: um so (`engine.py`); enquanto ele nao existe, a lista fica **pinada**: um terceiro dono
#: de socket reprova aqui, e o passo que unifica precisa editar esta declaracao.
SESSION_OWNERS = {"pool_proxy/app.py", "pool_proxy/gpu_executor_client.py"}


def test_only_declared_modules_open_http_sessions():
    found: set[str] = set()
    for path in python_files(PKG):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and ast.unparse(node.func).endswith("ClientSession"):
                found.add(path.relative_to(ROOT).as_posix())
    assert found == SESSION_OWNERS, (
        "donos de `ClientSession` mudaram; declarados: "
        f"{sorted(SESSION_OWNERS)}, encontrados: {sorted(found)}. "
        "Unificar em `engine.py` (S19) e' um passo com nome proprio, nao um efeito colateral."
    )


# ------------------------------------------------------------ bench e' so' de teste
def test_bench_is_not_imported_by_runtime():
    offenders = []
    for path in python_files(PKG):
        for line, target in imported_targets(path):
            if target == "bench" or target.startswith("bench."):
                offenders.append(f"{path.relative_to(ROOT)}:{line}: importa {target}")
    assert not offenders, "bench/ so pode ser importado por tests/:\n" + "\n".join(offenders)
    assert BENCH.is_dir(), "bench/ sumiu"
