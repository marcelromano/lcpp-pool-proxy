"""N1 (RESTRUCTURE §3) — coletores dos snapshots do contrato externo do pool-proxy.

Por que existe: a suite testa *comportamento*; a superficie que os consumidores leem
(painel, alerta, `deploy/`, `scripts/deploy/pp-metrics-fetch.sh`) nao estava fixada em
lugar nenhum. Uma refatoracao podia mudar a forma de um bloco do `/stats`, o nome de uma
metrica ou uma chave de config e **nenhum teste ficava vermelho**.

O que este modulo serializa (e `test_contract_surface.py` compara com
`tests/fixtures/contract/*.json`):

* ``routes.json``          — tabela de rotas: ``method path`` (HEAD implicito do aiohttp sai);
* ``reasons.json``        — vocabulario de ``X-Pool-Reason`` lido do codigo por AST;
* ``stats-tree.json``     — arvore de chaves do ``/stats`` (nomes, nunca valores);
* ``metrics-names.json``  — conjunto de nomes do ``/metrics`` (Prometheus, sem labels);
* ``config-keys.json``    — chaves + tipo + default de cada dataclass de ``config/schema.py``;
* ``config-live-keys.json`` — caminhos de chave da config VIVA do deploy
  (``deploy/config-t2318-combined.yaml``), em ordem: a config do repo nao pode mudar de
  forma sem declarar;
* ``stats-tree-live.json``/``metrics-names-live.json`` — a mesma arvore/conjunto com a
  config VIVA montada no ``App`` (sem rede, sem engine).

Nada aqui usa relogio, valor medido ou nome de backend: apenas **nomes**. Um numero que
muda a cada rodada nao pode entrar no snapshot; se entrar, o teste fica instavel e perde
o valor.

Divergiu -> o teste falha e mostra o caminho exato (`stats.health.<backend>.state`).
Quando a mudanca de superficie for proposital, regenere e revise o diff dos JSON **no
mesmo passo**:

    POOL_CONTRACT_RECORD=1 python -m pytest -q tests/test_contract_surface.py
"""
from __future__ import annotations

import ast
import dataclasses
import json
import os
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SNAPSHOT_DIR = HERE / "fixtures" / "contract"
PKG_DIR = HERE.parent / "pool_proxy"
LIVE_CONFIG = HERE.parent / "deploy" / "config-t2318-combined.yaml"

#: Variavel que troca "comparar" por "regravar os snapshots".
RECORD_ENV = "POOL_CONTRACT_RECORD"

#: Cabecalho cujo vocabulario e contrato (o painel filtra por ele).
REASON_HEADER = "X-Pool-Reason"


# --------------------------------------------------------------------------- snapshots
def _jsonable(value):
    """Normaliza para comparacao/gravacao: ordens e tipos estaveis, sem `set`."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, set):
        return sorted(_jsonable(v) for v in value)
    return value


def load_snapshot(name: str):
    path = SNAPSHOT_DIR / name
    return json.loads(path.read_text(encoding="utf-8"))


def record_snapshot(name: str, actual) -> None:
    path = SNAPSHOT_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(_jsonable(actual), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    # LF sempre: o snapshot e' comparado nas duas plataformas (Windows na estacao, Linux no
    # control-host) e o repositorio guarda LF — `write_text` sem `newline` gravaria CRLF aqui.
    tmp.write_text(body, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def diff_paths(expected, actual, _path: str = "") -> list[str]:
    """Diferenca legivel por **caminho de chave** (o que o teste precisa mostrar)."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        out: list[str] = []
        for key in sorted(set(expected) | set(actual)):
            where = f"{_path}.{key}" if _path else key
            if key not in expected:
                out.append(f"+ {where} = {json.dumps(actual[key], ensure_ascii=False)}")
            elif key not in actual:
                out.append(f"- {where} (sumiu)")
            else:
                out.extend(diff_paths(expected[key], actual[key], where))
        return out
    if isinstance(expected, list) and isinstance(actual, list):
        out = []
        only_expected = [x for x in expected if x not in actual]
        only_actual = [x for x in actual if x not in expected]
        for item in only_expected:
            out.append(f"- {_path}[] {json.dumps(item, ensure_ascii=False)} (sumiu)")
        for item in only_actual:
            out.append(f"+ {_path}[] {json.dumps(item, ensure_ascii=False)}")
        return out
    if expected != actual:
        return [f"~ {_path}: {json.dumps(expected, ensure_ascii=False)} -> "
                f"{json.dumps(actual, ensure_ascii=False)}"]
    return []


def check(name: str, actual) -> None:
    """Compara (ou regrava) um snapshot; falha listando o caminho de cada divergencia."""
    actual = _jsonable(actual)
    if os.environ.get(RECORD_ENV):
        record_snapshot(name, actual)
        pytest.skip(f"{name}: snapshot regravado ({RECORD_ENV}=1)")
    if not (SNAPSHOT_DIR / name).exists():
        pytest.fail(f"{name}: snapshot ausente; regenere com {RECORD_ENV}=1 ...")
    differences = diff_paths(load_snapshot(name), actual)
    assert not differences, (
        f"{name}: a superficie externa mudou ({len(differences)} diferenca(s)).\n"
        + "\n".join(differences[:40])
        + (f"\n... (+{len(differences) - 40})" if len(differences) > 40 else "")
        + f"\nSe for proposital: {RECORD_ENV}=1 python -m pytest -q "
          "tests/test_contract_surface.py e revise o diff do JSON."
    )


# ----------------------------------------------------------------------------- rotas
def route_table(app) -> list[str]:
    """``METHOD path`` de toda rota montada. HEAD sai: o aiohttp o adiciona nas GET."""
    routes = {(r.method, r.resource.canonical) for r in app.router.routes()}
    return sorted(f"{method} {path}" for method, path in routes if method != "HEAD")


# ---------------------------------------------------------------------- X-Pool-Reason
def _header_strings(value: ast.AST) -> list[str]:
    return [node.value for node in ast.walk(value)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)]


def _record_reason_value(value: ast.AST, literals: set[str], dynamic: list[str], where: str) -> None:
    """Classifica o valor do header: literal puro, f-string (dinamico) ou expressao."""
    if isinstance(value, ast.Constant) and isinstance(value.value, str):
        literals.add(value.value)
        return
    if isinstance(value, ast.JoinedStr):
        # f"{reason}+{cold}": os pedacos constantes ("+") nao sao motivos
        dynamic.append(f"{where}: {ast.unparse(value)}")
        return
    # `refuse.reason or "gpu_window"`, `reason`: os literais de fallback CONTAM como
    # vocabulario; o ponto de composicao entra em `dynamic` (um ponto novo = motivo novo).
    literals.update(_header_strings(value))
    dynamic.append(f"{where}: {ast.unparse(value)}")


#: Rotulo estavel dos pontos dinamicos: o **dono historico** do motivo.
#:
#: O identificador de um ponto dinamico e' ``arquivo: expressao``, e a docstring de
#: `reason_vocabulary` promete que um movimento puro nao mexe no snapshot. Isso so' vale se
#: o arquivo nao pesar: a onda 3 (S11-S15) levou exatamente este codigo de `app.py` para
#: `http/proxy.py`, `routing/admission.py`, `routing/lowband.py` e `kvtier_boot.py` **sem
#: mudar um motivo**. O mapa mantem o rotulo do dono historico; um ponto NOVO num arquivo
#: novo nao esta no mapa e aparece como ``arquivo: expressao`` — que e' o que o snapshot
#: deve pegar. Quando um motivo mudar de expressao, o snapshot muda (e' o objetivo).
MOVE_LABELS: dict[str, str] = {
    "http/proxy.py": "app.py",
    "routing/admission.py": "app.py",
    "routing/lowband.py": "app.py",
    "kvtier_boot.py": "app.py",
    "kv/dirty.py": "app.py",
}


def reason_vocabulary(pkg: Path | None = None) -> dict[str, list[str]]:
    """Vocabulario de ``X-Pool-Reason`` lido do codigo, sem importar nada.

    ``literals``: strings escritas como motivo (dict ``{"X-Pool-Reason": "x"}`` ou
    ``h["X-Pool-Reason"] = ...``). ``dynamic``: os pontos que montam o motivo em tempo de
    execucao (``refuse.reason``, ``str(why)``, ``f"{reason}+{cold}"``) — o conjunto deles
    tambem e contrato: um motivo novo so entra por um destes pontos, e cada ponto novo
    aparece aqui. O identificador nao carrega numero de linha para um movimento puro
    (mesmo codigo em outro arquivo) nao mexer no snapshot sem mudar o vocabulario.
    """
    pkg = pkg or PKG_DIR
    literals: set[str] = set()
    dynamic: list[str] = []
    for path in sorted(pkg.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = MOVE_LABELS.get(path.relative_to(pkg).as_posix(),
                             path.relative_to(pkg).as_posix())
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                for key, value in zip(node.keys, node.values):
                    if isinstance(key, ast.Constant) and key.value == REASON_HEADER:
                        _record_reason_value(value, literals, dynamic, rel)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if not isinstance(target, ast.Subscript):
                        continue
                    index = target.slice
                    if isinstance(index, ast.Constant) and index.value == REASON_HEADER:
                        _record_reason_value(node.value, literals, dynamic, rel)
    return {"literals": sorted(literals), "dynamic": sorted(dynamic)}


# ------------------------------------------------------------------------- /stats tree
def _merge(nodes: list):
    """Une os elementos de uma lista: o snapshot guarda nomes, entao listas de dicts
    (amostras) viram a **uniao** das chaves — o numero de amostras nao entra."""
    if not nodes:
        return "empty"
    first = nodes[0]
    if all(isinstance(n, dict) for n in nodes):
        out = {}
        for key in sorted({k for n in nodes for k in n}):
            out[key] = _merge([n[key] for n in nodes if key in n])
        return out
    if all(n == first for n in nodes):
        return first
    return "mixed:" + ",".join(sorted({json.dumps(n, sort_keys=True) for n in nodes}))


def stats_tree(value):
    """Arvore de nomes de um corpo JSON: dicts viram as chaves, listas a uniao dos itens e
    qualquer folha vira ``"value"``.

    Nao guardar o **tipo** da folha e' de proposito: o snapshot precisa ser estavel entre
    rodadas. `last_ok_s` e' `null` antes da primeira amostra boa e numero depois — o tipo
    mudaria sem nenhuma mudanca de superficie. O que interessa aqui e' o **nome** (e se o
    no e' objeto, lista ou folha), exatamente o que um dashboard le.
    """
    if isinstance(value, dict):
        # t2885: mapa com chaves TODAS numericas e' DADO do host, nao superficie. O caso real e'
        # `scheduler.vault.cold.bytes_by_level` (`{"0": .., "1": ..}`): o numero de niveis vem
        # dos tiers do cofre frio que existem NO HOST — no Windows a lista e' vazia e no control-host
        # tem dois niveis, entao o snapshot ficava com a forma de UMA plataforma e o teste
        # compara nas duas (`test_live_config_stats_tree_is_pinned`). A forma publicada e'
        # `{}` nas duas: o NOME do node continua pinado, as chaves de DADO nao.
        if value and all(isinstance(k, str) and k.isdigit() for k in value):
            return {}
        return {str(k): stats_tree(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return {"[]": _merge([stats_tree(v) for v in value])}
    return "value"


# ---------------------------------------------------------------------- /metrics names
def metrics_names(text: str) -> list[str]:
    """Nomes publicados (linhas de amostra e ``# TYPE/# HELP``), sem labels."""
    names: set[str] = set()
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            parts = line.split()
            if len(parts) >= 4 and parts[1] in ("TYPE", "HELP"):
                names.add(parts[2])
            continue
        names.add(line.split("{", 1)[0].split(" ", 1)[0])
    return sorted(names)


# ------------------------------------------------------------------------------ config
def _annotation(field) -> str:
    ann = field.type
    return ann if isinstance(ann, str) else getattr(ann, "__name__", repr(ann))


def _default_repr(value) -> str:
    """`repr` do default com o diretorio de estado neutralizado.

    Metade dos defaults deriva de `state_path()` (`ledger_dir`, `job_root`, ...). O
    diretorio de estado no teste e' um tempdir por sessao, entao sem isso o snapshot
    mudaria em toda rodada — e um snapshot que muda sozinho nao guarda contrato nenhum.
    O valor em si continua fixado: `<state>` no lugar do prefixo.
    """
    text = repr(value)
    from pool_proxy.obs.paths import state_dir

    directory = state_dir()
    for variant in (directory, directory.replace("\\", "\\\\")):
        if variant:
            text = text.replace(variant, "<state>")
    # O mesmo default tem que dar o MESMO texto nas duas plataformas: no Windows o `repr`
    # mostra o caminho com barra invertida escapada, no Linux com barra normal. Sem
    # normalizar, o snapshot s\u00f3 vale na plataforma que o gravou — e as duas rodam a suite
    # (Windows na esta\u00e7\u00e3o, Linux no control-host). Todas as barras invertidas que sobram nos
    # defaults vem de `state_path()`, ent\u00e3o virar `/` \u00e9 a normaliza\u00e7\u00e3o do snapshot, n\u00e3o
    # do valor em produ\u00e7\u00e3o.
    text = text.replace("\\\\", "/")
    return text


def config_snapshot() -> dict[str, dict[str, dict[str, str]]]:
    """``{dataclass: {campo: {type, default}}}`` de `config/schema.py`."""
    from pool_proxy.config import schema

    out: dict[str, dict[str, dict[str, str]]] = {}
    for name in sorted(dir(schema)):
        obj = getattr(schema, name)
        if not (isinstance(obj, type) and dataclasses.is_dataclass(obj)
                and obj.__module__ == schema.__name__):
            continue
        fields: dict[str, dict[str, str]] = {}
        for field in dataclasses.fields(obj):
            if field.default is not dataclasses.MISSING:
                default = _default_repr(field.default)
            elif field.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
                default = _default_repr(field.default_factory())
            else:
                default = "<required>"
            fields[field.name] = {"type": _annotation(field), "default": default}
        out[name] = fields
    return out


def live_config_keys(path: Path | None = None) -> list[str]:
    """Caminhos de chave (dotted) da config viva do deploy, em ordem."""
    import yaml

    path = path or LIVE_CONFIG
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out: list[str] = []

    def walk(node, prefix: str) -> None:
        if isinstance(node, dict):
            for key in node:
                walk(node[key], f"{prefix}.{key}" if prefix else str(key))
        elif isinstance(node, list):
            for index, item in enumerate(node):
                walk(item, f"{prefix}[{index}]")
        else:
            out.append(prefix)

    walk(data, "")
    return sorted(out)


# ---------------------------------------------------------------- allowlist do schema (t2885)
#: Notacao do caminho ate' um NODE de mapa do YAML: nome do campo e, para lista/dict de
#: dataclass, `*` no lugar do indice/chave dinamica (`units.modes.*.placements`). As chaves
#: desse node sao os campos da dataclass correspondente — e' a "allowlist do schema".
def _tipo(texto: str):
    """Nome de dataclass dentro de uma anotacao (`X`, `list[X]`, `dict[str, X] | None`).

    `config/schema.py` usa `from __future__ import annotations`, entao `field.type` e' STRING:
    sem resolver o texto, todo campo apareceria como folha escalar e a allowlist nao existiria.
    """
    from pool_proxy.config import schema

    base = texto.replace("Optional[", "[").replace(" ", "")
    base = base.split("|")[0].strip()
    if base.startswith("list[") and base.endswith("]"):
        return _tipo(base[5:-1])
    if base.startswith(("dict[", "Dict[")) and base.endswith("]"):
        return _tipo(base[base.index(",") + 1:-1])
    if base.startswith(("tuple[", "Tuple[")) and base.endswith("]"):
        return _tipo(base[base.index("[") + 1:-1].split(",")[0])
    obj = getattr(schema, base, None)
    return obj if isinstance(obj, type) and dataclasses.is_dataclass(obj) else None


def schema_allowlist(raiz=None) -> dict[str, dict]:
    """``{node: {"classe", "chaves", "obrigatorias", "filhos", "ciclo"?}}``.

    Cada node de MAPA que o arquivo do deploy pode ter, deduzido das dataclasses de
    `config/schema.py` — a MESMA fonte do `_build`, que recusa chave desconhecida. `filhos`
    diz, por campo, para onde o valor desce:

    * ``{"node": <caminho>, "tipo": "um"}``    — o valor E' o node (dataclass aninhada);
    * ``{"node": <caminho>, "tipo": "lista"}`` — cada item da lista e' o node;
    * ``{"node": <caminho>, "tipo": "mapa"}``  — cada VALOR do mapa e' o node (chave dinamica:
      `units.modes.*`, `backends.*`, `testjobs.boards.*`, `actuator.engines.*`...).

    `ciclo` marca a dataclass auto-referente (`EmbedOnDemandCfg.fallback`): um nivel e' o que a
    config pode declarar, e sem o corte o caminho cresceria para sempre.
    """
    from pool_proxy.config import schema

    raiz = raiz or schema.Config
    out: dict[str, dict] = {}

    def spec_de(cls, ciclo: bool = False) -> dict:
        campos = dataclasses.fields(cls)
        return {
            "classe": cls.__name__,
            "chaves": sorted(f.name for f in campos),
            "obrigatorias": sorted(f.name for f in campos
                                   if f.default is dataclasses.MISSING
                                   and f.default_factory is dataclasses.MISSING),
            "filhos": {},
            "ciclo": ciclo,
        }

    def anda(cls, caminho: str, ancestrais: frozenset = frozenset()) -> None:
        if caminho in out:
            return
        out[caminho] = spec_de(cls)
        for campo in dataclasses.fields(cls):
            filho = _tipo(_annotation(campo))
            if filho is None:
                continue
            nota = _annotation(campo).replace(" ", "")
            if nota.startswith(("list[", "List[")):
                tipo = "lista"
            elif nota.startswith(("dict[", "Dict[")):
                tipo = "mapa"
            else:
                tipo = "um"
            alvo = f"{caminho}.{campo.name}"
            out[caminho]["filhos"][campo.name] = {"node": alvo, "tipo": tipo}
            if filho in ancestrais | {cls}:
                out.setdefault(alvo, spec_de(filho, ciclo=True))
                continue
            anda(filho, alvo, ancestrais | {cls})

    anda(raiz, "config")
    return out


def config_vs_allowlist(config_path: Path | None = None) -> dict[str, list[str]]:
    """Confere a config VIVA contra a allowlist do schema, node a node.

    Devolve ``{"fora": [...], "faltando": [...], "nodes": [...]}``:

    * ``fora``     — chave na config que NAO e' campo da dataclass daquele node (o `_build`
      recusaria; aqui o erro vem com o caminho e sem carregar engine nenhuma);
    * ``faltando`` — campo OBRIGATORIO (sem default) da dataclass que a config nao declara;
    * ``nodes``    — nodes de mapa visitados (para o relatorio provar a cobertura).

    A direcao inversa completa (toda chave da allowlist presente na config) nao existe para
    campo com default: o arquivo do deploy declara 29 dos 131 campos de `Settings` e o resto e'
    default do schema. O que se cobra de verdade e': **no node raiz, as chaves da config sao
    exatamente os campos de `Config`** (`test_..._raiz_casa_com_o_schema`), e em todo node as
    obrigatorias aparecem.
    """
    import yaml

    from pool_proxy.config import schema

    allow = schema_allowlist(schema.Config)
    data = yaml.safe_load(Path(config_path or LIVE_CONFIG).read_text(encoding="utf-8")) or {}
    fora: list[str] = []
    faltando: list[str] = []
    visitados: list[str] = []

    def anda(node, caminho: str, profundidade: int = 0) -> None:
        spec = allow.get(caminho)
        if spec is None or not isinstance(node, dict) or profundidade > 32:
            return
        visitados.append(caminho)
        for chave in sorted(set(node) - set(spec["chaves"])):
            fora.append(f"{caminho}.{chave}" if caminho != "config" else chave)
        for chave in spec["obrigatorias"]:
            if chave not in node:
                faltando.append(f"{caminho}.{chave}")
        for chave, valor in node.items():
            filho = spec["filhos"].get(chave)
            if filho is None:
                continue
            if filho["tipo"] == "lista":
                for item in valor or []:
                    anda(item, filho["node"], profundidade + 1)
            elif filho["tipo"] == "mapa":
                for item in (valor or {}).values():
                    anda(item, filho["node"], profundidade + 1)
            else:
                anda(valor, filho["node"], profundidade + 1)

    anda(data, "config")
    return {"fora": fora, "faltando": faltando, "nodes": sorted(set(visitados))}
