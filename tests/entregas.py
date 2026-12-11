"""Registro declarativo das entregas de CONFIG do pool (t2885/F-714).

Antes desta tarefa o contrato do arquivo do deploy era escrito em constantes Python dentro de
duas suites (`test_t2318_combined_config.py` e `test_t2487_inkling_35.py`): cada entrega que
mexia na config viva exigia editar as DUAS listas `ADDED_*`/`CHANGED_*` a mao (a t2865 precisou
de 3 edicoes), o motivo/rollback de cada folha vivia em comentario — ou em lugar nenhum — e a
mesma entrega aparecia em varios `+` da concatenacao (a t2689 estava declarada mas faltava na
concatenacao: o teste precisava somar `ADDED + ADDED_T2689` na mao).

Agora um arquivo por entrega em `tests/fixtures/contract/entregas/<entrega>.json`:

    {
      "schema": "pool-entrega/2",
      "entrega": "t2487",                  # tambem o nome do arquivo
      "base": "texto livre: contra qual referencia o diff foi declarado",
      "motivo": "por que essas folhas existem (o que a entrega resolve)",
      "rollback": "o que fazer para desfazer",
      "added": ["settings.units.modes.S-INK-35.block", ...],
      "removed": [{"caminho": "...", "bases": ["live-t2275"]}],
      "changed": [{"caminho": "...", "antes": "S-INK", "depois": "S-INK-35",
                   "bases": ["live-control-host"]}],
      "dropped": ["..."]                   # declarado por um candidato anterior e ausente de
                                           # proposito no arquivo do deploy
    }

`added` e' sempre o CATALOGO contra a referencia da t2275 (`deploy/config-t2275-gpu-window.yaml`),
que e' o que o `test_t2318` compara com o primeiro diff. `removed`/`changed` carregam `bases`
porque a mesma folha pode mudar contra mais de uma referencia (a viva do control-host, o canario G4b)
e cada teste compara contra a sua:

* ``live-t2275``      ``deploy/config-t2275-gpu-window.yaml`` (referencia das t2317/t2314);
* ``live-control-host``      ``tests/fixtures/config-t2318-combined-live-a62e797f.yaml`` (viva 30/11);
* ``canario-g4b``     ``deploy/config-canario-g4b-35b.yaml`` (canario G4b da t2314);
* ``candidato-t2317`` ``deploy/config-t2317-inkling.yaml`` (candidato da t2317).

Regras que o carregador cobra (e o teste `test_t2885_entregas.py` prova):

* `schema`, `entrega`, `motivo` e `rollback` sao obrigatorios e nao podem ser vazios: uma
  entrega sem motivo/rollback era exatamente o que a lista anonima permitia;
* o nome do arquivo E' o id da entrega (nada de `final.json`, `v2.json`, `outros.json`);
* `base` de `changed`/`removed` tem de ser uma das referencias conhecidas (`BASES`);
* nenhuma folha pode ser declarada por duas entregas (em `added`, `removed`, `changed` ou
  `dropped`) — duas declaracoes da mesma folha fariam a uniao mentir sobre a base;
* a mesma folha nao pode estar em `added` e em `removed`/`dropped` (o diff contra uma base nao
  pode acrescentar e tirar a mesma chave).

Nada aqui le engine, GPU, rede ou relogio: so' JSON no disco.
"""
from __future__ import annotations

import json
from pathlib import Path

#: Diretorio versionado do registro.
DIR = Path(__file__).resolve().parent / "fixtures" / "contract" / "entregas"

#: Versao do formato de UM arquivo de entrega.
SCHEMA = "pool-entrega/2"

#: Campos obrigatorios (nao vazios) em toda entrega.
OBRIGATORIOS = ("schema", "entrega", "motivo", "rollback")

#: Referencias contra as quais `changed`/`removed` podem ser declarados.
BASES = {
    "live-t2275": "deploy/config-t2275-gpu-window.yaml (referencia das t2317/t2314)",
    "live-control-host": "tests/fixtures/config-t2318-combined-live-a62e797f.yaml (viva do control-host, 30/11)",
    "canario-g4b": "deploy/config-canario-g4b-35b.yaml (canario G4b da t2314)",
    "candidato-t2317": "deploy/config-t2317-inkling.yaml (candidato da t2317)",
}


class EntregaInvalida(ValueError):
    """Arquivo de entrega fora do formato — o contrato fica ilegivel, entao reprova."""


def arquivos(diretorio: Path | None = None) -> dict[str, Path]:
    """``{entrega: caminho}`` dos arquivos do registro (default: o versionado)."""
    pasta = Path(diretorio) if diretorio else DIR
    if not pasta.is_dir():
        raise EntregaInvalida(f"registro de entregas ausente: {pasta}")
    out = {p.stem: p for p in sorted(pasta.glob("*.json"))}
    if not out:
        raise EntregaInvalida(f"registro de entregas vazio: {pasta}")
    return out


def _bases(item: dict, onde: str, campo: str) -> list[str]:
    bases = item.get("bases")
    if not isinstance(bases, list) or not bases:
        raise EntregaInvalida(f"{onde}: `{campo}` exige `bases` (lista nao vazia)")
    desconhecidas = [b for b in bases if b not in BASES]
    if desconhecidas:
        raise EntregaInvalida(f"{onde}: base desconhecida {desconhecidas} "
                              f"(conhecidas: {sorted(BASES)})")
    return bases


def _valida(caminho: Path) -> dict:
    try:
        dados = json.loads(caminho.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise EntregaInvalida(f"{caminho.name}: JSON ilegivel ({exc})") from exc
    if not isinstance(dados, dict):
        raise EntregaInvalida(f"{caminho.name}: o arquivo tem de ser um objeto JSON")
    for campo in OBRIGATORIOS:
        valor = dados.get(campo)
        if not isinstance(valor, str) or not valor.strip():
            raise EntregaInvalida(f"{caminho.name}: `{campo}` obrigatorio (e nao vazio)")
    if dados["schema"] != SCHEMA:
        raise EntregaInvalida(f"{caminho.name}: schema {dados['schema']!r} != {SCHEMA!r}")
    if dados["entrega"] != caminho.stem:
        raise EntregaInvalida(f"{caminho.name}: `entrega` {dados['entrega']!r} nao casa com o "
                              f"nome do arquivo ({caminho.stem!r})")
    if len(dados["motivo"].strip()) < 20 or len(dados["rollback"].strip()) < 10:
        raise EntregaInvalida(f"{caminho.name}: `motivo`/`rollback` curtos demais para dizer "
                              f"alguma coisa (motivo>=20, rollback>=10 caracteres)")
    for campo in ("added", "dropped"):
        valor = dados.get(campo, [])
        if not isinstance(valor, list) or any(not isinstance(f, str) or not f for f in valor):
            raise EntregaInvalida(f"{caminho.name}: `{campo}` tem de ser lista de caminhos")
        if len(set(valor)) != len(valor):
            raise EntregaInvalida(f"{caminho.name}: `{campo}` com folha repetida")
    for campo in ("removed", "changed"):
        valor = dados.get(campo, [])
        if not isinstance(valor, list):
            raise EntregaInvalida(f"{caminho.name}: `{campo}` tem de ser lista")
        esperado = ({"caminho", "bases"} if campo == "removed"
                    else {"caminho", "antes", "depois", "bases"})
        for item in valor:
            if not isinstance(item, dict) or set(item) != esperado:
                raise EntregaInvalida(f"{caminho.name}: `{campo}` exige {sorted(esperado)}")
            if not isinstance(item["caminho"], str) or not item["caminho"]:
                raise EntregaInvalida(f"{caminho.name}: `{campo}.caminho` vazio")
            _bases(item, caminho.name, campo)
        if len({i["caminho"] for i in valor}) != len(valor):
            raise EntregaInvalida(f"{caminho.name}: `{campo}` com caminho repetido")
    return dados


def carregar(diretorio: Path | None = None) -> dict[str, dict]:
    """``{entrega: declaracao}`` de todo o registro, validado (duplicata entre arquivos reprova)."""
    out: dict[str, dict] = {}
    vistos: dict[tuple[str, str], str] = {}
    for nome, caminho in arquivos(diretorio).items():
        dados = _valida(caminho)
        for campo in ("added", "dropped"):
            for folha in dados.get(campo, []):
                chave = (campo, folha)
                if chave in vistos:
                    raise EntregaInvalida(f"folha {folha!r} declarada em `{campo}` por "
                                          f"{vistos[chave]} e {nome}")
                vistos[chave] = nome
        for campo in ("removed", "changed"):
            for item in dados.get(campo, []):
                for base in item["bases"]:
                    chave = (campo, f"{base}:{item['caminho']}")
                    if chave in vistos:
                        raise EntregaInvalida(f"folha {item['caminho']!r} em `{campo}` "
                                              f"({base}) por {vistos[chave]} e {nome}")
                    vistos[chave] = nome
        fora = (set(dados.get("added", []))
                & ({i["caminho"] for i in dados.get("removed", [])}
                   | set(dados.get("dropped", []))))
        if fora:
            raise EntregaInvalida(f"{nome}: folha em `added` E `removed`/`dropped` "
                                  f"({sorted(fora)})")
        out[nome] = dados
    return out


def _de(entrega: str | None, dados: dict[str, dict]) -> list[dict]:
    if entrega is None:
        return list(dados.values())
    if entrega not in dados:
        raise EntregaInvalida(f"entrega {entrega!r} nao existe no registro "
                              f"({', '.join(sorted(dados))})")
    return [dados[entrega]]


def acrescentadas(entrega: str | None = None, diretorio: Path | None = None) -> list[str]:
    """Folhas acrescentadas (de UMA entrega ou a uniao ordenada de todas)."""
    return sorted(f for d in _de(entrega, carregar(diretorio)) for f in d.get("added", []))


def removidas(entrega: str | None = None, base: str | None = None,
              diretorio: Path | None = None) -> list[str]:
    """Folhas removidas (filtradas pela base, quando dada)."""
    return sorted({i["caminho"] for d in _de(entrega, carregar(diretorio))
                   for i in d.get("removed", []) if base is None or base in i["bases"]})


def mudancas(entrega: str | None = None, base: str | None = None,
             diretorio: Path | None = None) -> list[tuple[str, object, object]]:
    """Folhas que MUDAM de valor: ``[(caminho, antes, depois)]`` (filtradas pela base)."""
    return sorted((i["caminho"], i["antes"], i["depois"]) for d in _de(entrega, carregar(diretorio))
                  for i in d.get("changed", []) if base is None or base in i["bases"])


def descartadas(entrega: str | None = None, diretorio: Path | None = None) -> list[str]:
    """Folhas que a cadeia anterior declarava e o arquivo do deploy NAO declara de proposito."""
    return sorted(f for d in _de(entrega, carregar(diretorio)) for f in d.get("dropped", []))
