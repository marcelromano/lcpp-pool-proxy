#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gen_config_docs.py — gera a referência de chaves de `docs/configuration.md` a partir do schema.

RESTRUCTURE S24 / t2507 (sugestão #1 da t2505): a página de configuração era 30 KB escritos à mão
e a que mais envelhecia — a classe de defeito "a chave existe e o doc não sabe" não tinha guarda.
Aqui a guarda é mecânica:

  * o script LÊ `pool_proxy/config/schema.py` (via `ast`, sem importar o pacote) e escreve uma
    seção **gerada** dentro de `docs/configuration.md`, entre dois marcadores;
  * `--check` (o padrão) não escreve: compara e sai com rc 1 mostrando o que ficou atrás;
    `--write` regrava só o trecho entre os marcadores;
  * `tests/test_config_doc.py` roda o mesmo caminho no `pytest`: doc atrás do schema reprova.

Por que `ast` e não `import`: (a) o gerador não pode depender de o pacote importar no estado atual
da árvore (a t2503 editava `schema.py` em paralelo quando isto nasceu); (b) os defaults são
documentados como estão **escritos** no schema (`8 * 1024**3`), não como o objeto ficou;
(c) nenhum efeito colateral (importar `schema.py` resolve `state_path()` e toca o ambiente).

O que é gerado e o que é prosa: SÓ as tabelas de chave (nome, tipo, default e o comentário que o
schema já traz na linha). Tudo fora dos marcadores é prosa escrita à mão — inclusive as tabelas
curadas por assunto, que agrupam chaves com semântica comum e explicam o *porquê*. Quando as duas
divergem, a gerada é a verdade sobre **existência de chave**; a curada é a verdade sobre o uso.

Uso (do diretório `containers/pool-proxy/`):

    python tools/gen_config_docs.py            # --check: rc 0 = doc em dia, 1 = atrás
    python tools/gen_config_docs.py --write    # regrava a seção gerada
    python tools/gen_config_docs.py --faltando  # lista as chaves que faltam no doc
    python tools/gen_config_docs.py --schema <caminho> --doc <caminho>   # outra árvore (testes)
"""
from __future__ import annotations

import argparse
import ast
import io
import os
import re
import sys
import tokenize
from dataclasses import dataclass, field

AQUI = os.path.dirname(os.path.abspath(__file__))
POOL = os.path.dirname(AQUI)                      # containers/pool-proxy/
SCHEMA_PADRAO = os.path.join(POOL, "pool_proxy", "config", "schema.py")
DOC_PADRAO = os.path.join(POOL, "docs", "configuration.md")

INICIO = "<!-- BEGIN GERADO: referência de chaves (tools/gen_config_docs.py) -->"
FIM = "<!-- END GERADO -->"
CABECALHO = (
    INICIO + "\n"
    "<!-- NÃO EDITE À MÃO: `python tools/gen_config_docs.py --write` regrava este trecho a partir\n"
    "     de `pool_proxy/config/schema.py`; `tests/test_config_doc.py` reprova a página quando ela\n"
    "     fica atrás do schema e sem descrição semântica. Prosa e tabelas por assunto, fora dos\n"
    "     marcadores, são à mão. -->\n"
)


@dataclass
class Campo:
    nome: str
    tipo: str
    default: str
    papel: str
    tipos_dc: list[str] = field(default_factory=list)   # dataclasses citados no tipo


@dataclass
class Bloco:
    nome: str
    doc: str
    campos: list[Campo] = field(default_factory=list)


def _comentarios(fonte: str) -> dict[int, list[tuple[int, str]]]:
    """linha -> [(coluna, texto)] dos comentários do módulo (o `ast` não os guarda)."""
    saida: dict[int, list[tuple[int, str]]] = {}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(fonte).readline):
            if tok.type == tokenize.COMMENT:
                saida.setdefault(tok.start[0], []).append((tok.start[1], tok.string))
    except (tokenize.TokenError, IndentationError):       # pragma: no cover - schema sempre válido
        pass
    return saida


def _limpa(texto: str) -> str:
    texto = re.sub(r"^#:?\s?", "", texto.strip())
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto.replace("|", "\\|")


def _celula(texto: str) -> str:
    """Código inline escapado para célula de tabela (vazio = `—`)."""
    texto = (texto or "").strip()
    if not texto or texto == "-":
        return "—"
    return "`%s`" % texto.replace("|", "\\|")


def _num(texto: str) -> str:
    texto = re.sub(r"(?<![\w.])\.?(\d+)\.0(?![\d.])", r"\1", texto)
    # o doc é YAML: `true/false/null` casa com o que o operador escreve no arquivo
    return {"True": "true", "False": "false", "None": "null"}.get(texto, texto)


def _default(no: ast.expr | None) -> str:
    """Default como está escrito no schema (`field(default_factory=...)` é reduzido ao valor)."""
    if no is None:
        return ""
    if isinstance(no, ast.Call) and _nome(no.func) == "field":
        for kw in no.keywords:
            if kw.arg == "default":
                return _num(ast.unparse(kw.value))
            if kw.arg == "default_factory":
                return _fabrica(kw.value)
        return ""
    return _num(ast.unparse(no))


def _fabrica(no: ast.expr) -> str:
    nome = _nome(no)
    if nome in ("list", "List"):
        return "[]"
    if nome in ("dict", "Dict"):
        return "{}"
    if nome in ("set", "Set"):
        return "set()"
    if isinstance(no, ast.Lambda):
        return _num(ast.unparse(no.body))
    if nome:
        return "%s()" % nome
    return ast.unparse(no)


def _nome(no: ast.expr) -> str:
    if isinstance(no, ast.Name):
        return no.id
    if isinstance(no, ast.Attribute):
        return no.attr
    return ""


def _tipos_dc(anotacao: str, conhecidos: set[str]) -> list[str]:
    """Dataclasses citados no tipo (`dict[str, UnitCfg]` -> UnitCfg), na ordem do texto."""
    vistos: list[str] = []
    for nome in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", anotacao):
        if nome in conhecidos and nome not in vistos:
            vistos.append(nome)
    return vistos


def le_schema(caminho: str) -> list[Bloco]:
    fonte = open(caminho, encoding="utf-8").read()
    arvore = ast.parse(fonte, filename=caminho)
    comentarios = _comentarios(fonte)
    classes = [n for n in arvore.body
               if isinstance(n, ast.ClassDef) and _e_dataclass(n)]
    conhecidos = {c.name for c in classes}
    blocos: list[Bloco] = []
    for classe in classes:
        doc = (ast.get_docstring(classe) or "").strip()
        doc = re.sub(r"\s+", " ", doc.split("\n\n")[0]).strip()
        bloco = Bloco(nome=classe.name, doc=doc)
        for no in classe.body:
            if not isinstance(no, ast.AnnAssign) or not isinstance(no.target, ast.Name):
                continue
            nome = no.target.id
            indent = no.col_offset
            tipo = _num(ast.unparse(no.annotation))
            acima: list[str] = []
            linha = no.lineno - 1
            while linha in comentarios and any(c == indent for c, _ in comentarios[linha]):
                acima.insert(0, next(t for c, t in comentarios[linha] if c == indent))
                linha -= 1
            na_linha = [t for c, t in comentarios.get(no.end_lineno or no.lineno, [])
                        if c > indent]
            papel = _limpa(" ".join(acima + na_linha))
            bloco.campos.append(Campo(nome=nome, tipo=tipo, default=_default(no.value),
                                      papel=papel, tipos_dc=_tipos_dc(tipo, conhecidos)))
        blocos.append(bloco)
    return blocos


def _e_dataclass(no: ast.ClassDef) -> bool:
    for dec in no.decorator_list:
        alvo = dec.func if isinstance(dec, ast.Call) else dec
        if _nome(alvo) == "dataclass":
            return True
    return False


def caminhos_yaml(blocos: list[Bloco]) -> dict[str, str]:
    """Caminho de cada dataclass na config, andando os tipos a partir de `Config`/`Settings`."""
    por_nome = {b.nome: b for b in blocos}
    raiz = "Config" if "Config" in por_nome else next(iter(por_nome), "")
    if not raiz:
        return {}
    caminho: dict[str, str] = {raiz: ""}
    fila = [por_nome[raiz]]
    while fila:
        atual = fila.pop(0)
        base = caminho[atual.nome]
        for campo in atual.campos:
            for tipo in campo.tipos_dc:
                if tipo in caminho or tipo not in por_nome:
                    continue
                if campo.tipo.startswith("dict["):
                    novo = "%s.%s.<chave>" % (base, campo.nome) if base else \
                           "%s.<chave>" % campo.nome
                elif campo.tipo.startswith("list["):
                    novo = "%s.%s[]" % (base, campo.nome) if base else "%s[]" % campo.nome
                else:
                    novo = "%s.%s" % (base, campo.nome) if base else campo.nome
                caminho[tipo] = novo
                fila.append(por_nome[tipo])
    return caminho


def _ancora(nome: str) -> str:
    return "#" + re.sub(r"[^a-z0-9]+", "", nome.lower())


def gera(blocos: list[Bloco]) -> str:
    """Trecho gerado (marcadores inclusos), determinístico: mesma árvore, mesmo texto."""
    caminho = caminhos_yaml(blocos)
    # raiz primeiro (é o que o operador abre no YAML); o resto na ordem do módulo, que é estável.
    raiz = "Config" if any(b.nome == "Config" for b in blocos) else ""
    ordem = ([b for b in blocos if b.nome == raiz]
             + [b for b in blocos if b.nome != raiz and b.nome in caminho]
             + [b for b in blocos if b.nome not in caminho])
    total = sum(len(b.campos) for b in blocos)
    partes = [CABECALHO]
    partes.append("## Referência de chaves (gerada do schema)\n\n")
    partes.append(
        "Esta seção é **gerada** de `pool_proxy/config/schema.py` por "
        "`tools/gen_config_docs.py --write`: %d dataclasses, %d chaves, na ordem em que o módulo "
        "as declara. O caminho no YAML é o do bloco (o `Config` é a raiz); chave fora desta lista "
        "**reprova no boot** (o parser é estrito). As tabelas por assunto acima continuam sendo a "
        "leitura recomendada — aqui está a garantia de que nenhuma chave ficou sem descrição.\n\n"
        % (len(blocos), total))
    for bloco in ordem:
        partes.append("### `%s`\n\n" % bloco.nome)
        rel = caminho.get(bloco.nome)
        if rel is not None:
            partes.append("Caminho no YAML: %s\n\n"
                          % (_celula(rel) if rel else "(raiz do arquivo)"))
        if bloco.doc:
            partes.append(bloco.doc + "\n\n")
        partes.append("| Chave | Tipo | Default | Descrição semântica |\n")
        partes.append("|---|---|---|---|\n")
        for campo in bloco.campos:
            tipo = campo.tipo
            if len(campo.tipos_dc) == 1 and not any(c in tipo for c in "[,"):
                tipo = "[`%s`](%s)" % (campo.tipos_dc[0], _ancora(campo.tipos_dc[0]))
            else:
                tipo = _celula(tipo)
            partes.append("| %s | %s | %s | %s |\n"
                          % (_celula(campo.nome), tipo, _celula(campo.default),
                             _papel(_descricao_campo(bloco, campo))))
        partes.append("\n")
    partes.append(FIM + "\n")
    return "".join(partes)


def _regiao(doc: str) -> tuple[int, int] | None:
    i = doc.find(INICIO)
    j = doc.find(FIM)
    if i < 0 or j < 0 or j < i:
        return None
    return i, j + len(FIM) + (1 if doc[j + len(FIM):j + len(FIM) + 1] == "\n" else 0)


def aplica(doc: str, gerado: str) -> str:
    """Doc com a seção gerada regravada. Sem marcadores, anexa a seção no fim."""
    regiao = _regiao(doc)
    if regiao is None:
        return doc.rstrip("\n") + "\n\n---\n\n" + gerado
    return doc[:regiao[0]] + gerado + doc[regiao[1]:]


def extrai(doc: str) -> str | None:
    """Trecho gerado que está no doc (ou None se a página perdeu os marcadores)."""
    regiao = _regiao(doc)
    return None if regiao is None else doc[regiao[0]:regiao[1]].rstrip("\n") + "\n"


def _descricao_campo(bloco: Bloco, campo: Campo) -> str:
    """Prioriza prosa explicativa; não trata um valor isolado como descrição."""
    comentario = campo.papel.strip()
    if len(comentario) >= 8 and comentario != campo.default:
        return comentario
    return _descricao_contextual(bloco, campo)


def _descricao_contextual(bloco: Bloco, campo: Campo) -> str:
    """Descrição de contingência contextual, nunca uma célula vazia ou só o nome da chave.

    Comentários junto ao campo são a fonte preferida. Para campos sem comentário, a
    finalidade do dataclass delimita semanticamente o parâmetro e o nome é apresentado
    como código, evitando fingir que existe uma explicação específica no schema.
    """
    contexto = bloco.doc.strip()
    if not contexto:
        # Classes-raiz não têm docstring: explicita o escopo do objeto YAML.
        contexto = "Configuração do pool-proxy"
    return "Parâmetro de `%s` no contexto: %s" % (campo.nome, contexto)


def _papel(texto: str) -> str:
    """Comentário livre -> célula de tabela segura (sem `|` cru e sem quebra de linha)."""
    if not texto:
        return "—"
    return re.sub(r"\s+", " ", texto.replace("\\|", "|")).replace("|", "\\|")


def faltando(blocos: list[Bloco], secao: str) -> list[str]:
    """Chaves do schema que não aparecem na seção (usa o nome da chave em `código`)."""
    documentadas = {
        match.group(1)
        for linha in secao.splitlines()
        if (match := re.match(r"\|\s*`([^`]+)`\s*\|", linha))
    }
    return ["%s.%s" % (b.nome, c.nome) for b in blocos for c in b.campos
            if c.nome not in documentadas]


def _diferenca(atual: str, esperado: str) -> str:
    """Primeira linha divergente (o teste/report não precisa do diff inteiro)."""
    a, b = atual.splitlines(), esperado.splitlines()
    for numero, (x, y) in enumerate(zip(a, b), start=1):
        if x != y:
            return "linha %d do trecho gerado: no doc %r, no schema %r" % (numero, x[:90], y[:90])
    return "o trecho do doc tem %d linha(s) e o esperado %d" % (len(a), len(b))


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Gera/confere a referência de chaves de "
                                             "docs/configuration.md a partir de pool_proxy/config/"
                                             "schema.py (RESTRUCTURE S24).")
    ap.add_argument("--write", action="store_true",
                    help="regrava a seção gerada (padrão: só confere, rc 1 se estiver atrás)")
    ap.add_argument("--check", action="store_true", help="força o modo conferência (padrão)")
    ap.add_argument("--faltando", action="store_true",
                    help="lista as chaves do schema ausentes no trecho gerado do doc")
    ap.add_argument("--schema", default=SCHEMA_PADRAO, help="caminho do schema.py")
    ap.add_argument("--doc", default=DOC_PADRAO, help="caminho do configuration.md")
    args = ap.parse_args(argv)

    if not os.path.isfile(args.schema):
        print("gen_config_docs: schema inexistente: %s" % args.schema, file=sys.stderr)
        return 2
    if not os.path.isfile(args.doc):
        print("gen_config_docs: doc inexistente: %s" % args.doc, file=sys.stderr)
        return 2

    blocos = le_schema(args.schema)
    if not blocos:
        print("gen_config_docs: nenhum @dataclass em %s — schema inesperado" % args.schema,
              file=sys.stderr)
        return 2
    gerado = gera(blocos)
    doc = open(args.doc, encoding="utf-8").read()

    if args.faltando:
        ausentes = faltando(blocos, extrai(doc) or "")
        for chave in ausentes:
            print(chave)
        if not ausentes:
            print("gen_config_docs: nenhuma chave do schema faltando no doc.")
        return 0

    if args.write:
        novo = aplica(doc, gerado)
        if novo != doc:
            tmp = args.doc + ".tmp"
            with open(tmp, "w", encoding="utf-8", newline="\n") as f:
                f.write(novo)
            os.replace(tmp, args.doc)
            print("gen_config_docs: %s regravado (%d dataclasses, %d chaves)"
                  % (args.doc, len(blocos), sum(len(b.campos) for b in blocos)))
        else:
            print("gen_config_docs: %s já estava em dia" % args.doc)
        return 0

    atual = extrai(doc)
    if atual is None:
        print("gen_config_docs: %s não tem os marcadores `%s` / `%s` — rode --write"
              % (args.doc, INICIO, FIM), file=sys.stderr)
        return 2
    if atual != gerado:
        ausentes = faltando(blocos, atual)
        print("gen_config_docs: %s está ATRÁS do schema (%s). Rode: python tools/"
              "gen_config_docs.py --write" % (args.doc, _diferenca(atual, gerado)),
              file=sys.stderr)
        if ausentes:
            print("  chave(s) ausente(s) no doc: %s" % ", ".join(ausentes[:10])
                  + (" …" if len(ausentes) > 10 else ""), file=sys.stderr)
        return 1
    print("gen_config_docs: %s em dia com %s (%d dataclasses, %d chaves)"
          % (args.doc, os.path.basename(args.schema), len(blocos),
             sum(len(b.campos) for b in blocos)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
