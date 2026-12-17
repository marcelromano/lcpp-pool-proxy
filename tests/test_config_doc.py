"""`docs/configuration.md` não pode ficar atrás de `pool_proxy/config/schema.py` (RESTRUCTURE S24).

t2507 (sugestão #1 da t2505): a página de configuração era escrita à mão e envelhecia — a chave
nova entrava no schema, o parser passava a aceitá-la e o doc continuava mudo. A guarda é a mesma do
`--links` para caminhos: uma execução, mecânica, sem depender de alguém lembrar.

Como o gerador `tools/gen_config_docs.py` lê o schema por `ast` (sem importar o pacote), estes
testes também rodam sem `state_path()`/ambiente: são CPU puro (ficam na suíte `fast`).

O que este arquivo NÃO garante: que a prosa (tabelas por assunto, seções "Sizing guidance" etc.)
esteja correta — só que **toda chave do schema aparece** na seção gerada e que ela está em dia.
"""
from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCHEMA = ROOT / "pool_proxy" / "config" / "schema.py"
DOC = ROOT / "docs" / "configuration.md"
FERRAMENTA = ROOT / "tools" / "gen_config_docs.py"


def carrega():
    """Importa a ferramenta por caminho (não é pacote). Registra em `sys.modules` porque
    `@dataclass` procura `sys.modules[cls.__module__]` ao resolver defaults."""
    spec = importlib.util.spec_from_file_location("gen_config_docs", FERRAMENTA)
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = modulo
    spec.loader.exec_module(modulo)
    return modulo


def test_ferramenta_existe_e_le_o_schema():
    assert FERRAMENTA.is_file(), "tools/gen_config_docs.py sumiu (RESTRUCTURE S24)"
    gen = carrega()
    blocos = gen.le_schema(str(SCHEMA))
    nomes = [b.nome for b in blocos]
    for obrigatorio in ("Config", "Settings", "BackendCfg"):
        assert obrigatorio in nomes, nomes
    assert sum(len(b.campos) for b in blocos) > 300, "schema lido pela metade"


def test_doc_tem_a_secao_gerada():
    texto = DOC.read_text(encoding="utf-8")
    gen = carrega()
    assert gen.INICIO in texto and gen.FIM in texto, (
        "docs/configuration.md perdeu os marcadores da seção gerada; rode "
        "`python tools/gen_config_docs.py --write`")
    assert texto.index(gen.INICIO) < texto.index(gen.FIM)


def test_doc_em_dia_com_o_schema():
    """O caso que a t2505 pediu: schema mudou e ninguém regerou a página -> reprova aqui."""
    gen = carrega()
    blocos = gen.le_schema(str(SCHEMA))
    esperado = gen.gera(blocos)
    atual = gen.extrai(DOC.read_text(encoding="utf-8"))
    assert atual is not None
    assert atual == esperado, (
        "docs/configuration.md está atrás de schema.py (%s). Rode: python tools/gen_config_docs.py "
        "--write" % gen._diferenca(atual, esperado))


def test_toda_chave_do_schema_aparece_na_secao_gerada():
    """Cobertura chave a chave: nenhuma chave do schema pode ficar sem documento."""
    gen = carrega()
    blocos = gen.le_schema(str(SCHEMA))
    secao = gen.extrai(DOC.read_text(encoding="utf-8")) or ""
    faltando = ["%s.%s" % (b.nome, c.nome) for b in blocos for c in b.campos
                if "`%s`" % c.nome not in secao]
    assert not faltando, "chave(s) do schema fora do doc: %s" % ", ".join(faltando[:20])


def test_todos_campos_tem_descricao_semantica_na_referencia():
    """Nenhuma chave pode aparecer apenas com nome/tipo/default ou papel vazio/genérico."""
    gen = carrega()
    blocos = gen.le_schema(str(SCHEMA))
    esperado = gen.gera(blocos)
    assert esperado.count("| Chave | Tipo | Default | Descrição semântica |") == len(blocos)
    for bloco in blocos:
        for campo in bloco.campos:
            descricao = gen._descricao_campo(bloco, campo)
            assert descricao.strip() and descricao != "—", "%s.%s sem descrição" % (
                bloco.nome, campo.nome)
            assert len(descricao.strip("` ")) >= 8, "%s.%s tem descrição genérica: %s" % (
                bloco.nome, campo.nome, descricao)
            assert descricao.strip("` ") != campo.nome, "%s.%s só repete o nome" % (
                bloco.nome, campo.nome)


def test_caminho_no_yaml_de_cada_dataclass_alcancavel():
    gen = carrega()
    blocos = gen.le_schema(str(SCHEMA))
    caminhos = gen.caminhos_yaml(blocos)
    assert caminhos["Config"] == ""
    assert caminhos["Settings"] == "settings"
    assert caminhos["SchedulerCfg"] == "settings.units.scheduler"
    assert caminhos["VaultCfg"] == "settings.units.scheduler.vault"
    assert caminhos["ModePolicy"] == "backends[].mode_policy"


def test_cli_check_passa_na_arvore_real():
    proc = subprocess.run([sys.executable, str(FERRAMENTA), "--check", "--schema", str(SCHEMA),
                           "--doc", str(DOC)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "em dia" in proc.stdout


def test_chave_nova_no_schema_reprova_o_doc(tmp_path):
    """O teste que a sugestão pediu, na forma direta: campo novo no schema -> doc desatualizado."""
    schema = tmp_path / "schema.py"
    texto = SCHEMA.read_text(encoding="utf-8")
    assert "    port: int = 8100\n" in texto
    schema.write_text(texto.replace("    port: int = 8100\n",
                                    "    port: int = 8100\n    chave_nova_t2507: bool = False\n"),
                      encoding="utf-8", newline="\n")
    proc = subprocess.run([sys.executable, str(FERRAMENTA), "--check", "--schema", str(schema),
                           "--doc", str(DOC)], capture_output=True, text=True)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "ATRÁS do schema" in proc.stderr
    assert "chave_nova_t2507" in proc.stderr


def test_write_regera_so_a_secao_e_preserva_a_prosa(tmp_path):
    doc = tmp_path / "configuration.md"
    shutil.copyfile(DOC, doc)
    antes = doc.read_text(encoding="utf-8")
    prosa = antes.split(carrega().INICIO)[0]
    # sujeira dentro da seção gerada (simula página editada à mão)
    sujo = antes.replace("| `port` | `int` | `8100` |", "| `port` | `int` | `9999` |")
    assert sujo != antes
    doc.write_text(sujo, encoding="utf-8", newline="\n")

    gen = carrega()
    assert gen.main(["--check", "--doc", str(doc)]) == 1
    assert gen.main(["--write", "--doc", str(doc)]) == 0
    depois = doc.read_text(encoding="utf-8")
    assert depois == antes, "--write tem de restaurar exatamente o trecho gerado"
    assert depois.split(gen.INICIO)[0] == prosa, "--write tocou na prosa (fora dos marcadores)"


def test_write_e_idempotente(tmp_path):
    doc = tmp_path / "configuration.md"
    shutil.copyfile(DOC, doc)
    gen = carrega()
    assert gen.main(["--write", "--doc", str(doc)]) == 0
    primeira = doc.read_text(encoding="utf-8")
    assert gen.main(["--write", "--doc", str(doc)]) == 0
    assert doc.read_text(encoding="utf-8") == primeira


def test_doc_sem_marcadores_recusa_e_aponta_o_write():
    gen = carrega()
    assert gen.extrai("# sem marcadores\n") is None
    assert gen._regiao("# sem marcadores\n") is None


def test_sem_marcadores_no_arquivo_o_check_sai_2(tmp_path):
    doc = tmp_path / "configuration.md"
    doc.write_text("# Configuration\n\nsem seção gerada\n", encoding="utf-8", newline="\n")
    proc = subprocess.run([sys.executable, str(FERRAMENTA), "--check", "--schema", str(SCHEMA),
                           "--doc", str(doc)], capture_output=True, text=True)
    assert proc.returncode == 2
    assert "marcadores" in proc.stderr


def test_write_anexa_a_secao_quando_a_pagina_nao_tem_marcadores(tmp_path):
    doc = tmp_path / "configuration.md"
    doc.write_text("# Configuration\n\nProsa à mão.\n", encoding="utf-8", newline="\n")
    gen = carrega()
    assert gen.main(["--write", "--doc", str(doc)]) == 0
    texto = doc.read_text(encoding="utf-8")
    assert texto.startswith("# Configuration\n\nProsa à mão.\n")
    assert gen.INICIO in texto and gen.FIM in texto
    assert gen.main(["--check", "--doc", str(doc)]) == 0


def test_faltando_lista_as_chaves_ausentes(tmp_path, capsys):
    gen = carrega()
    doc = tmp_path / "configuration.md"
    texto = DOC.read_text(encoding="utf-8")
    linha_port = next(linha for linha in texto.splitlines()
                      if linha.startswith("| `port` | `int` | `8100` |"))
    marcado = texto.replace(linha_port, linha_port.replace("`port`", "`porta`", 1), 1)
    doc.write_text(marcado, encoding="utf-8", newline="\n")
    assert gen.main(["--faltando", "--doc", str(doc)]) == 0
    saida = capsys.readouterr().out
    assert "Config.port" in saida
    assert "Config.host" not in saida


def test_gera_e_deterministico():
    gen = carrega()
    blocos = gen.le_schema(str(SCHEMA))
    assert gen.gera(blocos) == gen.gera(gen.le_schema(str(SCHEMA)))


def test_defaults_saem_como_estao_escritos_no_schema():
    """Default é o que o schema declara (não um valor recomputado): é o que o operador lê."""
    gen = carrega()
    blocos = {b.nome: b for b in gen.le_schema(str(SCHEMA))}
    cfg = {c.nome: c for c in blocos["Config"].campos}
    assert cfg["port"].default == "8100"
    assert cfg["models"].default == "['pool']"
    assert cfg["settings"].default == "Settings()"
    assert cfg["backends"].default == ""          # obrigatório: sem default
    mode = {c.nome: c for c in blocos["ModePolicy"].campos}
    assert mode["save_slots"].default == "true"   # o doc é YAML, não repr de Python
    assert mode["low_switch"].default == "false"


def test_comentario_do_schema_vira_coluna_papel():
    """O gerador aproveita o comentário que o schema já tem: nada de texto inventado."""
    gen = carrega()
    blocos = {b.nome: b for b in gen.le_schema(str(SCHEMA))}
    mode = {c.nome: c for c in blocos["ModePolicy"].campos}
    assert "janela deslizante" in mode["demand_window_s"].papel
    assert mode["load_timeout_s"].papel == ""


def _separadores(linha: str) -> int:
    r"""Quantos `|` são separador de coluna (um `\|` é conteúdo escapado, não separador)."""
    total = 0
    for indice, caractere in enumerate(linha):
        if caractere == "|" and (indice == 0 or linha[indice - 1] != "\\"):
            total += 1
    return total


def test_tabela_nao_quebra_com_pipe_nem_quebra_de_linha():
    """Um `|` no comentário ou no default não pode estourar a tabela markdown."""
    gen = carrega()
    blocos = [gen.Bloco(nome="Config", doc="", campos=[
        gen.Campo(nome="chave", tipo="str", default="'a|b'", papel="um | outro", tipos_dc=[])])]
    texto = gen.gera(blocos)
    linhas = [l for l in texto.splitlines() if l.startswith("| `chave`")]
    assert len(linhas) == 1, texto
    assert _separadores(linhas[0]) == 5      # 4 colunas -> 5 separadores, sem célula extra
    assert "a\\|b" in linhas[0]


def test_dataclass_fora_da_arvore_do_config_nao_some():
    """Bloco auxiliar não referenciado por `Config` continua documentado (sem caminho YAML)."""
    gen = carrega()
    texto = DOC.read_text(encoding="utf-8")
    secao = gen.extrai(texto) or ""
    blocos = gen.le_schema(str(SCHEMA))
    caminhos = gen.caminhos_yaml(blocos)
    for bloco in blocos:
        assert "### `%s`" % bloco.nome in secao, bloco.nome
        if bloco.nome not in caminhos:
            assert "Caminho no YAML" not in secao.split("### `%s`" % bloco.nome)[1].split("### ")[0]


@pytest.mark.parametrize("alvo", ["schema.py", "configuration.md"])
def test_caminho_default_da_ferramenta_aponta_para_a_arvore(alvo):
    gen = carrega()
    assert Path(gen.SCHEMA_PADRAO if alvo == "schema.py" else gen.DOC_PADRAO).resolve() == \
        (SCHEMA if alvo == "schema.py" else DOC).resolve()


def test_todas_as_linhas_da_secao_gerada_tem_quatro_colunas():
    """Tabela quebrada não reprova em pytest, mas quebra a leitura: guarda a forma das linhas."""
    gen = carrega()
    secao = gen.extrai(DOC.read_text(encoding="utf-8")) or ""
    linhas = [l for l in secao.splitlines() if l.startswith("| ")]
    assert linhas, "seção gerada sem tabelas"
    for linha in linhas:
        assert _separadores(linha) == 5, linha


def test_secao_gerada_fica_no_fim_e_a_prosa_antes():
    """A seção gerada é apêndice: nada de partir a prosa curada no meio."""
    gen = carrega()
    texto = DOC.read_text(encoding="utf-8")
    inicio = texto.index(gen.INICIO)
    assert inicio > texto.index("## Sizing guidance")
    assert texto.rstrip().endswith(gen.FIM), "tem de ser o último trecho da página"
