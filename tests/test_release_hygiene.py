"""t2511 (RESTRUCTURE §4 S25) — higiene do repo publico: versao, CHANGELOG, SECURITY.

A publicacao (F-235) e' um espelho sanitizado desta arvore. O que este arquivo guarda e' o
que a §7 do RESTRUCTURE chama de "public repository shape" e que **nao pode depender de
alguem lembrar**:

* `pool_proxy.__version__` e' semver e e' a **mesma** versao da secao mais recente do
  `CHANGELOG.md` — release e' tag (`vX.Y.Z`) com secao, nao push com mensagem de commit;
* as secoes do CHANGELOG descem de versao e tem data (`## [0.2.0] — 2026-11-30`), e a de
  topo nao esta vazia (uma secao sem conteudo nao descreve release nenhum);
* `SECURITY.md` existe e diz como reportar e o que esta' **fora** de escopo (e' um lab tool);
* `README.md` e' curto e aponta para `docs/`, `CHANGELOG.md` e `SECURITY.md` (o README nao
  pode voltar a ser a unica descricao de comportamento — foi assim que ele virou um
  changelog de 700 linhas);
* os templates de `.github/` existem e nao pedem dado sensivel;
* todo link relativo do README resolve (link quebrado no repo publico e' pagina 404).
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

import pool_proxy

ROOT = Path(__file__).resolve().parent.parent
CHANGELOG = ROOT / "CHANGELOG.md"
SECURITY = ROOT / "SECURITY.md"
README = ROOT / "README.md"

#: `## [0.2.0] — 2026-11-30` (aceita `-` ou em dash) e o sufixo `(unreleased)`.
SECAO = re.compile(r"^## \[(\d+\.\d+\.\d+)\][^\d\new]*(\d{4}-\d{2}-\d{2}|\(unreleased\))",
                   re.MULTILINE)


def _secoes() -> list[tuple[str, str]]:
    return SECAO.findall(CHANGELOG.read_text(encoding="utf-8"))


def test_versao_do_pacote_e_semver():
    assert re.fullmatch(r"\d+\.\d+\.\d+", pool_proxy.__version__), pool_proxy.__version__


def test_versao_do_pacote_e_a_secao_do_topo_do_changelog():
    assert CHANGELOG.exists(), "CHANGELOG.md ausente (RESTRUCTURE §7)"
    secoes = _secoes()
    assert secoes, "nenhuma secao `## [x.y.z]` no CHANGELOG.md"
    assert secoes[0][0] == pool_proxy.__version__, (
        f"`pool_proxy.__version__` = {pool_proxy.__version__} mas o topo do CHANGELOG e' "
        f"{secoes[0][0]}: atualize os dois no mesmo passo (release = tag com secao)")


def test_secoes_do_changelog_descem_e_tem_conteudo():
    secoes = _secoes()
    assert len({v for v, _ in secoes}) == len(secoes), f"versao repetida em {secoes}"

    def chave(v: str) -> tuple[int, ...]:
        return tuple(int(p) for p in v.split("."))

    assert [chave(v) for v, _ in secoes] == sorted((chave(v) for v, _ in secoes),
                                                   reverse=True), "ordem das secoes"
    texto = CHANGELOG.read_text(encoding="utf-8")
    topo = texto[SECAO.search(texto).start():]
    assert "### " in topo, "a secao do topo nao descreve nada (sem subsecoes Added/Changed/...)"
    assert len(topo) > 400, "secao do topo curta demais para um release"


def test_security_md_existe_e_declara_escopo():
    assert SECURITY.exists(), "SECURITY.md ausente (RESTRUCTURE §7)"
    texto = SECURITY.read_text(encoding="utf-8").lower()
    assert "advisory" in texto or "report" in texto
    assert "out of scope" in texto, "sem `Out of scope`: o leitor nao sabe o que nao e' bug"
    assert "no tls" in texto, "o pool fala HTTP puro; isso precisa estar declarado"


@pytest.mark.parametrize("rel", [
    ".github/PULL_REQUEST_TEMPLATE.md",
    ".github/ISSUE_TEMPLATE/bug_report.md",
    ".github/ISSUE_TEMPLATE/feature_request.md",
])
def test_templates_do_github_existem(rel):
    p = ROOT / rel
    assert p.exists(), f"{rel} ausente (RESTRUCTURE §4 S25)"
    texto = p.read_text(encoding="utf-8").lower()
    # pedir evidencia sem pedir conteudo: prompt/resposta e chave nunca vao para um issue
    assert "sanitiz" in texto or "prompt" in texto, (
        f"{rel} nao avisa que prompt/resposta/chave nao entram no issue/PR")


def test_readme_e_um_ponteiro_e_nao_um_changelog():
    texto = README.read_text(encoding="utf-8")
    assert len(texto.splitlines()) <= 200, (
        f"README.md com {len(texto.splitlines())} linhas: ele e' o ponto de entrada, o "
        "comportamento mora em docs/ (§7)")
    for alvo in ("docs/index.md", "CHANGELOG.md", "SECURITY.md", "docs/configuration.md",
                 "docs/operations.md"):
        assert alvo in texto, f"README.md nao aponta para {alvo}"


def test_links_relativos_do_readme_resolvem():
    texto = README.read_text(encoding="utf-8")
    faltando = []
    for alvo in re.findall(r"\]\(([^)#:]+)\)", texto):
        if alvo.startswith(("http", "mailto:", "//")):
            continue
        if not (ROOT / alvo).exists():
            faltando.append(alvo)
    assert not faltando, f"link quebrado no README.md: {sorted(set(faltando))}"
