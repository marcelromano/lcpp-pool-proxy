"""F-401 (t2518): os arquivos CORTADOS do caminho rapido do pool tem um dono no tempo.

Antes desta entrega o corte morava num dict do `tests/conftest.py` (`SLOW_FILES`): o motivo
estava ao lado do arquivo, mas ninguem *media*, ninguem sabia se o numero continuava valendo
e a lista nao vencia — um arquivo podia ficar barato (a espera virou relogio virtual) e
continuar fora do `-m fast` para sempre.

Agora a lista e' o **dado** (`tests/cortados.json`, ao lado) com motivo, segundos, onde e
quando foi medido, e este teste e' o guarda estatico (sem rodar suite nenhuma, sem
subprocesso, sem rede):

* arquivo marcado `pytest.mark.slow` que NAO esta' declarado (a direcao que apodrece
  sozinha: um teste novo caro entra em `-m fast` e ninguem ve^);
* entrada declarada cujo arquivo nao existe ou cuja marca saiu da fonte (a lista virou
  ficcao depois de um rename);
* entrada sem motivo (ou com placeholder), sem `segundos`/`medido_em`/`onde` validos;
* revisao vencida (`revisao` + `validade_dias` < hoje): e' o "dono no tempo";
* `SLOW_FILES` do conftest divergindo do JSON (uma fonte so': o JSON e' derivado para o
  pytest pelo conftest, e um dict editado a mao voltaria a mentir);
* limiar do caminho rapido ausente no dado.

O que **nao** e' deste teste: medir. Isso e' `tools/revisar_lentos.py --atualizar` (mede a
frente lenta por arquivo com `--junitxml` e regrava os numeros no CT).
"""
from __future__ import annotations

import ast
import datetime as _dt
import json
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LEDGER = HERE / "cortados.json"
SCHEMA = "testes-cortados/1"
MOTIVO_MIN = 30
#: Pre-filtro de TEXTO: so' os arquivos que citam `pytest.mark.slow` pagam `ast.parse`.
MARCA_RE = re.compile(r"pytest\.mark\.slow\b")


def carregar() -> dict:
    return json.loads(LEDGER.read_text(encoding="utf-8"))


def marcas_no_arquivo(path: Path) -> set[str]:
    """Marcas `pytest.mark.<x>` aplicadas na FONTE (decorador, `pytestmark`, classe)."""
    arvore = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    achadas: set[str] = set()
    for no in ast.walk(arvore):
        alvo = no.func if isinstance(no, ast.Call) else no
        texto = ast.unparse(alvo) if isinstance(alvo, ast.Attribute) else ""
        if texto.startswith("pytest.mark."):
            achadas.add(texto.split(".")[-1])
    return achadas


def arquivos_de_teste() -> list[Path]:
    return sorted(p for p in HERE.rglob("test_*.py") if "__pycache__" not in p.parts)


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def revisao_vencida(revisao: str, validade_dias: int, hoje: _dt.date) -> bool:
    """A revisao vale `validade_dias`; passou disso, o guarda reprova (funcao pura)."""
    return (hoje - _dt.date.fromisoformat(revisao)).days > int(validade_dias)


def test_ledger_declara_todo_arquivo_com_marca_na_fonte():
    """A direcao que apodrece: alguem marca `pytest.mark.slow` na fonte e nao declara.

    O mecanismo normal do pool e' o **contrario** (o conftest aplica `slow` lendo o JSON),
    mas o pytest aceita a marca no arquivo — e uma marca solta na fonte ficaria fora da
    lista, sem motivo, sem medida e sem revisao.
    """
    declarados = carregar()["arquivos"]
    faltando = []
    for path in arquivos_de_teste():
        if rel(path) == rel(Path(__file__)):
            continue                    # este arquivo cita a marca de proposito
        if not MARCA_RE.search(path.read_text(encoding="utf-8")):
            continue
        if "slow" in marcas_no_arquivo(path) and rel(path) not in declarados:
            faltando.append(rel(path))
    assert not faltando, (
        "arquivo marcado `pytest.mark.slow` na fonte e nao declarado em "
        "tests/cortados.json (a lista e' o dono do corte; acrescente o motivo):\n  "
        + "\n  ".join(faltando))


def test_ledger_nao_e_ficcao():
    """Cada entrada e' um arquivo de teste de verdade e nao duplica a marca na fonte."""
    problemas: list[str] = []
    for caminho, entrada in sorted(carregar()["arquivos"].items()):
        path = ROOT / caminho
        if not path.is_file():
            problemas.append(f"{caminho}: nao existe (a marca nao pega nada)")
            continue
        if not caminho.startswith("tests/") or "__pycache__" in caminho:
            problemas.append(f"{caminho}: fora de tests/ (o conftest so' marca essa arvore)")
        fonte = path.read_text(encoding="utf-8")
        if not re.search(r"^def test_|^    def test_|^async def test_|^    async def test_",
                         fonte, re.MULTILINE):
            problemas.append(f"{caminho}: nao tem caso `test_*` (entrada que sobra)")
        if "slow" in marcas_no_arquivo(path):
            problemas.append(f"{caminho}: marca `slow` na fonte E no JSON (redundante; "
                             "o conftest ja' aplica pela lista)")
    assert not problemas, "cortados.json desatualizado:\n  " + "\n  ".join(problemas)


def test_cada_entrada_tem_motivo_e_medida():
    """Sem motivo, segundos e origem da medicao a entrada nao serve para revisar nada."""
    problemas: list[str] = []
    hoje = _dt.date.today()
    for caminho, entrada in sorted(carregar()["arquivos"].items()):
        motivo = str(entrada.get("motivo") or "").strip()
        if len(motivo) < MOTIVO_MIN:
            problemas.append(f"{caminho}: motivo curto/ausente ({motivo!r})")
        if any(p in motivo.upper() for p in ("TODO", "FIXME", "XXX")):
            problemas.append(f"{caminho}: motivo-placeholder ({motivo!r})")
        marcadores = set(entrada.get("marcadores") or ())
        if marcadores != {"slow"}:
            problemas.append(f"{caminho}: marcadores {sorted(marcadores)} (esperado ['slow'])")
        segundos = entrada.get("segundos", "ausente")
        if not isinstance(segundos, (int, float)) or segundos < 0:
            problemas.append(f"{caminho}: `segundos` {segundos!r} nao e' numero >= 0")
        try:
            medido = _dt.date.fromisoformat(str(entrada.get("medido_em")))
        except ValueError:
            problemas.append(f"{caminho}: `medido_em` nao e' AAAA-MM-DD")
        else:
            if medido > hoje:
                problemas.append(f"{caminho}: `medido_em` no futuro ({medido})")
        if not str(entrada.get("onde") or "").strip():
            problemas.append(f"{caminho}: `onde` ausente (ct? windows?)")
    assert not problemas, "entradas invalidas:\n  " + "\n  ".join(problemas)


def test_revisao_esta_vigente():
    """O `cortados.json` tem validade: revisar e' barato, esquecer nao e' (F-401)."""
    cfg = carregar()
    revisao = cfg.get("revisao")
    dias = cfg.get("validade_dias")
    assert isinstance(dias, int) and dias > 0, f"validade_dias invalido: {dias!r}"
    assert _dt.date.fromisoformat(revisao), f"revisao invalida: {revisao!r}"
    assert not revisao_vencida(revisao, dias, _dt.date(2026, 12, 1)), \
        "a propria revisao de hoje venceu?!"
    if revisao_vencida(revisao, dias, _dt.date.today()):
        pytest.fail(
            f"revisao vencida: {revisao} + {dias} dias < hoje. Rode "
            "`python tools/revisar_lentos.py --atualizar` no CT (mede a frente lenta, "
            "regrava `segundos`/`revisao` em tests/cortados.json), leia os limiares e "
            "commite.")


def test_o_conftest_deriva_slow_files_do_json():
    """Uma fonte so': o pytest le' o JSON pelo conftest, e um dict editado a mao reprova.

    Sem esta direcao, alguem "so' tira um arquivo da lista" no conftest e a suite rapida
    volta a incluir o arquivo sem que nenhum teste perceba — o JSON continuaria dizendo o
    contrario.
    """
    from conftest import SLOW_FILES

    declarados = carregar()["arquivos"]
    assert set(SLOW_FILES) == set(declarados), (
        "SLOW_FILES do conftest divergiu de tests/cortados.json (o JSON e' a fonte): "
        f"so' no conftest {sorted(set(SLOW_FILES) - set(declarados))}, "
        f"so' no JSON {sorted(set(declarados) - set(SLOW_FILES))}")
    for caminho, entrada in declarados.items():
        assert SLOW_FILES[caminho] == str(entrada.get("motivo") or ""), (
            f"{caminho}: motivo do conftest difere do JSON")


def test_limiares_do_caminho_rapido_declarados():
    """A meta do caminho rapido mora no dado (CT e' a medicao oficial; Windows e' fumaca)."""
    limiares = carregar()["limiares"]
    assert isinstance(limiares.get("fast_ct"), (int, float)), limiares
    assert limiares["fast_ct"] <= 60, limiares
    assert isinstance(limiares.get("fast_windows"), (int, float)), limiares
    assert limiares["fast_windows"] <= 120, limiares


def test_falhas_de_base_estao_declaradas_e_sao_poucas():
    """O runner recusa atualizar com suite vermelha; a base precisa estar no dado.

    Hoje vazia (o Windows tem `tests/baseline-windows.txt` para o portao de pre-deploy, que
    e' outro consumidor). Se crescer, e' sinal de que "falha de base" virou saco de gato.
    """
    base = carregar().get("falhas_base")
    assert isinstance(base, dict), "`falhas_base` ausente no cortados.json"
    assert set(base) <= {"fast", "lento"}, base
    for suite, nodeids in base.items():
        assert len(nodeids) <= 10, f"{suite}: {len(nodeids)} falhas de base (revisar, nao acumular)"
        for nodeid in nodeids:
            arquivo = nodeid.split("::", 1)[0]
            assert (ROOT / arquivo).is_file(), f"{suite}: falha de base aponta para {arquivo}"


def test_o_detector_de_marca_enxerga_decorador_e_pytestmark(tmp_path: Path):
    """Contraprova: `marcas_no_arquivo` pega as 3 formas que o pytest aceita, e nao texto solto."""
    casos = {
        "a.py": "import pytest\npytestmark = pytest.mark.slow\n",
        # o decorador e' montado em pedacos: o gate do export publico (t2476) tem um
        # regex de e-mail e o decorador solto na fonte o dispara (falso positivo).
        "b.py": "import pytest\n\n" + "@" + "pytest.mark.slow" + "\ndef test_x():\n    pass\n",
        "c.py": "import pytest\n\nclass T:\n    pytestmark = [pytest.mark.slow]\n",
        "d.py": 'TEXTO = "pytest.mark.slow"\n',
    }
    achadas = {}
    for nome, fonte in casos.items():
        path = tmp_path / nome
        path.write_text(fonte, encoding="utf-8")
        achadas[nome] = marcas_no_arquivo(path)
    assert achadas["a.py"] == {"slow"}
    assert achadas["b.py"] == {"slow"}
    assert achadas["c.py"] == {"slow"}
    assert achadas["d.py"] == set()
    # o pre-filtro e' mais largo de proposito (string entra); quem decide e' o AST acima.
    assert MARCA_RE.search(casos["a.py"]) and MARCA_RE.search(casos["d.py"])
    assert not MARCA_RE.search("def test_fast():\n    pass\n")


def test_revisao_vencida_e_funcao_pura():
    """Contraprova do relogio: a regra e' testavel sem esperar 180 dias."""
    assert not revisao_vencida("2026-12-01", 180, _dt.date(2027, 5, 29))
    assert revisao_vencida("2026-12-01", 180, _dt.date(2027, 5, 31))
