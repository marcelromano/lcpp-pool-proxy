"""Layout da suite: a separacao `fast` x `slow` e o isolamento da bancada (N2/S3).

`tests/conftest.py` marca cada item: `slow` para os arquivos de `SLOW_FILES` (espera de
relogio de parede de proposito) e `fast` para o resto. A lista e' o **dono** da separacao,
entao ela precisa ser verdadeira: um arquivo renomeado/apagado deixa de casar e o teste
`slow` viraria `fast` silenciosamente — exatamente o tipo de podridao que o RESTRUCTURE
quer impedir.

Desde a t2511 (S26) o mesmo conftest marca a **intencao** (`unit`/`integration`/`bench`):
`bench` pelo caminho, `integration` por `INTEGRATION_FILES`, `unit` o resto. A guarda daqui
tambem vale para essa lista — inclusive na direcao que apodrece sozinha: um teste novo que
sobe servidor sem entrar em `INTEGRATION_FILES` reprova.

Este arquivo tambem fixa a casa dos duplos: as engines/relogios falsos moram em `bench/`.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from conftest import INTEGRATION_FILES, PLUGIN_FILES, PLUGIN_POSIX_ONLY, SLOW_FILES

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

#: Modulos do plugin de KV em tiers (F-274). Um teste marcado `plugin` tem de citar pelo
#: menos um deles: e' o que separa "testa o plugin" de "entrou na lista por engano".
PLUGIN_IMPORTS = ("kvtiers", "kvtier_ledger", "kvtier_worker", "kvtier_adapter",
                  "kvtier_prefetch", "vaultcold", "vaultindex", "kvtier_plugin",
                  "vaultplugin", "vaulttier", "kv_tiers_enabled", "TierStore", "ColdVault",
                  "vault_index", "vault_cold")


def test_plugin_files_existem_e_tem_motivo():
    """`PLUGIN_FILES` (F-274) e' o dono da marcacao `plugin`: caminho/motivo verdadeiros."""
    problemas = []
    for rel, motivo in sorted(PLUGIN_FILES.items()):
        if not (ROOT / rel).is_file():
            problemas.append(f"{rel}: nao existe (a marcacao `plugin` nao pega nada)")
        if len(str(motivo).strip()) < 8:
            problemas.append(f"{rel}: motivo curto/ausente ({motivo!r})")
    assert not problemas, "PLUGIN_FILES invalido:\n  " + "\n  ".join(problemas)


def test_arquivo_do_plugin_cita_o_plugin():
    """A direcao que apodrece: um teste sem nada do plugin entrando na lista (ou o contrario)."""
    if _espelho_publico():
        pytest.skip("espelho publico: as listas citam testes que so existem no repo privado")
    fora = [rel for rel in PLUGIN_FILES
            if not any(nome in (ROOT / rel).read_text(encoding="utf-8")
                       for nome in PLUGIN_IMPORTS)]
    assert not fora, ("arquivo em PLUGIN_FILES que nao cita nenhum modulo do plugin "
                      f"(tire da lista): {sorted(fora)}")


def test_o_subconjunto_posix_do_plugin_esta_declarado():
    """Quem precisa de `fcntl` e' subconjunto da lista do plugin (e continua existindo)."""
    if _espelho_publico():
        pytest.skip("espelho publico: as listas citam testes que so existem no repo privado")
    assert set(PLUGIN_POSIX_ONLY) <= set(PLUGIN_FILES), (
        sorted(set(PLUGIN_POSIX_ONLY) - set(PLUGIN_FILES)))
    for rel in PLUGIN_POSIX_ONLY:
        fonte = (ROOT / rel).read_text(encoding="utf-8")
        assert "kvtiers" in fonte or "kv_tiers_enabled" in fonte, (
            f"{rel}: declarado POSIX-only mas nao cita o kvtiers/D2 (rode no Windows de novo?)")


def test_lista_do_plugin_nao_e_a_suite_inteira():
    """Marcar tudo como `plugin` apagaria a distincao (e o `-m plugin` mentiria)."""
    if _espelho_publico():
        pytest.skip("espelho publico: a cobertura das listas e' do repo privado")
    tudo = {p.relative_to(ROOT).as_posix() for p in HERE.rglob("test_*.py")}
    assert set(PLUGIN_FILES) <= tudo, sorted(set(PLUGIN_FILES) - tudo)
    assert len(PLUGIN_FILES) < len(tudo) / 2, (
        f"{len(PLUGIN_FILES)} de {len(tudo)} arquivos marcados `plugin`: a lista cresceu demais")


def test_slow_files_exist():
    """Cada caminho de `SLOW_FILES` existe e tem teste (senao a marcacao nao pega nada)."""
    if _espelho_publico():
        pytest.skip("espelho publico: as listas citam testes que so existem no repo privado")
    missing = sorted(path for path in SLOW_FILES if not (ROOT / path).exists())
    assert not missing, f"SLOW_FILES aponta para arquivos que nao existem: {missing}"


def test_slow_list_is_not_the_whole_suite():
    """A suite rapida tem que sobrar: se `SLOW_FILES` engolir quase tudo, `-m fast` mente."""
    if _espelho_publico():
        pytest.skip("espelho publico: a cobertura das listas e' do repo privado")
    everything = {p.relative_to(ROOT).as_posix() for p in HERE.glob("test_*.py")}
    everything |= {p.relative_to(ROOT).as_posix() for p in (HERE / "bench").glob("test_*.py")}
    slow = set(SLOW_FILES)
    assert slow <= everything, f"SLOW_FILES com arquivo fora de tests/: {sorted(slow - everything)}"
    assert len(everything - slow) >= 60, (
        f"so' {len(everything - slow)} arquivos ficariam na suite rapida; "
        "a lista `slow` cresceu demais?"
    )


def test_fakes_live_in_bench():
    """Duplo de engine/relogio/probe so' em `bench/` (S3): em `tests/` nenhuma classe propria.

    Uma copia local de engine falsa e' o que fez `_V4Engine` existir quatro vezes, cada uma
    com o seu contrato v4 — quando o contrato muda, tres continuam verdes. As duas excecoes
    abaixo sao **declaradas** (com motivo) e verificadas: se o arquivo mudar de nome ou
    sumir, o teste tambem reprova.
    """
    import re

    allowed = {
        "tests/test_r0_fix2.py":
            "`_V4Engine` = `bench.fakes.V4Engine` + `cache_n` do restore (variante do teste)",
        "tests/test_testjobs.py":
            "`FakeEngine` e' a PLACA do `gpu-run` (janela/exclusividade), nao a engine do pool",
    }
    forbidden = re.compile(r"^class\s+(Fake(Clock|Probe|Engine|Park)|_?V4Engine)\b",
                           re.MULTILINE)
    offenders = [path.relative_to(ROOT).as_posix()
                 for path in sorted(HERE.rglob("test_*.py"))
                 if forbidden.search(path.read_text(encoding="utf-8"))]
    assert not [name for name in offenders if name not in allowed], (
        "duplo de engine/relogio/probe definido no teste; use `bench.fakes`: "
        + ", ".join(name for name in offenders if name not in allowed)
    )
    assert sorted(offenders) == sorted(allowed), (
        "excecao declarada em `allowed` sem uso (o teste foi consolidado?): "
        f"declaradas {sorted(allowed)}, encontradas {sorted(offenders)}"
    )
    from bench.fakes import FakeClock, FakePark, FakeProbe, V4Engine, v4_contract

    assert FakeClock().now() > 0 and FakeProbe().sample().ncpu == 8
    assert v4_contract()["state_version"] == 4 and V4Engine.contract
    # t2497: o parque duplo tambem tem um dono (eram quatro copias com semantica divergente).
    park = FakePark(running=("rx-27b",), present={"u-3090": False}, present_default=False,
                    product_by_model={"backend-h": "27b"})
    assert park.backend_ready("rx-27b") and not park.unit_available("u-3090")
    park.model["backend-u"] = "backend-h"
    assert park.active_product("u-backend-e", ()) == "27b"


# ----------------------------------------------------------- S26: intencao dos testes
#: Um teste de integracao sobe servidor/pool. O regex e' o sinal (nao a classificacao): a
#: classificacao e' a lista; o regex reprova quem ficou fora dela.
SERVIDOR = re.compile(r"\b(AppRunner|TCPSite)\b|runner\.setup\(")


def _espelho_publico() -> bool:
    """Esta arvore e' o **espelho publico** (o export escreve `.public-mirror`)?

    O repo publico nao leva os testes que dependem do que vive fora do pacote (empacotamento
    das engines, `scripts/`, dados de diagnostico): eles estao em
    `work/t2476/export-pool-proxy.py::EXCLUDE_FILES`, com o motivo. Isso deixa as listas do
    `conftest.py` citando arquivos ausentes — e' o unico caso em que as guardas de
    **cobertura** abaixo nao valem, e o marcador e' explicito justamente para nao afrouxar a
    guarda no repo privado. As guardas de conteudo (quem sobe servidor esta na lista, motivo
    escrito) continuam valendo nas duas arvores.
    """
    return (ROOT / ".public-mirror").exists()


def test_lista_de_integracao_aponta_para_arquivos_existentes():
    """`INTEGRATION_FILES` e' o dono da intencao: caminho que nao existe mentiria a marcacao."""
    if _espelho_publico():
        pytest.skip("espelho publico: as listas citam testes que so existem no repo privado")
    missing = sorted(rel for rel in INTEGRATION_FILES if not (ROOT / rel).exists())
    assert not missing, f"INTEGRATION_FILES aponta para arquivos que nao existem: {missing}"


def test_lista_de_integracao_tem_motivo():
    vazios = sorted(rel for rel, motivo in INTEGRATION_FILES.items() if len(motivo) < 8)
    assert not vazios, f"entrada de INTEGRATION_FILES sem motivo escrito: {vazios}"


def test_quem_sobe_servidor_esta_na_lista_de_integracao():
    """A direcao que apodrece: um teste de integracao novo nao pode nascer marcado `unit`."""
    fora = []
    for path in sorted(HERE.rglob("test_*.py")):
        rel = path.relative_to(ROOT).as_posix()
        if (rel.startswith("tests/bench/") or rel in INTEGRATION_FILES
                or rel == "tests/test_suite_layout.py"):    # este arquivo cita o regex
            continue
        if SERVIDOR.search(path.read_text(encoding="utf-8")):
            fora.append(rel)
    assert not fora, (
        "teste sobe servidor (`AppRunner`/`TCPSite`) mas nao esta em "
        f"`tests/conftest.py::INTEGRATION_FILES`: {fora}")


def test_as_tres_intencoes_tem_testes():
    """`-m unit`/`-m integration`/`-m bench` tem que sobrar alguma coisa (marcador util)."""
    if _espelho_publico():
        pytest.skip("espelho publico: a cobertura das listas e' do repo privado")
    arquivos = {p.relative_to(ROOT).as_posix() for p in HERE.glob("test_*.py")}
    bench = {p.relative_to(ROOT).as_posix() for p in (HERE / "bench").glob("test_*.py")}
    assert len(arquivos - set(INTEGRATION_FILES)) >= 50, "poucos arquivos `unit`"
    assert len(set(INTEGRATION_FILES) & arquivos) >= 30, "poucos arquivos `integration`"
    assert len(bench) >= 5, "poucos arquivos `bench`"
