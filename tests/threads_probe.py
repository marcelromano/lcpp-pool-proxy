"""Instrumentacao de threads da suite + teardown do audit do TierStore (F-449/t2529).

**O defeito medido (t2526 §3.6/t2527):** os testes do plugin de KV em tiers
(`t1780`/`t1782`/`t1784`) custam 2,3x mais DENTRO da suite cheia do que sozinhos no CT: cada
`TierStore` com `stat_verify`/auditoria assincrona sobe uma thread daemon `kvtier-audit`
(`pool_proxy/kvtiers.py::AsyncVerifier._ensure_thread`) que **nunca e' parada pelo teste**.
Ela nao morre com o `tmp_path`: continua no ar varrendo a fila (`sweep_s` de 0,02-0,05 s nos
testes) e as centenas de stores dos tres arquivos viram centenas de threads disputando o GIL
durante o resto da suite — o custo aparece nos arquivos *seguintes*, e por isso os tres
arquivos do plugin pareciam caros "na suite cheia".

**O conserto e' nos TESTES:** `make_store()` de cada arquivo do plugin chama
`threads_probe.registrar(store)`; a fixture autouse abaixo, no fim de CADA teste, faz
`store.stop_audit()` nos stores registrados naquele teste. Nada de monkeypatch no codigo do
plugin: `TierStore.stop_audit()` ja' existe e e' o shutdown que o boot usa.

**A instrumentacao** e' opt-in (`POOL_TEST_THREADS=1`): a fixture mede
`threading.active_count()` antes/depois de cada teste (e quantas `kvtier-audit` sobraram
depois do teardown) e o resumo por arquivo sai no fim da sessao. Sem a env, custo ~0.

Uso:
    POOL_TEST_THREADS=1 python -m pytest -q tests/test_t1780_tier_phases.py ...
    POOL_TEST_THREADS=1 python -m pytest -q            # suite cheia: o relatorio e' o mapa
"""
from __future__ import annotations

import collections
import os
import threading

import pytest

#: Nome da thread do auditor assincrono do plugin (o que vaza).
AUDIT_NAME = "kvtier-audit"

#: Mede? So' com a env: a fixture roda sempre (o teardown e' o conserto), a medicao nao.
LIGADO = bool(os.environ.get("POOL_TEST_THREADS"))

#: Diagnostico de ANTES do conserto: mede mas NAO para as threads (reproduz o vazamento).
SEM_TEARDOWN = bool(os.environ.get("POOL_TEST_THREADS_SEM_TEARDOWN"))

#: Stores vivos registrados pelos testes (janela = o teste corrente; a fixture esvazia).
LIVE: list = []

#: Diagnostico (so' com `LIGADO`): crescimento por arquivo, picos por teste e vazamentos.
CRESCIMENTO: "collections.Counter[str]" = collections.Counter()
PICOS: list[tuple[str, int, int]] = []
VAZAMENTOS: "collections.Counter[str]" = collections.Counter()


def registrar(store) -> None:
    """Registra um `TierStore` para o teardown do fim do teste (chamado no `make_store`)."""
    LIVE.append(store)


def audits_vivas() -> list[str]:
    """Nomes das threads `kvtier-audit` vivas agora (o sintoma do F-449)."""
    return [t.name for t in threading.enumerate() if t.name == AUDIT_NAME and t.is_alive()]


def fechar_audits(stores) -> int:
    """`stop_audit()` em cada store e devolve quantas `kvtier-audit` ainda estao vivas.

    `stop_audit` faz `join(timeout)`; nunca levanta (observacao/teardown nao pode derrubar
    um teste que ja' passou).
    """
    for store in stores:
        try:
            store.stop_audit(5.0)
        except Exception:                      # noqa: BLE001 - teardown best-effort
            pass
    return len(audits_vivas())


@pytest.fixture(autouse=True)
def threads_e_audit_do_plugin(request):
    """Fechar as threads do audit do plugin ao fim de CADA teste (+ medicao opt-in)."""
    antes = threading.active_count()
    marco = len(LIVE)
    try:
        yield
    finally:
        depois = threading.active_count()
        pendentes, LIVE[marco:] = LIVE[marco:], []
        if LIGADO:
            arquivo = getattr(getattr(request.node, "path", None), "name",
                              str(request.node.nodeid))
            if depois > antes:
                CRESCIMENTO[arquivo] += depois - antes
                PICOS.append((str(request.node.nodeid), antes, depois))
        if pendentes:
            arquivo = getattr(getattr(request.node, "path", None), "name",
                              str(request.node.nodeid))
            if SEM_TEARDOWN:
                vivas = len(audits_vivas())
                if LIGADO and vivas:
                    VAZAMENTOS[arquivo] += 1
            elif fechar_audits(pendentes) > 0:
                if LIGADO:
                    VAZAMENTOS[arquivo] += 1


def relatorio() -> str:
    """Resumo legivel: arquivos que mais cresceram, piores testes e vazamentos residuais."""
    if not LIGADO or not (CRESCIMENTO or VAZAMENTOS):
        return ""
    linhas = ["", "== threads (F-449/t2529) ==",
              "crescimento de threads por arquivo (soma dos testes):"]
    for arquivo, valor in CRESCIMENTO.most_common(12):
        linhas.append(f"  {valor:+4d}  {arquivo}")
    if PICOS:
        linhas.append("piores testes (antes -> depois):")
        for nodeid, a, d in sorted(PICOS, key=lambda x: x[2] - x[1], reverse=True)[:10]:
            linhas.append(f"  {a:3d} -> {d:3d}  {nodeid}")
    if VAZAMENTOS:
        linhas.append("VAZAMENTOS depois do stop_audit (por arquivo):")
        for arquivo, valor in VAZAMENTOS.most_common():
            linhas.append(f"  {valor:3d}  {arquivo}")
    if SEM_TEARDOWN:
        linhas.append("POOL_TEST_THREADS_SEM_TEARDOWN=1: nenhuma thread foi parada (diagnostico "
                      "do vazamento, nao da correcao)")
    linhas.append(f"kvtier-audit vivas no fim da sessao: {len(audits_vivas())}")
    return "\n".join(linhas)


def pytest_terminal_summary(terminalreporter, exitstatus, config):  # pragma: no cover
    texto = relatorio()
    if texto:
        terminalreporter.write_line(texto)
