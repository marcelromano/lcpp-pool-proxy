"""t2511 #5 — contrato de **valores** dos blocos novos do `/stats` (sugestao #5 da t2509).

O `stats-tree-live.json` fixa os **nomes** das chaves; ele nao diz nada sobre os **rotulos**
que aparecem dentro delas. Foi assim que `vault.saves.refused` (t2509 #1) entrou sem
contrato: um motivo novo de recusa passa a sair no `/stats` sem ninguem revisar, e o painel
que agrupa por `reason` quebra em silencio. Este arquivo fixa os valores que sao contrato:

* `scheduler.vault.saves.refused` tem **exatamente** os motivos de `SAVE_REFUSED_REASONS`
  (zeros inclusive), `refused_total` e' a soma e `ok` e' inteiro — e a serie
  `pool_scheduler_vault_saves_total` conta o mesmo numero com os mesmos rotulos;
* `scheduler.vault.floor.source` pertence ao vocabulario do resolvedor
  (`settings`/`vault`/`low_session`/`default`) e `bytes` e' o numero que o **save** exige
  (um dono: `kv/snapshot.py::min_free_bytes`);
* `scheduler.vault.budget.min_free_bytes`/`min_free_source` sao o mesmo numero/chave do
  `floor` e entram na soma de `budget_bytes` (t2511 #4) — o relatorio nao pode dizer
  "cabe" para um orcamento que o primeiro save grande recusa;
* `scheduler.vault.index.orphan_grace_s` e' o valor resolvido pelo dono
  (`orphan_grace_s()`): 60 s sem indice, 300 s com ele, valor explicito vence.
"""
from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest

from contract_surface import LIVE_CONFIG

from pool_proxy import config as cfgmod
from pool_proxy.app import App
from pool_proxy.config.schema import VaultCfg
from pool_proxy.kv import snapshot as snaps
from pool_proxy.obs.metrics import SAVE_REFUSED_REASONS

GIB = 1024 ** 3
#: Vocabulario de `vault.floor.source` (dono: `kv/snapshot.py::min_free_bytes`).
FLOOR_SOURCES = ("settings", "vault", "low_session", "default")


@pytest.fixture
def app():
    """`App` com a config VIVA do deploy (sem rede, sem engine, sem laco de saude)."""
    assert LIVE_CONFIG.exists(), f"config viva do deploy ausente: {LIVE_CONFIG}"
    return App(cfgmod.load(str(LIVE_CONFIG)))


def _request():
    return SimpleNamespace(rel_url=SimpleNamespace(query={}))


async def _stats(app) -> dict:
    response = await app.stats_ep(_request())
    return json.loads(response.text)


async def _metrics(app) -> str:
    response = await app.metrics_ep(_request())
    return response.text


def _serie(metrics_text: str, nome: str = "pool_scheduler_vault_saves_total") -> dict:
    """`{(result, reason): valor}` das linhas Prometheus da serie."""
    out: dict[tuple[str, str], float] = {}
    padrao = re.compile(
        r'^' + re.escape(nome) + r'\{result="([^"]+)",reason="([^"]+)"\}\s+([0-9.eE+-]+)$')
    for linha in metrics_text.splitlines():
        m = padrao.match(linha.strip())
        if m:
            out[(m.group(1), m.group(2))] = float(m.group(3))
    return out


# ------------------------------------------------------------------ vault.saves (labels)
async def test_saves_refused_tem_exatamente_o_vocabulario(app):
    vault = (await _stats(app))["scheduler"]["vault"]
    saves = vault["saves"]
    assert set(saves["refused"]) == set(SAVE_REFUSED_REASONS), (
        "motivo de recusa novo/removido no /stats sem contrato: "
        f"{sorted(set(saves['refused']) ^ set(SAVE_REFUSED_REASONS))}")
    assert isinstance(saves["ok"], int) and saves["ok"] >= 0
    assert all(isinstance(v, int) and v >= 0 for v in saves["refused"].values())
    assert saves["refused_total"] == sum(saves["refused"].values())


async def test_stats_e_serie_contam_o_mesmo(app):
    """O `/stats` le' o contador do `Metrics`; a serie persistida tem os mesmos numeros."""
    metrics = app.scheduler.metrics
    metrics.scheduler_vault_save("refused", "engine")
    metrics.scheduler_vault_save("refused", "engine")
    metrics.scheduler_vault_save("refused", "no_space")
    metrics.scheduler_vault_save("ok", "ok")

    saves = (await _stats(app))["scheduler"]["vault"]["saves"]
    assert saves["ok"] == 1
    assert saves["refused"]["engine"] == 2 and saves["refused"]["no_space"] == 1
    assert saves["refused_total"] == 3

    serie = _serie(await _metrics(app))
    assert serie[("ok", "ok")] == 1.0
    assert serie[("refused", "engine")] == 2.0
    assert serie[("refused", "no_space")] == 1.0
    assert {reason for _result, reason in serie
            if _result == "refused"} <= set(SAVE_REFUSED_REASONS)


async def test_motivo_fora_do_vocabulario_nao_inventa_chave(app):
    """Um rotulo desconhecido na serie nao cria chave nova no `/stats` (forma estavel)."""
    app.scheduler.metrics.scheduler_vault_save("refused", "motivo-inventado")
    saves = (await _stats(app))["scheduler"]["vault"]["saves"]
    assert set(saves["refused"]) == set(SAVE_REFUSED_REASONS)


# ---------------------------------------------------------------------- vault.floor
async def test_floor_bate_com_o_resolvedor_e_a_chave_que_decidiu(app):
    settings = app.cfg.settings
    esperado_bytes, esperado_source = snaps.min_free_bytes(settings)
    floor = (await _stats(app))["scheduler"]["vault"]["floor"]

    assert floor["source"] in FLOOR_SOURCES
    assert floor == {"bytes": esperado_bytes, "source": esperado_source}


async def test_floor_atribui_a_chave_certa(app):
    """As quatro origens do resolvedor, uma por vez (nunca `source` ambiguo)."""
    settings = app.cfg.settings
    vault = settings.units.scheduler.vault
    original = (settings.min_free_bytes, settings.low_session_min_free_bytes,
                vault.min_free_bytes)

    async def floor():
        return (await _stats(app))["scheduler"]["vault"]["floor"]

    try:
        settings.min_free_bytes = 3 * GIB
        assert await floor() == {"bytes": 3 * GIB, "source": "settings"}

        settings.min_free_bytes = 0
        settings.low_session_min_free_bytes = snaps.DEFAULT_MIN_FREE_BYTES
        vault.min_free_bytes = 5 * GIB
        assert await floor() == {"bytes": 5 * GIB, "source": "vault"}

        vault.min_free_bytes = snaps.DEFAULT_MIN_FREE_BYTES
        settings.low_session_min_free_bytes = 7 * GIB
        assert await floor() == {"bytes": 7 * GIB, "source": "low_session"}

        settings.low_session_min_free_bytes = snaps.DEFAULT_MIN_FREE_BYTES
        assert await floor() == {"bytes": snaps.DEFAULT_MIN_FREE_BYTES, "source": "default"}
    finally:
        settings.min_free_bytes, settings.low_session_min_free_bytes, \
            vault.min_free_bytes = original


# --------------------------------------------------------------------- vault.budget
async def test_budget_inclui_a_folga_viva_do_save(app):
    """t2511 #4: a folga que o save exige entra na conta e no `fits`."""
    vault_stats = (await _stats(app))["scheduler"]["vault"]
    budget, floor = vault_stats["budget"], vault_stats["floor"]

    assert budget["min_free_bytes"] == floor["bytes"]
    assert budget["min_free_source"] == floor["source"]
    assert budget["budget_bytes"] == (budget["vault_max_bytes"]
                                      + budget["low_session_max_bytes"]
                                      + budget["handoff_slack_bytes"]
                                      + budget["min_free_bytes"])
    tmpfs = budget["tmpfs_bytes"]
    if budget["declared"]:
        assert budget["fits"] == (budget["budget_bytes"] <= tmpfs)
    else:
        assert budget["fits"] is None


def test_budget_report_aritmetica_no_limite():
    """O caso medido: 28 GiB de tetos + 2 GiB de folga em 32 GiB nao cabe."""
    report = VaultCfg(max_bytes=20 * GIB, handoff_slack_bytes=2 * GIB,
                      tmpfs_bytes=32 * GIB).budget_report(
        6 * GIB, floor_bytes=2 * GIB, floor_source="default")
    assert report["budget_bytes"] == 30 * GIB
    assert report["fits"] is True                    # 30 <= 32: ainda cabe

    # 1 GiB a menos de tmpfs: o save recusaria e o relatorio agora diz isso
    report = VaultCfg(max_bytes=20 * GIB, handoff_slack_bytes=2 * GIB,
                      tmpfs_bytes=29 * GIB).budget_report(
        6 * GIB, floor_bytes=2 * GIB, floor_source="default")
    assert report["budget_bytes"] == 30 * GIB
    assert report["fits"] is False
    # a conta ANTIGA (sem a folga) diria que cabia: e' o defeito que a t2511 #4 fecha
    assert 20 * GIB + 6 * GIB + 2 * GIB <= 29 * GIB


def test_budget_report_sem_folga_e_o_comportamento_anterior():
    """Sem `floor_bytes` a conta e o dicionario continuam validos (teste de unidade)."""
    report = VaultCfg(max_bytes=GIB, tmpfs_bytes=10 * GIB).budget_report(GIB)
    assert report["min_free_bytes"] == 0 and report["min_free_source"] == ""
    assert report["budget_bytes"] == GIB + GIB + 2 * GIB
    assert report["fits"] is True


# ----------------------------------------------------------------- vault.index (grace)
async def test_index_orphan_grace_e_o_valor_resolvido(app):
    scheduler = app.scheduler
    index_stat = (await _stats(app))["scheduler"]["vault"]["index"]
    assert index_stat["orphan_grace_s"] == scheduler.orphan_grace_s()
    assert index_stat["orphan_grace_s"] in (scheduler.ORPHAN_GRACE_S,
                                            scheduler.ORPHAN_GRACE_INDEX_S)


async def test_index_orphan_grace_liga_em_300_com_o_indice(app):
    """Com o indice duravel a carencia sobe sozinha (60 -> 300 s): o numero que decide."""
    scheduler = app.scheduler
    scheduler.vault_index.enabled = True
    try:
        assert (await _stats(app))["scheduler"]["vault"]["index"]["orphan_grace_s"] == 300.0
    finally:
        scheduler.vault_index.enabled = False


async def test_index_orphan_grace_explicito_vence(app):
    scheduler = app.scheduler
    scheduler.cfg.vault.index.orphan_grace_s = 45.0
    try:
        assert (await _stats(app))["scheduler"]["vault"]["index"]["orphan_grace_s"] == 45.0
    finally:
        scheduler.cfg.vault.index.orphan_grace_s = 0.0
