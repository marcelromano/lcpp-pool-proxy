"""F-300 (t2497#2) — contrato PROPRIO da migracao e da troca de setup.

O `tests/test_contract_surface.py` fixa a superficie externa **do pool** (rotas, arvore do
`/stats`, nomes do `/metrics`, chaves de config). Os dois subsistemas que mudam de vocabulario
com mais frequencia ficavam so' com teste de COMPORTAMENTO: um rename de
`MigrationOutcome`, uma chave a menos em `/stats.scheduler.migrations` ou no bloco de setup
passava verde e quebrava painel/alerta/`pp-metrics-fetch`.

Este arquivo fixa o CONTRATO, nao o comportamento (esse fica nos `test_r0_*`/`test_t2160_*`):

1. o vocabulario de `MigrationOutcome` (o que aparece no `/stats` e no journal) e' fechado:
   valor novo/renomeado **reprova** e forca a decisao de conta-lo (ou nao) no `/stats`;
2. o bloco `scheduler.migrations` do `/stats` tem as chaves contaveis que o painel le', e
   cada uma corresponde a um `MigrationOutcome` de verdade;
3. o bloco de setup do `/stats` (`setup`, `setup_declared`, `switching`, `switch_modes`,
   `last_switch`) e' estavel, e o `last_switch` tem os campos que o painel usa;
4. `GET/POST /pool/setup` mantem o contrato HTTP: 401 fail-closed, 400 com `modes` no corpo,
   409 com `Retry-After` na troca em andamento e 202 com `accepted/from/to/reason/state`.

Nenhum caso aqui usa GPU, relogio de parede ou engine de verdade: os duplos sao os do
`test_t2160_setups` (um dono por duplo, ver RESTRUCTURE S3).
"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from test_t2160_setups import _app, _client, make_sched  # noqa: E402

from pool_proxy.scheduler import MigrationOutcome  # noqa: E402

#: Chaves do bloco `scheduler.migrations` do `/stats` (painel + `pp-metrics-fetch`).
MIGRATIONS_KEYS = {"total", "warm_v4", "parked_v4", "cold_fallback", "tokens_saved"}

#: Bloco de setup do `/stats.scheduler` (o que o operador/painel le^).
SETUP_KEYS = {"setup", "setup_declared", "switching", "switch_modes", "last_switch"}


# ------------------------------------------------------------------ 1. vocabulario
def test_vocabulario_do_migration_outcome_e_contrato():
    """`MigrationOutcome` e' `str` Enum (JSON) e o conjunto de valores nao muda em silencio."""
    import json

    assert issubclass(MigrationOutcome, str), "o /stats e o request-log serializam o valor"
    valores = {o.value for o in MigrationOutcome}
    assert valores == {"warm_v4", "parked_v4", "cold_fallback", "rejected", "failed"}
    # o VALOR e' o contrato (nome de chave do `/stats`, texto do journal): minusculo e JSON
    assert all(valor == valor.lower() and " " not in valor for valor in valores)
    assert json.loads(json.dumps({o.value: 0 for o in MigrationOutcome})) == {
        valor: 0 for valor in valores}
    # e da' a volta: quem le^ o texto consegue reconstruir o enum (sem inventar membro)
    assert {MigrationOutcome(valor) for valor in valores} == set(MigrationOutcome)


# ------------------------------------------------------- 2. bloco migrations do /stats
def test_bloco_migrations_do_stats_tem_forma_estavel():
    sched, _park, _cfg = make_sched()
    bloco = sched.snapshot()["migrations"]
    assert set(bloco) == MIGRATIONS_KEYS, sorted(set(bloco) ^ MIGRATIONS_KEYS)
    assert all(isinstance(valor, int) and valor >= 0 for valor in bloco.values())
    # cada chave contavel e' um outcome de verdade (o painel soma por nome)
    contaveis = set(bloco) - {"total", "tokens_saved"}
    assert contaveis <= {o.value for o in MigrationOutcome}, contaveis
    # o `total` conta a historia inteira; as parcelas nao podem estourar o total
    assert bloco["total"] >= sum(bloco[nome] for nome in contaveis)


def test_outcomes_fora_do_bloco_continuam_declarados():
    """`rejected`/`failed` nao entram no bloco contavel: se alguem passar a conta-los, a
    decisao tem de aparecer aqui (e no painel), nao entrar de carona."""
    sched, _park, _cfg = make_sched()
    bloco = sched.snapshot()["migrations"]
    for nome in ("rejected", "failed"):
        assert nome not in bloco, (
            f"`{nome}` entrou no /stats.migrations sem atualizar este contrato e o painel")


# ------------------------------------------------------------- 3. bloco de setup
def test_bloco_de_setup_do_stats_tem_forma_estavel():
    sched, _park, _cfg = make_sched()
    snap = sched.snapshot()
    assert SETUP_KEYS <= set(snap), sorted(SETUP_KEYS - set(snap))
    assert snap["setup"] == sched.setup
    assert snap["setup_declared"] == sched.units_cfg.default_mode
    assert snap["switch_modes"] == sched.setup_modes()        # ordenado, sem duplicata
    assert snap["switching"] is None                          # nenhuma troca em andamento
    assert snap["last_switch"] is None                        # e nenhuma concluida ainda


async def test_last_switch_tem_os_campos_que_o_painel_le():
    """Agendamento devolve 4 chaves; a troca concluida grava o `last_switch` completo."""
    import asyncio

    sched, _park, _cfg = make_sched()
    info = sched.start_setup_switch("S-MIX", "manual")
    assert set(info) == {"accepted", "from", "to", "reason"}
    assert info["accepted"] is True and info["to"] == "S-MIX"
    await asyncio.gather(*list(sched._switch_tasks))          # relogio virtual, sem poll
    registro = sched.snapshot()["last_switch"]
    assert set(registro) == {"from", "to", "reason", "started_at", "ok", "error",
                             "finished_at", "seconds", "setup"}
    assert registro["ok"] is True and registro["reason"] == "manual"
    assert registro["to"] == "S-MIX" and registro["setup"] == sched.setup


# --------------------------------------------------------- 4. contrato HTTP do /pool/setup
async def test_pool_setup_http_contrato_401_400_202(monkeypatch):
    monkeypatch.setenv("POOL_SETUP_KEY", "chave-de-contrato")
    monkeypatch.delenv("POOL_DRAIN_KEY", raising=False)
    sched, _park, _cfg = make_sched()
    client = await _client(_app(sched))
    try:
        r = await client.get("/pool/setup")
        assert r.status == 401 and "error" in await r.json()

        headers = {"Authorization": "Bearer chave-de-contrato"}
        r = await client.get("/pool/setup", headers=headers)
        assert r.status == 200
        estado = await r.json()
        # `GET` = estado: nao pode ganhar chave sem aparecer no contrato do painel
        assert set(estado) == {"enabled", "setup", "declared", "modes", "switching",
                               "pinned", "actuator", "last_switch", "load_switch",
                               # F-719: divida com o setup declarado e motivo da ultima
                               # recusa (a troca recusada deixou de ser muda).
                               "setup_pending", "last_refusal"}
        assert estado["enabled"] is True
        assert sorted(estado["modes"]) == ["S-35N", "S-AG", "S-MIX"]

        # 400: o corpo diz o que faltou E repete os setups validos
        r = await client.post("/pool/setup", headers=headers, json={})
        assert r.status == 400
        corpo = await r.json()
        assert "setup" in corpo["error"]["message"]
        assert sorted(corpo["error"]["modes"]) == ["S-35N", "S-AG", "S-MIX"]

        # 400 de setup desconhecido: mesma forma
        r = await client.post("/pool/setup", headers=headers, json={"setup": "NOPE"})
        assert r.status == 400 and "modes" in (await r.json())["error"]

        # 202: aceito, com o estado embutido (o cliente nao precisa de um 2o GET)
        r = await client.post("/pool/setup", headers=headers, json={"setup": "S-MIX"})
        assert r.status == 202
        aceito = await r.json()
        assert {"accepted", "from", "to", "reason", "state"} <= set(aceito)
        assert aceito["reason"] == "manual"          # default do campo
    finally:
        for task in list(sched._switch_tasks):
            task.cancel()
        await client.close()


async def test_pool_setup_409_durante_troca_tem_retry_after(monkeypatch):
    """Troca em andamento = 409 + `Retry-After`: e' o que o cliente espera (nao 500)."""
    monkeypatch.setenv("POOL_SETUP_KEY", "chave-de-contrato")
    sched, _park, _cfg = make_sched()
    sched.switching = "S-MIX"                       # troca "em voo" (sem task de verdade)
    client = await _client(_app(sched))
    try:
        r = await client.post("/pool/setup", headers={"Authorization": "Bearer chave-de-contrato"},
                              json={"setup": "S-35N"})
        assert r.status == 409
        assert r.headers.get("Retry-After") == "5"
        assert "S-MIX" in (await r.json())["error"]["message"]
    finally:
        sched.switching = None
        await client.close()


async def test_pool_setup_sem_scheduler_e_409_com_forma_de_erro(monkeypatch):
    """Scheduler de unidades desligado: 409 (nao 500) e o mesmo `error.message`."""
    monkeypatch.setenv("POOL_SETUP_KEY", "chave-de-contrato")
    sched, _park, _cfg = make_sched()
    app = _app(sched)
    app.scheduler = None
    client = await _client(app)
    try:
        r = await client.post("/pool/setup", headers={"Authorization": "Bearer chave-de-contrato"},
                              json={"setup": "S-MIX"})
        assert r.status == 409 and "error" in await r.json()
    finally:
        await client.close()
