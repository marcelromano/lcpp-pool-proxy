"""Troca da 3090 (Qwen4) para a hibrida Strata real (`int-slots` 90ea30e85, np=1), por HTTP.

A engine e' `bench.strata_fake.StrataServe`, fiel ao `server.py` 90ea30e85 (rotas, ledger de
slot, codigos de erro, contrato STRSESS v1, `max_tokens: 0` = sem teto, prompt so' texto). O
pool e' o `App` real com o produto `qwen4` em `units`, sessoes virtuais ligadas (o park de
producao em S-Q4) e o backend `backend-cd` com o delta da troca (`engine_kind: strata` etc.).

Cobre o que a troca exige: admissao np=1 (a engine nunca ve dois pedidos), fila no pool,
troca de sessao no slot unico (save da que sai, restore da que volta, no MESMO slot 0, com
op_id/ACK), sessao privada que nunca vai a disco, falha de restore depois de aceita que nao
trava o ledger, prefill Strata recusado antes de POST e o par fork x hibrida recusado.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web

from bench.clock import VirtualClock
from bench.fakes import V4Engine
from bench.strata_fake import StrataServe, strata_contract
from pool_proxy import config as cfgmod
from pool_proxy.app import App

HIB = "backend-cd"
MODEL = "qwen4-35b-a3b-iq3-xxs"          # model_name do config.json da troca
ALIAS = "qwen4-35b-mhip"                 # nome real que o pool manda hoje (model_aliases)

#: delta EXATO do backend em relacao ao backend-cd do fork (RESULT.md, secao Config)
#: rotas que o pool sonda e a Strata nao tem (o dialeto cai em `/tokenize`); nada alem disso
PROBES = {"POST /apply-template", "POST /v1/chat/completions/input_tokens"}

HIB_DELTA = {
    "engine_kind": "strata",
    "strata_dialect": True,
    "slotops_strata_compat": True,
    "health_loaded_field": "loaded",
    "engine_id": HIB,                    # = --slot-operation-engine-id da unidade
    "engine_owner": "proxy",
    "handoff_state_format": "strata-strsess-v1",
    "handoff_preset": {},
    "handoff_require_descriptor": False,
}


@pytest.fixture(autouse=True)
def _estado_isolado(tmp_path, monkeypatch):
    """Marcas privadas e ledgers vivem no diretorio de estado (sobrevivem ao reinicio): cada
    teste tem o seu, senao a marca de um teste vaza para o proximo."""
    monkeypatch.setenv("POOL_PROXY_STATE_DIR", str(tmp_path / "state"))


def _config(tmp_path: Path, engines: dict, *, virtual: bool = True, extra_backends=()):
    shared = tmp_path / "slots"
    gguf = tmp_path / "qwen4.gguf"
    gguf.write_bytes(b"qwen4-iq3-xxs")
    sched = {"enabled": True, "checkpoint_on_turn": False, "rx_thermal_gate": False,
             "migration_saturation_wait_s": 0.1}
    if virtual:
        sched["virtual_slots"] = {"enabled": True, "min_park_tokens": 0, "restore_mbps": 1350.0,
                                  "save_mbps": 1200.0, "backends": [HIB], "products": ["qwen4"]}
    hib = engines[HIB]
    backends = [{
        "name": HIB, "url": hib.url, "np": 1, "ctx_max": 262144, "vision": False,
        "models": ["qwen4-35b"], "model_aliases": {"qwen4-35b": ALIAS},
        "handoff_model_path": str(gguf), "handoff_gguf_path": str(gguf),
        "slotops_ledger_dir": str(tmp_path / "ledger"),
        "prefill_tps": 1600, "decode_tps": 116, **HIB_DELTA,
    }, *extra_backends]
    return cfgmod.from_dict({
        "models": ["qwen4-35b"],
        "backends": backends,
        "settings": {
            "health_interval_s": 3600.0,
            "queue_timeout_s": 30,
            "handoff_source_dir": str(shared),
            "handoff_target_dir": str(shared),
            "units": {
                "enabled": True, "default_mode": "S-Q4",
                "units": {"u-3090": {"arch": "cuda", "vram_gib": 24.0}},
                "products": {"qwen4": {"ctx_min": 262144, "prefer": ["u-3090"]}},
                "modes": {"S-Q4": {"placements": [{
                    "product": "qwen4", "backend": HIB, "units": ["u-3090"],
                    "model": "qwen4-35b", "ctx": 262144}]}},
                "handoff": {"per_product": {"qwen4": {"state_versions_aceitos": [4, 5],
                                                      "handoff_max_tokens": 250000}}},
                "scheduler": sched,
            },
        },
    })


async def _start(tmp_path: Path, *, virtual: bool = True, delay: float = 0.0):
    clock = VirtualClock()
    shared = tmp_path / "slots"
    shared.mkdir(exist_ok=True)
    hib = StrataServe(HIB, shared, model=MODEL, engine_id=HIB, op_owner="proxy", clock=clock)
    hib.snapshot_bytes = True
    hib.delay = delay
    hib.late_failed = 0
    await hib.start()
    cfg = _config(tmp_path, {HIB: hib}, virtual=virtual)
    app = App(cfg, clock=clock)
    runner = web.AppRunner(app.build(), handler_cancellation=True)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
    return app, runner, url, hib


def _prompt(tag: str, tokens: int = 4096) -> list[dict]:
    body = (tag + "-") * ((tokens * 4) // (len(tag) + 1) + 1)
    return [{"role": "user", "content": body[: tokens * 4]}]


async def _chat(client, url, tag, *, private=False, tokens=4096, max_tokens=8):
    payload = {"model": "qwen4-35b", "messages": _prompt(tag, tokens), "max_tokens": max_tokens,
               "cache_prompt": True}
    headers = {"x-no-kv-persist": "1"} if private else {}
    async with client.post(url + "/v1/chat/completions", json=payload, headers=headers) as resp:
        return resp.status, await resp.text(), dict(resp.headers)


def _ops_clean(hib):
    """Ledger da engine sem operacao pendente e sequencia continua (todo op teve ACK)."""
    return not hib.ops and hib.acked.get("proxy", 0) == len(hib.saves) + len(hib.restores) + hib.late_failed


@pytest.mark.asyncio
async def test_troca_de_sessao_no_slot_unico_salva_e_restaura_no_mesmo_slot(tmp_path):
    app, runner, url, hib = await _start(tmp_path)
    try:
        async with aiohttp.ClientSession() as client:
            for tag in ("s0", "s1", "s0"):
                status, text, headers = await _chat(client, url, tag)
                assert status == 200, text
                assert headers.get("X-Pool-Backend") == HIB
        # s0 saiu do slot (save), s1 saiu quando s0 voltou (save), s0 voltou no slot 0 (restore)
        assert [e[0] for e in hib.events if e[0] in ("save", "restore")] == ["save", "save", "restore"]
        saved_s0 = next(e for e in hib.events if e[0] == "save")
        restored = next(e for e in hib.events if e[0] == "restore")
        assert restored[1] == saved_s0[1] and restored[2] == saved_s0[2] > 0
        assert all(v["slot"] == 0 for v in (*hib.saves.values(), *hib.restores.values()))
        # o turno restaurado decodifica no slot 0 reaproveitando o KV restaurado
        last = hib.requests[-1]["body"]
        assert last.get("id_slot") == 0 and last.get("cache_prompt") is True
        assert hib.chats[-1]["cache_n"] >= restored[2] - 8
        assert _ops_clean(hib) and hib.acked["proxy"] == 3
        mig = app.scheduler.snapshot()["migrations"]
        assert mig["warm_v4"] == 1 and mig["cold_fallback"] == 0
        assert set(hib.not_found) <= PROBES and not hib.unbounded
    finally:
        await runner.cleanup()
        await hib.stop()


@pytest.mark.asyncio
async def test_np1_admissao_e_fila_no_pool(tmp_path):
    """Quatro sessoes ao mesmo tempo: a engine nunca ve dois pedidos (o FIFO interno do np=1 da
    Strata nunca tem fila); o pool enfileira, troca as sessoes no slot e todas respondem 200."""
    app, runner, url, hib = await _start(tmp_path, delay=0.05)
    try:
        async with aiohttp.ClientSession() as client:
            res = await asyncio.gather(*(_chat(client, url, f"c{i}") for i in range(4)))
        assert [r[0] for r in res] == [200] * 4, [r[1] for r in res]
        assert hib.max_active == 1 and hib.max_waiting == 0
        assert len(hib.chats) == 4
        assert _ops_clean(hib)
        assert app.pool.states[HIB].inflight == 0
    finally:
        await runner.cleanup()
        await hib.stop()


@pytest.mark.asyncio
async def test_sessao_privada_nunca_vai_a_disco(tmp_path):
    """`x-no-kv-persist`: a privada que sai do slot e' descartada (sem save), o cabecalho nao
    chega a engine e o erase que a Strata recusa (400) e' tolerado. A sessao publica que o
    pool ja' estacionou antes da privada volta do cofre normalmente."""
    app, runner, url, hib = await _start(tmp_path)
    shared = tmp_path / "slots"
    try:
        async with aiohttp.ClientSession() as client:
            assert (await _chat(client, url, "s0"))[0] == 200
            assert (await _chat(client, url, "p1", private=True))[0] == 200
            assert app.kv_privacy.all_slot_marks()
            assert (await _chat(client, url, "s2"))[0] == 200
        assert ("erase_refused", "erase") in hib.events
        body = hib.requests[-1]["body"]
        assert body["cache_prompt"] is False             # o pool nao reaproveita KV do slot marcado
        assert len(hib.saves) == 1                       # so' a s0, antes da privada
        (name,) = hib.saves
        assert b"p1" not in (shared / name).read_bytes()
        assert sorted(x.name for x in shared.iterdir()) == [name]
        assert all("x-no-kv-persist" not in h for h in hib.headers_seen)
        assert _ops_clean(hib)
    finally:
        await runner.cleanup()
        await hib.stop()


@pytest.mark.asyncio
async def test_risco_privada_desliga_o_cofre_do_slot_unico(tmp_path):
    """Risco D da troca (fixado, nao corrigido): a Strata nao apaga slot (sem erase) e o motor
    qwen4 ignora `cache_prompt=0`, entao o pool nunca prova que o KV privado saiu e a marca do
    slot 0 fica (ela sobrevive ao reinicio do pool). Desde o primeiro pedido privado nenhuma
    sessao e' salva no slot unico: toda troca de sessao paga prefill frio. Correto para a
    privacidade; a saida e' um erase na Strata ou tirar o privado deste backend."""
    app, runner, url, hib = await _start(tmp_path)
    try:
        async with aiohttp.ClientSession() as client:
            for tag, private in (("p0", True), ("s1", False), ("s2", False), ("s1", False)):
                assert (await _chat(client, url, tag, private=private))[0] == 200
        assert not hib.saves and not hib.restores and not list((tmp_path / "slots").iterdir())
        assert app.kv_privacy.slot(HIB, 0)
        assert all(r["body"]["cache_prompt"] is False for r in hib.requests[1:])
    finally:
        await runner.cleanup()
        await hib.stop()


@pytest.mark.asyncio
async def test_restore_que_falha_depois_de_aceito_nao_trava_o_ledger(tmp_path):
    """A Strata responde 404 ao restore cujo arquivo sumiu, com o op ja' `failed` no ledger. O
    pool le o envelope, da' ACK, segue em prefill frio e a operacao seguinte passa."""
    app, runner, url, hib = await _start(tmp_path)
    hib.late_failed = 1
    shared = tmp_path / "slots"
    try:
        async with aiohttp.ClientSession() as client:
            assert (await _chat(client, url, "s0"))[0] == 200
            assert (await _chat(client, url, "s1"))[0] == 200
            (lost,) = list(hib.saves)
            (shared / lost).unlink()                    # some o arquivo de s0
            status, text, _ = await _chat(client, url, "s0")
            assert status == 200, text
            assert not hib.restores and not hib.ops     # o op falho teve ACK
            seq = hib.acked["proxy"]
            assert (await _chat(client, url, "s1"))[0] == 200
        assert len(hib.restores) == 1                   # s1 voltou do cofre: ledger livre
        assert hib.acked["proxy"] > seq
        assert _ops_clean(hib)
    finally:
        await runner.cleanup()
        await hib.stop()


@pytest.mark.asyncio
async def test_sem_a_leitura_tardia_o_ledger_travava(tmp_path, monkeypatch):
    """Regressao: sem `strata.submit` ler o envelope, o 404 tardio deixava o op `pending` no
    pool e a Strata sem ACK; a operacao seguinte do mesmo dono era recusada e o pedido que
    precisava dela voltava 503."""
    from pool_proxy import strata

    async def cru(store, request, endpoint, body, op_id):
        return await request("POST", endpoint, body)
    monkeypatch.setattr(strata, "submit", cru)
    import pool_proxy.slotops as so
    monkeypatch.setattr(so, "_post", cru)
    app, runner, url, hib = await _start(tmp_path)
    shared = tmp_path / "slots"
    try:
        async with aiohttp.ClientSession() as client:
            assert (await _chat(client, url, "s0"))[0] == 200
            assert (await _chat(client, url, "s1"))[0] == 200
            (lost,) = list(hib.saves)
            (shared / lost).unlink()
            assert (await _chat(client, url, "s0"))[0] == 200
            status, text, _ = await _chat(client, url, "s1")
        assert status == 503, text                      # a troca seguinte falhava para o cliente
        assert hib.ops                                  # op falho sem ACK na engine
        assert not hib.restores
    finally:
        await runner.cleanup()
        await hib.stop()


def test_compatibilidade_hibrida_x_hibrida_e_fork():
    from pool_proxy.scheduler.migration import ProductContract, check_v4_compatibility
    from pool_proxy.units import EndpointFacts
    from bench.fakes import v4_contract
    qwen4 = ProductContract(product="qwen4", state_versions_aceitos=(4, 5))

    def facts(kind, contract):
        return EndpointFacts(model_path="/m/q.gguf", gguf_sha256="1" * 64, state_contract=contract,
                             ctx_slot=262144, cache_type_k="q8_0", cache_type_v="q4_0",
                             engine_epoch="e", engine_kind=kind)
    hib, fork = facts("strata", strata_contract()), facts("fork", v4_contract())
    assert check_v4_compatibility(qwen4, hib, hib, 1000).compatible
    assert qwen4.admits(hib) and qwen4.admits(fork)
    outro = facts("strata", {**strata_contract(), "contract": "strata-strsess-v2",
                             "state_version": 2, "read_versions": [2], "write_versions": [2]})
    assert check_v4_compatibility(qwen4, hib, outro, 1000).reason == "strata_contract_mismatch"
    assert check_v4_compatibility(qwen4, hib, fork, 1000).reason == "engine_kind_mismatch"
    assert check_v4_compatibility(qwen4, fork, hib, 1000).reason == "engine_kind_mismatch"
    assert check_v4_compatibility(qwen4, fork, fork, 1000).compatible          # fork inalterado
    # sem o par strata, o contrato do produto (v4/v5 do fork) recusava a STRSESS v1
    disfarce = facts("fork", strata_contract())
    assert check_v4_compatibility(qwen4, disfarce, disfarce, 1000).reason == "source_fork_state_version_v1"
    sem = facts("strata", {})
    assert not qwen4.admits(sem)
    assert check_v4_compatibility(qwen4, hib, hib, 262144).reason.startswith("ctx_insufficient")


def test_config_do_parque_com_o_delta_da_troca_carrega():
    """O `backend-cd` da config combinada do parque com o delta da troca valida e liga o B6;
    o `backend-d` (fork) fica como esta'."""
    import yaml
    path = Path(__file__).resolve().parents[1] / "deploy/config-t2318-combined.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    for b in raw["backends"]:
        if b["name"] == HIB:
            b.update(HIB_DELTA)
    cfg = cfgmod.from_dict(raw)
    by = {b.name: b for b in cfg.backends}
    assert by[HIB].engine_kind == "strata" and by[HIB].state_contract_require_published
    assert by["backend-d"].engine_kind == "" and not by["backend-d"].state_contract_require_published
    assert by[HIB].np == 1 and by[HIB].ctx_max == 262144
    assert cfg.settings.units.scheduler.virtual_slots.enabled
