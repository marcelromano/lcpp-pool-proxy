"""t2409 item 3 (t2395 sug. 5 + t2405 sug. 3) — `FakeEngine` fiel ao `/slots` do parque.

A bancada so conseguia exercitar dois comportamentos reais da engine por **subclasse dentro do
teste**: o `kv_capacity` (o 35B publica a ocupacao do KV mesmo sem tarefa) e o identificador
derivado do layout do estado (`state_layout`, F-055). Aqui os dois viram opcao de primeira
classe do `bench/engine.py`:

* `engine.kv_capacity = True` — `/slots` traz `kv_capacity` coerente com o KV do slot;
* `engine.restored_taskless = True` — slot restaurado fica **sem** `prompt_n`/`cache_n`/
  `n_cached_tokens` ate servir um turno (o caso do BUG-1 da t2393), com o `kv_capacity`
  continuando a dizer a ocupacao real;
* `engine.state_layout = "ss-…"` (ou `wire_contract = {...}`) — contrato anunciado em
  `/props` **e** `/slot-operations`, lido pelo `state_contract.discover()` do pool.

Sem as opcoes o `/slots` segue exatamente como antes (contadores de tarefa, sem `kv_capacity`)
— e' o que garante que a migracao dos testes da t2395/t2405 nao mudou o resto da suite. Os
dois arquivos migrados deixam de ter subclasse/`advertisements` (guarda estrutural abaixo).
"""
from __future__ import annotations

import json
from pathlib import Path

import aiohttp
import pytest

from bench.engine import FakeEngine, make_contract
from bench.harness import make_rig
from pool_proxy import state_contract as sc

BACKEND = "amd"
L_A = "ss-aaaaaaaaaaaaaaaa"
L_B = "ss-bbbbbbbbbbbbbbbb"
TESTS = Path(__file__).resolve().parent


async def _engine(tmp_path, **options) -> FakeEngine:
    directory = tmp_path / "slots"
    directory.mkdir(exist_ok=True)
    engine = FakeEngine(BACKEND, directory, np=2)
    for key, value in options.items():
        setattr(engine, key, value)
    await engine.start()
    return engine


async def _get_json(url: str, path: str):
    async with aiohttp.ClientSession() as client:
        async with client.get(url + path) as resp:
            assert resp.status == 200, await resp.text()
            return json.loads(await resp.text())


# ---------------------------------------------------------------- /slots
async def test_sem_opcoes_o_slots_continua_como_antes(tmp_path):
    engine = await _engine(tmp_path)
    try:
        rows = await _get_json(engine.url, "/slots")
        assert [r["id"] for r in rows] == [0, 1]
        for row in rows:
            assert "kv_capacity" not in row
            assert row["prompt_n"] == 0 and row["cache_n"] == 0
        engine.slot_tokens[0] = list(range(64))
        rows = await _get_json(engine.url, "/slots")
        assert rows[0]["prompt_n"] == rows[0]["cache_n"] == 64
    finally:
        await engine.stop()


async def test_kv_capacity_publica_a_ocupacao_real_do_kv(tmp_path):
    engine = await _engine(tmp_path, kv_capacity=True)
    try:
        engine.slot_tokens[1] = list(range(8180))
        rows = await _get_json(engine.url, "/slots")
        cap = rows[1]["kv_capacity"]
        assert cap["known"] is True and cap["unit"] == "cells"
        assert cap["used_cells"] == 8180 and cap["seq_cells"] == 8180
        assert cap["capacity_cells"] == engine.n_ctx and cap["stream_count"] == engine.np
        assert rows[0]["kv_capacity"]["used_cells"] == 0     # slot vazio dito pelo engine
    finally:
        await engine.stop()


async def test_slot_restaurado_sem_tarefa_ate_servir_um_turno(tmp_path):
    """A opcao migrada da subclasse `_ForkEngine` da t2395 (BUG-1 da t2393)."""
    engine = await _engine(tmp_path, kv_capacity=True, restored_taskless=True,
                           snapshot_bytes=True)
    try:
        engine.slot_tokens[0] = list(range(4096))
        # save -> restore no slot 1 (o cofre real da bancada)
        filename = "unit-amd-0-t2409.bin"
        path = engine.directory / filename
        path.write_bytes(b"state")
        (engine.directory / (filename + ".dft")).write_bytes(json.dumps(list(range(4096))).encode())
        (engine.directory / (filename + ".ckpt")).write_bytes(b"ckpt")
        result = await engine.apply_action("restore", {"filename": filename}, slot=1)
        assert result["n_restored"] == 4096
        assert 1 in engine.taskless

        row = (await _get_json(engine.url, "/slots"))[1]
        for key in ("prompt_n", "cache_n", "n_cached_tokens", "n_prompt_tokens"):
            assert key not in row, row          # restaurado e ainda nao servido
        assert row["kv_capacity"]["used_cells"] == 4096   # a ocupacao real continua publicada

        # serviu um turno: volta a publicar os contadores de tarefa
        async with aiohttp.ClientSession() as client:
            async with client.post(engine.url + "/v1/chat/completions",
                                   json={"messages": [{"role": "user", "content": "oi"}],
                                         "id_slot": 1}) as resp:
                assert resp.status == 200
        assert 1 not in engine.taskless
        assert "prompt_n" in (await _get_json(engine.url, "/slots"))[1]
    finally:
        await engine.stop()


# ---------------------------------------------------------------- state_layout
def test_make_contract_publica_o_identificador_explicito_e_no_kv_layout():
    c = make_contract(L_A)
    assert c["state_layout"] == L_A
    assert c["kv_layout"] == "upstream-v1.0.0-rotation+" + L_A
    assert sc.layout_of(c) == L_A and sc.base_layout(c["kv_layout"]) == "upstream-v1.0.0-rotation"
    assert c["state_version"] == 4 and c["read_versions"] == [4]
    assert "state_layout" not in make_contract("")            # contrato sem identificador


async def test_contrato_de_estado_anunciado_nas_duas_rotas(tmp_path):
    engine = await _engine(tmp_path, state_layout=L_A)
    try:
        props = await _get_json(engine.url, "/props")
        cap = await _get_json(engine.url, "/slot-operations")
        assert props["state_contract"]["state_layout"] == L_A
        assert cap["state_contract"] == props["state_contract"]
        # `discover()` do pool (o que handoff/sessoes usam) fecha o contrato
        async def request(method, path, body):
            return await _get_json(engine.url, path)
        found = await sc.discover(request)
        assert found["state_contract"]["state_layout"] == L_A
        assert found["engine_epoch"] == engine.engine_epoch

        # `wire_contract` explicito vence o atalho e aceita um contrato completo do teste
        engine.wire_contract = make_contract(L_B)
        again = await sc.discover(request)
        assert again["state_contract"]["state_layout"] == L_B
        # os dois lados com ids diferentes sao recusados ANTES de qualquer restore (F-055)
        assert sc.check_layout(make_contract(L_A), again["state_contract"]) == (
            False, "state_layout_mismatch")
    finally:
        await engine.stop()


async def test_engine_sem_anuncio_continua_legado(tmp_path):
    engine = await _engine(tmp_path)
    try:
        props = await _get_json(engine.url, "/props")
        cap = await _get_json(engine.url, "/slot-operations")
        assert "state_contract" not in props and "state_contract" not in cap
        async def request(method, path, body):
            return await _get_json(engine.url, path)
        found = await sc.discover(request)
        assert found["state_contract"] == sc.normalize(None)      # legacy v2, layout ""
    finally:
        await engine.stop()


async def test_recusa_de_restore_por_layout_nao_depende_de_monkeypatch(tmp_path):
    """O caminho do F-055 exercitado so com a opcao nova do engine (sem fixture de patch)."""
    engine = await _engine(tmp_path, state_layout=L_B)
    try:
        async def request(method, path, body):
            return await _get_json(engine.url, path)
        found = await sc.discover(request)
        blob = make_contract(L_A)          # blob gravado por outro build
        ok, reason = sc.check_layout(blob, found["state_contract"])
        assert (ok, reason) == (False, "state_layout_mismatch")
        assert sc.select(blob, found["state_contract"]) is None   # o gate do pool recusa
        assert not [e for e in engine.events if e[0] == "restore"]
    finally:
        await engine.stop()


# ---------------------------------------------------------------- migracao
def test_testes_da_t2395_e_t2405_nao_usam_mais_subclasse_nem_fixture_de_patch():
    t2395 = (TESTS / "test_t2395_park_restored.py").read_text(encoding="utf-8")
    t2405 = (TESTS / "test_t2405_state_layout.py").read_text(encoding="utf-8")
    # t2395: a subclasse `_ForkEngine` virou `kv_capacity`/`restored_taskless` no engine
    assert "_ForkEngine" not in t2395
    assert "engine.kv_capacity = True" in t2395
    assert "engine.restored_taskless = True" in t2395
    # t2405: o contrato agora e' anunciado nativamente (`wire_contract`), sem o fixture
    assert "advertisements" not in t2405
    assert "wire_contract" in t2405


def test_engine_documenta_as_opcoes_novas():
    fonte = (TESTS.parent / "bench" / "engine.py").read_text(encoding="utf-8")
    for token in ("kv_capacity", "restored_taskless", "state_layout", "wire_contract"):
        assert token in fonte
