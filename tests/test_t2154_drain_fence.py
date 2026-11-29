"""t2154 (R1) — o dreno de manutencao (`/pool/drain`) tem de chegar ao scheduler.

Antes desta correcao o `/pool/drain` so fechava a admissao do pool (`st.drain_until`): o
scheduler continuava vendo a placa como `available`, a afinidade mandava o pedido para ela e o
`pool.acquire` devolvia **503** ("fila de <backend> esgotada") no primeiro turno seguinte — o
`MigrationTrigger.DRAIN` existia no desenho mas nunca era alcancado fora de uma troca de setup.

Agora o fence e propagado (endpoint + tick de saude) e o pedido migra (warm_v4) para a outra
placa, que e o que a R1 precisa para "forcar drain da RX e conferir warm_v4".
"""
from __future__ import annotations

import os
import sys

import pytest
from aiohttp import web

sys.path.insert(0, os.path.dirname(__file__))

from test_r0_fix import (  # noqa: E402  (harness do R0 reaproveitado)
    Fake,
    _Clock,
    _RecordingTransport,
    _start_app,
    _stop_app,
)

DRAIN_KEY = "t2154-drain-key"


class _CacheHit(Fake):
    async def _chat(self, request):
        self.requests.append({"headers": dict(request.headers), "body": await request.json()})
        return web.json_response({"backend": self.name, "choices": [],
                                  "timings": {"cache_n": 12000}})


@pytest.fixture(autouse=True)
def _drain_key(monkeypatch):
    monkeypatch.setenv("POOL_DRAIN_KEY", DRAIN_KEY)


async def test_drain_do_endpoint_marca_draining_e_migra_warm_v4():
    a, b = _CacheHit("a"), _CacheHit("b")
    proxy = await _start_app([a, b], sched_over={"checkpoint_on_turn": True})
    app, _runner, url, http = proxy
    app.scheduler.transport = _RecordingTransport(_Clock(), [app.scheduler])
    try:
        async with http.post(url + "/v1/chat/completions",
                             json={"model": "pool", "messages": [{"role": "user", "content": "x " * 100}]},
                             headers={"x-session-id": "s-drain"}) as r1:
            assert r1.status == 200
        origem = r1.headers.get("X-Pool-Backend")
        destino = "b" if origem == "a" else "a"

        async with http.post(url + "/pool/drain", json={"backend": origem, "ttl_s": 60, "wait_s": 5},
                             headers={"Authorization": "Bearer " + DRAIN_KEY}) as dr:
            assert dr.status == 200, await dr.text()

        assert app.scheduler.boards[origem].draining is True, "fence nao chegou ao scheduler"
        assert app.scheduler.boards[origem].status.value == "draining"

        async with http.post(url + "/v1/chat/completions",
                             json={"model": "pool", "messages": [{"role": "user", "content": "y " * 100}]},
                             headers={"x-session-id": "s-drain"}) as r2:
            assert r2.status == 200, await r2.text()
            assert r2.headers.get("X-Pool-Backend") == destino
            assert r2.headers.get("X-Pool-Reason") == "scheduler_migrated"

        snap = app.scheduler.snapshot()
        assert snap["migrations"]["warm_v4"] == 1
        assert snap["migrations"]["tokens_saved"] > 0

        async with http.post(url + "/pool/resume", json={"backend": origem},
                             headers={"Authorization": "Bearer " + DRAIN_KEY}) as rs:
            assert rs.status == 200
        assert app.scheduler.boards[origem].draining is False, "resume nao devolveu a placa"
        assert app.scheduler.boards[origem].status.value == "available"
    finally:
        await _stop_app(proxy, [a, b])


async def test_sync_drain_fence_respeita_troca_de_setup():
    a, b = _CacheHit("a"), _CacheHit("b")
    proxy = await _start_app([a, b])
    app, _runner, url, http = proxy
    try:
        board = app.scheduler.boards["a"]
        board.switching = True          # durante `switch_setup` quem manda no dreno e a troca
        app.scheduler.sync_drain_fence("a", True)
        assert board.draining is False
        board.switching = False
        app.scheduler.sync_drain_fence("a", True)
        assert board.draining is True
        app.scheduler.sync_drain_fence("a", False)
        assert board.draining is False
        app.scheduler.sync_drain_fence("nao-existe", True)   # placa fora do setup: no-op
    finally:
        await _stop_app(proxy, [a, b])


class _SnapshotTransport:
    """Transporte fake que cria um arquivo `unit-*.bin` por save (como o SlotStateStore)."""

    def __init__(self, sock_dir, sched_ref):
        self.dir = sock_dir
        self.sched_ref = sched_ref
        self.files: list[str] = []

    def facts(self):
        from pool_proxy.units import EndpointFacts
        return EndpointFacts(model_path="/models/x.gguf", gguf_sha256="a" * 64,
                             state_contract={"family": "mainline-v1.0.0+fork",
                                             "kv_layout": "upstream-v1.0.0-rotation",
                                             "state_version": 4, "read_versions": [4],
                                             "write_versions": [4]},
                             ctx_slot=131072, np=2, cache_type_k="q8_0", cache_type_v="q4_0")

    async def endpoint_facts(self, backend, model=""):
        return self.facts()

    async def save_v4(self, backend, slot, session_id, model=""):
        name = f"unit-{backend}-{slot}-{len(self.files)}.bin"
        (self.dir / name).write_bytes(b"kv" * 16)
        self.files.append(name)
        return {"session_id": session_id, "origin": backend, "slot": slot,
                "filename": name, "tokens": 12000}, 32, 0.01

    async def restore_v4(self, backend, slot, session_id, state, model=""):
        return True, 0.01

    async def erase_slot(self, backend, slot, model=""):
        return None


async def test_checkpoint_poda_o_snapshot_anterior(tmp_path):
    """Um turno por arquivo enchia os 32 GB de /kvslots: a sessao guarda so o snapshot atual."""
    a, b = _CacheHit("a"), _CacheHit("b")
    proxy = await _start_app([a, b], sched_over={"checkpoint_on_turn": True})
    app, _runner, url, http = proxy
    tr = _SnapshotTransport(tmp_path, [app.scheduler])
    app.scheduler.transport = tr
    app.scheduler.snapshot_dir = str(tmp_path)
    try:
        for i in range(3):
            async with http.post(url + "/v1/chat/completions",
                                 json={"model": "pool",
                                       "messages": [{"role": "user", "content": f"t{i} " * 50}]},
                                 headers={"x-session-id": "s-pod"}) as r:
                assert r.status == 200
        existentes = sorted(p.name for p in tmp_path.glob("unit-*.bin"))
        assert len(tr.files) == 3, "esperado um save por turno no fake"
        assert existentes == [tr.files[-1]], "so o snapshot mais novo da sessao pode ficar"
    finally:
        await _stop_app(proxy, [a, b])


async def test_drop_snapshot_file_recusa_nome_fora_do_padrao(tmp_path):
    a, b = _CacheHit("a"), _CacheHit("b")
    proxy = await _start_app([a, b])
    app, _runner, url, http = proxy
    try:
        app.scheduler.snapshot_dir = str(tmp_path)
        (tmp_path / "sess-x.bin").write_bytes(b"x")
        assert app.scheduler.drop_snapshot_file("sess-x.bin") is False
        assert (tmp_path / "sess-x.bin").exists()
        assert app.scheduler.drop_snapshot_file("../etc/passwd") is False
        assert app.scheduler.drop_snapshot_file("") is False
        (tmp_path / "unit-a-0-1.bin").write_bytes(b"y")
        assert app.scheduler.drop_snapshot_file("unit-a-0-1.bin") is True
        assert not (tmp_path / "unit-a-0-1.bin").exists()
    finally:
        await _stop_app(proxy, [a, b])
