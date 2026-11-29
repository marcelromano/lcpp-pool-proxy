"""t2311 — as duas correcoes de CPU do G4b: `nbytes` real no save e `/slots` com `resident`.

O que este arquivo prova (CPU puro, sem GPU, sem producao):

1. **`SlotStateStore.save` devolve o tamanho REAL do arquivo v4** (`n_written` do envelope
   terminal ou `stat` no tmpfs de slots) e **nunca** estima por tokens. A heuristica antiga
   (`tokens * 1024` no `ParkStateTransport`) subestima o KV do 35B em ~10x — o numero medido
   e 10 880 B/token (t2283/t2299).
2. **`ParkStateTransport.save_v4` prefere `bytes`** e so cai na heuristica de 1 KiB/token
   quando o transporte nao informa tamanho (compatibilidade com ops antigos).
3. **`GET /slots` do pool** devolve a residencia por sessao `vram | host | absent`, com a flag
   `virtual_slots` **desligada** (cruzamento `slot_sessions` x cofre v4) e **ligada** (tabela de
   posse do G4b). E leitura pura: nao dispara save/restore nem altera o estado.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from bench import FakeEngine
from bench.cost import CostModel
from pool_proxy import config as cfgmod
from pool_proxy.app import App
from pool_proxy.scheduler import ParkStateTransport
from pool_proxy.units import SlotStateStore
from pool_proxy.virtual_slots import KV_BYTES_PER_TOKEN_35B, RESTORE_MBPS

import aiohttp
from aiohttp import web

PROFILE_35B_MHIP = CostModel(prefill_tps=1350, decode_tps=150, save_mbps=400,
                             restore_mbps=RESTORE_MBPS["mi50"],
                             kv_bytes_per_token=KV_BYTES_PER_TOKEN_35B, load_s=10)

V4 = {
    "contract": "mainline-v1.0.0+fork-t2311",
    "family": "mainline-v1.0.0+fork",
    "kv_layout": "upstream-v1.0.0-rotation",
    "state_version": 4,
    "read_versions": [4],
    "write_versions": [4],
}


# ---------------------------------------------------------------------------
# 1. SlotStateStore.save devolve nbytes real
# ---------------------------------------------------------------------------

class _Handoff:
    """`ColdHandoff.req` falso: `GET /slots` + save terminal com envelope."""

    def __init__(self, response: dict, slots: list[dict], base=None, write_bytes=None) -> None:
        self.response = response
        self.slots = slots
        self.base = base
        self.write_bytes = write_bytes      # simula a engine gravando o arquivo
        self.saves = 0

    async def req(self, st, method, path, body=None, **kw):
        if method == "GET":
            return self.slots
        self.saves += 1
        if self.write_bytes is not None and self.base is not None:
            (self.base / body["filename"]).write_bytes(b"v" * self.write_bytes)
        publish = kw.get("publish")
        if publish is not None:
            publish(self.response)
        return self.response


def _store(tmp_path, response: dict, slots: list[dict], *, write_bytes=None
           ) -> tuple[SlotStateStore, _Handoff]:
    handoff = _Handoff(response, slots, base=tmp_path, write_bytes=write_bytes)
    app = SimpleNamespace(
        cold_handoff=handoff,
        pool=SimpleNamespace(states={
            "amd-block-35b": SimpleNamespace(operation_blocked=False, dirty_fenced=False)}),
        cfg=SimpleNamespace(settings=SimpleNamespace(handoff_target_dir=str(tmp_path))),
    )
    return SlotStateStore(app), handoff


_SLOTS = [{"id": 0, "is_processing": False, "n_prompt_tokens": 8192, "cache_n": 8192,
           "n_cached_tokens": 8192}]


@pytest.mark.asyncio
async def test_save_devolve_n_written_do_envelope(tmp_path):
    """O que a engine gravou e o que o pool contabiliza (10 880 B/token, nao 1 KiB)."""
    real = 8192 * KV_BYTES_PER_TOKEN_35B
    store, handoff = _store(tmp_path, {"status": "completed", "n_written": real}, _SLOTS)
    out = await store.save("amd-block-35b", "35b", slot=0, session_id="s0")
    assert out is not None and handoff.saves == 1
    assert out["tokens"] == 8192
    assert out["bytes"] == real
    # o chute antigo (tokens x 1024) seria 10x menor
    assert out["bytes"] / (out["tokens"] * 1024) == pytest.approx(
        KV_BYTES_PER_TOKEN_35B / 1024, rel=0.01)


@pytest.mark.asyncio
async def test_save_cai_no_stat_quando_o_envelope_nao_traz_n_written(tmp_path):
    """Sem `n_written` o tamanho vem do arquivo no tmpfs de slots (nunca de tokens)."""
    store, _handoff = _store(tmp_path, {"status": "completed"}, _SLOTS, write_bytes=12345)
    out = await store.save("amd-block-35b", "35b", slot=0)
    assert out is not None and out["filename"].endswith(".bin")
    # a engine gravou o arquivo -> o tamanho vem do stat, nao de tokens x 1024
    assert out["bytes"] == 12345
    assert (tmp_path / out["filename"]).stat().st_size == 12345


@pytest.mark.asyncio
async def test_save_sem_fonte_de_tamanho_devolve_zero(tmp_path):
    """Sem envelope e sem arquivo: 0. Estimativa por tokens e proibida (era o bug)."""
    store, _ = _store(tmp_path, {"status": "failed"}, _SLOTS)   # nao publica terminal
    assert await store.save("amd-block-35b", "35b", slot=0) is None
    store2, _ = _store(tmp_path, {"status": "completed"}, _SLOTS)   # nada em disco
    out = await store2.save("amd-block-35b", "35b", slot=0)
    assert out is not None and out["bytes"] == 0


class _Ops:
    def __init__(self, handle: dict) -> None:
        self.handle = handle

    async def save_state(self, backend: str, model: str = ""):
        return dict(self.handle)


@pytest.mark.asyncio
async def test_transporte_prefere_bytes_reais_e_mantem_o_fallback_antigo():
    real = 8192 * KV_BYTES_PER_TOKEN_35B
    transport = ParkStateTransport(_Ops({"tokens": 8192, "bytes": real}))
    handle, nbytes, _dt = await transport.save_v4("amd-block-35b", 0, "s0")
    assert nbytes == real and handle["bytes"] == real
    # compatibilidade: transporte antigo, sem `bytes`, ainda rende o chute de 1 KiB/token
    old = ParkStateTransport(_Ops({"tokens": 8192}))
    _h, nbytes_old, _dt = await old.save_v4("amd-block-35b", 0, "s0")
    assert nbytes_old == 8192 * 1024


# ---------------------------------------------------------------------------
# 2. /slots do pool com `resident`
# ---------------------------------------------------------------------------

class _V4Engine(FakeEngine):
    async def capability(self, request):
        return web.json_response({
            "capability": "op_id-terminal-v1",
            "engine_epoch": self.engine_epoch,
            "engine_id": self.engine_id,
            "owner": "pool-proxy",
            "next_seq": self.last_acked + 1,
            "state_contract": dict(V4),
        })


def _config(tmp_path, url, engine, *, virtual, np: int = 3):
    shared = tmp_path / "slots"
    shared.mkdir(exist_ok=True)
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"gguf-t2311")
    sched = {"enabled": True, "checkpoint_on_turn": False, "rx_thermal_gate": False,
             "migration_saturation_wait_s": 0.1}
    if virtual is not None:
        sched["virtual_slots"] = virtual
    return cfgmod.from_dict({
        "models": ["pool", "35b"],
        "backends": [{
            "name": "amd-block-35b", "url": url, "np": np, "ctx_max": 262144,
            "models": ["pool", "qwen3.6-35b-mhip"], "engine_id": engine.engine_id,
            "engine_owner": "pool-proxy",
            "handoff_model_path": str(gguf), "handoff_gguf_path": str(gguf),
            "handoff_preset": {"cache-type-k": "q8_0", "cache-type-v": "q8_0"},
            "slotops_ledger_dir": str(tmp_path / "ledger"),
            "prefill_tps": 1350, "decode_tps": 150,
        }],
        "settings": {
            "health_interval_s": 3600.0,
            "handoff_source_dir": str(shared),
            "handoff_target_dir": str(shared),
            "units": {
                "enabled": True, "default_mode": "S-MIX",
                "units": {"u-hip-35b": {"arch": "hip", "vram_gib": 19.2}},
                "products": {"35b": {"ctx_min": 262144, "prefer": ["u-hip-35b"]}},
                "modes": {"S-MIX": {"placements": [{
                    "product": "35b", "backend": "amd-block-35b",
                    "units": ["u-hip-35b"], "model": "qwen3.6-35b-mhip",
                    "ctx": 262144,
                }]}},
                "scheduler": sched,
            },
        },
    })


async def _start(tmp_path, *, virtual, np: int = 3):
    from bench.clock import VirtualClock
    clock = VirtualClock()
    slot_dir = tmp_path / "amd"
    slot_dir.mkdir(exist_ok=True)
    engine = _V4Engine("amd-block-35b", slot_dir, PROFILE_35B_MHIP, clock=clock, np=np)
    engine.snapshot_bytes = True
    await engine.start()
    cfg = _config(tmp_path, engine.url, engine, virtual=virtual, np=np)
    app = App(cfg, clock=clock)
    runner = web.AppRunner(app.build(), handler_cancellation=True)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
    return app, runner, url, engine, clock


def _prompt(tag: str, tokens: int) -> list[dict]:
    body = (tag + "-") * ((tokens * 4) // (len(tag) + 1) + 1)
    return [{"role": "user", "content": body[: tokens * 4]}]


async def _chat(client, url, tag, tokens, max_tokens=8):
    payload = {"model": "35b", "messages": _prompt(tag, tokens),
               "max_tokens": max_tokens, "cache_prompt": True}
    async with client.post(url + "/v1/chat/completions", json=payload) as resp:
        return resp.status, await resp.text()


async def _slots(client, url) -> dict:
    async with client.get(url + "/slots") as resp:
        assert resp.status == 200, await resp.text()
        return await resp.json()


@pytest.mark.asyncio
async def test_slots_flag_desligada_marca_vram_e_absent(tmp_path):
    """Sem a flag, a sessao despejada por reaproveitamento de slot fica `absent` (KV perdido)."""
    app, runner, url, engine, clock = await _start(tmp_path, virtual=None)
    try:
        async with aiohttp.ClientSession() as client:
            for i in range(6):
                status, text = await _chat(client, url, f"s{i}", 8192)
                assert status == 200, text
            body = await _slots(client, url)
            assert body["enabled"] is False
            assert body["counts"] == {"vram": 3, "host": 0, "absent": 3}
            by_id = {row["session_id"]: row for row in body["sessions"]}
            assert len(by_id) == 6
            vram = [r for r in body["sessions"] if r["resident"] == "vram"]
            assert {r["slot"] for r in vram} == {0, 1, 2}
            assert all(r["backend"] == "amd-block-35b" for r in vram)
            assert all(r["tokens"] > 0 for r in vram)
            assert all(r["bytes"] == 0 for r in vram)     # em VRAM nao ha arquivo
            # flag OFF: o pool perdeu o KV das despejadas (nada no cofre)
            assert body["host_bytes"] == 0
            # a visao das placas continua publica e completa
            board = body["backends"]["amd-block-35b"]
            assert board["slots_total"] == 3
            assert sorted(board["slots"]) == ["0", "1", "2"]
    finally:
        await runner.cleanup()
        await engine.stop()


@pytest.mark.asyncio
async def test_slots_flag_ligada_marca_host_com_bytes_reais(tmp_path):
    """Com o G4b ligado a despejada esta em `host`, com o tamanho medido do snapshot v4."""
    app, runner, url, engine, clock = await _start(
        tmp_path, virtual={"enabled": True, "restore_mbps": 27.0, "profile": "mi50"})
    try:
        async with aiohttp.ClientSession() as client:
            for i in range(6):
                status, text = await _chat(client, url, f"s{i}", 8192)
                assert status == 200, text
            body = await _slots(client, url)
            assert body["enabled"] is True
            assert body["counts"] == {"vram": 3, "host": 3, "absent": 0}
            host = [r for r in body["sessions"] if r["resident"] == "host"]
            expect = 8192 * KV_BYTES_PER_TOKEN_35B
            assert all(r["bytes"] == pytest.approx(expect, rel=0.02) for r in host)
            assert all(r["slot"] is None for r in host)
            assert body["host_bytes"] == pytest.approx(3 * expect, rel=0.02)
            assert all(r["resident"] == "vram" for r in body["sessions"]
                       if r["session_id"] in {x["session_id"] for x in body["sessions"]
                                              if x["resident"] == "vram"})
    finally:
        await runner.cleanup()
        await engine.stop()


@pytest.mark.asyncio
async def test_slots_e_leitura_pura_e_idempotente(tmp_path):
    """Ler `/slots` nao faz save/restore nem muda a tabela de posse."""
    app, runner, url, engine, clock = await _start(
        tmp_path, virtual={"enabled": True, "restore_mbps": 27.0, "profile": "mi50"})
    try:
        async with aiohttp.ClientSession() as client:
            for i in range(5):
                status, text = await _chat(client, url, f"s{i}", 4096)
                assert status == 200, text
            saves, restores = dict(engine.saves), dict(engine.restores)
            first = await _slots(client, url)
            second = await _slots(client, url)
            assert first["sessions"] == second["sessions"]
            assert first["counts"] == second["counts"]
            assert engine.saves == saves and engine.restores == restores
            # `counts` sempre fecha com a lista de sessoes
            assert sum(first["counts"].values()) == len(first["sessions"])
    finally:
        await runner.cleanup()
        await engine.stop()
