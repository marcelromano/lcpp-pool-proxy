"""Support helpers for test_postsave_turn (server fixture + paused transport)."""
from __future__ import annotations

import asyncio

from aiohttp import web

from conftest import Fake, be, make_cfg
from pool_proxy.app import App
from pool_proxy.units import EndpointFacts

V4 = {
    "contract": "mainline-v1.0.0+fork-cd18e6ef5",
    "family": "mainline-v1.0.0+fork",
    "kv_layout": "upstream-v1.0.0-rotation",
    "state_version": 4,
    "read_versions": [4],
    "write_versions": [4],
}


class PausedTransport:
    def __init__(self):
        self.started = asyncio.Event()
        self.gate = asyncio.Event()
        self.calls = 0
        self.cancelled = 0
        self.finished = 0
        self.fail = False

    def facts(self):
        return EndpointFacts(
            model_path="/models/x.gguf",
            gguf_sha256="a" * 64,
            state_contract=dict(V4),
            ctx_slot=131072,
            np=1,
            cache_type_k="q8_0",
            cache_type_v="q4_0",
        )

    async def endpoint_facts(self, backend, model=""):
        return self.facts()

    async def save_v4(self, backend, slot, session_id, model=""):
        self.calls += 1
        self.started.set()
        try:
            await self.gate.wait()
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        if self.fail:
            raise RuntimeError("checkpoint failed")
        self.finished += 1
        return {"session_id": session_id, "origin": backend, "slot": slot}, 4096, 0.2

    async def restore_v4(self, *args, **kwargs):
        return False, 0.0

    async def erase_slot(self, *args, **kwargs):
        pass


async def start_app(tmp_path):
    fake = Fake("a", chunks=2, delay=0.01)
    await fake.start()
    backends = [be(fake, np=1, ctx_max=131072, kv_unified_ctx=131072)]
    backends[0].setdefault("slotops_ledger_dir", str(tmp_path / "slotops"))
    units = {
        "enabled": True,
        "default_mode": "S-AG",
        "units": {"u-a": {"arch": "cuda", "vram_gib": 23.5}},
        "products": {"27b": {"ctx_min": 131072, "prefer": ["u-a"]}},
        "modes": {"S-AG": {"placements": [
            {"product": "27b", "backend": "a", "units": ["u-a"], "model": "m-27b", "ctx": 131072},
        ]}},
        "scheduler": {"enabled": True, "checkpoint_on_turn": True, "interactive_timeout_s": 5.0},
        "eval_interval_s": 3600.0,
        "mode_min_s": 0.0,
        "drain_timeout_s": 5.0,
    }
    app = App(make_cfg(backends, units=units))
    transport = PausedTransport()
    app.scheduler.transport = transport
    runner = web.AppRunner(app.build(), handler_cancellation=True)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
    return app, runner, url, fake, transport
