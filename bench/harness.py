"""Bancada: monta o `App` real contra engines falsas, com relógio virtual (TESTES §4).

Uso típico num cenário:

    rig = await make_rig(tmp_path, [
        {"name": "3090", "np": 1, "profile": PROFILE_3090_27B},
        {"name": "mi50", "np": 1, "profile": PROFILE_MI50_27B},
    ])
    status, headers, text = await rig.chat([{"role": "user", "content": "oi"}])
    await rig.stop()

O `App` é o de produção (`pool_proxy.app.App`), servido por `web.AppRunner` num porto
livre em 127.0.0.1 (transporte real; latência nenhuma). `rig.clock` é o
`VirtualClock` injetado no `App` e nas engines: `Sleep` vira avanço de instante
lógico, não espera de parede.

README do bench: `bench/README.md` (como escrever um cenário).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import aiohttp
from aiohttp import web

from pool_proxy.app import App
from pool_proxy.config import from_dict

from .clock import VirtualClock
from .cost import PROFILE_3090_27B
from .engine import FakeEngine

DEFAULT_SETTINGS = {
    "health_interval_s": 3600.0,   # sem loop de health real nos cenários
    "queue_timeout_s": 5.0,
    "dirty_wait_s": 0.05,
    "dirty_poll_s": 0.005,
    "probe_enabled": False,
}


def isolate_env(root: Path) -> None:
    """Estado e request-log dentro do tmp do teste (nunca o caminho de produção)."""
    os.environ.setdefault("POOL_REQUEST_LOG", str(root / "request-log.jsonl"))
    os.environ.setdefault("POOL_PROXY_STATE_DIR", str(root / "state"))


@dataclass
class Rig:
    app: App
    engines: dict[str, FakeEngine]
    clock: VirtualClock
    url: str
    http: aiohttp.ClientSession
    runner: web.AppRunner
    tmp: Path
    calls: list[dict] = field(default_factory=list)

    async def request(self, path: str, body: dict | None = None, **kw):
        async with self.http.post(self.url + path, json=body, **kw) as resp:
            text = await resp.text()
            self.calls.append({"path": path, "status": resp.status,
                               "backend": resp.headers.get("X-Pool-Backend"),
                               "reason": resp.headers.get("X-Pool-Reason")})
            return resp.status, dict(resp.headers), text

    async def chat(self, messages, **body):
        payload = {"model": "pool", "messages": messages, **body}
        return await self.request("/v1/chat/completions", payload)

    async def metrics(self) -> str:
        async with self.http.get(self.url + "/metrics") as resp:
            return await resp.text()

    async def stop(self) -> None:
        await self.http.close()
        await self.runner.cleanup()
        for engine in self.engines.values():
            await engine.stop()


async def make_rig(tmp_path, specs, *, settings: dict | None = None, clock: VirtualClock | None = None,
                   latency: bool = True, models: list[str] | None = None) -> Rig:
    """Sobe `len(specs)` engines falsas + o App real.

    Cada spec: `{name, np?, profile?, gguf?, latency?}` + qualquer campo de backend da
    config (`prefill_tps`, `decode_tps`, `handoff_model_path`, `handoff_state_format`,
    `router`, ...). Os diretórios de snapshot/ledger são criados sob `tmp_path`.
    """
    tmp_path = Path(tmp_path)
    isolate_env(tmp_path)
    clock = clock or VirtualClock()
    settings = {**DEFAULT_SETTINGS, **(settings or {})}
    engines: dict[str, FakeEngine] = {}
    backends = []
    for spec in specs:
        spec = dict(spec)
        name = spec.pop("name")
        np = int(spec.pop("np", 1))
        profile = spec.pop("profile", PROFILE_3090_27B)
        gguf = spec.pop("gguf", None)
        engine_latency = spec.pop("latency", latency)
        snapshot_bytes = bool(spec.pop("snapshot_bytes", False))
        chat_tokens = spec.pop("chat_tokens", "messages")
        exp24 = bool(spec.pop("exp24", False))
        # t2409: falha injetada antes da subida do App (ex. `fail="slots"` = engine subindo
        # com o pool e `/slots` ainda mudo durante o reconcile do boot).
        fail = spec.pop("fail", "")
        slot_dir = tmp_path / name
        slot_dir.mkdir(parents=True, exist_ok=True)
        engine = FakeEngine(name, slot_dir, profile, clock=clock, np=np, gguf=gguf,
                            latency=engine_latency)
        engine.snapshot_bytes = snapshot_bytes
        engine.chat_tokens = chat_tokens
        engine.exp24 = exp24
        engine.fail = fail
        await engine.start()
        engines[name] = engine
        backend = {"name": name, "url": engine.url, "np": np,
                   "prefill_tps": profile.prefill_tps, "decode_tps": profile.decode_tps,
                   "engine_id": engine.engine_id, "engine_owner": "pool-proxy",
                   "slotops_ledger_dir": str(tmp_path / f"ledger-{name}"), **spec}
        Path(backend["slotops_ledger_dir"]).mkdir(parents=True, exist_ok=True)
        backends.append(backend)
    settings.setdefault("handoff_source_dir", str(tmp_path / specs[0]["name"]))
    settings.setdefault("handoff_target_dir", str(tmp_path / specs[-1]["name"]))
    cfg = from_dict({"backends": backends, "settings": settings,
                     "models": models or ["pool"]})
    app = App(cfg, clock=clock)
    runner = web.AppRunner(app.build(), handler_cancellation=True)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
    rig = Rig(app=app, engines=engines, clock=clock, url=url,
              http=aiohttp.ClientSession(), runner=runner, tmp=tmp_path)
    return rig
