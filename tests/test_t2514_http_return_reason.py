"""F-243/t2514 — o MOTIVO da volta do setup visto por **HTTP** (nao so' na politica).

A t2487 provou a histerese no `GlobalScheduler` + duplos (relogio falso, sem HTTP). O
incidente de 29/11 so' foi diagnosticavel pelo journal: o cliente nao tinha como saber por
que o parque voltou e o `/stats` so' mostrava a ultima troca (sem o motivo por perfil).
Este arquivo fecha o caminho HTTP com o `App` real (servidor aiohttp de verdade), o worker
de verdade (o laco do scheduler, `sleep` no relogio virtual) e engines falsas:

1. um pedido de `inkling` (perfil `hold: false`) leva **503 + Retry-After** e a demanda
   dispara a troca em segundo plano (`on-demand`);
2. a troca concluida aparece no `/stats` (`scheduler.setup`, `last_switch.reason` e o
   `on_demand.profiles[].last_decision`) e no `/metrics` (`pool_setup_switches_total`);
3. um pedido de `35b` (produto que o setup novo nao serve) **espera na fila** e, quando a politica
   volta, o motivo `on-demand-back` sai no `/stats` **por perfil** — o que faltava para
   diagnosticar a volta sem abrir o journal — junto do custo medido da troca
   (`pool_setup_switch_seconds*`, F-240);
4. o pedido que esperava e' servido depois da volta (200): o 503 de (1) era so' da entrada.
"""
from __future__ import annotations

import json
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web

from bench.clock import VirtualClock
from bench.cost import CostModel
from bench.engine import FakeEngine
from pool_proxy import config as cfgmod
from pool_proxy.app import App
from pool_proxy.virtual_slots import KV_BYTES_PER_TOKEN_27B, KV_BYTES_PER_TOKEN_35B

#: Tempos do perfil neste teste (segundos de relogio VIRTUAL, que o laco avanca sozinho):
#: tudo em 1 s para a cena caber em poucos ticks; `idle_s` alto para a volta so' poder vir
#: do motivo que estamos provando (`on-demand-back`), nunca da ociosidade.
HYST = 1.0


def _profile(**over) -> dict:
    prof = {"product": "inkling", "setup": "S-INK", "back_setup": "S-MIX",
            "hold": False, "retry_after_s": 5, "demand_ttl_s": 1, "wait_s": 600,
            "dwell_s": 0, "defer_max_s": HYST, "min_dwell_s": HYST, "idle_s": 3600,
            "back_demand_persist_s": HYST, "back_min_idle_s": HYST,
            "min_switch_interval_s": HYST}
    prof.update(over)
    return prof


def _config(shared: Path, urls: dict[str, str], gguf: Path, **over) -> cfgmod.Config:
    prof = _profile(**over)
    return cfgmod.from_dict({
        "models": ["pool", "qwen3.6-35b", "inkling-2-mini"],
        "backends": [
            {"name": "amd-block-35b", "url": urls["amd-block-35b"], "np": 2,
             "ctx_max": 262144, "models": ["pool", "qwen3.6-35b"],
             "engine_id": "e-amd-35", "engine_owner": "pool-proxy",
             "handoff_model_path": str(gguf), "handoff_gguf_path": str(gguf),
             "slotops_ledger_dir": str(shared.parent / "ledger"),
             "prefill_tps": 1270, "decode_tps": 108},
            {"name": "rtx3090-inkling", "url": urls["rtx3090-inkling"], "np": 2,
             "ctx_max": 131072, "models": ["pool", "inkling-2-mini"],
             "engine_id": "e-3090-ink", "engine_owner": "pool-proxy",
             "handoff_model_path": str(gguf), "handoff_gguf_path": str(gguf),
             "slotops_ledger_dir": str(shared.parent / "ledger"),
             "prefill_tps": 900, "decode_tps": 44},
        ],
        "settings": {
            "health_interval_s": 3600.0,
            "handoff_source_dir": str(shared),
            "handoff_target_dir": str(shared),
            "units": {
                "enabled": True,
                "default_mode": "S-MIX",
                "units": {
                    "u-hip-35b": {"arch": "hip", "vram_gib": 19.2},
                    "u-3090": {"arch": "cuda", "vram_gib": 23.5},
                },
                "products": {
                    "35b": {"ctx_min": 262144, "prefer": ["u-hip-35b"],
                            "models": ["pool", "qwen3.6-35b"]},
                    "inkling": {"ctx_min": 131072, "prefer": ["u-3090"],
                                "models": ["pool", "inkling-2-mini"]},
                },
                "modes": {
                    # o setup de PRODUCAO: o 35B no par AMD, sem Inkling
                    "S-MIX": {"block": True, "placements": [
                        {"product": "35b", "backend": "amd-block-35b",
                         "units": ["u-hip-35b"], "model": "qwen3.6-35b", "ctx": 262144},
                    ]},
                    # o setup sob demanda: o Inkling ocupa a 3090; o 35B NAO existe aqui
                    "S-INK": {"block": True, "placements": [
                        {"product": "inkling", "backend": "rtx3090-inkling",
                         "units": ["u-3090"], "model": "inkling-2-mini", "ctx": 131072},
                    ]},
                },
                "scheduler": {"enabled": True, "checkpoint_on_turn": False,
                              "migration_saturation_wait_s": 0.1},
                "on_demand": {"enabled": True, "profiles": [prof]},
                "drain_timeout_s": 5.0,
                "eval_interval_s": 3600.0,
            },
        },
    })


async def _start(tmp_path: Path, **over):
    clock = VirtualClock()
    shared = tmp_path / "slots"
    shared.mkdir(exist_ok=True)
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"gguf-t2514")
    engines = {}
    for name, per in (("amd-block-35b", KV_BYTES_PER_TOKEN_35B),
                      ("rtx3090-inkling", KV_BYTES_PER_TOKEN_27B)):
        directory = tmp_path / name
        directory.mkdir(exist_ok=True)
        engine = FakeEngine(name, directory, CostModel(kv_bytes_per_token=per),
                            clock=clock, np=2)
        engine.snapshot_bytes = True
        await engine.start()
        engines[name] = engine
    urls = {name: engine.url for name, engine in engines.items()}
    app = App(_config(shared, urls, gguf, **over), clock=clock)
    runner = web.AppRunner(app.build(), handler_cancellation=True)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
    return app, runner, url, engines, clock


def _prompt(tag: str, tokens: int) -> str:
    """Prompt deterministico de ~`tokens` tokens (o tokenizador falso conta por palavra)."""
    return f"{tag} " + " ".join(f"w{i}" for i in range(max(1, tokens - 1)))


async def _chat(client, url: str, model: str, tag: str, tokens: int = 64, **extra):
    payload = {"model": model, "messages": [{"role": "user", "content": _prompt(tag, tokens)}],
               "max_tokens": 8, "cache_prompt": True, **extra}
    async with client.post(url + "/v1/chat/completions", json=payload) as resp:
        return resp.status, dict(resp.headers), await resp.text()


async def _stats(client, url: str) -> dict:
    async with client.get(url + "/stats") as resp:
        assert resp.status == 200, await resp.text()
        return json.loads(await resp.text())


async def _metrics(client, url: str) -> str:
    async with client.get(url + "/metrics") as resp:
        assert resp.status == 200
        return await resp.text()


def _prof(stats: dict) -> dict:
    """Perfil do `/stats` (a forma plana e' de um perfil so'; a lista e' de dois ou mais)."""
    on_demand = stats["scheduler"]["on_demand"]
    return on_demand["profiles"][0] if "profiles" in on_demand else on_demand


async def _wait_setup(client, url: str, want: str, *, timeout_s: float = 10.0) -> dict:
    """Espera o setup ativo chegar em `want` (o worker decide; nada e' forcado aqui)."""
    import asyncio
    import time

    deadline = time.monotonic() + timeout_s
    while True:
        stats = await _stats(client, url)
        if stats["scheduler"]["setup"] == want and stats["scheduler"]["switching"] is None:
            return stats
        if time.monotonic() > deadline:
            raise AssertionError(
                f"setup nao chegou em {want}: {stats['scheduler']['setup']} "
                f"(switching={stats['scheduler']['switching']}, "
                f"last={stats['scheduler']['last_switch']})")
        await asyncio.sleep(0.02)


@pytest.mark.asyncio
async def test_motivo_da_volta_aparece_no_http(tmp_path):
    app, runner, url, engines, clock = await _start(tmp_path)
    try:
        async with aiohttp.ClientSession() as client:
            # 1. producao: o 35B e' servido no S-MIX
            status, _h, text = await _chat(client, url, "qwen3.6-35b", "s35", 64)
            assert status == 200, text
            assert (await _stats(client, url))["scheduler"]["setup"] == "S-MIX"

            # 2. o Inkling nao existe no setup ativo: 503 com o Retry-After do perfil e a
            #    demanda registrada (hold: false — o cliente NAO fica na fila).
            status, headers, text = await _chat(client, url, "inkling-2-mini", "sink", 64)
            assert status == 503, text
            assert headers.get("Retry-After") == "5"
            assert "setup sob demanda" in text

            # 3. o WORKER (laco do scheduler no relogio virtual) faz a ida; o motivo e' o
            #    que a politica decidiu, visivel no /stats e no /metrics.
            stats = await _wait_setup(client, url, "S-INK")
            assert stats["scheduler"]["last_switch"]["reason"] == "on-demand"
            assert stats["scheduler"]["last_switch"]["ok"] is True
            assert stats["scheduler"]["last_switch"]["seconds"] >= 0
            prof = _prof(stats)
            assert prof["last_decision"]["reason"] == "on-demand"
            assert prof["last_decision"]["outcome"] == "ok"

            # 4. um pedido de 35B no S-INK ESPERA (produto do setup de volta): e' a demanda
            #    que arma a volta. Nada de 503 para ele.
            task = __import__("asyncio").ensure_future(
                _chat(client, url, "qwen3.6-35b", "volta", 64))
            await __import__("asyncio").sleep(0.05)
            assert not task.done(), "o pedido do produto de volta nao podia levar 503"

            # 5. a politica VOLTA (`on-demand-back`) e o motivo fica visivel por HTTP.
            stats = await _wait_setup(client, url, "S-MIX")
            prof = _prof(stats)
            assert prof["last_decision"]["reason"] == "on-demand-back"
            assert prof["last_decision"]["outcome"] == "ok"
            assert prof["last_decision"]["setup"] == "S-MIX"
            assert prof["last_decision"]["age_s"] >= 0
            assert stats["scheduler"]["last_switch"]["reason"] == "on-demand-back"
            assert stats["scheduler"]["last_switch"]["ok"] is True
            assert stats["scheduler"]["last_switch"]["seconds"] >= 0

            # o pedido que esperava e' servido depois da volta (o 503 de (2) era da entrada)
            status, _h, text = await task
            assert status == 200, text

            metrics = await _metrics(client, url)
            assert ('pool_setup_switches_total{from="S-MIX",to="S-INK",reason="on-demand"} 1'
                    in metrics)
            assert ('pool_setup_switches_total{from="S-INK",to="S-MIX",'
                    'reason="on-demand-back"} 1' in metrics)
            # F-240: o custo medido da troca, por sentido
            assert "# TYPE pool_setup_switch_seconds histogram" in metrics
            assert ('pool_setup_switch_seconds_count{from="S-INK",to="S-MIX",'
                    'result="ok"} 1' in metrics)
            assert ('pool_setup_switch_seconds_count{from="S-MIX",to="S-INK",'
                    'result="ok"} 1' in metrics)
            assert 'pool_setup_switch_seconds_sum{from="S-INK",to="S-MIX",result="ok"}' in metrics
    finally:
        await runner.cleanup()
        for engine in engines.values():
            await engine.stop()
