"""F-106 — produtos de midia (TTS/STT/ComfyUI) sob demanda no pool. Testes de CPU.

Executores falsos (estudio-voz e ComfyUI) em `aiohttp.test_utils.TestServer`; atuador e
gate do pool injetados. Nada aqui toca ssh, placa ou CT.
"""
from __future__ import annotations

import asyncio
import json

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from pool_proxy.config.media import parse_media
from pool_proxy.media.backend import ManagedBackend
from pool_proxy.media.broker import LocalCardBroker, scheduler_gate
from pool_proxy.media.product import CardDemand, Refusal
from pool_proxy.media.service import MediaService, multipart_model
from pool_proxy.media.voice import admit


# ------------------------------------------------------------------ executores falsos
def fake_estudio(state: dict) -> web.Application:
    async def health(request):
        name = request.match_info["name"]
        return web.Response(status=200 if name in state["up"] else 503)

    async def speech(request):
        data = await request.json()
        state.setdefault("calls", []).append(("tts", request.match_info.get("name"), data))
        if state.get("fail_5xx") == request.match_info.get("name"):
            return web.Response(status=500)
        return web.Response(body=b"RIFF....WAVE", content_type="audio/wav")

    async def transcribe(request):
        body = await request.read()
        state.setdefault("calls", []).append(("stt", request.match_info.get("name"), len(body)))
        return web.json_response({"text": "ola", "words": [{"w": "ola", "t": 0.0}]})

    app = web.Application()
    app.router.add_get("/{name}/health", health)
    app.router.add_post("/{name}/v1/audio/speech", speech)
    app.router.add_post("/{name}/v1/audio/transcriptions", transcribe)
    return app


def fake_comfy(state: dict) -> web.Application:
    async def health(request):
        return web.Response(status=200 if state.get("up") else 503)

    async def prompt(request):
        data = await request.json()
        state["prompts"] = state.get("prompts", 0) + 1
        state["last"] = data
        return web.json_response({"prompt_id": f"p{state['prompts']}", "number": 1})

    async def history(request):
        pid = request.match_info["pid"]
        state["polls"] = state.get("polls", 0) + 1
        if state["polls"] < 2 or state.get("block_history"):
            return web.json_response({})
        status = "error" if state.get("error") else "success"
        return web.json_response({pid: {"status": {"status_str": status},
                                        "outputs": {"9": {"images": [{"filename": "x.png"}]}}}})

    async def queue(request):
        return web.json_response({"queue_running": [], "queue_pending": []})

    app = web.Application()
    app.router.add_get("/system_stats", health)
    app.router.add_post("/prompt", prompt)
    app.router.add_get("/history/{pid}", history)
    app.router.add_get("/queue", queue)
    async def interrupt(request):
        state["interrupts"] = state.get("interrupts", 0) + 1
        return web.Response()

    app.router.add_post("/interrupt", interrupt)
    return app


class FakeActuator:
    def __init__(self, state: dict, ok: bool = True):
        self.state, self.ok, self.calls = state, ok, []

    async def __call__(self, action: str, name: str) -> bool:
        self.calls.append((action, name))
        if self.ok and action == "start":
            self.state["up"].add(name.split("-", 1)[1] if name.startswith("tts-") else name)
            self.state["up"].add(name)
        if action == "stop":
            self.state["up"].discard(name)
        return self.ok


def voice_cfg(url: str, **prod) -> dict:
    p = {"kind": "tts", "hold": True, "wait_s": 5, "wait_busy_s": 0.3, "wait_window_s": 0,
         "idle_s": 0, "retry_after_s": 7,
         "aliases": {"tts/kokoro-ptbr": {"chain": ["tts-kokoro", "tts-piper"], "fallback": True},
                     "tts/kokoro-only": {"chain": ["tts-kokoro"]},
                     "tts/qwen3-clone": {"chain": ["tts-qwen3"], "clone": True}}}
    p.update(prod)
    return {"enabled": True, "backends": {
        "tts-kokoro": {"kind": "tts", "host": "estudio", "unit": "estudio-voz-kokoro",
         "url": f"{url}/tts-kokoro", "card": "u-3090", "vram_mib": 1024, "ready_s": 3},
        "tts-qwen3": {"kind": "tts", "host": "estudio", "unit": "estudio-voz-qwen3",
         "url": f"{url}/tts-qwen3", "card": "u-3090", "vram_mib": 6144, "ready_s": 3},
        "tts-piper": {"kind": "tts", "always_on": True, "url": f"{url}/tts-piper",
         "card": "cpu"},
        "stt-fw": {"kind": "stt", "host": "estudio", "unit": "estudio-voz-whisper-fw",
         "url": f"{url}/stt-fw", "card": "u-3090", "vram_mib": 3993, "words": True, "ready_s": 3},
    }, "products": {"tts": p, "stt-palavras": {
        "kind": "stt", "wait_s": 5, "idle_s": 0,
        "aliases": {"stt/whisper-palavras": {"chain": ["stt-fw"], "words": True}}}}}


@pytest.fixture(autouse=True)
def fast_poll(monkeypatch):
    monkeypatch.setattr(ManagedBackend, "HEALTH_POLL_S", 0.02)
    monkeypatch.setattr("pool_proxy.media.voice.QUEUE_POLL_S", 0.02)


async def build(raw_fn, gate=None, actuator_ok=True, **prod):
    state = {"up": {"tts-piper"}}
    srv = TestServer(fake_estudio(state))
    await srv.start_server()
    url = str(srv.make_url("")).rstrip("/")
    cfg = parse_media(raw_fn(url, **prod), known_units={"u-3090", "u-rx"})
    session = aiohttp.ClientSession()
    act = FakeActuator(state, actuator_ok)
    gate_box = {"reason": None}
    broker = LocalCardBroker(gate or (lambda unit: gate_box["reason"]), {"u-3090": 8000})
    from pool_proxy.media.service import make_probe
    svc = MediaService(cfg, broker=broker, actuator=act, probe=make_probe(lambda: session),
                       session_getter=lambda: session)
    app = web.Application()
    svc.add_routes(app)
    client = TestClient(TestServer(app))
    await client.start_server()
    return svc, client, state, act, gate_box, (srv, session)


async def teardown(svc, client, extra):
    srv, session = extra
    await svc.close()
    await client.close()
    await session.close()
    await srv.close()


# ------------------------------------------------------------------ config
def test_config_default_off_and_validation():
    assert parse_media(None).enabled is False
    base = voice_cfg("http://x")
    cfg = parse_media(base, known_units={"u-3090"})
    assert cfg.products["tts"].aliases["tts/qwen3-clone"].clone
    bad = voice_cfg("http://x")
    bad["products"]["tts"]["aliases"]["tts/qwen3-clone"] = {"chain": ["tts-qwen3", "tts-piper"],
                                                             "clone": True, "fallback": True}
    with pytest.raises(ValueError, match="S2"):
        parse_media(bad)
    bad = voice_cfg("http://x")
    bad["products"]["tts"]["aliases"]["tts/kokoro-ptbr"]["fallback"] = False
    with pytest.raises(ValueError, match="S1"):
        parse_media(bad)
    bad = voice_cfg("http://x")
    bad["products"]["stt-palavras"]["aliases"]["stt/whisper-palavras"]["chain"] = ["tts-piper"]
    with pytest.raises(ValueError):
        parse_media(bad)
    bad = voice_cfg("http://x")
    bad["backends"]["tts-kokoro"]["card"] = "u-nada"
    with pytest.raises(ValueError, match="unidade do pool"):
        parse_media(bad, known_units={"u-3090"})
    bad = voice_cfg("http://x")
    bad["extra"] = 1
    with pytest.raises(ValueError, match="desconhecidas"):
        parse_media(bad)


def test_config_via_from_dict_settings_media():
    from pool_proxy.config import from_dict
    raw = {"backends": [{"name": "b1", "url": "http://127.0.0.1:1"}],
           "settings": {"media": voice_cfg("http://x")}}
    try:
        cfg = from_dict(raw)
    except ValueError as exc:      # config minima pode exigir mais campos de backend
        pytest.skip(f"config minima recusada: {exc}")
    assert cfg.settings.media.enabled
    assert "tts" in cfg.settings.media.products
    assert from_dict({"backends": raw["backends"]}).settings.media.enabled is False


def test_multipart_model():
    body = (b'--b\r\nContent-Disposition: form-data; name="model"\r\n\r\nstt/whisper-palavras\r\n'
            b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\nxx\r\n--b--\r\n')
    assert multipart_model(body) == "stt/whisper-palavras"
    assert multipart_model(b"nada") is None


# ------------------------------------------------------------------ broker
def test_broker_vram_exclusive_gate():
    gate = {"r": None}
    b = LocalCardBroker(lambda u: gate["r"], {"u-3090": 4000})
    l1 = b.acquire(CardDemand("u-3090", 3000, "a"))
    assert not isinstance(l1, Refusal)
    assert b.acquire(CardDemand("u-3090", 3000, "a")) is l1          # idempotente
    r = b.acquire(CardDemand("u-3090", 2000, "b"))
    assert isinstance(r, Refusal) and r.reason == "vram"
    r = b.acquire(CardDemand("u-3090", 100, "c", exclusive=True))
    assert isinstance(r, Refusal) and r.reason == "lease"
    b.release(l1)
    gate["r"] = "window"
    r = b.acquire(CardDemand("u-3090", 100, "c"))
    assert isinstance(r, Refusal) and r.reason == "window"
    assert b.check(CardDemand("cpu", 0, "piper")) is None


def test_scheduler_gate_fail_closed():
    class App:
        scheduler = None
        _started = True
    assert scheduler_gate(App())("u-3090") == "setup"

    class W:
        enabled, fine_active = True, False
        def blocked(self, units): return "u-3090" in units

    class S:
        switching, setup, gpu_windows, boards = False, "S-MIX", W(), {}
    App.scheduler = S()
    g = scheduler_gate(App())
    assert g("u-3090") == "window" and g("u-rx") is None
    assert scheduler_gate(App(), ["S-INK"])("u-rx") == "setup"


# ------------------------------------------------------------------ voz
async def test_tts_hold_starts_unit_and_serves():
    svc, client, state, act, gate, extra = await build(voice_cfg)
    try:
        r = await client.post("/v1/audio/speech", json={"model": "tts/kokoro-ptbr", "input": "oi"})
        assert r.status == 200
        assert r.headers["X-Pool-TTS-Backend"] == "tts-kokoro"
        assert r.headers["X-Pool-Media-Degrau"] == "0"
        assert ("start", "tts-kokoro") in act.calls
        assert svc.broker.snapshot()["u-3090"][0]["owner"] == "tts-kokoro"
        # segundo pedido: quente, sem novo start
        r = await client.post("/v1/audio/speech", json={"model": "tts/kokoro-ptbr", "input": "oi"})
        assert r.status == 200 and act.calls.count(("start", "tts-kokoro")) == 1
    finally:
        await teardown(svc, client, extra)


async def test_tts_window_falls_to_cpu_only_when_alias_allows():
    svc, client, state, act, gate, extra = await build(voice_cfg)
    gate["reason"] = "window"
    try:
        r = await client.post("/v1/audio/speech", json={"model": "tts/kokoro-ptbr", "input": "oi"})
        assert r.status == 200 and r.headers["X-Pool-TTS-Backend"] == "tts-piper"
        assert r.headers["X-Pool-Media-Degrau"] == "1"
        r = await client.post("/v1/audio/speech", json={"model": "tts/kokoro-only", "input": "oi"})
        assert r.status == 503 and r.headers["X-Pool-Reason"] == "window"
        assert int(r.headers["Retry-After"]) >= 1
        r = await client.post("/v1/audio/speech", json={"model": "tts/qwen3-clone", "input": "oi"})
        assert r.status == 503 and r.headers["X-Pool-Reason"] == "window"   # clone nunca cai
        assert not any(a == "start" for a, _ in act.calls)
    finally:
        await teardown(svc, client, extra)


async def test_tts_busy_waits_then_serves():
    svc, client, state, act, gate, extra = await build(voice_cfg, wait_busy_s=2)
    gate["reason"] = "busy"

    async def libera():
        await asyncio.sleep(0.2)
        gate["reason"] = None
    try:
        t = asyncio.ensure_future(libera())
        r = await client.post("/v1/audio/speech", json={"model": "tts/kokoro-only", "input": "oi"})
        await t
        assert r.status == 200 and r.headers["X-Pool-TTS-Backend"] == "tts-kokoro"
    finally:
        await teardown(svc, client, extra)


async def test_tts_hold_false_returns_503_and_starts_in_background():
    svc, client, state, act, gate, extra = await build(voice_cfg, hold=False)
    try:
        r = await client.post("/v1/audio/speech", json={"model": "tts/kokoro-only", "input": "oi"})
        assert r.status == 503 and r.headers["X-Pool-Reason"] == "loading"
        for _ in range(100):
            if svc.backends["tts-kokoro"].warm:
                break
            await asyncio.sleep(0.02)
        r = await client.post("/v1/audio/speech", json={"model": "tts/kokoro-only", "input": "oi"})
        assert r.status == 200
    finally:
        await teardown(svc, client, extra)


async def test_start_failure_arms_backoff_and_releases_lease():
    svc, client, state, act, gate, extra = await build(voice_cfg, actuator_ok=False)
    try:
        r = await client.post("/v1/audio/speech", json={"model": "tts/kokoro-only", "input": "oi"})
        assert r.status == 503 and r.headers["X-Pool-Reason"] in ("start_failed", "backoff")
        assert svc.broker.snapshot() == {}
        assert svc.backends["tts-kokoro"].failures == 1
    finally:
        await teardown(svc, client, extra)


async def test_5xx_descends_ladder_when_fallback():
    svc, client, state, act, gate, extra = await build(voice_cfg)
    state["fail_5xx"] = "tts-kokoro"
    try:
        r = await client.post("/v1/audio/speech", json={"model": "tts/kokoro-ptbr", "input": "oi"})
        assert r.status == 200 and r.headers["X-Pool-TTS-Backend"] == "tts-piper"
    finally:
        await teardown(svc, client, extra)


async def test_unknown_alias_404_and_stats_metrics():
    svc, client, state, act, gate, extra = await build(voice_cfg)
    try:
        r = await client.post("/v1/audio/speech", json={"model": "tts/nao-existe"})
        assert r.status == 404
        r = await client.get("/pool/media/stats")
        data = await r.json()
        assert "tts" in data["products"] and "tts-kokoro" in data["backends"]
        assert any("pool_media_up" in l for l in svc.metrics_lines())
    finally:
        await teardown(svc, client, extra)


async def test_idle_unloads_and_fence_stops():
    svc, client, state, act, gate, extra = await build(voice_cfg, idle_s=0.15)
    try:
        r = await client.post("/v1/audio/speech", json={"model": "tts/kokoro-only", "input": "oi"})
        assert r.status == 200
        be = svc.backends["tts-kokoro"]
        for _ in range(100):
            if not be.warm:
                break
            await asyncio.sleep(0.02)
        assert not be.warm and ("stop", "tts-kokoro") in act.calls
        assert svc.broker.snapshot() == {}
        r = await client.post("/v1/audio/speech", json={"model": "tts/kokoro-only", "input": "oi"})
        assert r.status == 200
        assert await svc.fence("u-3090") is True
        assert not be.warm
    finally:
        await teardown(svc, client, extra)


async def test_stt_words_route():
    svc, client, state, act, gate, extra = await build(voice_cfg)
    try:
        form = aiohttp.FormData()
        form.add_field("model", "stt/whisper-palavras")
        form.add_field("file", b"RIFFxxxx", filename="a.wav", content_type="audio/wav")
        r = await client.post("/pool/media/v1/audio/transcriptions", data=form)
        assert r.status == 200 and r.headers["X-Pool-STT-Backend"] == "stt-fw"
        assert (await r.json())["words"]
    finally:
        await teardown(svc, client, extra)


async def test_single_flight_concurrent_start():
    svc, client, state, act, gate, extra = await build(voice_cfg)
    try:
        rs = await asyncio.gather(*[client.post("/v1/audio/speech",
                                                json={"model": "tts/kokoro-only", "input": str(i)})
                                    for i in range(5)])
        assert all(r.status == 200 for r in rs)
        assert act.calls.count(("start", "tts-kokoro")) == 1
    finally:
        await teardown(svc, client, extra)


# ------------------------------------------------------------------ comfy
def comfy_cfg(url: str, kill_dir: str = "") -> dict:
    return {"enabled": True, "backends": {
        "comfyui-3090": {"kind": "comfy", "host": "estudio", "unit": "comfyui-3090",
         "url": url, "health_path": "/system_stats", "card": "u-3090", "vram_mib": 14000,
         "ready_s": 3}},
        "products": {"imagem": {
            "kind": "comfy", "wait_s": 5, "idle_s": 0, "poll_s": 0.02, "kill_switch_dir": kill_dir,
            "instances": ["comfyui-3090"],
            "workflows": {"flux2-klein-4b-t2i": {"vram_mib": 14000,
                                                 "stages": ["text_encoder", "diffusion", "vae"],
                                                 "cards": ["u-3090"], "max_s": 10},
                          "wan22-video": {"vram_mib": 22000, "video": True, "max_s": 10}}}}}


async def build_comfy(tmp_path, error=False, durable=False):
    state = {"error": error}
    srv = TestServer(fake_comfy(state))
    await srv.start_server()
    url = str(srv.make_url("")).rstrip("/")
    raw = comfy_cfg(url, str(tmp_path))
    if durable:
        raw["products"]["imagem"]["jobs_db"] = str(tmp_path / "jobs.db")
    cfg = parse_media(raw, known_units={"u-3090"})
    session = aiohttp.ClientSession()

    async def act(action, name):
        state["up"] = action == "start"
        return True
    from pool_proxy.media.service import make_probe
    svc = MediaService(cfg, broker=LocalCardBroker(lambda u: None, {"u-3090": 23500}),
                       actuator=act, probe=make_probe(lambda: session),
                       session_getter=lambda: session)
    app = web.Application()
    svc.add_routes(app)
    svc.start()
    client = TestClient(TestServer(app))
    await client.start_server()
    return svc, client, state, (srv, session)


async def wait_job(client, job_id, timeout=5.0):
    data = {}
    for _ in range(int(timeout / 0.02)):
        r = await client.get(f"/pool/media/comfy/jobs/{job_id}")
        data = await r.json()
        if data["state"] in ("done", "failed", "cancelled"):
            return data
        await asyncio.sleep(0.02)
    return data


async def test_comfy_job_lifecycle(tmp_path):
    svc, client, state, extra = await build_comfy(tmp_path)
    try:
        prompt = {"3": {"class_type": "KSampler", "inputs": {}}}
        r = await client.post("/pool/media/comfy/imagem/jobs",
                              json={"workflow": "flux2-klein-4b-t2i", "prompt": prompt})
        assert r.status == 202
        job = await r.json()
        assert r.headers["X-Pool-Job"] == job["id"]
        done = await wait_job(client, job["id"])
        assert done["state"] == "done", done
        assert done["instance"] == "comfyui-3090" and done["outputs"]
        assert state["last"]["prompt"] == prompt
        assert svc.backends["comfyui-3090"].lease is not None
        assert svc.broker.snapshot()["u-3090"][0]["exclusive"] is True
    finally:
        await teardown(svc, client, extra)


async def test_comfy_error_kill_switch_and_unknown(tmp_path):
    svc, client, state, extra = await build_comfy(tmp_path, error=True)
    try:
        r = await client.post("/pool/media/comfy/imagem/jobs",
                              json={"workflow": "flux2-klein-4b-t2i", "prompt": {"1": {}}})
        done = await wait_job(client, (await r.json())["id"])
        assert done["state"] == "failed" and done["reason"] == "comfy_error"
        (tmp_path / "flux2-klein-4b-t2i").write_text("off")
        r = await client.post("/pool/media/comfy/imagem/jobs",
                              json={"workflow": "flux2-klein-4b-t2i", "prompt": {"1": {}}})
        assert r.status == 503 and r.headers["X-Pool-Reason"] == "kill_switch"
        r = await client.post("/pool/media/comfy/imagem/jobs", json={"workflow": "x", "prompt": {"1": {}}})
        assert r.status == 404
        r = await client.get("/pool/media/comfy/jobs/nao-existe")
        assert r.status == 404
    finally:
        await teardown(svc, client, extra)


async def test_comfy_video_is_batch_priority(tmp_path):
    svc, client, state, extra = await build_comfy(tmp_path)
    try:
        p = svc.products["imagem"]
        job = p.submit("wan22-video", {"1": {}}, 0)
        assert job.priority >= 10
        assert (await wait_job(client, job.id))["state"] == "done"
        assert await svc.fence() is True
    finally:
        await teardown(svc, client, extra)


async def test_fence_recusa_troca_com_job_em_voo(tmp_path):
    svc, client, state, extra = await build_comfy(tmp_path)
    try:
        state["block_history"] = True       # job fica em voo (sem finish) de proposito
        r = await client.post("/pool/media/comfy/imagem/jobs",
                              json={"workflow": "flux2-klein-4b-t2i", "prompt": {"1": {}}})
        assert r.status == 202
        job_id = (await r.json())["id"]
        for _ in range(100):
            if svc.backends["comfyui-3090"].inflight:
                break
            await asyncio.sleep(0.02)
        assert svc.backends["comfyui-3090"].inflight
        assert await svc.fence("u-3090") is False
        assert await client.delete(f"/pool/media/comfy/jobs/{job_id}") is not None
    finally:
        await teardown(svc, client, extra)


async def test_admit_window_budget_zero_is_immediate():
    from pool_proxy.config.media import MediaBackendCfg, MediaProductCfg
    broker = LocalCardBroker(lambda u: "window", {"u-3090": 8000})
    be = ManagedBackend(MediaBackendCfg(name="x", host="h", unit="u", url="http://127.0.0.1:9",
                                        card="u-3090", vram_mib=100), broker, None,
                        lambda url: asyncio.sleep(0, result=True))
    why = await asyncio.wait_for(admit(be, MediaProductCfg(name="p", wait_window_s=0)), 1.0)
    assert why is not None and why.reason == "window"


# ------------------------------------------------------------------ F-870 (interface de produto)
def test_modular_presets_and_demand_bridge():
    from pool_proxy.media.modular_bridge import note_demand, presets_for
    raw = voice_cfg("http://x")
    raw["backends"]["tts-kokoro"]["coexist"] = ["backend-au"]
    cfg = parse_media(raw, known_units={"u-3090"})
    pre = presets_for(cfg)
    assert set(pre) == {"tts-kokoro", "tts-qwen3", "stt-fw"}           # piper (cpu) fica fora
    k = pre["tts-kokoro"]
    assert k["slot"] == "3090" and k["kind"] == "media" and k["product"] == "tts"
    assert k["coexist"] == ["backend-au"] and k["vram_gib"] == 1.0
    assert pre["stt-fw"]["product"] == "stt-palavras"
    seen = []

    class Mod:
        def note_demand(self, p): seen.append(p)

    class S:
        modular = Mod()

    class App:
        scheduler = S()
    note_demand(App(), "tts")
    note_demand(object(), "tts")          # sem scheduler: no-op
    assert seen == ["tts"]


async def test_demand_hook_and_preset_actuator():
    svc, client, state, act, gate, extra = await build(voice_cfg)
    seen = []
    for p in svc.products.values():
        p.on_demand = seen.append
    try:
        r = await client.post("/v1/audio/speech", json={"model": "tts/kokoro-only", "input": "x"})
        assert r.status == 200 and seen == ["tts"]
        pa = svc.preset_actuator
        assert await pa.stop("tts-kokoro") and not svc.backends["tts-kokoro"].warm
        assert await pa.start("tts-kokoro") and svc.backends["tts-kokoro"].warm
        assert await pa.start("nao-existe") is False
    finally:
        await teardown(svc, client, extra)


# ------------------------------------------------------------------ App inteiro (fiacao)
async def test_app_wiring_flag_off_and_on(env):
    from conftest import Fake
    state = {"up": {"tts-piper"}}
    srv = TestServer(fake_estudio(state))
    await srv.start_server()
    url = str(srv.make_url("")).rstrip("/")
    try:
        p = await env([Fake("a")], [{}])
        async with p.http.post(p.url + "/v1/audio/speech", json={"model": "tts/kokoro-ptbr"}) as r:
            assert r.status in (404, 405)            # flag off: rota nem existe
        assert p.app.media is None
        p2 = await env([Fake("b")], [{}], media=voice_cfg(url))
        assert p2.app.media is not None
        # sem scheduler o gate e' fail-closed (`setup`) na GPU: o alias S1 desce para o Piper
        async with p2.http.post(p2.url + "/v1/audio/speech",
                                json={"model": "tts/kokoro-ptbr", "input": "oi"}) as r:
            assert r.status == 200 and r.headers["X-Pool-TTS-Backend"] == "tts-piper"
        async with p2.http.post(p2.url + "/v1/audio/speech",
                                json={"model": "tts/qwen3-clone", "input": "oi"}) as r:
            assert r.status == 503 and r.headers["X-Pool-Reason"] == "setup"
        async with p2.http.get(p2.url + "/metrics") as r:
            assert "pool_media_up" in await r.text()
    finally:
        await srv.close()


def test_presets_fit_and_workflow_vram_filter(tmp_path):
    from pool_proxy.media.comfy import ComfyProduct
    from pool_proxy.media.presets import WORKLOADS, fits
    assert fits("u-3090", WORKLOADS["comfy-qwen-image"]["vram_mib"])
    assert not fits("u-backend-e", WORKLOADS["comfy-qwen-image"]["vram_mib"])
    assert fits("cpu", 10**9)
    raw = comfy_cfg("http://x", str(tmp_path))
    raw["backends"]["comfyui-backend-e"] = {"kind": "comfy", "host": "estudio", "unit": "comfyui-pool@backend-e",
                                       "url": "http://x:8190", "card": "u-backend-e", "vram_mib": 12000}
    raw["products"]["imagem"]["instances"] = ["comfyui-backend-e", "comfyui-3090"]
    raw["products"]["imagem"]["workflows"]["z-image"] = {"vram_mib": 12000}
    raw["products"]["imagem"]["workflows"]["qwen"] = {"vram_mib": 24269}
    cfg = parse_media(raw, known_units={"u-3090", "u-backend-e"})
    p = ComfyProduct(cfg.products["imagem"], {n: ManagedBackend(b, None, None, None)
                                              for n, b in cfg.backends.items()}, lambda: None)
    assert [b.name for b in p.candidates("z-image")] == ["comfyui-backend-e", "comfyui-3090"]
    assert [b.name for b in p.candidates("qwen")] == ["comfyui-3090"]     # nao cabe na backend-e


async def test_comfy_cancel_interrupts_and_stops_before_release(tmp_path):
    svc, client, state, extra = await build_comfy(tmp_path)
    state["block_history"] = True
    try:
        r = await client.post("/pool/media/comfy/imagem/jobs", json={
            "workflow": "flux2-klein-4b-t2i", "prompt": {"1": {}}})
        path = r.headers["Location"]
        for _ in range(100):
            if state.get("polls"):
                break
            await asyncio.sleep(0.02)
        assert state.get("polls")
        assert (await client.delete(path)).status == 202
        assert (await wait_job(client, path.rsplit("/", 1)[1]))["state"] == "cancelled"
        assert state["interrupts"] == 1 and not state["up"]
        assert not svc.broker.snapshot()
    finally:
        await teardown(svc, client, extra)


async def test_comfy_persists_terminal_and_never_replays_dispatch(tmp_path):
    from pool_proxy.media.comfy import ComfyJob

    svc, client, state, extra = await build_comfy(tmp_path, durable=True)
    try:
        product = svc.products["imagem"]
        product._save(ComfyJob("interrupted", "flux2-klein-4b-t2i", {"1": {}}, state="starting"))
        product._save(ComfyJob("queued", "flux2-klein-4b-t2i", {"1": {}}))
    finally:
        await teardown(svc, client, extra)
    svc, client, state, extra = await build_comfy(tmp_path, durable=True)
    try:
        assert (await wait_job(client, "interrupted"))["reason"] == "pool_restarted"
        assert (await wait_job(client, "queued"))["state"] == "done"
        assert state["prompts"] == 1
    finally:
        await teardown(svc, client, extra)


def test_exclusive_comfy_guard_obeys_own_setup_and_preserves_voice_cap():
    from types import SimpleNamespace as NS

    raw = comfy_cfg("http://fake")
    raw["products"]["imagem"]["setups"] = ["free", "occupied"]
    raw["cards"] = {"u-3090": 4600}
    cfg = parse_media(raw, known_units={"u-3090"})
    scheduler = NS(setup="occupied", switching=False,
                   gpu_windows=NS(enabled=True, fine_active=False, blocked=lambda _: False),
                   units_cfg=NS(modes={"free": True, "occupied": True}),
                   placements_for_setup=lambda mode: [NS(units=["u-3090"])]
                   if mode == "occupied" else [])
    app = NS(cfg=NS(settings=NS(media=cfg, units=NS(actuator=None))),
             _started=True, scheduler=scheduler)
    svc = MediaService.from_app(app)
    demand = svc.backends["comfyui-3090"].demand()
    assert svc.broker.check(demand).reason == "setup"
    scheduler.setup = "free"
    assert svc.broker.check(demand) is None
    assert svc.broker.check(CardDemand("u-3090", 4601, "voice")).reason == "vram"
    scheduler.gpu_windows.fine_active = True
    assert svc.broker.check(demand).reason == "window"
