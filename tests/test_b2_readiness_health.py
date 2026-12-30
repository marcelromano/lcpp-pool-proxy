"""B2: readiness/loaded no 200 como `loading` opt-in por backend (default OFF)."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp import web

from conftest import Fake
from pool_proxy import config as cfgmod
from pool_proxy import engine as eng
from pool_proxy import units as unitsmod


class StrataHealthFake(Fake):
    """Strata falsa: /health com `loaded` e /pool/readiness com `stage`."""

    def __init__(self, name="a", loaded=False, ready_doc=None, health_body=None, **kw):
        super().__init__(name, **kw)
        self.loaded = loaded
        self.ready_doc = ready_doc
        self.health_body = health_body

    async def _health(self, request):
        if self.health_body is not None:
            return web.json_response(self.health_body, status=self.health_status)
        return web.json_response({"status": "ok", "loaded": self.loaded, "service": "strata"},
                                 status=self.health_status)

    def extra_routes(self, app):
        app.router.add_get("/pool/readiness", self._ready)

    async def _ready(self, request):
        if self.ready_doc is None:
            return web.Response(text="not json", status=200)
        return web.json_response(self.ready_doc)


async def _sample(fake, **kw):
    await fake.start()
    session = aiohttp.ClientSession()
    try:
        client = eng.EngineClient(lambda: session)
        return await client.health(eng.Target(url=fake.url), **kw)
    finally:
        await session.close()
        await fake.stop()


async def test_loaded_field_200_false_e_loading():
    s = await _sample(StrataHealthFake(loaded=False), loaded_field="loaded")
    assert s.state == "loading" and s.idle_unloaded is True
    s = await _sample(StrataHealthFake(loaded=True), loaded_field="loaded")
    assert s.state == "ok" and s.ok is True and s.idle_unloaded is False
    s = await _sample(StrataHealthFake(health_body={"status": "ok"}), loaded_field="loaded")
    assert s.state == "fail"                         # campo ausente nao vira ok
    s = await _sample(StrataHealthFake(health_body={"loaded": "false"}), loaded_field="loaded")
    assert s.state == "fail"                         # tipo errado nao vira loading


async def test_readiness_path_mapeia_stage_e_loaded():
    cases = [
        ({"stage": "loading", "loaded": False}, "loading", False),
        ({"stage": "unloaded", "loaded": False}, "loading", True),  # ocioso, roteavel
        ({"stage": "ready", "loaded": True}, "ok", False),
        ({"stage": "serving", "loaded": True}, "ok", False),
        ({"stage": "failed", "loaded": False}, "fail", False),
        ({"stage": "loading", "loaded": True}, "fail", False),   # contraditorio: fail-closed
        (None, "fail", False),                                    # corpo nao-JSON
    ]
    for doc, expected, idle in cases:
        s = await _sample(StrataHealthFake(ready_doc=doc), path="/pool/readiness")
        assert (s.state, s.idle_unloaded) == (expected, idle), (doc, s)


async def test_default_off_mantem_200_como_ok():
    s = await _sample(StrataHealthFake(loaded=False))
    assert s.state == "ok"
    assert eng.health_readiness({"stage": "loading", "loaded": False}) == "loading"
    assert eng.health_readiness({"loaded": False}) == "unloaded"
    assert eng.health_readiness({"stage": "unloaded", "loaded": False}) == "unloaded"


async def test_wait_backend_espera_readiness_sair_de_loading(env):
    a = StrataHealthFake("a", ready_doc={"stage": "loading", "loaded": False})
    p = await env([a], [{"health_readiness_path": "/pool/readiness"}], health_interval_s=3600)
    st = p.app.pool.states["a"]
    await p.app.check_all()
    assert st.fails == 0
    st.healthy = False

    async def flip():
        await asyncio.sleep(0.05)
        a.ready_doc = {"stage": "ready", "loaded": True}

    task = asyncio.create_task(flip())
    ok = await unitsmod.PoolParkOps(p.app)._wait_backend("a", up=True, timeout=0.4)
    await task
    assert ok is True and st.healthy is True


def test_config_valida_readiness_por_backend():
    cfg = cfgmod.from_dict({"backends": [{
        "name": "a", "url": "http://x",
        "health_readiness_path": "/pool/readiness", "health_loaded_field": "loaded"}]})
    b = cfg.backends[0]
    assert b.health_readiness_path == "/pool/readiness" and b.health_loaded_field == "loaded"
    for bad in ({"health_readiness_path": "pool/readiness"},
                {"health_readiness_path": "/pool/readiness x"},
                {"health_loaded_field": 1},
                {"health_loaded_field": "loaded field"}):
        with pytest.raises(ValueError):
            cfgmod.from_dict({"backends": [{"name": "a", "url": "http://x", **bad}]})


async def test_idle_unloaded_200_mantem_backend_saudavel_e_roteavel(env):
    """Strata real: 200 loaded:false ocioso nao e' falha nem para de rotear (nem expira)."""
    a = StrataHealthFake("idle1", loaded=False)
    p = await env([a], [{"health_loaded_field": "loaded"}],
                  loading_max_s=60, health_interval_s=3600)
    st = p.app.pool.states["idle1"]
    t = [1000.0]
    p.app.pool.clock = lambda: t[0]
    st.healthy, st.fails = False, 2              # pior caso: veio de falha
    await p.app.check_all()
    assert st.healthy is True and st.fails == 0 and st.loading_since is None
    for _ in range(3):                            # muito alem de loading_max_s
        t[0] += 120.0
        await p.app.check_all()
    assert st.healthy is True and st.fails == 0 and st.loading_since is None
    assert not st.operation_blocked and not st.dirty_fenced
    metrics = p.app.metrics.render(p.app.pool.states.values())
    assert 'pool_backend_up{backend="idle1"} 1' in metrics
    assert "pool_engine_loading_expired_total" not in metrics
    st.healthy = False
    assert await unitsmod.PoolParkOps(p.app)._wait_backend("idle1", up=True, timeout=0.2) is True
    assert st.healthy is True
    status, backend, _reason, _body = await p.chat([{"role": "user", "content": "oi"}])
    assert status == 200 and backend == "idle1"


async def test_startup_503_loading_idle_200_mantem_roteamento(env):
    a = StrataHealthFake("boot1", loaded=False, health=503,
                         health_body={"error": {"message": "Loading model"}})
    p = await env([a], [{"health_loaded_field": "loaded"}],
                  loading_max_s=60, health_interval_s=3600)
    st = p.app.pool.states["boot1"]
    await p.app.check_all()
    assert st.healthy is True and st.fails == 0 and st.loading_since is not None
    # termina a carga: 200 loaded:false ocioso -> sai do episodio e segue saudavel/roteavel
    a.health_status, a.health_body, a.loaded = 200, None, False
    await p.app.check_all()
    assert st.healthy is True and st.fails == 0 and st.loading_since is None
    status, backend, _reason, _body = await p.chat([{"role": "user", "content": "oi"}])
    assert status == 200 and backend == "boot1"


async def test_status_error_ou_stage_failed_com_loaded_false_e_fail():
    s = await _sample(StrataHealthFake(health_body={"status": "error", "loaded": False}),
                      loaded_field="loaded")
    assert s.state == "fail" and s.idle_unloaded is False
    s = await _sample(StrataHealthFake(health_body={"status": "error", "loaded": True}),
                      loaded_field="loaded")
    assert s.state == "fail"
    s = await _sample(StrataHealthFake(health_body={"stage": "failed", "loaded": False}),
                      loaded_field="loaded")
    assert s.state == "fail"
    s = await _sample(StrataHealthFake(ready_doc={"stage": "failed", "loaded": False}),
                      path="/pool/readiness")
    assert s.state == "fail"
    assert eng.health_readiness({"status": "error", "loaded": False}, loaded_field="loaded") == "fail"
    assert eng.health_readiness({"stage": "failed", "loaded": False}, loaded_field="loaded") == "fail"


async def test_idle_unloaded_nao_ignora_modes_broken(env):
    a = StrataHealthFake("brk1", loaded=False)
    p = await env([a], [{"health_loaded_field": "loaded"}], health_interval_s=3600)
    st = p.app.pool.states["brk1"]
    st.modes = SimpleNamespace(broken=True)
    st.healthy, st.fails = False, 2
    try:
        sample = await p.app._check(st)
        assert sample is None
        assert st.healthy is False and st.fails == 2
    finally:
        st.modes = None


async def test_idle_unloaded_executa_release_lost_dirty(env):
    a = StrataHealthFake("dirt1", loaded=False)
    p = await env([a], [{"health_loaded_field": "loaded"}], health_interval_s=3600)
    st = p.app.pool.states["dirt1"]
    called = []

    async def release(s):
        called.append(s.cfg.name)
        return False

    p.app._release_lost_dirty = release
    st.dirty_fenced = True
    sample = await p.app._check(st)
    assert sample is not None and called == ["dirt1"]
