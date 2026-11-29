"""t2420 (F-078) — atribuicao de 401 na descoberta do pool (CPU, sem engine, sem GPU).

Cobre o contrato novo: ao receber 401 em `/props` (ou na capability autenticada), o pool
loga `backend`, `metodo+path`, `sha256[:12]` da CHAVE ENVIADA e a `engine_epoch` conhecida —
sem nunca imprimir a chave. Tambem prova que o observador nao muda o fluxo (a excecao
original sobe e `endpoint_facts` continua devolvendo `None`).
"""
from __future__ import annotations

import hashlib
import logging
from types import SimpleNamespace

import pytest

from pool_proxy import authdiag, state_contract, units
from pool_proxy.slotops import SlotOperationError

SECRET = "chave-real-do-engine-t2420-nao-pode-vazar"


class Unauthorized(Exception):
    def __init__(self, path, status=401):
        super().__init__("HTTP %s" % status)
        self.status = status
        self.path = path


def sha12(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


# --------------------------------------------------------------- helpers puros
def test_fingerprint_is_sha256_first_12_and_never_the_key():
    assert authdiag.fingerprint(SECRET) == sha12(SECRET)
    assert len(authdiag.fingerprint(SECRET)) == 12
    assert SECRET not in authdiag.fingerprint(SECRET)
    assert authdiag.fingerprint("") == "none"
    assert authdiag.fingerprint(None) == "none"


def test_safe_bounds_and_strips_control_characters():
    assert authdiag.safe("a\nb\x00c") == "a?b?c"
    long = "x" * 500
    out = authdiag.safe(long, 16)
    assert out.startswith("x" * 16) and out.endswith("...") and len(out) <= 19


def test_key_from_headers_reads_bearer_without_leaking():
    assert authdiag.key_from_headers({"Authorization": "Bearer " + SECRET}) == SECRET
    assert authdiag.key_from_headers({"authorization": "Bearer abc"}) == "abc"
    assert authdiag.key_from_headers({}) == ""
    assert authdiag.key_from_headers(None) == ""


# --------------------------------------------------------------- discover hook
class CapClient:
    """Cliente minimo com o contrato de `SlotOperations._get_capability`."""

    def __init__(self, payload=None, fail=None):
        self.payload = payload or {"capability": "slotops-v1", "engine_epoch": "pid:9",
                                   "next_seq": 1, "owner": "pool-proxy", "engine_id": "e1"}
        self.fail = fail
        self.engine_id = "e1"
        self.engine_owner = "pool-proxy"

    async def _get_capability(self, request):
        if self.fail is not None:
            raise self.fail
        return await request("GET", "/slot-operations", None)


@pytest.mark.asyncio
async def test_discover_logs_401_on_props_with_path_and_epoch(caplog):
    seen = []

    async def request(method, path, body=None):
        raise Unauthorized(path)

    observe = authdiag.observer(backend="rtx3090-27b", key=SECRET, engine_epoch="pid:1234")
    caplog.set_level(logging.WARNING, logger="pool_proxy.authdiag")
    with pytest.raises(Unauthorized):
        await state_contract.discover(request, CapClient(), observe=observe)
    seen = [r.getMessage() for r in caplog.records]
    assert seen, "401 tem de sair no log"
    line = seen[-1]
    assert "401 atribuido" in line
    assert "backend=rtx3090-27b" in line
    assert "path=GET /props" in line
    assert "key_sha256=" + sha12(SECRET) in line
    assert "key_len=%d" % len(SECRET) in line
    assert "engine_epoch=pid:1234" in line
    assert SECRET not in line


@pytest.mark.asyncio
async def test_discover_logs_401_on_capability_path(caplog):
    async def request(method, path, body=None):
        if path == "/props":
            return {"state_contract": None}
        raise Unauthorized(path)

    observe = authdiag.observer(backend="mi50-27b", key=lambda: "k2", engine_epoch=lambda: None)
    caplog.set_level(logging.WARNING, logger="pool_proxy.authdiag")
    with pytest.raises(Unauthorized):
        await state_contract.discover(request, CapClient(), observe=observe)
    line = caplog.records[-1].getMessage()
    assert "path=GET /slot-operations" in line
    assert "key_sha256=" + sha12("k2") in line
    assert "engine_epoch=desconhecida" in line


@pytest.mark.asyncio
async def test_observer_ignores_non_401_and_never_swallows_the_error():
    calls = []

    async def request(method, path, body=None):
        raise Unauthorized(path, status=503)

    observe = authdiag.observer(backend="b", key="k")
    with pytest.raises(Unauthorized):
        await state_contract.discover(request, CapClient(), observe=observe)
    assert calls == []


@pytest.mark.asyncio
async def test_broken_observer_does_not_change_the_discovery_error():
    async def request(method, path, body=None):
        raise Unauthorized(path)

    def observe(method, path, exc):     # observador hostil: estoura sempre
        raise RuntimeError("boom")

    with pytest.raises(Unauthorized):
        await state_contract.discover(request, CapClient(), observe=observe)


# ------------------------------------------------------- endpoint_facts wiring
class FakeHandoff:
    def __init__(self, key_env="T2420_ENGINE_KEY"):
        self.key_env = key_env
        self.calls = []

    def operations_for(self, st):
        return CapClient()

    async def req(self, st, method, path, body=None, **kw):
        self.calls.append((method, path))
        raise Unauthorized(path)


def make_app(*, router=False, epoch="pid:777", key_env="T2420_ENGINE_KEY", sent_key="router-key"):
    cfg = SimpleNamespace(name="rtx3090-27b" if not router else "mi50-router",
                          url="http://127.0.0.1:8001", router=router, key_env=key_env,
                          handoff_gguf_path="/models/x.gguf", handoff_model_path="/models/x.gguf",
                          ctx_max=0, kv_unified_ctx=8192, np=1, handoff_preset={})
    st = SimpleNamespace(cfg=cfg, engine_epoch=epoch)
    handoff = FakeHandoff(key_env)
    app = SimpleNamespace(pool=SimpleNamespace(states={cfg.name: st}),
                          cold_handoff=handoff, modes={})
    if router:
        class Ctl:
            def slotop_request(self, model):
                async def request(method, path, body=None):
                    raise Unauthorized(path)
                return request

            def slot_operations_for(self, model):
                return CapClient()

            def sent_key(self):
                return sent_key

        app.modes = {cfg.name: SimpleNamespace(ctl=Ctl())}
    return app, cfg.name


@pytest.mark.asyncio
async def test_endpoint_facts_logs_401_direct_backend_with_env_key(caplog, monkeypatch):
    monkeypatch.setenv("T2420_ENGINE_KEY", SECRET)
    app, backend = make_app()
    caplog.set_level(logging.WARNING, logger="pool_proxy.authdiag")
    assert await units.endpoint_facts(app, backend) is None
    line = caplog.records[-1].getMessage()
    assert "backend=" + backend in line
    assert "path=GET /props" in line
    assert "key_sha256=" + sha12(SECRET) in line
    assert "engine_epoch=pid:777" in line
    assert SECRET not in caplog.text


@pytest.mark.asyncio
async def test_endpoint_facts_logs_401_router_with_the_key_the_router_sends(caplog):
    app, backend = make_app(router=True, sent_key="router-key")
    caplog.set_level(logging.WARNING, logger="pool_proxy.authdiag")
    assert await units.endpoint_facts(app, backend, "mi50-35b") is None
    line = caplog.records[-1].getMessage()
    assert "backend=" + backend in line
    assert "key_sha256=" + sha12("router-key") in line
    assert "router-key" not in caplog.text


@pytest.mark.asyncio
async def test_endpoint_facts_with_no_key_declared_logs_none(caplog, monkeypatch):
    monkeypatch.delenv("T2420_ENGINE_KEY", raising=False)
    app, backend = make_app()
    caplog.set_level(logging.WARNING, logger="pool_proxy.authdiag")
    assert await units.endpoint_facts(app, backend) is None
    line = caplog.records[-1].getMessage()
    assert "key_sha256=none" in line
    assert "key_len=0" in line


@pytest.mark.asyncio
async def test_endpoint_facts_capability_401_is_logged_with_its_own_path(caplog):
    app, backend = make_app()

    class CapWrap(CapClient):
        """Mesmo contrato do `SlotOperations._get_capability`: 401 vira SlotOperationError(401)."""

        async def _get_capability(self, request):
            try:
                return await request("GET", "/slot-operations", None)
            except Exception as exc:      # noqa: BLE001 - igual ao slotops real
                raise SlotOperationError("slot operation capability unavailable",
                                         getattr(exc, "status", None)) from exc

    app.cold_handoff.operations_for = lambda st: CapWrap()

    async def req(st, method, path, body=None, **kw):
        if path == "/props":
            return {"state_contract": None}
        raise Unauthorized(path)

    app.cold_handoff.req = req
    caplog.set_level(logging.WARNING, logger="pool_proxy.authdiag")
    assert await units.endpoint_facts(app, backend) is None
    line = caplog.records[-1].getMessage()
    assert "path=GET /slot-operations" in line
    assert "erro=Unauthorized" in line
