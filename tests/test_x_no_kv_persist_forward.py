"""P0: garantir encaminhamento de x-no-kv-persist e resposta HTTP 501 fail-closed."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from aiohttp.test_utils import make_mocked_request

from pool_proxy.config.schema import Settings
from pool_proxy.http.proxy import DROP_REQ, ProxyMixin


class _FakeUpstream:
    def __init__(self, status: int, body: bytes, content_type: str = "application/json"):
        self.status = status
        self._body = body
        self.headers = {"Content-Type": content_type}
        self.closed = False

    async def read(self) -> bytes:
        return self._body

    def close(self) -> None:
        self.closed = True


class _FakeEngine:
    def __init__(self, upstream: _FakeUpstream):
        self.upstream = upstream
        self.seen_headers: dict[str, str] = {}

    def target(self, st):
        return st

    async def chat(self, target, raw, hdrs, path="/v1/chat/completions"):
        self.seen_headers = dict(hdrs)
        return self.upstream


class _FakePrivacy:
    def __init__(self):
        self.marks: list[tuple[str, str]] = []

    def slot(self, backend: str, slot_id: int) -> bool:
        return False

    def all_slot_marks(self):
        return []

    def mark(self, kind: str, target: str) -> None:
        self.marks.append((kind, target))


class _FakeMetrics:
    handoffs = {"cache_miss": 0}

    def _safe(self, fn, *args, **kwargs):
        return None


class _FakeSessions:
    def sid(self, info) -> str:
        return "sess-1"


class _FakeProxy(ProxyMixin):
    def __init__(self, upstream: _FakeUpstream):
        self.engine = _FakeEngine(upstream)
        self.kv_privacy = _FakePrivacy()
        self.metrics = _FakeMetrics()
        self.sessions = _FakeSessions()
        self.cfg = SimpleNamespace(settings=Settings())

    def _record_prefix(self, request, info, st):
        return None


def _make_state():
    cfg = SimpleNamespace(name="backend-cd", url="http://127.0.0.1:8001", key_env="")
    return SimpleNamespace(cfg=cfg, slot_sid={})


def test_x_no_kv_persist_nao_esta_em_drop_req():
    assert "x-no-kv-persist" not in DROP_REQ


@pytest.mark.asyncio
async def test_forward_repassa_x_no_kv_persist_e_preserva_501_sem_sse():
    body = json.dumps({"error": "x-no-kv-persist unsupported"}).encode()
    # Mesmo se o upstream enviar Content-Type text/event-stream, HTTP 501 deve sair como 501.
    upstream = _FakeUpstream(501, body, content_type="text/event-stream")
    proxy = _FakeProxy(upstream)
    req = make_mocked_request(
        "POST",
        "/v1/chat/completions",
        headers={"x-no-kv-persist": "1", "Content-Type": "application/json"},
    )
    raw = json.dumps({"model": "qwen4-35b", "messages": [{"role": "user", "content": "oi"}]}).encode()

    resp, status_str, cache_n = await proxy._forward(req, _make_state(), "scheduler", raw)

    assert proxy.engine.seen_headers.get("x-no-kv-persist") == "1"
    assert resp.status == 501
    assert status_str == "501"
    assert cache_n is None
    assert upstream.closed is True
    assert proxy.kv_privacy.marks == [("slot", "backend-cd:*")]


@pytest.mark.asyncio
async def test_pedido_protegido_nao_inicia_wait_stream_para_preservar_501():
    from aiohttp import web
    from pool_proxy.http.wait_stream import WaitStreamMixin

    class _FakeWait(WaitStreamMixin):
        def __init__(self):
            self.cfg = SimpleNamespace(settings=Settings(wait_stream_s=30, wait_stream_after_s=0))
            self.began = False

        def _wait_stream_begin(self, request, body, *, product=None):
            self.began = True
            return None

    # Garante que a guarda de `admission.py` nao inicia wait_stream quando `protected=True`.
    from pathlib import Path
    src = Path(__file__).resolve().parents[1].joinpath("pool_proxy/routing/admission.py").read_text(encoding="utf-8")
    assert "waiter = None if protected else self._wait_stream_begin(request, body, product=product)" in src
    assert "if not protected:\n            self._wait_stream_begin(request, body)" in src

    fake = _FakeWait()
    req = make_mocked_request("POST", "/v1/chat/completions", headers={"x-no-kv-persist": "1"})
    resp_501 = web.Response(status=501, text="unsupported")
    out = await fake._wait_stream_settle(req, resp_501)
    assert out.status == 501
    assert fake.began is False
