"""Opt-in F-864 operation on the existing loopback setup control route."""
import asyncio
import hmac
import ipaddress
import json
import os
from urllib.parse import urlsplit

from aiohttp import web

from ..engine import target_of
from ..f864_launch import run_trial


PROBE_BACKENDS = {"S-Q4": "amd-block-q4", "S-MIX": "amd-block-35b"}
MAX_EVENT_BYTES = 1024 * 1024


class ProbeError(RuntimeError):
    def __init__(self, reason, status=None, retry_after=None):
        super().__init__(reason)
        self.status = status
        self.retry_after_s = int(retry_after) if (
            retry_after and retry_after.isascii() and retry_after.isdecimal()
            and len(retry_after) <= 9) else None


async def first_token(lines):
    data = []
    size = 0
    async for raw in lines:
        line = raw.rstrip(b"\r\n")
        if line.startswith(b"data:"):
            part = line[5:]
            part = part[1:] if part.startswith(b" ") else part
            size += len(part) + 1
            if size > MAX_EVENT_BYTES:
                raise ProbeError("SSE event exceeds 1 MiB")
            data.append(part)
        elif not line and data:
            event = b"\n".join(data)
            data.clear()
            size = 0
            if event == b"[DONE]":
                break
            try:
                chunk = json.loads(event)
                choices = chunk.get("choices", [])
                if not isinstance(choices, list) or chunk.get("error") is not None:
                    raise ValueError
                for choice in choices:
                    content = choice.get("delta", {}).get("content")
                    if isinstance(content, str) and content:
                        return
            except (ValueError, AttributeError) as exc:
                raise ProbeError("invalid SSE chat event") from exc
    raise ProbeError("SSE ended without visible content")


def scoped_probe(app, scheduler):
    session = app.session
    if scheduler is None or session is None or session.closed:
        raise ValueError("pool session unavailable")
    engine = app.engine
    targets = {}
    for setup, backend in PROBE_BACKENDS.items():
        matches = [p for p in scheduler.placements_for_setup(setup) if p.backend == backend]
        state = app.pool.states.get(backend)
        if len(matches) != 1 or not matches[0].model or state is None:
            raise ValueError("F-864 probe placement unavailable")
        target = target_of(state)
        url = urlsplit(target.url)
        if (url.scheme not in {"http", "https"} or not url.hostname or url.username is not None
                or url.password is not None or url.path not in {"", "/"} or url.query or url.fragment
                or not target.headers.get("Authorization")):
            raise ValueError("F-864 probe target or credentials unavailable")
        targets[setup] = (target, matches[0].model)

    async def probe(setup, scope):
        if (scope.scheduler is not scheduler or scheduler.setup != setup
                or scheduler.switching is not None or not await scope.confirm_target()):
            raise ProbeError("F-864 probe fenced")
        target, model = targets[setup]
        async with asyncio.timeout(120):
            async with engine.open_sse_chat(target, {
                "model": model, "stream": True, "max_tokens": 16, "cache_prompt": False,
                "messages": [{"role": "user", "content": "Reply with a single word."}],
            }) as response:
                if response.status != 200:
                    raise ProbeError("F-864 upstream refused", response.status,
                                     response.headers.get("Retry-After"))
                if response.content_type != "text/event-stream":
                    raise ProbeError("F-864 upstream is not SSE")
                await first_token(response.content)

    return probe


def authorized(request):
    key = os.environ.get("POOL_F864_KEY", "")
    peer = request.transport.get_extra_info("peername") if request.transport else None
    got = request.headers.get("Authorization", "")
    try:
        loopback = isinstance(peer, tuple) and ipaddress.ip_address(peer[0]).is_loopback
    except ValueError:
        loopback = False
    return (loopback and bool(key) and got.startswith("Bearer ")
            and hmac.compare_digest(got[7:].encode(), key.encode()))


async def run_endpoint(app, request):
    if not authorized(request):
        return web.json_response({"error": "unauthorized"}, status=401)
    try:
        body = await request.json()
    except ValueError:
        body = None
    if (not isinstance(body, dict) or body.keys() != {"f864_cycles"}
            or type(body["f864_cycles"]) is not int or body["f864_cycles"] not in (1, 5)):
        return web.json_response({"error": "expected only f864_cycles: 1 or 5"}, status=400)
    try:
        probe = scoped_probe(app, app.scheduler)
        result = await run_trial(app.scheduler, probe, cycles=body["f864_cycles"])
    except (ValueError, RuntimeError, OSError):
        return web.json_response({"error": "F-864 unavailable before trial"}, status=409)
    ok = result["error"] is None and result["closed_verified"]
    return web.json_response(result, status=200 if ok else 503, headers={"Cache-Control": "no-store"})
