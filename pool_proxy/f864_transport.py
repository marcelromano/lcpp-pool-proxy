"""Explicit F-864 transport using the installed restricted SSH actuator key."""
import asyncio
from contextlib import suppress
import json
import re

from .f864_switch import BACKENDS, HOME, CooperativeSwitch


TICKET = re.compile(r"[A-Za-z0-9_.-]{1,255}\Z")
IDENTITY = re.compile(r"[A-Za-z0-9_.-]{1,255}:[1-9][0-9]{0,9}:[0-9]{1,20}\Z")
HOST = re.compile(r"(?:root@)?[A-Za-z0-9][A-Za-z0-9_.-]*\Z")


class RestrictedSSH:
    def __init__(self, scheduler):
        cfg = scheduler.units_cfg.actuator
        argv = cfg.command
        if (not cfg.enabled or not argv or argv[0] != "ssh"
                or list(argv[-4:]) != ["{host}", "unit", "{action}", "{unit}"]):
            raise ValueError("F-864 requires the restricted SSH actuator")
        self.prefix = tuple(argv[:-4])
        self.hosts = {}
        self.timeout = float(cfg.action_timeout_s)
        if not 0 < self.timeout <= 300:
            raise ValueError("invalid actuator timeout")
        for backend, (source, unit) in BACKENDS.items():
            engine = cfg.engines.get(backend)
            if engine is None or engine.unit.removesuffix(".service") != unit or not HOST.fullmatch(engine.host):
                raise ValueError("invalid F-864 actuator mapping")
            if self.hosts.setdefault(source, engine.host) != engine.host:
                raise ValueError("inconsistent F-864 actuator host")
        if len(set(self.hosts.values())) != 2:
            raise ValueError("F-864 requires two distinct actuator hosts")

    async def _run(self, source, *args):
        # No shell here; every remote argument is validated by the methods below
        # because OpenSSH serializes remote argv into a command string.
        proc = await asyncio.create_subprocess_exec(
            *self.prefix, self.hosts[source], *args, stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            output, _ = await asyncio.wait_for(proc.communicate(), timeout=self.timeout)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            with suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()
            raise
        if proc.returncode or len(output) > 1024:
            raise ConnectionError("F-864 remote request refused or unconfirmed")
        try:
            result = json.loads(output)
        except ValueError as exc:
            raise ConnectionError("F-864 invalid reply") from exc
        if not isinstance(result, dict):
            raise ConnectionError("F-864 invalid reply")
        return result

    async def launch(self, source, nonce, seconds):
        if not re.fullmatch(r"[0-9a-f]{24}", nonce) or not 100 <= seconds <= 5400:
            raise ValueError("invalid F-864 window request")
        return await asyncio.create_subprocess_exec(
            *self.prefix, self.hosts[source], "f864-window", nonce, str(seconds),
            stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )

    async def close(self, source, identity):
        if not IDENTITY.fullmatch(identity):
            raise ValueError("invalid ticket identity")
        result = await self._run(source, "f864", identity.split(":", 1)[0], "close", identity)
        if (result.get("ok") is not True or result.get("state") != "closing"
                or result.get("identity") != identity):
            raise ConnectionError("F-864 close unconfirmed")

    async def snapshot(self, source, ticket):
        if not TICKET.fullmatch(ticket):
            raise ValueError("invalid ticket")
        result = await self._run(source, "f864", ticket, "snapshot")
        identity = result.get("identity", "")
        if (result.get("ok") is not True or result.get("state") != "running"
                or not isinstance(identity, str) or not IDENTITY.fullmatch(identity)
                or identity.split(":", 1)[0] != ticket):
            raise ConnectionError("F-864 incarnation unverified")
        return identity

    async def action(self, source, action, identity, unit):
        if (action not in ("start", "stop") or not IDENTITY.fullmatch(identity)
                or (source, unit) not in BACKENDS.values()):
            raise ValueError("invalid F-864 operation")
        return await self._run(source, "f864", identity.split(":", 1)[0], action, identity, unit)

    async def recovery(self, source, identity):
        if not IDENTITY.fullmatch(identity):
            raise ValueError("invalid ticket identity")
        return await self._run(source, "f864-proof", identity)


async def open_scope(scheduler, tickets):
    """Bind the real planner to authenticated helpers; never starts a GPU window."""
    if set(tickets) != set(HOME) or scheduler.on_demand is None:
        raise ValueError("F-864 needs two actuator tickets and on-demand policy")
    profile = scheduler.on_demand.for_product("qwen4")
    if profile is None:
        raise ValueError("F-864 qwen4 on-demand policy not found")
    ssh = RestrictedSSH(scheduler)
    identities = await asyncio.gather(*(ssh.snapshot(source, tickets[source]) for source in HOME))
    return CooperativeSwitch(scheduler, profile, dict(zip(HOME, identities)), ssh.action, ssh.recovery)
