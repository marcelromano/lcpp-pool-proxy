"""Cliente HTTP do executor de GPU co-localizado (t1767).

O pool-proxy mora no control-host e a placa nos mi50-host/221: o unico canal e este, um servico pequeno que
escuta **so no IP interno** do CT da placa, autenticado com a **mesma chave de testjob** (D7) e que
roda o comando pelo `/usr/local/bin/gpu-run` (ticket nativo, `--max` = `budget_s`).

Regras:

* a chave vai no header do bloco `testjobs` (`x-pool-test-token`) e **nunca** e logada;
* toda chamada tem timeout curto: o pool nunca fica pendurado num executor morto;
* erro de rede vira `None`/`(0, {})` — quem decide o que fazer e o runtime (nunca o caminho quente
  de producao: um executor fora do ar nao pode derrubar o pool).
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Callable, Mapping

import aiohttp

log = logging.getLogger("pool_proxy.testjobs")


class ExecutorClient:
    """Cliente de UM executor (uma placa). Sessao propria, criada sob demanda e fechada no stop."""

    def __init__(self, base_url: str, token_getter: Callable[[], str],
                 header: str = "x-pool-test-token", timeout_s: float = 10.0,
                 session: aiohttp.ClientSession | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self._token = token_getter
        self.header = header
        self.timeout_s = timeout_s
        self._session = session
        self._own = session is None

    async def _sess(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.timeout_s))
            self._own = True
        return self._session

    async def close(self) -> None:
        if self._own and self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None

    def _headers(self) -> dict[str, str]:
        tok = self._token() or ""
        return {self.header: tok} if tok else {}

    async def _req(self, method: str, path: str, payload: Mapping[str, Any] | None = None,
                   ) -> tuple[int, Any]:
        url = self.base_url + path
        try:
            sess = await self._sess()
            kwargs: dict[str, Any] = {"headers": self._headers()}
            if payload is not None:
                kwargs["json"] = dict(payload)
            async with sess.request(method, url, **kwargs) as resp:
                raw = await resp.read()
                if resp.content_type == "application/json":
                    try:
                        return resp.status, json.loads(raw or b"{}")
                    except (ValueError, UnicodeDecodeError):
                        return resp.status, {"error": {"message": "JSON invalido do executor"}}
                return resp.status, raw.decode("utf-8", "replace")
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError) as exc:
            log.debug("testjobs: executor %s %s falhou (%s)", method, path, type(exc).__name__)
            return 0, {"error": {"message": f"executor indisponivel ({type(exc).__name__})"}}

    # -- API ---------------------------------------------------------------
    async def queue(self) -> dict | None:
        """Native live tickets, including external jobs (not only pool testjobs)."""
        code, body = await self._req("GET", "/v1/queue")
        return body if code == 200 and isinstance(body, dict) else None

    async def health(self) -> dict | None:
        code, body = await self._req("GET", "/health")
        if code == 200 and isinstance(body, dict):
            return body
        return None

    async def submit(self, payload: Mapping[str, Any]) -> tuple[int, dict]:
        code, body = await self._req("POST", "/v1/jobs", payload)
        return code, body if isinstance(body, dict) else {"error": {"message": str(body)}}

    async def status(self, job_id: str) -> dict | None:
        code, body = await self._req("GET", f"/v1/jobs/{job_id}")
        if code == 200 and isinstance(body, dict):
            return body
        if code == 404:
            return {"state": "unknown", "rc": None, "reason": "executor-unknown-job"}
        return None

    async def log(self, job_id: str, offset: int = 0) -> tuple[int, str, int]:
        """(status, texto novo, proximo offset). O executor responde text/plain."""
        url = self.base_url + f"/v1/jobs/{job_id}/log?offset={int(offset)}"
        try:
            sess = await self._sess()
            async with sess.get(url, headers=self._headers()) as resp:
                raw = await resp.read()
                nxt = int(resp.headers.get("X-Log-Next-Offset", offset) or offset)
                return resp.status, raw.decode("utf-8", "replace"), nxt
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError):
            return 0, "", offset

    async def abort(self, job_id: str, reason: str = "prod-arrival") -> tuple[int, dict]:
        code, body = await self._req("POST", f"/v1/jobs/{job_id}/abort", {"reason": reason})
        return code, body if isinstance(body, dict) else {"error": {"message": str(body)}}
