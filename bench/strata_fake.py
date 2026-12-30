"""Hibrida Strata falsa, fiel ao `server.py` do `int-slots` 90ea30e85 (np=1), por HTTP real.

O que a engine real serve e como responde (lido no fonte, `terminal/serve/server.py` e
`server_parts/slot_operations.py` do commit 90ea30e85) e' o que este duplo reproduz; o que
ela NAO serve responde como ela responde:

* `GET /health`: 200 `{status, max_context, model, loaded, service: "strata", ...}`; carregando,
  503 `Loading model...`.
* `GET /props` (chave): `n_slots`/`total_slots` = 1, `n_ctx`, `model_path`, `state_contract`
  STRSESS v1 (`strata-hibrida`/`strata-strsess-v1`, versao 1, `state_layout` vazio);
  `?model=` fora dos nomes servidos = 404.
* `GET /slots` (chave): UMA entrada; `n_prompt_tokens`/`n_cached_tokens` = prompt do ULTIMO
  pedido (um restore nao atualiza), `kv_capacity.known=false`, `kv_gen`.
* `GET /slot-operations`: `capability op_id-terminal-v1`, `engine_id`, `engine_epoch` (UUID por
  processo), `owner`, `next_seq`, `kv_gen`, `state_contract` (o mesmo de `/props`).
* `POST /slots/0?action=save|restore`: ledger por `op_id`; 200 = corpo do llama.cpp
  (`n_saved`/`n_written` ou `n_restored`/`n_read`) **mais** `op` (o envelope); falha DEPOIS de
  aceitar = 4xx/5xx com o op ja' terminal `failed` no ledger (restore sem arquivo = 404);
  `erase` = 400 `action must be save or restore` SEM `kind` (antes do ledger); slot != 0 = 400.
* `POST /slot-operations/<op>/ack`: 204 (aceito, repetido ou epoch antiga), 409 nao terminal ou
  owner/engine_id divergente, 404 desconhecido, 400 `owner_seq` invalido.
* `POST /tokenize`: `{count, tokens, max_model_len, token_strs}` para `prompt` ou `messages`.
* `POST /v1/completions`: `prompt` TEM de ser texto (lista de ids = 400) e `max_tokens: 0`
  significa **sem teto** (gera ate' encher o contexto; aqui vira o evento `unbounded`).
* `POST /completion` = 404 (so' hy4-flash); `/apply-template` e `input_tokens` = 404.
* `POST /v1/chat/completions`: um pedido por vez (FIFO interno do np=1); `id_slot` so' 0.
* cabecalhos do cliente chegam como vieram (a engine nao conhece `x-no-kv-persist`).

Arquivo de sessao: `STRSESS\\x01` + ids do slot (a engine real grava o STRSESS v1 com
fingerprints de modelo/config; o pool nunca interpreta esse corpo).
"""
from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path

from aiohttp import web

from .engine import FakeEngine, lcp, messages_tokens

STATE_CONTRACT = {
    "contract": "strata-strsess-v1",
    "family": "strata-hibrida",
    "kv_layout": "strata-strsess-v1",
    "state_version": 1,
    "read_versions": [1],
    "write_versions": [1],
    "state_layout": "",
    "state_layout_descriptor": "",
}
MAGIC = b"STRSESS\x01"
TERMINAL = ("completed", "failed", "cancelled_before_start")


def strata_contract() -> dict:
    return dict(STATE_CONTRACT, read_versions=[1], write_versions=[1])


def _err(code: int, message: str, **extra) -> web.Response:
    body = {"error": {"code": code, "message": message,
                      "type": "invalid_request_error" if code < 500 else "server_error", **extra}}
    return web.json_response(body, status=code)


class _Op:
    def __init__(self, op_id, owner, engine_id, epoch, seq, action, slot, filename):
        self.op_id, self.owner, self.engine_id, self.epoch = op_id, owner, engine_id, epoch
        self.seq, self.action, self.slot, self.filename = seq, action, slot, filename
        self.status, self.result, self.error, self.kv_gen = "queued", None, "", None

    def terminal(self) -> bool:
        return self.status in TERMINAL

    def to_json(self) -> dict:
        return {"op_id": self.op_id, "engine_id": self.engine_id, "owner": self.owner,
                "engine_epoch": self.epoch, "owner_seq": self.seq, "action": self.action,
                "status": self.status, "slot": self.slot, "filename": self.filename,
                "kv_gen": self.kv_gen, "result": self.result, "error": self.error}


class StrataServe(FakeEngine):
    """`server.py` 90ea30e85 com np=1 e `--slot-save-path` (contrato publicado)."""

    def __init__(self, name, directory, *, model="qwen4-35b-a3b-iq3-xxs", engine_id=None,
                 op_owner="proxy", api_key="", n_ctx=262144, **kw):
        super().__init__(name, directory, np=1, n_ctx=n_ctx, **kw)
        self.model = model
        self.aliases: list[str] = []
        self.engine_id = engine_id or model          # default real: o id do modelo carregado
        self.op_owner = op_owner
        self.api_key = api_key
        self.engine_epoch = str(uuid.uuid4())
        self.loaded = True
        self.slot_save = True                        # False = sem --slot-save-path (501, sem contrato)
        self.kv_gen = 0
        self.in_use = 0                              # prompt do ultimo pedido (o que /slots mostra)
        self.ops: dict[str, _Op] = {}
        self.acked: dict[str, int] = {}
        self.fifo = asyncio.Lock()
        self.waiting = 0
        self.max_waiting = 0
        self.unbounded: list[dict] = []
        self.not_found: list[str] = []
        self.headers_seen: list[dict] = []
        self.files_written: list[str] = []
        #: be4367b6: `slot_held` e `/slots.held_tokens` NAO zeram no restart da Strata.
        self.held_tokens: dict[int, int] = {}
        #: `slot_held[b]` do motor (nao zera no restart da Strata be4367b6)
        self.slot_held: list[int] = []
        #: True = restart imediatamente antes do POST de slot-op (injetar 409 OLD_EPOCH)
        self.restart_on_action = False
        #: True = engine_epoch gira no restart e pedidos com epoch antiga levam
        #: 409 `OLD_EPOCH` / `ENGINE_RESTART_ERROR`. Default False = fiel a 90ea30e85.
        self.epoch_restart_error = False

    # ---- ciclo de vida -------------------------------------------------------------
    async def start(self):
        app = web.Application()
        app.router.add_get("/health", self.health_ep)
        app.router.add_get("/props", self.props)
        app.router.add_get("/slots", self.slots)
        app.router.add_get("/slot-operations", self.capability)
        app.router.add_get("/slot-operations/{op_id}", self.operation)
        app.router.add_post("/slot-operations/{op_id}/ack", self.ack)
        app.router.add_post("/slots/{slot}", self.action)
        app.router.add_post("/tokenize", self.tokenize)
        app.router.add_post("/v1/completions", self.v1_completions)
        app.router.add_post("/completion", self.raw_completion)
        app.router.add_post("/v1/chat/completions", self._chat)
        app.router.add_route("*", "/{tail:.*}", self.not_found_ep)
        self.runner = web.AppRunner(app, handler_cancellation=True)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        return self

    def _old_epoch_response(self):
        return web.json_response({"error": {"code": 409, "message": "OLD_EPOCH: engine restarted",
                                            "type": "ENGINE_RESTART_ERROR",
                                            "errcode": "OLD_EPOCH"}}, status=409)

    def restart(self, epoch=None) -> str:
        """Reinicio do SERVIDOR: epoch nova, ledger novo, KV vazio (o restart so' do motor mantem a epoch)."""
        self.engine_epoch = epoch or str(uuid.uuid4())
        self.ops.clear()
        self.acked.clear()
        self.slot_tokens = {0: []}
        self.in_use = 0
        # Ressalva be4367b6: `slot_held`/`/slots.held_tokens` sobrevivem ao restart.
        if self.epoch_restart_error:
            self.held_tokens[0] = max(1, self.held_tokens.get(0, 0) or 4096)
        return self.engine_epoch

    # ---- auxiliares ----------------------------------------------------------------
    def _authorized(self, request) -> bool:
        if not self.api_key:
            return True
        auth = request.headers.get("Authorization", "")
        given = auth[7:].strip() if auth.lower().startswith("bearer ") else request.headers.get("x-api-key", "")
        return given == self.api_key

    def _deny(self):
        return web.json_response({"error": {"type": "authentication_error",
                                            "message": "missing or wrong API key"}}, status=401)

    def contract(self) -> dict | None:
        return strata_contract() if self.slot_save else None

    async def not_found_ep(self, request):
        self.not_found.append(f"{request.method} {request.path}")
        return web.json_response({"error": {"message": "not found"}}, status=404)

    # ---- leituras ------------------------------------------------------------------
    async def health_ep(self, request):
        if not self.loaded:
            return web.json_response({"error": {"code": 503, "message": "Loading model...",
                                                "type": "server_error"}}, status=503)
        return web.json_response({"status": "ok", "max_context": self.n_ctx, "model": self.model,
                                  "family": "qwen4", "images": False, "api_key": bool(self.api_key),
                                  "image_generation": False, "loaded": True, "service": "strata"})

    async def props(self, request):
        if not self._authorized(request):
            return self._deny()
        asked = request.query.get("model", self.model)
        if asked not in (self.model, *self.aliases):
            return web.json_response({"error": {"message": "model not found"}}, status=404)
        props = {"default_generation_settings": {"n_ctx": self.n_ctx, "params": {"n_predict": -1}},
                 "total_slots": 1, "n_ctx": self.n_ctx, "n_slots": 1, "n_ctx_slot": self.n_ctx,
                 "model_alias": self.model, "chat_template": "", "modalities": {"vision": False},
                 "models_autoload": True, "is_sleeping": False, "model_path": self.gguf,
                 "build_info": "Strata fake-90ea30e85"}
        if self.contract() is not None:
            props["state_contract"] = self.contract()
        return web.json_response(props)

    async def slots(self, request):
        if not self._authorized(request):
            return self._deny()
        row = {
            "id": 0, "n_ctx": self.n_ctx, "is_processing": bool(self.busy),
            "n_prompt_tokens": self.in_use, "n_cached_tokens": self.in_use, "has_media": False,
            "kv_capacity": {"seq_cells": 0, "seq_exclusive_cells": 0, "known": False},
            "n_prefix_shared": 0, "kv_gen": self.kv_gen}
        if self.epoch_restart_error:
            row["held_tokens"] = self.held_tokens.get(0, 0)
        return web.json_response([row])

    async def capability(self, request):
        if not self._authorized(request):
            return self._deny()
        if not self.slot_save:
            return web.json_response({"error": {"code": 501, "message":
                                                "slot operation protocol is disabled (no --slot-save-path)"}},
                                     status=501)
        cap = {"capability": "op_id-terminal-v1", "engine_id": self.engine_id,
               "engine_epoch": self.engine_epoch, "owner": self.op_owner,
               "next_seq": self.acked.get(self.op_owner, 0) + 1, "kv_gen": {"0": self.kv_gen}}
        cap["state_contract"] = self.contract()
        return web.json_response(cap)

    async def operation(self, request):
        if not self._authorized(request):
            return self._deny()
        op = self.ops.get(request.match_info["op_id"])
        if op is None:
            return web.json_response({"error": {"code": 404, "message": "unknown slot operation"}}, status=404)
        return web.json_response(op.to_json())

    # ---- operacoes de slot -----------------------------------------------------------
    def _submit(self, req, action, slot, filename):
        op_id, who = req.get("op_id"), req.get("owner") or self.op_owner
        seq = req.get("owner_seq")
        seq = seq if type(seq) is int else 0
        engine_id = req.get("engine_id") or self.engine_id
        epoch = req.get("engine_epoch") or self.engine_epoch
        try:
            ok_uuid = isinstance(op_id, str) and str(uuid.UUID(op_id)) == op_id.lower()
        except ValueError:
            ok_uuid = False
        if not ok_uuid or seq <= 0:
            return "conflict", None
        found = self.ops.get(op_id)
        if found is not None:
            same = (found.owner == who and found.seq == seq
                    and (found.action, found.slot, found.filename) == (action, slot, filename))
            return ("exact_retry" if same else "conflict"), found
        if who != self.op_owner or engine_id != self.engine_id or epoch != self.engine_epoch:
            if self.epoch_restart_error and epoch != self.engine_epoch:
                return "old_epoch", None
            return "conflict", None
        last = self.acked.get(who, 0)
        if seq != last + 1:
            return "conflict", None
        if any(o.owner == who and not o.terminal() for o in self.ops.values()):
            return "conflict", None
        op = _Op(op_id, who, engine_id, epoch, seq, action, slot, filename)
        self.ops[op_id] = op
        return "created", op

    def _fail(self, op, code, message, **extra):
        resp = _err(code, message, **extra)
        if op is not None:
            op.status, op.result, op.error = "failed", json.loads(resp.text), message
        return resp

    async def action(self, request):
        if not request.headers.get("Content-Type", "").startswith("application/json"):
            return web.json_response({"error": {"message": "send application/json"}}, status=415)
        if not self._authorized(request):
            return self._deny()
        req = await request.json()
        req = req if isinstance(req, dict) else {}
        action = request.query.get("action", "")
        raw = request.match_info["slot"]
        if not self.slot_save:
            return _err(501, "slot save/restore is disabled (start the server with --slot-save-path DIR)")
        if raw.strip() != "0":
            return _err(400, f"invalid slot ID {raw!r}: this server has slot 0")
        if action not in ("save", "restore"):
            self.events.append(("erase_refused" if action == "erase" else "action_refused", action))
            return _err(400, "action must be save or restore")
        filename = req.get("filename")
        if not isinstance(filename, str) or not filename or "/" in filename or "\\" in filename \
                or filename.startswith("."):
            return _err(400, "filename must be a plain file name")
        op, tracked = None, False
        if any(req.get(k) is not None for k in ("op_id", "owner_seq", "engine_epoch")):
            if self.restart_on_action:
                self.restart_on_action = False
                self.restart()
            code, op = self._submit(req, action, 0, filename)
            if code == "old_epoch":
                return self._old_epoch_response()
            if code == "conflict":
                return _err(409, "stale sequence, epoch, owner, engine_id, op_id, or payload conflict")
            if code == "exact_retry":
                if not op.terminal():
                    return web.json_response({"op": op.to_json()}, status=202)
                return web.json_response({**(op.result or {}), "op": op.to_json()})
            tracked = True
        path = Path(self.directory) / filename
        if action == "restore" and not path.exists():
            return self._fail(op if tracked else None, 404, f"no saved session named {filename}")
        if not self.loaded:
            return self._fail(op if tracked else None, 503, "the model is not loaded")
        self.waiting += 1
        async with self.fifo:                         # espera o slot ficar ocioso (FIFO do servidor)
            self.waiting -= 1
            if tracked:
                op.status = "running"
            if self.fail == action:
                return self._fail(op if tracked else None, 409 if action == "restore" else 500,
                                  f"injected {action} failure", kind="io")
            gen = self.kv_gen
            if tracked:
                op.kv_gen = gen
            if action == "save":
                ids = list(self.slot_tokens.get(0) or [])
                nbytes = max(1, self.cost.kv_bytes(len(ids))) if self.snapshot_bytes else 64
                blob = MAGIC + json.dumps(ids).encode()
                path.write_bytes(blob.ljust(max(nbytes, len(blob)), b" "))
                nbytes = path.stat().st_size
                ms = round(self.cost.save_s(nbytes) * 1000, 3)
                await self._spend(ms / 1000)
                self.files_written.append(filename)
                self.saves[filename] = {"tokens": len(ids), "bytes": nbytes, "ms": ms, "slot": 0}
                self.events.append(("save", filename, len(ids)))
                body = {"id_slot": 0, "filename": filename, "n_saved": len(ids), "n_written": nbytes,
                        "kv_gen": gen, "timings": {"save_ms": ms}}
            else:
                blob = path.read_bytes()
                if not blob.startswith(MAGIC):
                    return self._fail(op if tracked else None, 400, "not a Strata session file",
                                      kind="format")
                ids = json.loads(blob[len(MAGIC):].decode().rstrip())
                ms = round(self.cost.restore_s(len(blob)) * 1000, 3)
                await self._spend(ms / 1000)
                self.slot_tokens[0] = list(ids)
                self.slot_held = list(ids)
                self.kv_gen += 1                     # restore muda o KV: kv_gen avanca
                self.restores[filename] = {"tokens": len(ids), "bytes": len(blob), "ms": ms, "slot": 0}
                self.events.append(("restore", filename, len(ids)))
                body = {"id_slot": 0, "filename": filename, "n_restored": len(ids), "n_read": len(blob),
                        "kv_gen": self.kv_gen, "timings": {"restore_ms": ms}}
        if tracked:
            op.status, op.result = "completed", body
            return web.json_response({**body, "op": op.to_json()})
        return web.json_response(body)

    async def ack(self, request):
        if not self._authorized(request):
            return self._deny()
        req = await request.json()
        req = req if isinstance(req, dict) else {}
        seq = req.get("owner_seq")
        if type(seq) is not int or seq <= 0:
            return web.json_response({"error": {"code": 400, "message": "owner_seq must be a positive integer"}},
                                     status=400)
        who = req.get("owner")
        if who != self.op_owner or req.get("engine_id") != self.engine_id:
            return web.json_response({"error": {"code": 409, "message":
                                                "engine_id or owner does not match this endpoint"}}, status=409)
        if req.get("engine_epoch") != self.engine_epoch:
            if self.epoch_restart_error:
                return self._old_epoch_response()
            return web.Response(status=204)          # old_epoch: nada muda
        op = self.ops.get(request.match_info["op_id"])
        if op is None:
            if seq <= self.acked.get(who, 0):
                return web.Response(status=204)      # repetido
            return web.json_response({"error": {"code": 404, "message": "unknown slot operation"}}, status=404)
        if op.owner != who or op.seq != seq:
            return web.json_response({"error": {"code": 404, "message": "unknown slot operation"}}, status=404)
        if not op.terminal():
            return web.json_response({"error": {"code": 409, "message": "operation is not terminal"}}, status=409)
        self.acked[who] = seq
        del self.ops[op.op_id]
        self.last_acked = seq
        return web.Response(status=204)

    # ---- tokenize / completions --------------------------------------------------------
    async def tokenize(self, request):
        if not self._authorized(request):
            return self._deny()
        body = await request.json()
        self.events.append(("tokenize", body))
        if "content" in body:
            body = {**body, "prompt": body["content"]}
        if ("prompt" in body) == ("messages" in body):
            return web.json_response({"error": {"type": "invalid_request_error", "message":
                                                "send a 'prompt' (a plain text) or a chat 'messages' "
                                                "conversation - not both, not neither"}}, status=400)
        ids = (messages_tokens([{"role": "user", "content": body["prompt"]}]) if "prompt" in body
               else self._prompt_ids(body))
        return web.json_response({"count": len(ids), "tokens": ids, "max_model_len": self.n_ctx,
                                  "token_strs": None})

    async def raw_completion(self, request):
        self.not_found.append("POST /completion")
        return web.json_response({"error": {"message": "raw completion requires hy4-flash"}}, status=404)

    async def v1_completions(self, request):
        if not self._authorized(request):
            return self._deny()
        body = await request.json()
        self.events.append(("v1_completions", body))
        if not isinstance(body.get("prompt"), str):
            return web.json_response({"error": {"type": "invalid_request_error",
                                                "message": "prompt must be a string"}}, status=400)
        cap = body.get("max_tokens")
        if cap in (None, 0, -1):
            # core.token_limit: 0/-1 = sem teto; o servidor gera ate' encher o contexto
            self.unbounded.append(body)
        return web.json_response({"id": "cmpl-fake", "object": "text_completion",
                                  "choices": [{"text": "", "index": 0, "finish_reason": "length"}]})

    def _prompt_ids(self, body) -> list[int]:
        if self.chat_tokens == "tokenize":
            return list(self.tokens)
        return messages_tokens(body.get("messages")) or list(self.tokens)

    async def _chat(self, request):
        if not self._authorized(request):
            return self._deny()
        body = await request.json()
        self.headers_seen.append({k.lower(): v for k, v in request.headers.items()})
        self.requests.append({"headers": dict(request.headers), "body": body})
        pin = body.get("id_slot")
        if pin is not None and pin != 0:
            return web.json_response({"error": {"type": "invalid_request_error", "message":
                                                f"id_slot {pin} is out of range (the server has 1 slot(s): 0..0)"}},
                                     status=400)
        if body.get("cache_prompt") not in (None, True, False):
            return web.json_response({"error": {"type": "invalid_request_error",
                                                "message": "cache_prompt must be true or false"}}, status=400)
        prompt = self._prompt_ids(body)
        queued = self.fifo.locked()                   # so' conta fila quando o slot esta' ocupado
        if queued:
            self.waiting += 1
            self.max_waiting = max(self.max_waiting, self.waiting)
        async with self.fifo:                         # np=1: um pedido por vez dentro da engine
            if queued:
                self.waiting -= 1
            cached = 0 if body.get("cache_prompt") is False else lcp(prompt, self.slot_tokens.get(0, []))
            predicted = int(body.get("max_tokens") or 3)
            timings = self.cost.timings(len(prompt), cached, predicted)
            self.chats.append({"slot": 0, **timings, "predicted_n": predicted})
            self.busy.add(0)
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            try:
                if self.delay:
                    await asyncio.sleep(self.delay)
                await self._spend((timings["prompt_ms"] + timings["predicted_ms"]) / 1000)
            finally:
                self.busy.discard(0)
                self.active -= 1
                self.in_use = len(prompt)
                self.slot_tokens[0] = prompt + [0] * predicted
                self.slot_held = list(self.slot_tokens[0])
                self.kv_gen += 1
        out = {"id": "chatcmpl-fake", "object": "chat.completion", "model": self.model,
               "id_slot": 0, "backend": self.name,
               "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "length"}],
               "usage": {"prompt_tokens": len(prompt), "completion_tokens": predicted},
               "timings": timings}
        if body.get("stream"):
            return await self._stream(request, timings)
        return web.json_response(out)
