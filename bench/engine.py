"""Engine falsa (llama-server) da bancada — teste de primeira classe (TESTES §4.2).

Fala o contrato que o pool-proxy usa de verdade contra a engine, com o custo do
`CostModel` em vez de `sleep` de parede:

| rota | uso no pool-proxy |
|---|---|
| `GET /health` | health loop (`app._health`) |
| `GET /props` | contrato do handoff (GGUF, n_ctx, total_slots) |
| `GET /slots` | probe exp24 / slotselect (`prompt_n`, `cache_n`, `is_processing`) |
| `POST /tokenize`, `POST /apply-template` | handoff (tokens + prova de template) |
| `POST /completion` | prefill sem decode do handoff (`n_predict: 0`) |
| `POST /v1/chat/completions` | forward normal (JSON ou SSE mínimo) |
| `POST /slots/{n}?action=save|restore|erase` | protocolo de operação de slot |
| `GET /slot-operations` (+`/{op}`, `POST .../ack`) | capability + envelope terminal |
| `GET /metrics` | Prometheus mínimo (`prompt_tokens_total`, `n_busy_slots`, ...) |

Opções que reproduzem o `/slots` real das engines do parque (t2395/t2405/t2409):

* `kv_capacity = True` — cada linha de `/slots` leva o bloco `kv_capacity` (ocupação real do
  KV, publicado mesmo sem tarefa), como o 35B faz;
* `restored_taskless = True` — slot restaurado (`POST /slots/{n}?action=restore`) fica **sem
  os contadores de tarefa** (`prompt_n`/`cache_n`/`n_cached_tokens`) até servir um turno: é o
  caso "sessão restaurada e ainda não servida" do BUG-1 da t2393. A lista `taskless` é
  pública (o teste pode inspecionar/forçar);
* `wire_contract = {...}` ou `state_layout = "ss-…"` — contrato de estado anunciado em
  `/props` e `/slot-operations` (F-055: identificador derivado do layout do blob).

O `SlotEngine` que vivia em `tests/test_handoff.py:16` foi movido para cá; aquela
classe passa a ser um alias (`from bench.engine import FakeEngine as SlotEngine`)
para os testes existentes não mudarem.

Determinismo: nenhuma espera real. Com `latency=True` (default) o custo é gasto no
relógio injetado (`bench.clock.VirtualClock`), então `timings` e o instante lógico
batem com o `CostModel`; sem relógio, o custo só aparece nos `timings`.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

from aiohttp import web

from .cost import PROFILE_3090_27B, CostModel

CHARS_PER_TOKEN = 4.0


def _stable_tokens(text: str) -> list[int]:
    """Tokeniza por bloco de 4 chars com id estável (hash) — mesmo prefixo, mesmos ids."""
    out = []
    for i in range(0, len(text), int(CHARS_PER_TOKEN)):
        chunk = text[i:i + int(CHARS_PER_TOKEN)].encode("utf-8", "replace")
        out.append(int.from_bytes(hashlib.md5(chunk).digest()[:2], "big"))
    return out


def message_parts(messages) -> list[str]:
    parts = []
    for m in messages or []:
        content = m.get("content") if isinstance(m, dict) else None
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts.extend(c.get("text", "") for c in content if isinstance(c, dict))
    return parts


def messages_text(messages) -> str:
    return "\n".join(message_parts(messages))


def messages_tokens(messages) -> list[int]:
    """Tokens por mensagem (nao por texto corrido): o prefixo de um turno novo casa."""
    tokens: list[int] = []
    for part in message_parts(messages):
        tokens.extend(_stable_tokens(part))
    return tokens


def lcp(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


BLOCK = 256


def make_contract(layout: str = "", *, version: int = 4,
                  base: str = "upstream-v1.0.0-rotation",
                  family: str = "mainline-v1.0.0+fork",
                  name: str = "mainline-v1.0.0+fork-build") -> dict:
    """Contrato de estado como o engine real publica (t2405/F-055).

    Com `layout` (`"ss-<16 hex>"`) o identificador entra explícito em `state_layout` **e** como
    sufixo do `kv_layout` (`<base>+ss-…`) — exatamente o formato do fork. Sem ele, é o contrato
    da mainline (v4) sem identificador de layout (blob legado do ponto de vista do F-055).
    """
    kv = base + ("+" + layout if layout else "")
    out = {"contract": name, "family": family, "state_version": version,
           "read_versions": [version], "write_versions": [version], "kv_layout": kv}
    if layout:
        out["state_layout"] = layout
        out["state_layout_descriptor"] = f"container={version}"
    return out


def block_hashes(tokens: list[int], block: int = BLOCK) -> list[str]:
    """Hash por bloco de `block` tokens (contrato do `prefix_hash` do engine exp24)."""
    return [hashlib.sha256(repr(tokens[i:i + block]).encode()).hexdigest()[:16]
            for i in range(0, len(tokens), block)]


class FakeEngine:
    """llama-server falso com KV por slot, custo modelado e falhas injetáveis.

    Falhas (`engine.fail = <nome>`): `prefill`, `save`, `restore`, `partial`, `busy`,
    `decode`, `decode_body`, `slots`, `refuse`, `gguf`, `tokens`, `hash`, `cache`, `restart`.
    `slots` = engine subindo: `/slots` responde 500 sem sair da lista de saude.
    """

    def __init__(self, name: str, directory, profile: CostModel = PROFILE_3090_27B, *,
                 clock=None, np: int = 1, n_ctx: int = 131072, gguf: str | None = None,
                 latency: bool = True) -> None:
        self.name = name
        self.directory = Path(directory)
        self.cost = profile
        self.clock = clock
        self.latency = latency and clock is not None
        self._np = int(np)
        self.n_ctx = n_ctx
        self.gguf = gguf or f"/models/{name}.gguf"
        # observável pelos cenários
        self.events: list[tuple] = []
        self.requests: list[dict] = []
        self.chats: list[dict] = []
        self.saves: dict[str, dict] = {}
        self.restores: dict[str, dict] = {}
        self.active = 0
        self.max_active = 0
        self.total_prefill_tokens = 0
        self.total_decode_tokens = 0
        self.total_saved_bytes = 0
        # contrato/injeção
        self.fail = ""
        # t2446: quantas leituras de `/slots` ficaram penduradas (`fail="slots_hang"`).
        self.slots_hung = 0
        self.tokens = list(range(16))
        # tokenizador do /tokenize e dos prompts de /chat: "messages" (hash do texto) ou
        # "tokenize" (usa `self.tokens`, como os testes de contrato do handoff esperam)
        self.chat_tokens = "messages"
        # estilo do snapshot: legado (b"state" + b".dft" + b".ckpt", 14 bytes, como o
        # SlotEngine original esperado por testes de contrato) ou por MB (kv_bytes_per_token)
        self.snapshot_bytes = False
        self.delay = 0.0              # espera de parede real (compatibilidade com tests/conftest.Fake)
        self.cache_n: int | None = None
        self.prefilled = None
        self.prefilling = asyncio.Event()
        self.pause: asyncio.Event | None = None
        self.engine_epoch = "fake-epoch"   # mesma epoch default do SlotEngine original
        self.engine_id = f"engine-{name}"
        # contrato exp24 (probe): /slots com `prefix_hash` em blocos + `n_cached_tokens` e
        # /v1/chat/completions/input_tokens. Sem isso o probe apenas tokeniza (t1393).
        self.exp24 = False
        self.last_acked = 0
        self.operations: dict[str, dict] = {}
        self.restarts = 0
        # t2409: `/slots` fiel ao parque — bloco `kv_capacity` (ocupação real do KV, mesmo sem
        # tarefa) e a opção "slot restaurado sem tarefa" (o caso do BUG-1 da t2393).
        self.kv_capacity = False
        self.restored_taskless = False
        self.taskless: set[int] = set()
        # t2409 (t2405 sug. 3): contrato de estado anunciado em `/props` e `/slot-operations`.
        # `wire_contract` = contrato completo; `state_layout` = atalho só com o identificador.
        self.wire_contract: dict | None = None
        self.state_layout = ""
        # S3 /pd: estado configuravel do endpoint de teto de prompt (contrato fork/Strata).
        self.pd_calls: list[dict] = []
        self.pd_get_status = 200
        self.pd_post_status = 200
        self.pd_bad_body = False
        self.pd_delay = 0.0
        self.pd_n_batch: int | None = None
        self.pd_n_ubatch: int | None = None
        self.pd_doc = {
            "effective_prompt_cap": 0, "boot_id": "boot-1", "n_decoding": 2,
            "n_prompting": 1, "oldest_prompt_wait_ms": 0.0,
            "itl_p50_ms": None, "itl_p99_ms": None, "itl_samples": 0,
            "itl_window_ms": None,
        }
        # KV residente por slot
        self.slot_tokens: dict[int, list[int]] = {i: [] for i in range(np)}
        self.slot_last_used: dict[int, int] = {i: 0 for i in range(np)}
        self._use_seq = 0
        self.busy: set[int] = set()
        self.runner: web.AppRunner | None = None
        self.url = ""

    @property
    def np(self) -> int:
        return self._np

    @np.setter
    def np(self, value: int) -> None:
        """Trocar `np` depois de criada redimensiona o KV por slot (os testes fazem isso)."""
        value = int(value)
        self._np = value
        for name in ("slot_tokens", "slot_last_used"):
            table = getattr(self, name, None)
            if isinstance(table, dict):
                setattr(self, name, {i: table.get(i, [] if name == "slot_tokens" else 0) for i in range(value)})
        if isinstance(getattr(self, "busy", None), set):
            self.busy = {i for i in self.busy if i < value}
        if isinstance(getattr(self, "taskless", None), set):
            self.taskless = {i for i in self.taskless if i < value}

    # ---- ciclo de vida -----------------------------------------------------------
    async def start(self) -> "FakeEngine":
        app = web.Application()
        app.router.add_get("/health", self.health_ep)
        app.router.add_post("/v1/chat/completions", self._chat)
        app.router.add_post("/v1/chat/completions/input_tokens", self.input_tokens)
        app.router.add_get("/props", self.props)
        app.router.add_get("/slots", self.slots)
        app.router.add_post("/apply-template", self.template)
        app.router.add_post("/tokenize", self.tokenize)
        app.router.add_post("/completion", self.completion)
        app.router.add_post("/slots/{slot}", self.action)
        app.router.add_get("/slot-operations", self.capability)
        app.router.add_get("/slot-operations/{op_id}", self.operation)
        app.router.add_post("/slot-operations/{op_id}/ack", self.ack)
        app.router.add_get("/metrics", self.metrics_ep)
        app.router.add_get("/pd", self.pd_get_ep)
        app.router.add_post("/pd", self.pd_post_ep)
        self.runner = web.AppRunner(app, handler_cancellation=True)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        return self

    async def stop(self) -> None:
        if self.runner is not None:
            await self.runner.cleanup()
            self.runner = None

    def restart(self, epoch: str | None = None) -> str:
        """Simula reinício do processo: epoch nova e KV residente perdido."""
        self.restarts += 1
        self.engine_epoch = epoch or f"{self.name}-epoch-{self.restarts}"
        self.slot_tokens = {i: [] for i in range(self.np)}
        self.busy.clear()
        self.slot_last_used = {i: 0 for i in range(self.np)}
        self.operations.clear()
        self.last_acked = 0
        self.taskless.clear()
        return self.engine_epoch

    # ---- custo -------------------------------------------------------------------
    async def _spend(self, seconds: float) -> None:
        if self.latency and seconds > 0:
            await self.clock.sleep(seconds)

    def _pick_slot(self, wanted=None, prompt: list[int] | None = None) -> int:
        """Slot explicito (`id_slot`) ou, como o llama-server, o slot livre com maior prefixo."""
        if isinstance(wanted, int) and 0 <= wanted < self.np:
            return wanted
        free = [i for i in range(self.np) if i not in self.busy] or list(range(self.np))
        if prompt:
            # llama-server: maior prefixo; empate -> slot vazio, depois o usado ha mais tempo
            return max(free, key=lambda i: (lcp(prompt, self.slot_tokens.get(i, [])),
                                            1 if not self.slot_tokens.get(i) else 0,
                                            -self.slot_last_used.get(i, 0), -i))
        return min(free, key=lambda i: (self.slot_last_used.get(i, 0), i))

    # ---- /health, /props, /slots, /metrics ---------------------------------------
    async def health_ep(self, request):
        status = 500 if self.fail == "health" else 200
        return web.json_response({"status": "ok" if status == 200 else "error"}, status=status)

    def announced_contract(self) -> dict | None:
        """Contrato de estado publicado nas duas rotas (`None` = engine sem anúncio)."""
        if self.wire_contract is not None:
            return self.wire_contract
        if self.state_layout:
            return make_contract(self.state_layout)
        return None

    async def props(self, request):
        payload = {"model_path": self.gguf, "total_slots": self.np, "n_ctx": self.n_ctx,
                   "model_alias": self.name}
        contract = self.announced_contract()
        if contract is not None:
            payload["state_contract"] = contract
        return web.json_response(payload)

    async def slots(self, request):
        if self.fail == "slots":
            # engine subindo/carregando: `/slots` ainda nao responde (o /health responde)
            return web.json_response({"error": "loading"}, status=500)
        if self.fail == "slots_hang":
            # t2446/F-148: engine que aceita a conexao e NUNCA responde o `/slots` (o caso
            # do LXC parado sem RST). Sem prazo no chamador o `await` fica preso para sempre.
            self.slots_hung += 1
            await asyncio.Event().wait()
        out = []
        for i in range(self.np):
            tokens = list(self.slot_tokens.get(i, []))
            taskless = i in self.taskless
            slot = {"id": i, "id_task": -1, "n_ctx": self.n_ctx,
                    "is_processing": self.fail == "busy" or i in self.busy,
                    "has_media": False,
                    "prompt_n": len(tokens), "cache_n": len(tokens)}
            if self.kv_capacity:
                # o engine publica a ocupação do KV mesmo sem tarefa (slot restaurado)
                slot["kv_capacity"] = {
                    "known": True, "scope": "attention_kv_stream", "unit": "cells",
                    "stream_id": i, "stream_count": self.np,
                    "capacity_cells": self.n_ctx, "used_cells": len(tokens),
                    "seq_cells": len(tokens), "seq_exclusive_cells": len(tokens)}
            if self.exp24:
                slot.update(prefix_hash=block_hashes(tokens), prefix_hash_block=BLOCK,
                            n_cached_tokens=len(tokens), n_checkpoints=0, ckpt_pos_max=-1)
            else:
                slot["prefix_hash"] = hashlib.sha256(repr(tokens[:32]).encode()).hexdigest()[:16]
            if taskless:
                # restaurado e ainda não servido: só o `kv_capacity` fala da ocupação
                for key in ("prompt_n", "cache_n", "n_cached_tokens", "n_prompt_tokens"):
                    slot.pop(key, None)
            out.append(slot)
        return web.json_response(out)

    async def metrics_ep(self, request):
        text = (
            "# TYPE prompt_tokens_total counter\n"
            f"prompt_tokens_total {self.total_prefill_tokens}\n"
            "# TYPE tokens_predicted_total counter\n"
            f"tokens_predicted_total {self.total_decode_tokens}\n"
            "# TYPE n_busy_slots gauge\n"
            f"n_busy_slots {len(self.busy)}\n"
            "# TYPE kv_save_bytes_total counter\n"
            f"kv_save_bytes_total {self.total_saved_bytes}\n"
        )
        return web.Response(text=text, content_type="text/plain")

    # ---- /pd (teto de prompt no lote misto) -----------------------------------
    async def pd_get_ep(self, request):
        self.pd_calls.append({"method": "GET", "path": request.path,
                              "headers": dict(request.headers)})
        if self.pd_delay:
            await asyncio.sleep(self.pd_delay)
        if self.pd_get_status != 200:
            return web.json_response({"error": "pd_status"}, status=self.pd_get_status)
        if self.pd_bad_body:
            return web.Response(text="nao-json", content_type="text/plain", status=200)
        doc = dict(self.pd_doc)
        if self.pd_n_batch is not None:
            doc["n_batch"] = self.pd_n_batch
        if self.pd_n_ubatch is not None:
            doc["n_ubatch"] = self.pd_n_ubatch
        return web.json_response(doc)

    async def pd_post_ep(self, request):
        body = await request.json()
        self.pd_calls.append({"method": "POST", "path": request.path,
                              "headers": dict(request.headers), "body": body})
        if self.pd_delay:
            await asyncio.sleep(self.pd_delay)
        if self.pd_post_status not in (200, 204):
            return web.json_response({"error": "pd_post_status"}, status=self.pd_post_status)
        self.pd_doc["effective_prompt_cap"] = int(body.get("max_prompt_tok", 0))
        if self.pd_post_status == 204:
            return web.Response(status=204)
        return web.json_response({"ok": True})

    # ---- tokenize / template -----------------------------------------------------
    async def template(self, request):
        body = await request.json()
        self.events.append(("template", body))
        return web.json_response({"prompt": "templated"})

    async def input_tokens(self, request):
        """Contrato exp24 que o SlotProbe prefere: ids + prefix_hash em blocos do prompt."""
        if not self.exp24:
            return web.json_response({"error": "not found"}, status=404)
        body = await request.json()
        tokens = messages_tokens(body.get("messages"))
        self.events.append(("input_tokens", body))
        return web.json_response({"input_tokens": len(tokens), "ids": tokens,
                                  "prefix_hash": block_hashes(tokens), "prefix_hash_block": BLOCK})

    async def tokenize(self, request):
        return web.json_response({"tokens": list(self.tokens)})

    # ---- prefill (handoff) /completion ------------------------------------------
    async def completion(self, request):
        body = await request.json()
        self.events.append(("prefill", body))
        prompt = list(body.get("prompt") or [])
        slot = self._pick_slot(body.get("id_slot"))
        self.prefilled = prompt
        if body.get("cache_prompt") is False:
            cached = 0
        else:
            cached = self.cache_n if self.cache_n is not None else lcp(prompt, self.slot_tokens.get(slot, []))
        timings = self.cost.timings(len(prompt), cached, int(body.get("n_predict") or 0))
        self.total_prefill_tokens += timings["prompt_n"] - timings["cache_n"]
        self.total_decode_tokens += int(body.get("n_predict") or 0)
        await self._spend((timings["prompt_ms"] + timings["predicted_ms"]) / 1000)
        self.slot_tokens[slot] = prompt + [0] * int(body.get("n_predict") or 0)
        self.prefilling.set()
        if self.pause:
            await self.pause.wait()
        status = 500 if self.fail == "prefill" else 200
        return web.json_response({"content": "", "timings": timings}, status=status)

    # ---- forward /v1/chat/completions -------------------------------------------
    async def _chat(self, request):
        body = await request.json()
        self.requests.append({"headers": dict(request.headers), "body": body})
        if self.fail == "decode":
            return web.json_response({"error": "failed"}, status=500)
        if self.fail == "decode_body":
            response = web.StreamResponse(headers={"Content-Length": "999"})
            await response.prepare(request)
            await response.write(b"truncated")
            request.transport.close()
            return response
        prompt = (list(self.tokens) if self.chat_tokens == "tokenize"
                  else messages_tokens(body.get("messages")))
        if not prompt:
            prompt = list(self.tokens)
        slot = self._pick_slot(body.get("id_slot"), prompt)
        if body.get("cache_prompt") is False:
            cached = 0
        else:
            cached = self.cache_n if self.cache_n is not None else lcp(prompt, self.slot_tokens.get(slot, []))
        predicted = int(body.get("max_tokens") or body.get("n_predict") or 3)
        timings = self.cost.timings(len(prompt), cached, predicted)
        self.chats.append({"slot": slot, **timings, "predicted_n": predicted})
        if self.cache_n is not None and self.fail == "cache":
            timings = {**timings, "cache_n": self.cache_n}
        self.total_prefill_tokens += timings["prompt_n"] - timings["cache_n"]
        self.total_decode_tokens += predicted
        self.busy.add(slot)
        self._use_seq += 1
        self.slot_last_used[slot] = self._use_seq
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if self.delay:                # espera REAL (só quando o teste pede: np2/contention)
                await asyncio.sleep(self.delay)
            await self._spend((timings["prompt_ms"] + timings["predicted_ms"]) / 1000)
            if body.get("stream"):
                return await self._stream(request, timings)
            return web.json_response({"backend": self.name, "choices": [], "timings": timings})
        finally:
            self.busy.discard(slot)
            self.active -= 1
            self.slot_tokens[slot] = prompt + [0] * predicted
            self.taskless.discard(int(slot))     # serviu turno: volta a publicar a tarefa

    async def _stream(self, request, timings):
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        for i in range(3):
            chunk = {"choices": [{"delta": {"content": f"{self.name}{i}"}}],
                     "timings": timings if i == 2 else {"cache_n": timings["cache_n"]}}
            await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())
        await resp.write(b"data: [DONE]\n\n")
        return resp

    # ---- protocolo de operação de slot (slotops.py) ------------------------------
    async def capability(self, request):
        payload = {"capability": "op_id-terminal-v1", "engine_epoch": self.engine_epoch,
                   "engine_id": self.engine_id, "owner": "pool-proxy",
                   "next_seq": self.last_acked + 1}
        contract = self.announced_contract()
        if contract is not None:
            payload["state_contract"] = contract
        return web.json_response(payload)

    async def operation(self, request):
        op_id = request.match_info["op_id"]
        if op_id not in self.operations:
            return web.json_response({"error": "unknown"}, status=404)
        return web.json_response(self.operations[op_id])

    async def ack(self, request):
        body = await request.json()
        if (body.get("engine_epoch") != self.engine_epoch or type(body.get("owner_seq")) is not int
                or body.get("owner") != "pool-proxy" or body.get("engine_id") != self.engine_id):
            return web.json_response({"error": "identity claims required"}, status=400)
        op_id = request.match_info["op_id"]
        op = self.operations.get(op_id)
        if not op:
            return web.Response(status=204)
        if op["status"] not in {"completed", "failed", "cancelled_before_start"}:
            return web.json_response({"error": "not terminal"}, status=409)
        if body["owner_seq"] != op["owner_seq"]:
            return web.json_response({"error": "sequence mismatch"}, status=409)
        self.last_acked = max(self.last_acked, op["owner_seq"])
        del self.operations[op_id]
        return web.Response(status=204)

    async def action(self, request):
        op = request.query["action"]
        b = await request.json()
        if op in ("save", "restore", "erase"):
            required = {"op_id", "engine_epoch", "owner_seq", "owner", "engine_id"}
            if op in ("save", "restore"):
                required.add("filename")
            if set(b) != required or b.get("owner") != "pool-proxy" or b.get("engine_id") != self.engine_id:
                return web.json_response({"error": "wire shape or identity mismatch"}, status=409)
            op_id = b.get("op_id")
            if not op_id:
                return web.json_response({"error": "op id required"}, status=409)
            if op_id in self.operations:
                return web.json_response(self.operations[op_id])
            if b.get("engine_epoch") != self.engine_epoch or b.get("owner_seq") != self.last_acked + 1:
                return web.json_response({"error": "stale sequence or epoch"}, status=409)
            slot = int(request.match_info["slot"])
            if self.fail == op:
                envelope = {"op_id": op_id, "engine_id": self.engine_id, "engine_epoch": self.engine_epoch,
                            "owner": "pool-proxy", "owner_seq": b["owner_seq"], "action": op,
                            "slot": slot, "filename": b.get("filename", ""),
                            "status": "failed", "error": {"message": "injected"}}
                self.operations[op_id] = envelope
                return web.json_response(envelope)
            self._action_slot = slot
            result = await self.apply_action(op, b)
            envelope = {"op_id": op_id, "engine_id": self.engine_id, "engine_epoch": self.engine_epoch,
                        "owner": "pool-proxy", "owner_seq": b["owner_seq"], "action": op,
                        "slot": slot, "filename": b.get("filename", ""),
                        "status": "completed", "result": result}
            self.operations[op_id] = envelope
            return web.json_response(envelope)
        self._action_slot = int(request.match_info["slot"])
        return web.json_response(await self.apply_action(op, b))

    async def apply_action(self, op, b, slot: int | None = None) -> dict:
        # assinatura (op, body) como o SlotEngine original: testes fazem monkeypatch dela
        if slot is None:
            slot = getattr(self, "_action_slot", 0)
        self.events.append((op, b))
        if op == "erase":
            self.slot_tokens[slot] = []
            return {"n_erased": 1}
        path = self.directory / b["filename"]
        if op == "save":
            ids = list(self.slot_tokens.get(slot) or self.prefilled or [])
            tokens = len(ids)
            if self.snapshot_bytes:
                nbytes = max(1, self.cost.kv_bytes(tokens))
                path.write_bytes((b"state" * (nbytes // 5 + 1))[:nbytes])
                (self.directory / (b["filename"] + ".dft")).write_bytes(json.dumps(ids).encode())
                (self.directory / (b["filename"] + ".ckpt")).write_bytes(b"ckpt")
            else:                                   # legado: mesmo formato byte a byte do SlotEngine
                path.write_bytes(b"state")
                (self.directory / (b["filename"] + ".dft")).write_bytes(b".dft")
                (self.directory / (b["filename"] + ".ckpt")).write_bytes(b".ckpt")
                nbytes = 5
            ms = round(self.cost.save_s(nbytes) * 1000, 3)
            await self._spend(ms / 1000)
            self.total_saved_bytes += nbytes
            self.saves[b["filename"]] = {"tokens": tokens, "bytes": nbytes, "ms": ms, "slot": slot}
            return {"n_saved": tokens, "n_written": nbytes, "timings": {"save_ms": ms}}
        if op == "restore":
            if not path.exists():
                return {"n_restored": 0, "error": "missing"}
            nbytes = path.stat().st_size
            dft = self.directory / (b["filename"] + ".dft")
            if self.snapshot_bytes:
                try:
                    ids = json.loads(dft.read_text()) if dft.exists() else []
                except ValueError:
                    ids = []
                if not ids:
                    ids = list(range(nbytes // int(self.cost.kv_bytes_per_token)))
            else:                                   # legado: o .dft nao carrega tokens; usa o tokenizador
                ids = list(self.tokens)[:max(0, len(self.tokens) - 1)]
            if self.fail == "partial":
                ids = ids[:-1]
            tokens = len(ids)
            ms = round(self.cost.restore_s(nbytes) * 1000, 3)
            await self._spend(ms / 1000)
            self.slot_tokens[slot] = list(ids)
            if self.restored_taskless and tokens:
                # t2393 §3: restaurado e ainda não servido — `/slots` sem contadores de tarefa
                self.taskless.add(int(slot))
            self.restores[b["filename"]] = {"tokens": tokens, "bytes": nbytes, "ms": ms, "slot": slot}
            return {"n_restored": tokens, "timings": {"restore_ms": ms}}
        return {}
