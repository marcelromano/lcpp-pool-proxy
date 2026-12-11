"""ComfyUI como produto do pool (E2 esqueleto funcional + gancho de E3 multi-etapas).

* **Instancias por placa** (`comfyui-3090`, `comfyui-rx`, ...): cada uma e' um
  `ManagedBackend` com lease `exclusive` (o ComfyUI gerencia a propria VRAM com offload e
  nao divide placa com outro executor de midia).
* **Fila de jobs**: `POST /pool/media/comfy/jobs {workflow, prompt, priority}` -> `202 +
  job_id`. Nunca segura o cliente durante o job (video = minutos). O `hold` do produto vale
  para ENTRADA: o job espera a instancia subir dentro de `wait_s` por motivo; se estourar,
  o job falha com o motivo (o cliente reenvia).
* **Escolha de instancia**: placas aceitas pelo workflow, na ordem `instances`; prefere
  instancia ja' quente; depois a primeira cujo broker aceita o lease.
* **Etapas**: o grafo e' do ComfyUI (offload nativo, §3.3.2 opcao 1); o job publica o
  estagio corrente pelo `executing.node` mapeado via `stage_of` (class_type -> estagio).
  Estagios em processos separados (opcao 2) ficam para a E3 medida.
* **Kill switch**: arquivo `<kill_switch_dir>/<workflow>` recusa o workflow na entrada.
"""
from __future__ import annotations

import asyncio
import itertools
import json
import logging
import os
import sqlite3
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from ..config.media import MediaProductCfg
from .backend import ManagedBackend
from .presets import fits
from .product import ProductStats, Refusal
from .voice import admit

log = logging.getLogger("pool_proxy.media")

#: class_type do ComfyUI -> estagio declarado (heuristica; o workflow pode ter outros).
STAGE_OF = {
    "CLIPTextEncode": "text_encoder", "CLIPLoader": "text_encoder",
    "DualCLIPLoader": "text_encoder", "TextEncodeQwenImageEdit": "text_encoder",
    "KSampler": "diffusion", "KSamplerAdvanced": "diffusion", "SamplerCustomAdvanced": "diffusion",
    "UNETLoader": "diffusion", "CheckpointLoaderSimple": "diffusion",
    "VAEDecode": "vae", "VAEDecodeTiled": "vae", "VAELoader": "vae",
    "ImageUpscaleWithModel": "upscale", "UpscaleModelLoader": "upscale",
    "SaveImage": "save", "SaveAnimatedWEBP": "save", "SaveVideo": "save",
}
TERMINAL = ("done", "failed", "cancelled")


@dataclass
class ComfyJob:
    id: str
    workflow: str
    prompt: dict[str, Any]
    priority: int = 0
    state: str = "queued"          # queued -> starting -> running -> done|failed|cancelled
    instance: str = ""
    prompt_id: str = ""
    stage: str = ""
    reason: str = ""
    created: float = 0.0
    started: float | None = None
    finished: float | None = None
    cancel_requested: bool = False
    outputs: dict[str, Any] = field(default_factory=dict)

    def public(self) -> dict[str, Any]:
        return {"id": self.id, "workflow": self.workflow, "state": self.state,
                "instance": self.instance, "prompt_id": self.prompt_id, "stage": self.stage,
                "reason": self.reason, "priority": self.priority, "cancel_requested": self.cancel_requested,
                "queued_s": (round((self.started or self.finished or 0) - self.created, 3)
                             if (self.started or self.finished) else None),
                "run_s": (round(self.finished - self.started, 3)
                          if self.started and self.finished else None),
                "outputs": self.outputs}


class ComfyProduct:
    def __init__(self, cfg: MediaProductCfg, backends: dict[str, ManagedBackend],
                 session_getter: Callable[[], Any], *,
                 clock: Callable[[], float] = time.monotonic,
                 on_demand: Callable[[str], None] | None = None) -> None:
        self.on_demand = on_demand or (lambda product: None)
        #: VRAM por placa (override `media.cards`; senao o preset). Preenchido pelo servico.
        self.card_vram: dict[str, int] = {}
        self.cfg = cfg
        self.name = cfg.name
        self.kind = "comfy"
        self.backends = backends
        self.instances = [backends[i] for i in cfg.instances]
        self.session_getter = session_getter
        self.clock = clock
        self.jobs: dict[str, ComfyJob] = {}
        self.queue: asyncio.PriorityQueue | None = None
        self.workers: list[asyncio.Task] = []
        self.stats_ = ProductStats()
        self._sequence = itertools.count()

    def start(self) -> None:
        if not self.cfg.jobs_db:
            return
        with self._db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS comfy_jobs (product TEXT, id TEXT, data TEXT, "
                       "PRIMARY KEY(product, id))")
            rows = db.execute("SELECT data FROM comfy_jobs WHERE product=? ORDER BY rowid",
                              (self.name,)).fetchall()
        for (data,) in rows:
            job = ComfyJob(**json.loads(data))
            if job.state in ("starting", "running"):
                job.state, job.reason, job.finished = "failed", "pool_restarted", job.started or job.created
                self._save(job)
            elif job.state == "queued":
                if job.workflow not in self.cfg.workflows:
                    job.state, job.reason, job.finished = "failed", "unknown_workflow", self.clock()
                    self._save(job)
                else:
                    job.created = self.clock()
                    self._enqueue(job)
            self.jobs[job.id] = job
        self._gc()

    def _db(self):
        # Context manager closes as well as committing/rolling back.
        from contextlib import contextmanager

        @contextmanager
        def connect():
            db = sqlite3.connect(self.cfg.jobs_db, timeout=0.2)
            try:
                with db:
                    yield db
            finally:
                db.close()
        return connect()

    def _save(self, job: ComfyJob) -> None:
        if self.cfg.jobs_db:
            data = asdict(job)
            if job.state != "queued":
                data["prompt"] = {}  # no replay after dispatch; do not retain raw prompts
            with self._db() as db:
                db.execute("INSERT INTO comfy_jobs VALUES (?, ?, ?) "
                           "ON CONFLICT(product,id) DO UPDATE SET data=excluded.data",
                           (self.name, job.id, json.dumps(data)))

    def _enqueue(self, job: ComfyJob) -> None:
        self._ensure_workers()
        assert self.queue is not None
        self.queue.put_nowait((job.priority, next(self._sequence), job.id))

    # ---- entrada ------------------------------------------------------------
    def killed(self, workflow: str) -> bool:
        d = self.cfg.kill_switch_dir
        return bool(d) and os.path.exists(os.path.join(d, workflow))

    def candidates(self, workflow: str) -> list[ManagedBackend]:
        wf = self.cfg.workflows[workflow]
        inst = [b for b in self.instances if (not wf.cards or b.card in wf.cards)
                and (not wf.vram_mib or fits(b.card, wf.vram_mib, self.card_vram))]
        return sorted(inst, key=lambda b: (not b.warm, self.instances.index(b)))

    def submit(self, workflow: str, prompt: dict[str, Any], priority: int = 0) -> ComfyJob | Refusal:
        self.stats_.requests += 1
        if workflow not in self.cfg.workflows:
            why = Refusal("unknown_alias", 1, workflow)
        elif self.killed(workflow):
            why = Refusal("kill_switch", 3600, workflow)
        elif not isinstance(prompt, dict) or not prompt:
            why = Refusal("unknown_alias", 1, "prompt vazio")
        elif sum(1 for j in self.jobs.values() if j.state not in TERMINAL) >= self.cfg.max_jobs:
            why = Refusal("queue_full", self.cfg.retry_after_s)
        else:
            why = None
        if why is not None:
            self.stats_.refuse(why.reason)
            return why
        if self.cfg.workflows[workflow].video:
            priority = max(priority, 10)          # video = batch, depois de imagem
        job = ComfyJob(f"mj-{uuid.uuid4().hex}", workflow, prompt,
                       priority, created=self.clock())
        try:
            self._save(job)
        except sqlite3.Error:
            self.stats_.refuse("queue_storage")
            return Refusal("queue_storage", self.cfg.retry_after_s)
        self.jobs[job.id] = job
        self.on_demand(self.name)
        self._enqueue(job)
        self._gc()
        return job

    def cancel(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if job is None or job.state in TERMINAL:
            return False
        if job.state == "queued":
            job.state, job.finished = "cancelled", self.clock()
            try:
                self._save(job)
            except sqlite3.Error:
                job.state, job.finished = "queued", None
                return False
            return True
        job.cancel_requested = True
        return True

    def _gc(self, keep: int = 500) -> None:
        done = [j for j in self.jobs.values() if j.state in TERMINAL]
        excess = max(0, len(self.jobs) - keep)
        for j in sorted(done, key=lambda j: j.finished or 0)[:excess]:
            if self.cfg.jobs_db:
                try:
                    with self._db() as db:
                        db.execute("DELETE FROM comfy_jobs WHERE product=? AND id=?", (self.name, j.id))
                except sqlite3.Error:
                    log.exception("media: cannot prune ComfyUI jobs")
                    break
            self.jobs.pop(j.id, None)

    # ---- execucao -----------------------------------------------------------
    def _ensure_workers(self) -> None:
        if self.queue is None:
            self.queue = asyncio.PriorityQueue()
        self.workers = [w for w in self.workers if not w.done()]
        while len(self.workers) < max(1, len(self.instances)):
            self.workers.append(asyncio.ensure_future(self._worker()))

    async def _worker(self) -> None:
        assert self.queue is not None
        while True:
            _, _, job_id = await self.queue.get()
            job = self.jobs.get(job_id)
            if job is None or job.state != "queued":
                continue
            try:
                await self._run(job)
            except asyncio.CancelledError:
                job.state, job.reason, job.finished = "failed", "cancelled_by_pool", self.clock()
                raise
            except Exception as exc:     # noqa: BLE001 - um job nunca derruba o worker
                log.exception("media: job %s falhou", job.id)
                job.state, job.reason, job.finished = "failed", type(exc).__name__, self.clock()
                self.stats_.refuse("exception")
            finally:
                try:
                    self._save(job)
                except sqlite3.Error:
                    log.exception("media: cannot persist job %s", job.id)

    async def _pick(self, job: ComfyJob) -> tuple[ManagedBackend | None, Refusal | None]:
        last: Refusal | None = None
        for be in self.candidates(job.workflow):
            if be.inflight:
                last = Refusal("busy", self.cfg.retry_after_s, be.name)
                continue
            why = be.refusal()
            if why is None or why.reason == "loading":
                return be, None
            last = why
        # nenhuma livre agora: espera a primeira candidata dentro do orcamento do motivo
        cands = self.candidates(job.workflow)
        return (cands[0] if cands else None), last

    async def _run(self, job: ComfyJob) -> None:
        job.state = "starting"
        self._save(job)  # durable before any external effect
        if self.killed(job.workflow):
            job.state, job.reason, job.finished = "failed", "kill_switch", self.clock()
            return
        be, _ = await self._pick(job)
        if be is None:
            job.state, job.reason, job.finished = "failed", "unavailable", self.clock()
            self.stats_.refuse("unavailable")
            return
        job.instance = be.name
        why = await admit(be, self.cfg, clock=self.clock)
        if job.cancel_requested:
            job.state, job.finished = "cancelled", self.clock()
            return
        why = why or be.broker.check(be.demand())
        if why is not None:
            job.state, job.reason, job.finished = "failed", why.reason, self.clock()
            self.stats_.refuse(why.reason)
            return
        be.enter()
        job.started = self.clock()
        job.state = "running"
        try:
            await self._execute(be, job)
        except Exception:
            # A lost reply can hide an accepted prompt. Do not reuse this instance.
            await be.stop()
            raise
        finally:
            be.leave()
            job.finished = self.clock()
        if job.state == "done":
            self.stats_.served += 1
            self.stats_.last_backend = be.name
            self.stats_.wait(job.started - job.created)

    async def _execute(self, be: ManagedBackend, job: ComfyJob) -> None:
        import aiohttp
        base = be.cfg.url.rstrip("/")
        session = self.session_getter()
        wf = self.cfg.workflows[job.workflow]
        async with session.post(f"{base}/prompt", json={"prompt": job.prompt,
                                                        "client_id": f"pool-{job.id}"},
                                timeout=aiohttp.ClientTimeout(total=30)) as r:
            data = await r.json(content_type=None)
            if r.status != 200 or not isinstance(data, dict) or "prompt_id" not in data:
                job.state, job.reason = "failed", f"prompt_http_{r.status}"
                job.outputs = {"error": data if isinstance(data, dict) else str(data)[:500]}
                if r.status >= 500 or r.status == 200:
                    await be.stop()  # may have accepted the prompt despite an invalid reply
                return
            job.prompt_id = str(data["prompt_id"])
        deadline = job.started + wf.max_s if job.started else self.clock() + wf.max_s
        while not job.cancel_requested and self.clock() < deadline:
            async with session.get(f"{base}/history/{job.prompt_id}",
                                   timeout=aiohttp.ClientTimeout(total=10)) as r:
                hist = await r.json(content_type=None) if r.status == 200 else {}
            entry = (hist or {}).get(job.prompt_id)
            if entry:
                status = (entry.get("status") or {})
                if status.get("status_str") == "error":
                    job.state, job.reason = "failed", "comfy_error"
                else:
                    job.state, job.stage = "done", "save"
                job.outputs = entry.get("outputs") or {}
                return
            job.stage = await self._stage(session, base, job) or job.stage
            await asyncio.sleep(self.cfg.poll_s)
        try:      # Instance is exclusive and this worker still owns it.
            async with session.post(f"{base}/interrupt", timeout=aiohttp.ClientTimeout(total=5)):
                pass
        except Exception:      # noqa: BLE001
            pass
        # /interrupt acknowledges a request, not completion. Stop before reuse.
        if not await be.stop():
            job.state, job.reason = "failed", "stop_failed"
        elif job.cancel_requested:
            job.state = "cancelled"
        else:
            job.state, job.reason = "failed", "timeout"

    async def _stage(self, session: Any, base: str, job: ComfyJob) -> str:
        """Estagio corrente por `/queue` + class_type do no' (best effort)."""
        import aiohttp
        try:
            async with session.get(f"{base}/queue", timeout=aiohttp.ClientTimeout(total=5)) as r:
                q = await r.json(content_type=None) if r.status == 200 else {}
        except Exception:      # noqa: BLE001
            return ""
        running = (q or {}).get("queue_running") or []
        if not any(job.prompt_id in map(str, item[:3]) for item in running if isinstance(item, list)):
            return "queued_in_comfy"
        node = (q or {}).get("executing_node")
        if node and node in job.prompt:
            return STAGE_OF.get(str(job.prompt[node].get("class_type")), "")
        return "running"

    # ---- interface de produto ----------------------------------------------
    def demands(self):
        return [b.demand() for b in self.instances]

    async def fence(self, unit: str | None = None) -> bool:
        ok = True
        for be in self.instances:
            if unit is not None and be.card != unit:
                continue
            if be.inflight:
                return False          # nunca trocar no meio de um job (§5)
            ok = await be.fence(unit) and ok
        return ok

    def stats(self) -> dict[str, Any]:
        states: dict[str, int] = {}
        for j in self.jobs.values():
            states[j.state] = states.get(j.state, 0) + 1
        return {"kind": "comfy", "jobs": states, **self.stats_.as_dict(),
                "workflows": {n: {"cards": w.cards, "stages": w.stages, "video": w.video,
                                  "killed": self.killed(n)} for n, w in self.cfg.workflows.items()}}

    async def close(self) -> None:
        for w in self.workers:
            w.cancel()
        await asyncio.gather(*self.workers, return_exceptions=True)
        self.workers = []
