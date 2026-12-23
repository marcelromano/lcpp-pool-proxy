# Concepts

Read this once and the rest of the documentation (and the code) will use the same words.
These are the words the code and this guide use.

## The shape in one picture

```
            ┌──────────────────────────── pool-proxy (one process) ───────────────────────────┐
client ───► │ HTTP layer → admission loop → GlobalScheduler → forward → engine                │
            │      │             │              │              │                              │
            │      │             │              ├─ vault (KV snapshots: tmpfs → disk)         │
            │      │             │              └─ units / setups (which boards are up)       │
            │      └─ request-log, metrics, counters                                             │
            └────────────────────────────────────────────────────────────────────────────────┘
```

- **One front door.** Every local model request goes through the same HTTP surface, so
  there is exactly one admission decision point and one place to observe it.
- **Many boards.** Each upstream is a `llama-server` with its own speed, context size and
  number of slots. The pool hides that heterogeneity behind one OpenAI-compatible API.
- **The proxy never generates.** It forwards the request body unchanged except for the
  `id_slot` and `cache_prompt` injection described below, and streams the answer back.

## Vocabulary

| Term | Meaning in this code |
|---|---|
| **pool** | The whole proxy process: one OpenAI-compatible facade over several engines. |
| **backend / board** | One engine endpoint (a `llama-server`) with `np` slots. A "board" is the same thing seen from the scheduler side. |
| **engine** | The `llama-server` process that actually runs the model. In *router mode* one engine serves several models, one model set at a time. |
| **slot** | One generation seat inside an engine. `np` is how many slots a backend has, so `np` is also the maximum concurrency of that backend. |
| **product** | A logical model the bench serves (`27b`, `35b`, `qwen4`, `inkling`, `flashnext`, …). Clients ask for a model name; the pool maps it to a product. |
| **setup** | A closed set of placements that are mounted together: which product runs on which board with which context and offload. Example names: `example-setup-a`, `example-setup-b`. |
| **placement** | `(product, backend, units, ctx, offload)` — one product running on one backend inside a park mode. |
| **unit** | One physical board with its own software stack (`example-unit-a`, `example-unit-b`). |
| **park mode** | The closed arrangement of placements on the units (`example-park-mode-a`, `example-park-mode-b`). |
| **lease** | A one-turn permission for a board/slot, issued by the scheduler. It is what a request holds while it runs. |
| **queue** | The single global admission queue. Every local turn waits here; priority decides who is dispatched first. |
| **vault / cofre** | Where a session's KV lives when it is not on a slot: tmpfs (hot) or disk (cold), indexed by session. |
| **session** | The identity of a conversation: `x-session-id`, or a hash chained up to the second message. |
| **snapshot** | A saved KV state blob for a session, plus sidecars and a manifest. |
| **dirty slot** | A slot whose KV from the last turn has not been persisted yet. The pool owes it a save. |
| **fence** | An explicit block on a resource: dirty slot, drain, GPU window, unresolved slot operation. Fenced work is never silently dropped. |
| **handoff** | Moving KV state from one board to another instead of paying the prefill again. |
| **virtual residency** | With more sessions than `np`: whether a session is `vram` (on a slot), `host` (snapshot in the vault) or `absent`. |
| **hot / cold tier** | The two layers of KV storage: tmpfs is hot, disk is cold. The tier plugin is optional and off by default. |
| **low band** | Lower-priority traffic (`x-pool-priority: low`) that only fills gaps and never forces a mode switch. |
| **gpu-run window** | A reservation of a board for bench work; pool requests are fenced or displaced for its duration. |
| **testjob** | An operator-submitted job that runs on the boards when the testjobs runner is enabled. |
| **request log** | Per-request telemetry with sizes, hashes and classifications — never prompt text. |
| **probe** | The `/slots` + tokenization read that tells the proxy which slot already holds which prefix. |
| **plan** | The read-only prediction of what the pool would do for a hypothetical request (`GET /pool/plan`). |

## The unit of capacity is the slot

A backend is not "up" or "down" as a whole: it has `np` slots, and each slot can hold one
turn at a time. The pool tracks, per slot:

- which session's KV is on it (`slot_sid`),
- how recently it was used (`slot_used`, the LRU order),
- how many tokens it holds (`slot_tokens`),
- whether its KV is dirty (not yet saved),
- whether it is busy right now (`slot_busy`).

That per-slot bookkeeping is what makes prefix reuse possible: the next turn of a
conversation can go back to the slot that already has its prefix, instead of paying prefill
again.

## The unit of work is the turn

One request = one turn = one slot for its duration. A turn:

1. enters the HTTP layer and is classified (`RequestInfo`: estimated prompt tokens, prefix
   hash, image presence, session id, priority band);
2. is probed (`/slots` on each backend) to learn which slot already holds the prefix;
3. is routed to a backend (or spilled to `overflow`);
4. waits for a mode gate if it needs a model that is not loaded (router backends);
5. is admitted by the scheduler: a board and a slot, or a timeout;
6. may need its session's KV restored from the vault first;
7. is forwarded to the engine;
8. after the response, folds usage back into the metrics and may mark the slot dirty for a
   deferred save.

## Sessions outlive slots

There are usually more conversations than slots. The vault is the answer: a session's KV
can be parked in the vault and restored later. The policy that decides who stays in VRAM,
who goes to host memory and who is absent is `virtual_slots.py`; the execution (save and
restore through the slot-operation protocol) belongs to the scheduler.

Two rules matter here and are enforced, not just intended:

- **Privacy is sticky and fail-closed.** A session marked `no_kv_persist`, or a slot marked
  private, never produces a snapshot on disk. The mark is only cleared when the private KV
  has been proven destroyed on the engine.
- **A session is never discarded silently.** A refused save, a full queue or a timeout is
  reported with a reason; it is not a silent loss. When the engine has already emptied a
  slot, the pool treats that as data (`kv_capacity.used_cells: 0`) and releases the slot
  without a save instead of counting a refusal.

## Routing: cheapest predicted turn, not least busy

Each candidate backend gets an estimated cost:

```
wait_estimate + (prompt_tokens - reusable_prefix)/prefill_tps + max_tokens/decode_tps + mode_penalty
----------------------------------------------------------------------------------------------
                                        weight
```

The proxy then picks the source of truth it has, in order:

1. **probe**: if `/slots` gave reusable prefix information, the lowest cost *with that reuse*;
2. **affinity**: the local mirror of "this conversation was served here", if the estimated
   wait fits `affinity_max_wait_s`;
3. **long cold prompt**: if the prompt is long and cold, the backend with the highest
   `prefill_tps`;
4. **cost**: otherwise, the lowest estimated cost.

The reason for the choice travels in `X-Pool-Reason` and in the `pool_route_decisions_total`
label. If the estimated wait exceeds `spill_after_s`, the request can go to the `overflow`
backend instead (`spill`).

## Slots and the order of proof

When a conversation needs a slot on a backend, the pool does not guess. It tries, in order:

1. **probe** — what the engine's `/slots` says is reusable on this backend;
2. **tracking** — which slot this proxy process fixed for this session;
3. **snapshot** — the last snapshot of this conversation, if it was saved by this backend;
4. **LRU** — the least recently used free slot, when allowed.

The same order is used by the foreground path and by the low-priority band, so they cannot
disagree about the same evidence.

## Modes: one model set at a time

A router-mode engine serves a *mode*: a set of models loaded together. Switching modes is
expensive (drain, save slots, unload, load, restore), so it is demand-driven with
hysteresis: a different mode must show sustained demand for a minimum dwell time and a
minimum number of requests, and the current mode must be idle enough. While a request
waits for its model, it is bounded by `switch_timeout_s`; when the switch cannot happen, the
request can spill or get a 503 with a reason.

## Setups: the whole park can change

A setup switch is bigger than a mode switch: it changes which product runs on which board
across the whole bench. It is always executed by `GlobalScheduler.switch_setup`
(drain → save KV → stop the old engine → start the new one → restore). Three policies may
*decide* to switch, never execute it themselves:

- **on demand** — a request arrives for a product the active setup does not have;
- **load switch** — one product is overloaded while another board is idle;
- **traffic** — the demand mix picks the setup profile (can run in shadow).

`POST /pool/setup` is the manual path and returns `202` immediately; you follow the switch
in `/stats` (`scheduler.setup`, `scheduler.switching`, `scheduler.last_switch`).

## Plan before you act

`GET /pool/plan?product=<p>` answers "what would happen if I asked for this now" without
touching anything: it returns the same decision the admission would take, as data
(`dry_run: true`). It is read-only and authenticated like `/stats`. It is useful to explain a
routing choice, to test a config, and to debug "why did my request go there".

## Draining: stop admitting without losing work

Draining a board means: stop admitting new work to it, let the work already there finish,
flush the deferred saves, and keep it fenced for a TTL. It deliberately does **not** reset
health, dirty-KV fences or writer fences. `POST /pool/drain` returns `200` when the board is
actually drained and `409` with the list of blockers when it is not. `POST /pool/resume`
removes the fence (and hands the board back to the scheduler).

The same drain machinery runs under setup and mode switches, which is why a switch does not
lose a session.

## Invariants the code enforces

1. **The proxy admits, the engine infers.** The proxy never rewrites the prompt or picks a
   token; it decides who serves, when, and what happens to the KV.
2. **A session is never discarded silently.** Refusals and timeouts carry a reason; private
   KV is never demoted; a save failure is counted, not hidden.
3. **KV privacy is sticky and fail-closed.** Marks survive restarts and are cleared only
   with confirmed destruction.
4. **Doubt about the engine fails closed.** Unproven state or layout means a refused
   restore, not a hopeful one; an unresolved slot operation is a fence.
5. **Every wait has a deadline.** Every long wait in the code has a configurable ceiling and
   a 503-with-reason path.

## Where this comes from

- 🟢 `pool_proxy/app.py:61` — `class App(...)`, the composition root; `:787` `chat()`.
- 🟢 `pool_proxy/http/routes.py:28-66` — route table and middlewares.
- 🟢 `pool_proxy/routing/pool.py:28-127` — `BackendState` fields and `cost()`.
- 🟢 `pool_proxy/routing/pool.py:151-226` — eligibility, `route`, `_decide`, `_decide_probed`.
- 🟢 `pool_proxy/routing/slotselect.py:66-180` — probe → tracking → snapshot → LRU.
- 🟢 `pool_proxy/routing/handoff_chain.py:34` — `PLANNERS = ("contention", "cold_handoff", "swap35")`.
- 🟢 `pool_proxy/modes.py:162-195` — `decide()` hysteresis; `:276` `enter()` gate.
- 🟢 `pool_proxy/scheduler/queue.py:398-557` — global `submit` (backpressure, deadline, lease).
- 🟢 `pool_proxy/scheduler/vault.py:33-92` and `pool_proxy/scheduler/vaulttier.py:1-18` — vault index and tier delegation.
- 🟢 `pool_proxy/kvprivacy.py:1-8` — sticky no-persist policy.
- 🟢 `pool_proxy/virtual_slots.py:1-14` — residency `vram|host|absent`, opt-in.
- 🟢 `pool_proxy/http/endpoints.py:70-100` — client auth middleware, media exception and `/pool/plan`.
- 🟢 `pool_proxy/http/drain.py:1` and `:86-160` — drain semantics.
- 🟢 `pool_proxy/http/setup.py:1-15` and `:81-150` — setup endpoint and switch follow-up.
- 🟢 `pool_proxy/http/plan.py:1-22` and `:38-80` — read-only plan.
- 🟢 `pool_proxy/units.py:1-14` — unit / park mode / placement definitions.
- 🟢 `pool_proxy/obs/request_log.py:1-25` — content-free telemetry.
- 🟡 Setup, unit and park-mode names are configuration strings: the code treats them as opaque.
