# Architecture

`pool-proxy` is a single asyncio process. Everything below describes that process, the boards
it talks to, and the rules it applies between them.

If you only remember one thing: **the proxy owns admission, the engine owns inference.** The
proxy never parses a completion, never rewrites a prompt, and never picks a token. It decides
*which* engine gets a request, *when* the request may run, and *what happens to the KV cache*
of the conversation afterwards.

---

## C4 level 1 — context

```mermaid
flowchart LR
    subgraph people["People and callers"]
        agent["Agent / IDE / chat UI"]
        batch["Batch workers, evals, cron jobs"]
        voice["Voice apps"]
    end

    llm["LiteLLM gateway (optional)<br/>aliases, virtual keys, cloud fallback"]
    pool["pool-proxy<br/>:8100<br/>routing + admission + KV residency"]
    engineA["llama-server — engine<br/>one model, np slots"]
    engineB["llama-server — router mode<br/>one model set at a time"]
    cloud["Overflow / cloud<br/>any OpenAI-compatible endpoint"]
    bridge["Health bridges<br/>read-only GPU + engine telemetry"]
    window["GPU window tool<br/>reserves a board for bench work"]
    prom["Prometheus / dashboards"]

    agent --> llm
    batch --> llm
    voice --> llm
    voice --> pool
    agent --> pool
    llm --> pool
    pool --> engineA
    pool --> engineB
    pool -. spill only .-> cloud
    bridge -. health samples .-> pool
    window -. reservations .-> pool
    prom -. scrapes /metrics .-> pool
```

Two integration styles are supported and both are used in practice:

- **Through a gateway** (LiteLLM or anything else): the gateway maps public aliases to the
  proxy's `api_base` and keeps the client contract stable while the bench behind it changes.
- **Directly**: clients that already speak OpenAI call the proxy's `/v1/...` routes.

The proxy does not care which one it is. It sees `model`, `messages`, headers and sizes.

---

## C4 level 2 — containers

```mermaid
flowchart TB
    subgraph proc["pool-proxy process (one event loop)"]
        http["HTTP layer<br/>aiohttp routes + middlewares"]
        adm["Admission loop<br/>bands, queue, leases"]
        sched["GlobalScheduler<br/>boards, products, setups, vault"]
        fwd["Forwarder<br/>raw body, SSE, X-Pool-* headers"]
        obs["Observability<br/>metrics, /stats, request log, counters"]
        threads["Thread offload<br/>SQLite ledgers, snapshots, fsync"]
    end

    state["State directory<br/>ledgers, counters.json, request-log.jsonl"]
    snaps["Snapshot stores<br/>hot (tmpfs) and cold (disk)"]
    engines["Engine hosts<br/>llama-server, direct or router mode"]
    ctl["Remote control planes<br/>actuator (ssh), job executor (HTTP)"]

    http --> adm --> sched
    adm --> fwd --> engines
    sched --> engines
    sched --> snaps
    sched --> ctl
    sched --> threads --> state
    obs --> state
    obs --> http
```

| Container | Responsibility | Lives in |
|---|---|---|
| **HTTP layer** | The external contract: routes, status codes, headers, SSE passthrough, Prometheus exposition | `http/routes.py`, `http/endpoints.py`, `http/drain.py`, `http/setup.py` |
| **Admission loop** | One request's journey: band selection, probing, handoff chain, retries, spill, 503s with reasons | `routing/admission.py`, `routing/lowband.py`, `routing/handoff_chain.py` |
| **GlobalScheduler** | Board and product state, global queue, leases, setups, session vault, migration, virtual slots | `scheduler/` (`boards`, `collectors`, `queue`, `migration`, `setup`, `vault`), `virtual_slots.py`, `units.py`, `ondemand.py` |
| **Forwarder** | Byte-for-byte forwarding (JSON and SSE), `X-Pool-*` headers, upstream failure handling | `http/proxy.py` |
| **Observability** | `/metrics`, `/stats`, `/slots`, content-free request log, counters that survive restarts, fence and canary trackers | `obs/` (`metrics`, `request_log`, `counters`, `fences`, `canary`, `paths`) |
| **Thread offload** | Anything that blocks: SQLite, hashing GGUFs, fsync, snapshot copies | called via `asyncio.to_thread` inside the modules that own them |
| **Lifecycle** | Build the services, start them with a deadline and one retry, and shut them down in a fixed order with the HTTP session closed in every case | `app.py` (composition), `cli.py` (entry point), `shutdown.py` (shutdown order and the single owner of the session close) |

Two state stores are separate on purpose:

- **State directory** (`settings` → `POOL_PROXY_STATE_DIR`, default `/var/lib/pool-proxy`):
  small, durable, owned by the proxy. Slot-operation ledgers, `counters.json`, kill switches,
  test-job state, `request-log.jsonl`.
- **Snapshot stores**: large, replaceable KV snapshots. A hot store on tmpfs, a cold store on
  disk. Losing them costs time, never correctness.

---

## C4 level 3 — components

```mermaid
flowchart LR
    subgraph entry["Entry"]
        routes["routes / endpoints"]
        middle["auth + request metrics"]
    end

    subgraph core["Request path"]
        reqinfo["RequestInfo<br/>sizes, prefix hash, band"]
        probe["SlotProbe (exp24)<br/>/slots + tokenize"]
        router["Pool / BackendState<br/>eligibility, cost, health"]
        sched["GlobalScheduler<br/>queue + lease + board state"]
        streams["stream guard<br/>disconnect → upstream close"]
    end

    subgraph kv["KV residency"]
        vs["VirtualSlots<br/>policy only"]
        vault["SessionVault<br/>records + snapshot index"]
        store["SlotOperations<br/>save / restore / erase, ledger"]
        dirty["dirty guard<br/>slot dirty, epoch, fence"]
        tiers["KV tiers<br/>hot/cold, audit, prefetch"]
    end

    subgraph products["Products and switching"]
        modes["ModeManager<br/>router model sets"]
        units["UnitRouter<br/>park modes, placements"]
        od["on-demand setups"]
        handoff["ColdHandoff / Contention / Swap35"]
        stt["STT chain<br/>GPU legs + CPU + hedge"]
    end

    subgraph obs["Observability"]
        metrics["Metrics"]
        stats["/stats + /slots"]
        rlog["request log"]
        counters["counter snapshots"]
    end

    routes --> middle --> reqinfo --> probe --> router --> sched --> streams
    sched --> vs --> vault --> store
    sched --> dirty
    store --> tiers
    sched --> modes
    sched --> units --> od
    router --> handoff
    routes --> stt
    streams --> metrics --> stats
    reqinfo --> rlog
    sched --> counters
```

Component notes, in the order a request meets them:

| Component | Key idea |
|---|---|
| `RequestInfo` | Everything the router needs, derived once: estimated prompt tokens, image presence, prefix hash, whether the client pinned a slot, session id, band. |
| `SlotProbe` | Asks the engine what it already has cached (`/slots`, `/tokenize`). This is the only source of *exact* prefix reuse; without it the proxy estimates reuse from message hashes. |
| `Pool` / `BackendState` | Per-backend mutable state (slots, health, sessions, dirty marks) plus the cost model and the eligibility rules. |
| `GlobalScheduler` | The single owner of the queue and of literal admission: it hands out a **lease** for one turn on one board. Also owns boards, products, setups, the vault and migration. |
| `VirtualSlots` | Pure policy: given N sessions and `np` slots, decide who runs now, who is parked, who is evicted. Never performs I/O. |
| `SessionVault` | In-memory index of sessions and their last snapshot, plus the on-disk snapshots themselves (TTL, byte cap, LRU). |
| `SlotOperations` | The wire contract with the engine for save/restore/erase, with a SQLite ledger so an interrupted operation is recoverable. |
| `ModeManager` | Drives router-mode model-set switches: demand, hysteresis, drain, save, unload, load, restore, rollback. |
| `UnitRouter` | The heterogeneous bench model: units (boards), park modes (which boards run together), placements (product × backend × units), RAM/CPU admission for offloaded models. |
| `ColdHandoff` | Prefill on a fast board, transfer the KV state, decode on a big-memory board. Opt-in, contract-checked. |
| `ContentionHandoff` | Keeps a conversation on *its* slot: asks the single slot-selection owner (`routing/slotselect.py`) which slot likely holds the prefix, defers the post-response save, holds one slot permit until the save lands. |
| `Swap35` | A time-boxed window where a large model takes the fast board while a control service stops the small one, with reconciliation after a crash. |
| `STT` | Speech-to-text as a *chain*: primary GPU leg, backup GPU legs, CPU floor, plus the hedge. |
| `Embed` | BGE-M3 under demand on the shared board: load on first `/v1/embeddings`, unload on idleness, dimension checked. |
| `Metrics` / `/stats` / request log | Three different audiences: Prometheus series, one JSON snapshot for humans and scripts, and per-request records for offline analysis. |
| `routing/slotselect` | The single owner of *which slot a conversation gets* (probe → `slot_sid` → session index → LRU) and of the evidence gathering its two callers need (foreground `ContentionHandoff.slot_hint`, low band `_low_session_slot`). Pure: data in, decision out (t2509/S17). |
| `kv/snapshot` | The single owner of the snapshot **files**: one namespace per writer (`sess-`, `pp-handoff-`, `pp35-`, `unit-`, `unit-cold-`), the sidecar family (`.ckpt`/`.dft`), real usage/size, the free-space floor (`min_free_bytes`, one number for vault and low sessions) and the privacy predicate. `kv/dirty.py` owns the dirty rule (t2509/S18). |

---

## Request lifecycle

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant P as pool-proxy
    participant S as GlobalScheduler
    participant E as Engine

    C->>P: POST /v1/chat/completions
    P->>P: auth, size limits, schema normalization
    P->>P: RequestInfo (tokens, prefix hash, session, band)
    P->>P: probe /slots (optional, cached ~1.5 s)
    P->>S: submit(request, board preference)
    S->>S: queue, pick board + slot (cost, affinity, ctx)
    S-->>P: lease (backend, slot, deadline)
    P->>S: session on host? restore snapshot
    S->>E: POST slots/N?action=restore
    P->>E: POST /v1/chat/completions (raw body + id_slot)
    E-->>P: JSON or SSE stream
    P-->>C: same bytes + X-Pool-Backend / X-Pool-Reason
    P->>S: complete turn (usage, cache_n, timings)
    S->>S: defer save, mark slot dirty, update vault
```

### Step by step

1. **Entry.** `POST /v1/chat/completions` (plus `/v1/embeddings`, `/v1/ocr`,
   `/v1/audio/transcriptions` and `/inference` on the STT side). Middlewares count the request
   and, if `settings.client_key_env` is set, require a bearer key — `/health` is always open.
   The `/pool/` prefix is not an auth boundary: `/pool/plan` uses the client key and the
   media routes (`/pool/media/*`) require it, answering `403` when no key
   is configured (F-1139). Full matrix: [SECURITY.md](../SECURITY.md#authentication-by-route).
2. **Normalization.** JSON Schemas in `tools` / `response_format` are repaired before
   forwarding (`schema_normalize`); a client that pins a slot keeps it.
3. **RequestInfo.** Token estimate (`chars_per_token`, or exact tokens when the probe can
   tokenize), prefix hash, image presence, session id (`x-session-id` or the hash), band
   (foreground vs **low**).
4. **Probe.** With `probe_enabled`, the proxy asks the engine which blocks each slot already
   holds, then computes the **reusable prefix** per slot. Results are cached for
   `probe_slots_ttl_s`. The `/slots` read goes through the engine's own queue, so it is
   awaited with a short deadline (`probe_slots_timeout_s`): a slow probe times out and the
   backend is treated as having no prefix evidence for this request.
5. **Route decision.** See [why this backend](#why-this-backend-x-pool-reason).
6. **Gate.** For a router-mode backend, `ModeManager.enter()` makes the request wait until the
   model it asked for is loaded (bounded by `switch_timeout_s`), or the backend is dropped from
   this attempt.
7. **Queue and lease.** The scheduler admits the request against a board, honouring `np`,
   unified-KV capacity, context contract (`ctx_min`), product and window constraints. On the
   scheduler path a queue timeout ends in `503` with `Retry-After` and
   `X-Pool-Reason: queue_timeout`. On the direct path (no scheduler) the pool may first spill
   the request to the `overflow` backend (`Pool.spill_target`) and retry there. A *predictive*
   spill also exists in both: when the estimated wait exceeds `spill_after_s` and an overflow
   backend is eligible, `Pool.route` sends it there immediately.
8. **Residency.** If the session's KV is parked in the vault instead of on a slot, it is
   restored before the turn (see [virtual slots](#virtual-slots-sessions-above-np)).
9. **Forward.** The raw request body is sent upstream, with `id_slot` injected and
   `cache_prompt: true` forced. The only exception is a backend configured with
   `slot_pick: engine` when the proxy has no prefix proof for this session: then the slot is
   left to the engine (LCP similarity) and the client's `cache_prompt` is preserved. Streaming
   responses are proxied as they arrive; a client disconnect closes the upstream connection.
10. **After the turn.** Usage and timings (`cache_n`, `draft_n_accepted`, …) are folded into
    metrics and the request log. The slot may be marked **dirty** (save deferred), and a low-band
    session snapshot may be written.

### Waiting in-band: what the client sees while steps 6-7 wait (`wait_stream_s`, L1/t2877)

Until t2877 the client received **zero bytes** while the request waited (global queue up to
`interactive_timeout_s`, a setup switch measured at 62.6 s and 16.6 s in t2862). Whoever gave
up first was therefore the *client*: LiteLLM's timeout, an nginx `proxy_read_timeout`, an
agent's HTTP client. With `settings.wait_stream_s > 0` **and** `stream: true` on
`/v1/chat/completions`, the pool opens `200 text/event-stream` once `wait_stream_after_s` has
elapsed without an admission and writes one OpenAI-valid `chat.completion.chunk` every
`wait_stream_every_s`, with the status text in `delta.reasoning_content` (never in
`delta.content`, so it cannot be mistaken for the answer): `fila #N` (queue position),
`setup <from>→<to>` (switch in progress) or `on_demand <product>`.

When the admission lands, `_forward` (step 9) is handed the **same writer**: the engine chunks
and the engine's `[DONE]` continue on it, with no second `prepare` and no status rewrite. If
the admission fails **after** the 200 (refusal, timeout, `dispatch_failed`), the writer emits
an SSE error frame (`type: pool_error_after_200`) plus `data: [DONE]` — the status is already
on the wire. `stream: false` is untouched, and with `wait_stream_s: 0` (**the default**) none
of this exists: not a header, not a chunk, not a metric. Owner: `http/wait_stream.py`; the
queue position comes from `GlobalScheduler.queue_position()` (pure read, no dispatch side
effects).

---

## Why this backend (`X-Pool-Reason`)

The order is fixed and inspectable; each reason is also a label on
`pool_route_decisions_total`:

| Order | Reason | Rule |
|---|---|---|
| 1 | `vision` | Request has an image and the backend does not advertise `vision` → ineligible. |
| 2 | `ctx` | `ctx_max` (or the product's context contract) cannot hold prompt + `max_tokens` → ineligible. |
| 3 | `affinity` | A slot on this backend already holds a prefix that saves more work than the difference in queue time, and the estimated wait fits `affinity_max_wait_s`. |
| 4 | `long_cold` | Cold prompt above `long_prompt_tokens` → the backend with the highest `prefill_tps`. |
| 5 | `cost` | Otherwise: estimated wait + prefill + decode, divided by `weight`. Lowest cost wins. |
| 6 | `spill` | Estimated wait above `spill_after_s`, or the queue exceeded `queue_timeout_s` → the `overflow` backend. |
| 7 | `low` | Low band: only gaps — no foreground work, no queue, idle for `low_idle_s`, capped at `low_max_inflight`. |
| 8 | `handoff` | A cold-handoff candidate was accepted: prefill here, decode there. |
| 9 | `mode` / `setup` | The backend needed (or lost) a model-set switch. |

Two failure-shaped reasons round it out: `spill_timeout` (overflow also full) and
`state_layout_mismatch` (a snapshot that cannot be restored into this engine — see
[state contract](#state-and-the-state-contract)).

---

## Prefix affinity

The expensive part of an agentic turn is the prefill of a long, mostly-unchanged prefix. The
proxy tries hard to make that prefix already resident:

- **Exact mode (`exp24`):** the engine exposes `prefix_hash` per block in `/slots` and a
  tokenizer endpoint that returns block hashes. The proxy computes, per slot, how many leading
  blocks match the incoming request (`usable_prefix`) and prices the request accordingly.
  If the request *extends* everything the slot holds, the whole cached length counts; otherwise
  only the matching block boundary does.
  **Behind a flag (t2761):** exact mode also requires `settings.probe_prefix_hash_exact: true`.
  With the default (`false`) an engine that publishes `prefix_hash` is proxied exactly like one
  without the patch: no hash affinity, cost/estimate decide, and the exact token count (t1393)
  is unaffected — the count comes from the tokenizer, not from the hash. The reason is the
  capability key: `prefix_hash` *is* how the pool detects exp24, so publishing it in the engine
  (`LLAMA_EXP24_PREFIX_HASH=1`) would flip the pool from estimate to exact on the first deploy,
  without a decision. Flipping is one config key (`/stats.flags.prefix_hash_exact` shows it).
- **Estimate mode:** engines without that capability are proxied with a local mirror: chain
  hash of the message list, compare with the session previously routed to each backend.
- **Stickiness:** the next turn of a conversation prefers the slot the conversation already
  owns (`contention_slot_sticky`), even if another slot looks marginally cheaper — a wrong
  choice costs a full re-prefill.
- **Injection:** when affinity wins and the client did not pin `id_slot`, the proxy injects the
  slot id, so the engine writes into the slot that was priced.

Observability: `pool_prefix_reused_tokens_estimated_total{backend}` (predicted at routing
time), `pool_prefix_reused_tokens_observed_total{backend}` (`timings.cache_n` from the
response), `pool_affinity_route_total{outcome}` and `pool_affinity_result_total{result}`.

---

## Scheduler

`GlobalScheduler` is the only component allowed to say "this request runs now".

**Boards.** One `BoardState` per backend: product served, model loaded, slot occupancy,
free VRAM, health and thermal state, operational status (`available` / `draining` /
`absent`). A board that is a multi-unit block (two boards glued by one process) is still one
board from the queue's point of view.

**Products.** A *product* is what the pool routes to: `27b`, `35b`, `flashnext`, `stt`, … A
backend advertises which products it can serve; a product may be served by several boards, and
a board may only serve one product at a time.

**Queue.** One queue, two priorities: interactive (default) and agentic batch (`low` band).
Batch never occupies a board that has foreground work or foreground queue behind it; batch
after batch does not wait. Fairness touches are bounded so a burst of interactive traffic
cannot starve batch forever, and vice versa.

**Lease.** A request does not run because it was routed; it runs because it holds a lease for
one turn on one board/slot, with a deadline. Releasing the lease is part of finishing the turn
— including on client disconnect.

**Backpressure.** The queue is bounded (`units.scheduler.max_queue_depth`). Full queue → 503 with
`Retry-After` and a *real* reason in the body/header, never a 500. Duplicate submissions of the
same request id inside a TTL are collapsed instead of consuming a second slot.

**Migration.** Between two boards that can both serve the product, the scheduler can move a
session instead of doing a cold prefill — but only when the state contract matches on both
ends (same GGUF sha256, same state version, same K/V types). Otherwise the move is refused,
loudly, and the turn continues cold on the board it was already on.

**Setups.** The scheduler also owns *which set of placements runs right now*; see
[setups and modes](#setups-and-modes).

---

## Setups and modes

These two words describe the same problem at two levels:

| Level | Unit | Owner | Switch cost |
|---|---|---|---|
| **Mode** (router mode) | Model set loaded in one `llama-server` parent | `ModeManager` | seconds to ~10 s |
| **Setup** | The whole bench: which process runs on which board | `GlobalScheduler.switch_setup` | tens of seconds to minutes |

A **setup** is a closed set of **placements** (`product × backend × units × ctx`). Only one
setup is active. `POST /pool/setup` pins a setup manually; `units.on_demand` lets *demand* pick
one and come back afterwards.

### What a switch actually does

```mermaid
sequenceDiagram
    autonumber
    participant O as Trigger (operator or demand)
    participant S as Scheduler
    participant V as Vault
    participant A as Actuator
    participant E as Engines

    O->>S: switch to setup X
    S->>S: close admission gate, new requests queue
    S->>S: wait in-flight turns (drain_timeout_s)
    S->>V: park sessions of placements that leave (save state)
    S->>A: stop engines that leave
    A->>E: unit stop
    S->>A: start engines that enter
    A->>E: unit start
    S->>V: restore sessions onto the new placements
    S->>S: reopen gate, dispatch queued requests
    Note over S,A: failure at any step → rollback:<br/>stop what entered, start what left,<br/>restore their sessions
```

Rules that matter:

- Placements present in both setups are **not touched**; their sessions never leave the board.
- A board that is missing or broken is skipped, not fatal: the setup comes up incomplete and
  reports which placement is missing.
- A failed switch rolls back. If the rollback also fails, the backend is marked unhealthy and
  a background task retries the previous setup — the proxy never pretends the switch worked.
- Because a restart drops in-flight turns, the switch waits for `inflight == 0` first. The
  operator variant (`/pool/setup`) is authorized by a key; the on-demand variant obeys
  hysteresis (`min_dwell_s`, `idle_s`, `defer_max_s`, failure backoff).

### On-demand setup switching

`units.on_demand.profiles[]` declares, per product: which setup serves it, which setup to come
back to, and how long a request may wait. Two behaviours are supported and both are used:

- `hold: true` — the triggering request waits in the global queue up to `wait_s` and is served
  when the switch finishes.
- `hold: false` — the triggering request gets `503 + Retry-After` immediately, the demand is
  remembered for `demand_ttl_s`, and the switch runs in the background.

The return trip is triggered by idleness of the new setup's product (`idle_s`) or by demand for
a product the new setup lost, and is rejected if the switch happened less than `min_dwell_s`
ago. Only the product the new setup serves **exclusively** counts as use: a product both setups
share (the 35B lives in `S-MIX`, `S-INK-35` and `S-INK-LONG`) never holds the return — the same
predicate `note_use()` applies (t2826).

### Load-driven setup switching

`units.on_demand` answers "a product nobody has is being asked for". The other reason to swap
is **capacity for a product that is right here**: the 27B's queue and slots stay full and its
unified KV starts evicting neighbours while the 35B holds two AMD boards doing nothing. That
is `units.load_switch` (module `loadswitch.py`; ADR 7).

| Piece | Where |
|---|---|
| Policy (`LoadSwitch`) | `loadswitch.py`: measures the window, decides, logs, counts |
| Execution | `GlobalScheduler.switch_setup` — same drain/save/stop/start/restore as everything else |
| Tick | `scheduler/queue.py:_load_switch_tick` (after the on-demand tick) |
| Signal | `scheduler/boards.py:BoardState.evicted_lru` (LRU evictions) + queue depth/wait + slot occupancy |
| Observation | `/stats.scheduler.load_switch`, `pool_load_switch_*` |

What makes it decide:

- **The window.** `window_s` of samples (`sample_s` apart). The product's mean slot occupancy,
  the oldest queue wait and the LRU evictions of its KV *inside the window* — any of the
  three over `busy_ratio`/`queue_wait_s`+`queue_depth`/`evictions` is overload.
- **Sustained.** Overload must hold `confirm_s` without a single false sample, with at least
  `min_samples` samples (a window that just opened is not evidence).
- **The dropped product must be idle.** No turn in flight, no queued request and no use in the
  last `lost_idle_s`. A request for a product the target setup cannot serve (an `on_demand`
  hold, a `flashnext` waiting) postpones the switch — the policy never cuts what is running.
- **Cooldown.** `cooldown_s` from the end of the previous automatic switch, in both directions.
- **The way back.** Demand for the dropped product (`return_demand_hits` refusals, oldest older
  than `return_demand_s`), or the product going calm (`return_calm_s` false + `return_queue_idle_s`
  empty), or `max_hold_s` — the ceiling that gives the dropped product its boards back even
  under constant load.
- **`mode: shadow`** (the default) decides, logs and counts and touches nothing; `mode: active`
  executes. `floor_ctx`/`floor_np` refuse a pair where the dropped product would sit below the
  authorised floor.

The dropped product is unavailable while the target setup runs: its requests get
`503 + Retry-After` (`X-Pool-Reason: setup_unavailable`) and those refusals are what the return
listens to — the load-switch equivalent of the on-demand `hold`.

---

## Units and park modes

The bench is modelled as **units** (one board plus its driver stack: CUDA or HIP, its
generation, its thermal envelope) and **park modes**: a park mode is a set of placements that
run together.

- `M-sep` — one process per board.
- `M-HIP` — two AMD boards in one multi-arch process.
- `M-RPC` — an AMD block plus a remote stage (RPC).

Constraints encoded in the model:

- A **block** (one process across several units) makes those units exclusive.
- A **shared** unit runs one product at a time and switches on demand.
- Offloaded placements (experts in RAM) pass an admission gate on `MemAvailable` and load
  average, fail-closed when the sample is unavailable (`fail_open` must be asked for).
- Cross-unit handoff requires matching state contracts on both ends; a shared unit currently
  serving another product refuses with an explicit reason.

`units.enabled: false` makes all of this inert: no tasks, no host reads, no filtering. That is
the rollback lever.

---

## Virtual slots (sessions above `np`)

A board exposes `np` slots. Real usage has more conversations than that, and dropping a
conversation's KV costs a full re-prefill next turn. Virtual slots add a layer above the
physical slots:

```
session state:  vram  ──park──►  host  ──restore──►  vram
                  │                │
                  └── on eviction ──┴──► absent (KV forgotten, next turn is cold)
```

- **`VirtualSlots` is policy only.** It decides who runs, who is parked, who is evicted; it
  performs no I/O. The scheduler (`scheduler/vault.py`) executes the save/restore through the same slot-operations
  contract used by handoff and migration.
- **Parking is measured, not guessed.** Snapshot size (`kv_bytes_per_token`) and restore
  throughput (`restore_mbps`) come from config and were measured on the real pair; the model
  refuses a park that cannot be restored inside the request's budget.
- **Eviction is CLOCK/LRU over idle residents.** Slots in flight are never victims. Victims are
  saved before eviction; `refuse_on_save_failure` makes a failed save a refusal instead of a
  silent KV loss.
- **The victim is the cheapest one, not just the oldest** (t2520). When every slot is occupied,
  the slot whose occupant costs least to evict wins before pure LRU: a slot the engine already
  emptied (`kv_vazio` — nothing to save), then a one-shot below `min_park_tokens` (discarded),
  then the smallest measured snapshot. LRU stays as the tie-break, so equal-cost victims behave
  exactly as before. Without this, a short one-shot arriving on a busy board parked the oldest
  **long** session (~280 MB on the 27B / ~1 GiB on the 35B) even when a disposable victim was
  sitting on the same board.
- **A slot the engine already emptied is not a refusal** (t2520). `/slots` saying
  `kv_capacity.used_cells: 0` is data, not doubt: the pool releases the slot without a save
  (`pool_scheduler_virtual_evictions_total{result="discarded",reason="empty"}`,
  `/stats.scheduler.virtual_slots.stats.discarded_empty`) and the arriving request proceeds
  cold. Trying to save that slot produced the 01/12 journal line
  `sem_tokens (kv_vazio: ...)` on every slot rotation of the 27B and, on the eviction path, a
  503 (`park_failed`) for a KV that did not exist.
- **Restore returns to the snapshot's origin slot** when it is free (t2520): moving a session to
  another slot of the same board is a migration with no gain.
- **The vault is bounded**: `vault.max_bytes`, `vault.ttl_s`, and an LRU sweep. Every eviction
  and every park failure is counted.
- **Reconciliation at boot.** The proxy reads `/slots` from each board to learn what is really
  resident. A board that answers TCP but never replies must not hold up the boot, so there is a
  per-read (`reconcile_timeout_s`) and a total (`boot_timeout_s`) deadline; a board that cannot
  be read is left **pending**, never assumed clean. Pending boards are retried by the health
  loop and by epoch changes.
- **A busy victim is waited for, not refused** (F-687/t2835). When the only evictable slot belongs
  to a session in a turn of its own, the arriving request is put **back in the global queue** and
  re-dispatched until that turn ends, bounded by `victim_wait_s` (default 30 s, `0` = the old
  immediate 503) and spaced by `victim_wait_retry_s` (default 2 s). `host_cap`/`too_large`/
  `park_failed` stay immediate — a byte ceiling does not change in seconds. When the ceiling is
  exhausted the 503 keeps `X-Pool-Reason: virtual_slots:victim_busy` and answers
  `Retry-After: <victim_wait_s>`; `pool_scheduler_backpressure_total{action="victim_wait"|
  "victim_wait_timeout"}` counts the requeue and the exhausted wait.
- **Exposure is measured, not assumed.** A canary counter publishes how long the feature has run
  without actually acting (`pool_canary_unexposed_seconds`), so "green" cannot mean "never
  exercised".
- **The park floor reads the real KV, once per batch.** Before parking, an idle victim whose
  real slot KV is below `virtual_slots.min_park_tokens` is discarded (the fixed snapshot
  overhead of a large model dwarfs a short one-shot). The `/slots` reading behind that decision
  is cached for `probe_slots_ttl_s` (1.5 s) per board, so a burst of evictions costs one round
  trip, not one per victim; the reading is dropped as soon as the proxy writes to that slot,
  and an unreadable `/slots` is never cached ("unknown" never discards anything).

Config lives under `units.scheduler.virtual_slots` (see [configuration](configuration.md)).

---

## Fences

A **fence** removes a board from routing without killing the engine. There are three families,
each with an owner and an exit condition:

| Fence | Cause | Exit |
|---|---|---|
| `dirty` | The slot holds unsaved KV (deferred save pending, writer in flight, or identity lost) | the save is published, or the engine is *proven* to have restarted (epoch change) — proof, not a timeout |
| `drain` | Maintenance lease (`POST /pool/drain`) | lease expires, pending saves flushed, operator resumes |
| `gpu_window` | A benchmark window reserved the board through the window tool | window closes and the restore hysteresis delay passes |

Properties worth knowing:

- **Doubt holds, evidence fails closed.** A missing health sample does not drop a board
  immediately; a *positive* sample saying "the engine is not on the GPU" does, at once.
- A dirty fence never silently loses a snapshot: the previous snapshot stays on disk, the loss
  is logged with session/slot/tokens, and metrics count the release reason.
- `pool_fence_episode_seconds` and `pool_fence_episodes_total` record how long each board spent
  under each fence family — that number, not the log, is how you find chronic fencing.

---

## Handoff

Three related features share the same KV-state machinery; all are opt-in.

1. **Cold handoff (27B-shaped):** a long cold prompt is prefilled on the fast board, the state
   is transferred, and the decode happens on the big-memory board. Gated by model list, minimum
   prompt tokens, no image, no pinned slot, and no `x-no-kv-persist`. Before touching anything
   the proxy verifies `/props`, the state contract and the GGUF hash on both ends; a failure
   before the response starts resumes normal routing, and metrics carry the reason.
2. **Contention (hot) handoff:** keeps a conversation on its own slot across turns, defers the
   snapshot to after the response, and holds one slot permit until the save lands. It has a
   file-based kill switch so it can be disabled without redeploying.
3. **Timed window (`swap35`):** a control service stops the small model, loads the large one on
   the same board, and reverses it afterwards. The proxy treats the window as a fence plus a
   short wait for foreground turns, reconciles orphan windows at boot, and provably does not
   start engines while a window holds the board.

---

## Optional plugins: KV tiers and the cold vault (F-274/t2518)

Two pieces of KV machinery are **optional plugins**, not part of the serving path:

* the **D2 tier store** (`kvtiers`, `kvtier_ledger`, `kvtier_worker`, ...) — `save_budget_v1`
  hot/cold generations across boards; flag `settings.kv_tiers_enabled` (default `false`);
* the **cold vault** (`vaultcold`, `vaultindex`) — demote instead of `unlink()` when the
  vault evicts a snapshot, plus the durable index; flags `units.scheduler.vault.cold.enabled`
  and `...vault.index.{enabled,history}`.

The core knows exactly one module, `pool_proxy/kvtier_api.py`:

```
app.py / scheduler/  ->  kvtier_api (Protocol + Flags + Nulos)  -->  kvtier_plugin (D2, POSIX)
                                                              -->  vaultplugin   (index + cold vault)
```

`kvtier_api` exposes `TierBox(store, adapter, worker)`, `build_tiers(settings, privacy=...)`,
`contract_bound(...)`, `build_cold(vault_cfg, ...)` and the null implementations
(`NullVaultIndex`, `NullColdVault`) that answer with the `/stats` **shape** and zeros when a
flag is off. `Refused`/`HotBudgetRefused` and the `DEFERRED` sentinel also live there, so the
core can treat a tier refusal without importing the plugin (`kvtiers`/`vaultcold` re-export
them for the historical imports).

Two rules make the plugin *optional* in practice:

1. **flag off = zero import.** With every plugin flag off, importing/booting the pool leaves
   no plugin module in `sys.modules`: no `fcntl`, no sqlite, no thread, and a plugin that does
   not load on the platform cannot take the pool down. `tests/test_t2518_plugin_isolation.py`
   proves it in a **subprocess** (the suite itself is polluted by other files) and by `ast`:
   only `kvtier_api.py` may import `PLUGIN_MODULES`.
2. **one owner per state directory.** The D2 store, the cold vault and the tmpfs are process
   state; the boot takes the OS lock of `handoff_source_dir`/`handoff_target_dir` **and** of
   `units.scheduler.vault.cold.dir` (F-399) and exits `3` naming the directory, the owner pid
   and the fix. The lock is the dotfile `.pool-owner.lock` **inside** that directory
   (F-422/t2522 — the parent may be read-only for the unit, as `/kvslots` is in production);
   the vault's own scans ignore it, and `/stats.scheduler.vault.guard` reports
   `ativo`/`inativo` with the reason when the directory is not writable. A disabled cold
   plugin never creates or touches that directory.

The plugin's own tests carry the `plugin` marker (`tests/conftest.py::PLUGIN_FILES`, one list
with a reason per file). Only the POSIX half (`PLUGIN_POSIX_ONLY`: the files that import
`kvtiers`, which needs `fcntl`) is **skipped with the reason** on other platforms instead of
failing as if the code were broken; `vaultcold`/`vaultindex` are portable and keep running
there. The official run is on the CT. `-m plugin` selects them, `-m "fast and not plugin"` is
the portable subset.

---

## STT: a chain of legs, with a hedge

Speech-to-text is a product with its own placement rules, because the wrong backend is not
"slower" — it is *more wrong* (a small CPU model has several times the word error rate of the
GPU model).

```mermaid
flowchart LR
    req["POST /v1/audio/transcriptions"] --> primary["GPU leg 1<br/>(primary board)"]
    primary -- "refuses: window / busy" --> hedge["hedge: CPU leg starts now"]
    primary -- "refuses: setup / disabled / failed" --> next["GPU leg 2..n<br/>(backup boards)"]
    next -- "all GPU legs refuse" --> cpu["CPU floor"]
    hedge --> decide{"GPU free inside budget?"}
    hedge --> cpu
    decide -- yes --> gpuWin["answer from GPU<br/>(CPU result discarded)"]
    decide -- no --> cpuWin["answer from CPU as soon as it is ready"]
    primary -- "accepts" --> answer["answer"]
```

Rules the code enforces:

- **One whisper engine at a time** (`stt.one_engine`): the leg that is about to start stops the
  others and refuses if another leg has work in flight. Two whisper processes on two boards is
  a measurement mode, not a production mode.
- **Waiting is budgeted per reason**: a short GPU window or a single turn in flight are worth
  waiting for (`wait_window_s`, `wait_busy_s`); a broken or disabled sidecar is not.
- **The hedge is not "first one wins".** Inside the budget the GPU answer wins even if the CPU
  finished first; past the budget the CPU answer is delivered immediately. The discarded CPU
  work is measured (`pool_stt_discarded_cpu_seconds_total`), so the cost of the policy is
  visible rather than argued about.
- **Board gating**: a leg can be gated on live telemetry of its board (free VRAM, junction
  temperature). Unknown telemetry is fail-closed: the chain moves to the next leg.
- The response carries `X-Pool-STT-Backend` and `/stats.stt` exposes the chain, the budget in
  force and the last decision.

---

## Embedder: the same "sidecar under demand" idea, without a fallback

T2654: `POST /v1/embeddings` serves the BGE-M3 embedder (1024-dim, ~0.9 GiB) that the
OpenViking index needs. There is no CPU floor and no hedge — an embedding from another model
is not "less accurate", it is a **different vector space** — so the policy is *load, serve,
unload*:

- **The pool owns the unit** (`bge-m3-embed-nvidia` on the 3090). The first request starts it
  through the same actuator used by the setup switch and the STT sidecar; concurrent requests
  share a single `start` (single-flight) and wait inside their own `wait_s`.
- **The board is still the neighbour's.** A `gpu-run` window or a turn in flight on the 27B is
  a refusal (`window`/`busy`). A window answers `503 + Retry-After` immediately by default
  (`wait_window_s: 0`): a window has arbitrary length and 0.9 GiB is not worth holding a
  request for. Being **busy** waits `wait_busy_s`.
- **Unload on idleness** (`idle_s`, or `idle_policy: window` to hold it until a window needs
  the board), plus the setup-switch fence and the live board gate.
- **Dimension is a contract**: every response is checked against `embed.dimension` and a
  mismatch is `502` — the index dimension is create-only, so a swapped embedder has to fail
  here and not inside the vector store.
- The response carries `X-Pool-Embed-Backend`; `/stats.embed` shows `warm`/`loading`/`refusal`
  and `/metrics` publishes `pool_embed_up`, the signal of the `pp_alert` rule (`up == 0` for N
  readings = embedder unavailable, which means the index cannot be written at all).

---

## One engine client

Every HTTP call to an engine goes through `pool_proxy/engine.py` (`EngineClient`). The `App`
still owns the single `aiohttp.ClientSession` (created in the boot, closed in the shutdown —
`docs/operations.md`), but the *protocol* lives in one module, so a change of deadline, header
or error mapping is a one-place edit instead of five.

| Piece | What it owns |
|---|---|
| `Target` / `target_of` / `auth_headers` | the base URL (trailing slash stripped once) and the `Authorization` from the backend's `key_env` |
| `Timeouts` | a budget **per role** (`health`, `slots`, `tokenize`, `handoff`, `op`), resolved from `Settings` by `Timeouts.from_settings`; a test fails when the defaults drift from `config/schema.py` |
| `Failure` / `EngineFail` / `classify` | one classification of a failed call: `timeout`, `connection`, `client`, `os`, `protocol` (plus `status` for a non-2xx reply) — and `Failure.transient`, the bit admission wants |
| `props`, `slots`, `tokenize`, `apply_template`, `completion`, `chat`, `health`, `capability` | the endpoints, including the router-mode rule (model in the query of a `GET`, in the body of a `POST`, always `autoload=false`) |
| `slot_op_path` / `parse_slot_op` | the **only** owner of `POST /slots/<n>?action=<save\|restore\|erase>`; `SlotOperations` composes the path with it and `ColdHandoff.req` reads it back |
| `UpstreamDown` / `KvCapacity` | the error contract inherited from wave 3 (raised by the forwarder and by admission, not by the client) |

**Callers keep their own error vocabulary** — `HandoffError` (handoff), `RouterError` (router
management), `None`/`"not known"` (the probe), `{ok, reason}` (the health loop),
`UpstreamDown` (the forwarder) — because that vocabulary is what `/stats`, `X-Pool-Reason` and
the logs publish. What they no longer do is build a URL, pick a timeout or decide what a failed
call "was": they translate `EngineFail` (see `_engine_error` in `handoff.py`).

Two things are deliberately *not* engines and keep their own HTTP: `stt.py` (the STT legs) and
`swap35.py` (the `prefill35-ctl` window on rtx3090-host). Both are declared in
`tests/test_import_boundaries.py::HTTP_OTHER_SERVICES`, and the AST guard
`test_only_the_engine_client_talks_http_to_an_engine` fails the build on a second engine client
(URL built from `cfg.url` inside an HTTP verb, or a verb on the pool session).

---

## Health

Health comes from two places, and both use the same vocabulary:

| Path | When | Source |
|---|---|---|
| **Bridge** | `units.scheduler.health_bridges[]` is configured | a read-only HTTP endpoint per board host publishing GPU and engine telemetry |
| **Direct** | no bridge configured | the proxy polls the engine's own `/health` |

Both produce a three-state view, not a boolean:

| State | Meaning | Effect on routing |
|---|---|---|
| `ok` | Last sample proved the engine is on the GPU | eligible |
| `held` | Sample missing or bad, but the last good sample is recent and the failure streak is below the threshold | **still eligible** (doubt is not evidence) |
| `absent` | Streak closed, hold expired, no good sample yet, or positive proof of absence | ineligible; slots and session bindings cleared; dirty KV fenced |

Knobs: `health_failures` / `health_absent_hold_s` (direct path) and
`absent_after` / `absent_hold_s` per bridge. Setting the threshold to `1` restores one-sample
fail-closed. `/stats.health` publishes `{state, reason, streak, last_ok_s}` per backend, in the
same words the bridges use.

---

## State and the state contract

**In memory** (lost on restart, rebuilt from the engines): per-backend slots and sessions,
in-flight counters, health streaks, queue contents, vault index, mode and setup state.

**On disk** (`POOL_PROXY_STATE_DIR`): slot-operation ledgers, `counters.json`, kill switches,
test-job state, `request-log.jsonl`, `kv-privacy` quarantine, plus the snapshots themselves in
the hot and cold stores.

**The state contract** is what makes snapshots portable between engines:

- `family` (engine flavour), `kv_layout` (K/V types and rotation), `state_version`.
- Since the layout-ID change, the engine also publishes `state_layout` (`ss-<16 hex>`, derived
  from the real serialized format) and repeats it as a suffix of `kv_layout`.
- A restore compares the **blob's** identifier with the **engine's** and refuses *before*
  trying. A refused restore is a declared cold turn, not a silent full re-prefill:
  `X-Pool-Reason` carries `<route>+state_layout_mismatch` and
  `pool_state_layout_refusals_total{backend,reason}` counts it.
- The comparison is **symmetric** (t2597): different tags, a tagged blob against an engine that
  declares the v4 envelope without a discriminator, and a blob with no provable layout against
  a tagged engine are all cold misses with no POST — the sealed endpoint wipes the slot before
  its native reader refuses (t2595). `state_layout` is stored next to every blob (session,
  mode and vault metadata); when the metadata is missing the header is the evidence
  (`state_header.probe`: `0x67677371` legacy, `0x67677372` replay with the hash in words 3/4),
  and metadata that omits a discriminator the bytes carry is discarded from selection.
- A blob from a build that published no layout is refused by a tagged engine unless
  `state_layout_legacy_refuse: false` (rollout window only); that flag never opens the
  mirrored direction.

Also versioned and checked: the GGUF sha256 on both ends of a handoff, the accepted
`state_versions` list per product, and the engine epoch (a restart is a new epoch, which is the
only proof that frees a dirty fence).

---

## Observability surfaces

| Surface | Audience | What it answers |
|---|---|---|
| `/metrics` | Prometheus | Rates and series: decisions, latency, handoff outcomes, mode/setup switches, prefix reuse, fences, vault, STT, embedder, probe latency |
| `/stats` | humans, scripts, `gpu-run status` | One JSON: queue depth, boards, setups, health states, vault, virtual slots, STT chain, embedder, drain status, startup progress |
| `/slots` | humans, scripts | Per-session residency (`vram` / `host` / `absent`) and slot occupancy |
| `request-log.jsonl` | offline analysis | One content-free record per request: sizes, timings, route reason, origin, reusable prefix, draft depth |
| `counters.json` | restart continuity | Monotone counters that would otherwise reset with the process |
| `/health` | load balancers | 200 with the list of healthy backends, 503 when none |

Nothing in these surfaces contains a prompt, a message, a reversible hash of content, or a
credential. Field names and derivations are documented in [operations](operations.md#observability).

---

## External contract (do not break casually)

| Surface | Contract |
|---|---|
| Routes | `/v1/chat/completions`, `/v1/embeddings`, `/v1/ocr`, `/v1/audio/transcriptions`, `/inference`, `/v1/models`, `/health`, `/metrics`, `/stats`, `/slots`, `/pool/plan`, `/pool/drain`, `/pool/resume`, `/pool/setup` (+ `/pool/testjobs*` and `/pool/media/*` when enabled; media requires the client key) |
| Response headers | `X-Pool-Backend`, `X-Pool-Reason`, `X-Pool-STT-Backend`, `X-Pool-Embed-Backend`, `Retry-After` on 503 |
| Request headers | `x-session-id`, `x-pool-priority: low`, `x-no-kv-persist`, `x-park-campaign`, `x-pool-model-group`, `x-pool-test-token` |
| Body | Passed through unchanged except for `id_slot` injection (only when the client did not pin it) and configured per-model body defaults |
| Config | Strict: an unknown key is an error, not a warning. Renaming a key breaks deployments silently, so keys are forever (or deprecated with a window) |
| Env | `POOL_PROXY_STATE_DIR`, `POOL_REQUEST_LOG`, `POOL_COUNTERS_FILE`, `POOL_COUNTERS`, `POOL_DRAIN_KEY`, `POOL_SETUP_KEY`, and per-backend `key_env` |
| Disk | State-directory layout, snapshot filenames (`sess-*.bin`, slot files, `.ckpt` — all named by `kv/snapshot.py`), and store roots |
| Metrics | `pool_*` names and labels (consumed by dashboards and scripts) |

---

## Design decisions

These are the decisions that explain most of the code's shape. Seven have a short record in
[adr/](adr/); the rest are stated here.

1. **One gateway path for every local model request** ([ADR 1](adr/0001-single-gateway.md)).
   A second, direct path to an engine is a second set of rules, and the two drift. Everything
   goes through one queue.
2. **Route by cached prefix before load** ([ADR 2](adr/0002-prefix-affinity.md)). Prefill
   dominates latency on long prompts; a busy board with the prefix beats an idle board without
   it.
3. **One model set at a time, switched on measured demand**
   ([ADR 3](adr/0003-demand-driven-mode-switching.md)). Loading everything is impossible; the
   alternative to demand-driven switching is 503s while a human notices.
4. **Sessions above `np` are paid for by the vault, gated by measured restore cost**
   ([ADR 4](adr/0004-vault-above-np.md)). Snapshot/restore is worth seconds, not minutes.
5. **Doubt holds, evidence fails closed** ([ADR 5](adr/0005-health-hysteresis.md)). A restarting
   telemetry bridge must not evict a board; a positive "engine not on GPU" must.
6. **The GPU wins inside the STT budget** ([ADR 6](adr/0006-stt-hedge.md)). Accuracy first,
   latency budget second, CPU as the floor.
7. **The proxy is the only controller of a shared engine.** Two controllers (proxy plus a
   human, or proxy plus an external park tool) is how KV gets lost. Critical sections take an
   explicit lease.
8. **Every hot-path change ships behind a config key or a kill-switch file.** Rollback must be
   a config edit, not a code revert under pressure.
9. **Snapshots are portable only if both ends prove it.** Contract, layout ID, version, GGUF
   hash; otherwise a declared cold turn. Never "try and see".
10. **Counters survive restarts.** A restart that silently resets a series makes dashboards lie
    for days.
11. **Failures carry reasons, not just codes.** `X-Pool-Reason`, queue rejection reasons and
    `/stats.health` reasons exist because "503" cost more operator time than the outage.
12. **No content in telemetry, ever.** Sizes, timings, labels and opaque session ids only.

ADR 7 ([capacity-driven switching](adr/0007-load-driven-setup-switching.md)) is the second
switch axis: a setup also swaps when the product that is *present* is out of slots, measured
over a window, drained like every other switch, and shipped in `shadow` first.

---

## Limits

- Single process, single event loop. CPU-heavy work is pushed to threads, but a bug that blocks
  the loop blocks everything.
- No TLS, no per-tenant quota: fairness is two bands plus per-board `np`.
- The cost model uses configured speeds and observed averages — it is a scheduler heuristic
  with an affine model, not a simulator.
- A few features are deliberately inert until configured (`units.enabled`, `virtual_slots`,
  `handoff_enabled`, `stt.on_demand`). Defaults are the conservative ones.
- Some ledger tests require POSIX (`fcntl`); on Windows they fail at collection by design.
