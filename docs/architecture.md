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
2. **Normalization.** JSON Schemas in `tools` / `response_format` are repaired before
   forwarding (`schema_normalize`); a client that pins a slot keeps it.
3. **RequestInfo.** Token estimate (`chars_per_token`, or exact tokens when the probe can
   tokenize), prefix hash, image presence, session id (`x-session-id` or the hash), band
   (foreground vs **low**).
4. **Probe.** With `probe_enabled`, the proxy asks the engine which blocks each slot already
   holds, then computes the **reusable prefix** per slot. Results are cached for
   `probe_slots_ttl_s`; a slow probe is dropped, never awaited into the request path.
5. **Route decision.** See [why this backend](#why-this-backend-x-pool-reason).
6. **Gate.** For a router-mode backend, `ModeManager.enter()` makes the request wait until the
   model it asked for is loaded (bounded by `switch_timeout_s`), or the backend is dropped from
   this attempt.
7. **Queue and lease.** The scheduler admits the request against a board, honouring `np`,
   unified-KV capacity, context contract (`ctx_min`), product and window constraints. Timeout
   becomes a spill to the `overflow` backend, then a 503 with `Retry-After`.
8. **Residency.** If the session's KV is parked in the vault instead of on a slot, it is
   restored before the turn (see [virtual slots](#virtual-slots-sessions-above-np)).
9. **Forward.** The raw request body is sent upstream, with `id_slot` injected when the client
   did not pin one and the chosen slot has reusable prefix. Streaming responses are proxied as
   they arrive; a client disconnect closes the upstream connection.
10. **After the turn.** Usage and timings (`cache_n`, `draft_n_accepted`, …) are folded into
    metrics and the request log. The slot may be marked **dirty** (save deferred), and a low-band
    session snapshot may be written.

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
ago.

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
- **The vault is bounded**: `vault.max_bytes`, `vault.ttl_s`, and an LRU sweep. Every eviction
  and every park failure is counted.
- **Reconciliation at boot.** The proxy reads `/slots` from each board to learn what is really
  resident. A board that answers TCP but never replies must not hold up the boot, so there is a
  per-read (`reconcile_timeout_s`) and a total (`boot_timeout_s`) deadline; a board that cannot
  be read is left **pending**, never assumed clean. Pending boards are retried by the health
  loop and by epoch changes.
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
- A blob from a build that published no layout is refused unless
  `state_layout_legacy_refuse: false` (rollout window only).

Also versioned and checked: the GGUF sha256 on both ends of a handoff, the accepted
`state_versions` list per product, and the engine epoch (a restart is a new epoch, which is the
only proof that frees a dirty fence).

---

## Observability surfaces

| Surface | Audience | What it answers |
|---|---|---|
| `/metrics` | Prometheus | Rates and series: decisions, latency, handoff outcomes, mode/setup switches, prefix reuse, fences, vault, STT, probe latency |
| `/stats` | humans, scripts, `gpu-run status` | One JSON: queue depth, boards, setups, health states, vault, virtual slots, STT chain, drain status, startup progress |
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
| Routes | `/v1/chat/completions`, `/v1/embeddings`, `/v1/ocr`, `/v1/audio/transcriptions`, `/inference`, `/v1/models`, `/health`, `/metrics`, `/stats`, `/slots`, `/pool/drain`, `/pool/resume`, `/pool/setup` (+ `/pool/testjobs*` when enabled) |
| Response headers | `X-Pool-Backend`, `X-Pool-Reason`, `X-Pool-STT-Backend`, `Retry-After` on 503 |
| Request headers | `x-session-id`, `x-pool-priority: low`, `x-no-kv-persist`, `x-park-campaign`, `x-pool-model-group`, `x-pool-test-token` |
| Body | Passed through unchanged except for `id_slot` injection (only when the client did not pin it) and configured per-model body defaults |
| Config | Strict: an unknown key is an error, not a warning. Renaming a key breaks deployments silently, so keys are forever (or deprecated with a window) |
| Env | `POOL_PROXY_STATE_DIR`, `POOL_REQUEST_LOG`, `POOL_COUNTERS_FILE`, `POOL_COUNTERS`, `POOL_DRAIN_KEY`, `POOL_SETUP_KEY`, and per-backend `key_env` |
| Disk | State-directory layout, snapshot filenames (`sess-*.bin`, slot files, `.ckpt` — all named by `kv/snapshot.py`), and store roots |
| Metrics | `pool_*` names and labels (consumed by dashboards and scripts) |

---

## Design decisions

These are the decisions that explain most of the code's shape. Six have a short record in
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
