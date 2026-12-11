# Concepts

Every word the code, the config and `/stats` use, in the sense this project means it. Terms are
grouped by theme; each points at the page where the behaviour is described.

If you are reading code and a term is missing here, that is a documentation bug — add it.

---

## Bench topology

**Pool** — the whole thing this service presents: all configured backends, one queue, one set
of routes. "The pool is full" means the queue or every board is busy. See
[architecture](architecture.md#scheduler).

**Backend** — one upstream endpoint in `backends[]`: a URL, a key, `np`, speeds, capabilities,
and optionally router-mode metadata. The unit of routing.

**Board** — the physical GPU plus whatever host state the scheduler knows about it: free VRAM,
temperature/clock envelope, whether the engine is actually on the GPU. One backend maps to one
board. "The board is absent" means the pool will not send work there. See
[health](architecture.md#health).

**Unit** — a board *plus its driver stack* (`cuda` or `hip`, generation, thermal gate). Units
exist so a heterogeneous bench can be described without pretending the boards are
interchangeable. See [units](architecture.md#units-and-park-modes).

**Placement** — the tuple that makes one product servable: `product × backend × units × ctx`,
optionally `offload` (experts in RAM) with its own memory working set.

**Product** — what the pool routes *to*, as opposed to which model the client names: `27b`,
`35b`, `flashnext`, `stt`. A product may be served by several placements; the client's `model`
is mapped to a product. See [configuration](configuration.md#settingsunits).

**Setup** — a closed set of placements that run together. Only one setup is active. Switching
setups means stopping and starting real processes and moving sessions, which is why it is
drained, ordered and reversible. See [setups](architecture.md#setups-and-modes).

**Mode** — the model set loaded inside a *router-mode* backend. A mode is cheaper to switch
than a setup (one parent process loads/unloads children) but obeys the same "one at a time"
rule. See [setups](architecture.md#setups-and-modes).

**Park mode** — the bench-level equivalent of a mode: which placements run together
(`M-sep`, `M-HIP`, `M-RPC`). Distinct from a *model set mode*; the code keeps them apart.

**Load switch** — a setup switch triggered by *capacity*, not availability: the product is
present and saturated (queue wait, slot occupancy and KV evictions measured over a window)
while another product is idle. `units.load_switch`; shipped in `mode: shadow` first. See
[ADR 7](adr/0007-load-driven-setup-switching.md).

**Overload window** — the `window_s` of samples a load switch looks at. One sample is the
product's slot occupancy, the oldest queue wait and its board's cumulative LRU evictions;
"overload" is any of the three over threshold across the window, held for `confirm_s`.

**Floor (load switch)** — `floor_ctx`/`floor_np`: the minimum context per slot and `np` the
* dropped product may sit at when a load switch moves the bench. `0` = no floor.

**Overflow** — a backend marked `overflow: true` that receives only spilled work (typically a
bigger box or a cloud endpoint). Never used for normal routing and never probed.

---

## Requests

**Request** — one HTTP call to `/v1/...`. The proxy treats it as an opaque body plus a small
`RequestInfo` (sizes, prefix hash, session, band, pinned slot).

**Band** — priority class. `foreground` is interactive traffic and wins everything; `low` is
batch/worker traffic and only fills gaps. Selected by the `x-pool-priority: low` header or by
the caller's model alias mapping. See [scheduler](architecture.md#scheduler).

**Gap** — a board state where low traffic may run: no foreground turn in flight, no foreground
queue, idle for `low_idle_s`, under `low_max_inflight`, and not mid-handoff.

**Lease** — the scheduler's permission to run exactly one turn on one board/slot, with a
deadline. Holding a lease is what "admitted" means; releasing it is part of finishing.
See [request lifecycle](architecture.md#request-lifecycle).

**Admission** — the decision to grant a lease. Admission is not routing: routing proposes, the
scheduler admits, and the two can disagree (a board may become unavailable in between).

**Queue** — one global queue per pool, bounded by `max_queue_depth`, with two priorities.
Waiting is bounded by `queue_timeout_s`.

**Spill** — moving a request to the overflow backend because the estimated wait exceeded
`spill_after_s` or its queue deadline expired.

**Backpressure** — the pool refuses work instead of queueing it forever: 503, `Retry-After`,
and a real reason in the body and `X-Pool-Reason`.

**Reason** — the short string that says why a backend got (or did not get) a request:
`affinity`, `cost`, `long_cold`, `vision`, `spill`, `low`, `handoff`, `mode`, `setup`,
`spill_timeout`, plus suffixed failures like `state_layout_mismatch`. Published per request in
`X-Pool-Reason` and as a label on `pool_route_decisions_total`. See
[the table](architecture.md#why-this-backend-x-pool-reason).

**Session** — a conversation identity. Comes from `x-session-id`, or from a chain hash of the
message prefix. Sessions are what residency, stickiness and the vault are keyed on.

**Slot** — one KV cache area inside an engine, addressed by `id_slot`. `np` slots per backend.
A slot holds at most one conversation's KV at a time.

**`np`** — how many requests a backend runs concurrently, and therefore how many slots it
exposes. All capacity reasoning (`low_max_inflight`, virtual slots, unified KV) derives from it.

**Unified KV** — a single shared KV pool inside the engine instead of per-slot areas
(`kv_unified_ctx`). When it is on, an oversized request needs other slots evicted first.

**Prefix affinity** — preferring the board/slot whose cached tokens already match the request's
prefix. See [prefix affinity](architecture.md#prefix-affinity).

**Reusable prefix** — the number of leading tokens of a request that a given slot can serve from
cache without recomputing. Exact with the probe; estimated otherwise.

**Probe (exp24)** — the optional engine capability that exposes per-slot prefix hashes and a
tokenizer endpoint, making reusable prefix *measured* instead of guessed. Cached, timed out
aggressively, and never allowed to fail a request.

**Sticky** — a deliberate stickiness rule: the conversation keeps its slot / its board even when
another looks marginally cheaper, because moving costs a re-prefill.

---

## KV residency

**KV / KV cache** — the attention key/value state of a conversation inside the engine. It is
what makes the next turn cheap, it lives in VRAM, and it is the thing this project spends most
of its complexity protecting.

**Snapshot** — a serialized copy of a slot's KV state, produced by the engine's slot-operations
contract. Snapshot files are the unit of parking, handoff and migration.

**Park** — save a session's KV out of VRAM so the slot can be reused. The session becomes
`host` resident.

**Restore** — load a snapshot back into a slot. The session becomes `vram` resident again.

**Residency** — the three-state answer to "where is this session's KV": `vram` (on a slot),
`host` (in the vault), `absent` (nowhere — the next turn is cold). Published per session in
`/slots`, aggregated in `/stats.scheduler.virtual_slots`, and per request in the request log
(`slot_state`, `slot_state_after`).

**Vault** — the in-memory index plus the on-disk store of parked snapshots, with a TTL and a
byte cap. Bounded on purpose: parking is a cache, not a guarantee.

**Virtual slot** — a session's claim on future capacity, independent of the physical slots.
Virtual slots let the pool hold more conversations than `np`. See
[virtual slots](architecture.md#virtual-slots-sessions-above-np).

**Eviction** — dropping a session's residency to make room (LRU/CLOCK over idle residents).
In-flight slots are never victims. Evicting without saving loses the KV, so the policy prefers
parking and counts every loss.

**Dirty slot** — a slot holding KV that has not yet been snapshotted (deferred save). A dirty
slot must be flushed before it is reused; if the save cannot be proven, the slot is fenced.

**Fence** — a barrier that removes a board from routing without stopping the engine. Three
families: `dirty`, `drain`, `gpu_window`. See [fences](architecture.md#fences).

**Epoch** — the engine's restart generation. A new epoch is the *only* acceptable proof that a
dirty fence can be dropped, because it proves the resident KV is already gone.

**State contract** — the declaration that makes a snapshot portable: `family`, `kv_layout`,
`state_version`, and the layout identifier. Two engines with different contracts cannot exchange
state, and the proxy refuses instead of trying. See
[state contract](architecture.md#state-and-the-state-contract).

**Layout ID** — `ss-<16 hex>` published by the engine, derived from the actual serialized state
format, repeated as a suffix of `kv_layout`. A blob and an engine must agree on it, in both
directions: a tagged blob against an engine that publishes none is refused too, and the blob's
header (`0x67677371` legacy, `0x67677372` replay with the hash) is the evidence when the pool's
metadata does not say. See [state contract](architecture.md#state-and-the-state-contract).

**Tier (KV tier)** — a store between VRAM and cold disk: a hot store (tmpfs) with budgets,
pins, verification and demotion. Tiers are the general form; the vault is the session-level use
of it.

---

## Handoff and windows

**Handoff** — moving work (or state) between boards mid-conversation. Two flavours: **cold**
(prefill on the fast board, decode on the big-memory board) and **hot/contention** (keep the
conversation on its own slot and snapshot after the response).

**Swap window** — a time-boxed takeover of a board by a larger model, driven by an external
control service, with a stop/load/restore sequence on both ends and reconciliation after a
crash. The proxy treats it as a fence plus a bounded wait.

**Window / ticket** — a reservation of a board for benchmark work, published by the window tool.
While a ticket exists the board is fenced for production; a "fine" ticket blocks setup switches
anywhere on the bench.

**Actuator** — the component allowed to stop/start an engine process, always through a narrow,
argument-based remote command interface (no shell). Used by setup switching; inert unless
enabled.

---

## Products

**STT leg** — one GPU placement of the speech product: sidecar service, board, gate thresholds,
budget. The chain is `first leg → backup legs → CPU floor`.

**Hedge** — running the CPU leg *in parallel* with the wait for the GPU, and letting the GPU win
if it frees up inside the budget. Not "first one wins": accuracy wins, latency budget bounds it.
See [STT](architecture.md#stt-a-chain-of-legs-with-a-hedge).

**Gate (board gate)** — the admission check in front of an STT leg: minimum free VRAM, maximum
junction temperature, watchdog state. Unknown telemetry is fail-closed.

**Budget (STT wait budget)** — how long a request may wait for the GPU before the CPU answer is
delivered, per refusal reason (`wait_window_s`, `wait_busy_s`).

**Test job** — an opt-in job run on an idle board (benchmark, evaluation) with its own token,
its own queue, and preemption when production traffic arrives. See
[configuration](configuration.md#settingstestjobs).

---

## Operations

**Bridge (health bridge)** — a small read-only HTTP service, one per board host, publishing GPU
telemetry and engine presence. The pool prefers it to guessing from `nvidia-smi`-style local
probes. See [health](architecture.md#health).

**Held / absent** — the two non-`ok` health states. `held` = doubt (still eligible), `absent` =
evidence (ineligible). See [health](architecture.md#health).

**Drain** — an authenticated maintenance lease on a backend (`POST /pool/drain`): stop sending
work, flush pending saves, report when idle. It never resets health, KV or writer state.

**Kill switch** — a config key or a file that disables a hot-path feature without touching code
(`contention_handoff`, `contention_disable_file`, `schema_normalize`, `dirty_wait_s: 0`, …).
Every risky feature has one.

**Counter snapshot** — `counters.json`: monotone counters persisted periodically so a restart
does not silently reset a series. See
[observability](operations.md#observability).

**Canary exposure** — how long a canary feature has been enabled *without acting* (no park, no
restore, …). Turns "green by vacuity" into a number.

**Strict config** — an unknown key in the YAML is an error at startup. Intentional: a typo'd key
that is silently ignored is a production incident waiting for a restart.

**`key_env`** — backends reference the *name* of an environment variable holding their API key,
never the key itself. Keys never appear in config, logs or metrics.
