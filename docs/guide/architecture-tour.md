# Architecture tour

For the developer who is about to change the code. It follows the path a request takes and
stops at every owner you will need to know, with `path:line` pointers. Read
[concepts](concepts.md) first if the vocabulary is new.

## The ten-minute map

```
pool_proxy/
  app.py              composition root: App (13 mixins), chat(), _start/_stop
  cli.py              `python -m pool_proxy -c config.yaml [--host] [--port]`
  shutdown.py         shutdown order and the single owner of the HTTP session close
  engine.py           EngineClient: the only HTTP client to engines
  clock.py            injectable clock (real and virtual)
  http/               routes, endpoints, proxy forwarding, maintenance endpoints
  routing/            request info, probe, pool/backends, admission, slot selection, low band
  scheduler/          GlobalScheduler: boards, queue, leases, setups, vault, migration
  kv/                 dirty KV, snapshots, fencing, state headers
  obs/                metrics, request log, counters, fences, canary, redaction
  config/             dataclass schema + strict validation
  units.py            heterogeneous bench: units, park modes, placements, offload
  virtual_slots.py    residency policy for more sessions than np
  handoff.py          cold handoff: prefill on one board, decode on another
  contention.py       keep a conversation on its own slot, defer the save
  swap35.py           the 35B window: prefill on one board, decode on another board
  sessions.py         low-band session snapshots
  stt.py, embed.py    on-demand speech-to-text and embedding products
  media/              TTS/STT/Comfy products behind the media block
  testjobs*.py        opt-in bench/job runner on idle boards
  kvtier*.py          optional KV-tier plugin (off by default)
  vault*.py           cold vault, durable vault index, codec, privacy
deploy/               systemd unit, drop-ins, example configs, setups, metrics fetcher
docs/                 the documentation set
tools/                config docs generator, alerting, predeploy gate, codec tools
bench/                fake engine + virtual clock used by tests
tests/                the suite; `-m fast` is the step gate
```

## Composition and lifecycle

`App` is a monolith by mixins: each mixin owns one subsystem and the `App` only orchestrates.
The class is declared with 13 mixins at `pool_proxy/app.py:61`; the route table is added by
`http/routes.py:28-66`.

- **Startup** `pool_proxy/app.py:260` runs a list of named steps (`_start_steps`,
  `pool_proxy/app.py:344`) with an overall deadline and a single retry of pending steps. A
  timed-out step leaves the app not-ready: `/health` and chat answer `503 starting`.
- **Shutdown** `pool_proxy/app.py:616` delegates to `pool_proxy/shutdown.py:49`, the single
  owner of the shutdown order and of closing the shared HTTP session.
- **CLI** `pool_proxy/cli.py:26-30` (parser) and `:34-75` (`main`): media-auth check,
  vault-owner lock, codec preflight, counters decision, `web.run_app(handler_cancellation=True)`.

Startup refuses to proceed in three cases worth knowing: an enabled media block with no
named, non-empty client key (`pool_proxy/cli.py`, exit 5), a second instance
owning the same vault directories (`pool_proxy/vault_guard.py`, exit 3) and an enabled codec
with no backend (`pool_proxy/codec_backend.py`, exit 4).

## The HTTP surface

- `pool_proxy/http/routes.py:34` installs the two middlewares; `:35-61` registers the text
  routes; testjobs and media routes are added only when their objects exist (`:62-66`).
- `pool_proxy/http/endpoints.py` owns the middlewares and read endpoints:
  `_request_metrics` `:24`, `_client_auth` `:70`, `/health` `:101`, `/v1/models` `:109`,
  `/stats` `:113`, `/slots` `:218`, `/metrics` `:247`.
- `_client_auth` (`:70-100`) skips most of `/pool/`, but not `/pool/plan` and not
  `/pool/media/*`. Media routes need the client key; an enabled media block with no
  `client_key_env` is rejected at startup. See [security](security.md).
- `pool_proxy/http/proxy.py:51` `_forward` is the only place that writes the pool's response:
  it forwards the raw body, handles SSE, sets `X-Pool-Backend`/`X-Pool-Reason`, reads
  `cache_n`, and translates transport failures into `UpstreamDown`/`KvCapacity`.
- `pool_proxy/http/wait_stream.py` is the in-band wait: with `wait_stream_s > 0` and
  `stream: true`, the pool opens the SSE response before admission and writes position
  chunks; `_forward` later reuses the same writer.
- Maintenance endpoints: `http/drain.py:86`, `http/setup.py:81`, `http/vault.py:117`,
  `http/plan.py:38`, and the F-864 opt-in in `http/f864.py:111`.

## The request path in code

```
POST /v1/chat/completions
  App.chat                         app.py:787
  -> _chat_ready                   routing/admission.py:590
     -> _chat_scheduled            routing/admission.py:175      (when the scheduler is on)
        -> HandoffChain.attempt    routing/handoff_chain.py:34
        -> GlobalScheduler.submit  scheduler/queue.py:398
           -> _choose_dispatch     scheduler/queue.py:251
              -> AdmissionLease    scheduler/queue.py:126
        -> Pool.acquire            routing/pool.py:241
        -> _forward                http/proxy.py:51
        -> complete_turn           (scheduler, after the response)
     -> _chat_ready without scheduler:
        Pool.route -> Pool.acquire -> _forward, with spill and dirty backpressure
```

Two paths exist on purpose: the scheduled one (the GlobalScheduler decides board+slot,
honours setups, GPU windows, products, seats and migrations) and the direct one (the pool
routes locally and retries). They share the same `Pool`, the same handoff chain and the same
forwarding.

`slot_payload` at `pool_proxy/routing/admission.py:32` is the one place that decides what the
engine receives: in `proxy` mode it always injects `id_slot` and forces `cache_prompt: true`;
in `engine` mode, with no prefix proof, it leaves the choice to the engine.

## Routing decisions

- **State per board** `pool_proxy/routing/pool.py:28` (`BackendState`): semaphore of `np`
  slots, in-flight/queued, health, fences, per-slot session/LRU/tokens/dirty/busy.
- **Cost** `pool_proxy/routing/pool.py:83`: wait + fresh prefill + decode + mode penalty,
  divided by `weight`.
- **Eligibility** `:151`: overflow, health, pause, fences, unit filter, router model, model
  list, vision, context.
- **Route** `:172` reserves `queued` without awaits and can spill; **decision** `:187` and
  **probed decision** `:208` implement probe → affinity → long prompt → cost.
- **Probe** `pool_proxy/routing/probe.py:132` (`ServerSlotProbe`): reads `/slots`, tokenizes
  once, computes the usable prefix per slot (`usable_prefix`, `:78`).
- **Slot choice** `pool_proxy/routing/slotselect.py:66` (`choose_slot`) and `:96`
  (`pick_prefix_slot`, highest useful prefix, free slot, cheapest cell, id).
- **Low band** `pool_proxy/routing/lowband.py`: gaps only, never forces a switch or spill.
- **Seats** `pool_proxy/routing/seats.py`: optional admission by seat with a wait ceiling
  derived from real cost.
- **Handoff order** `pool_proxy/routing/handoff_chain.py:34`: contention → cold handoff →
  swap35. The chain holds the `App`, not the planners, so tests can swap doubles.

## The scheduler

`GlobalScheduler` (`pool_proxy/scheduler/__init__.py:85`) is a facade over 13 mixins.

- **Queue** `pool_proxy/scheduler/queue.py:163` (`QueueMixin`): `submit` `:398` does GPU
  window tick, context-impossible refusal, duplicate request-id guard, backpressure, deadline
  by priority, vault registration, enqueue, cold prefetch, dispatch, then waits on the lease
  future. `_choose_dispatch` `:251` selects the next request + board + slot: priority with
  anti-starvation, board compatibility, vault affinity, migration trigger, slot choice,
  per-session/per-product serialization. `_dispatch_pending` `:576`.
- **Boards and health** `scheduler/boards.py`, `scheduler/collectors.py`.
- **Setups** `scheduler/setup.py`: the only executor of a setup switch (drain → save →
  engine stop/start → restore).
- **Vault** `scheduler/vault.py:33` (`SessionRecord`), `:65` (`SessionVault`), `:93`
  (`VaultMixin`); durable index and cold tier in `scheduler/vaulttier.py:1-18`, policy in
  `vaultpolicy.py`, purge in `vaultpurge.py`.
- **Migration** `scheduler/migration.py`; **GPU windows** `scheduler/window_epoch_park.py`
  and `pool_proxy/gpu_windows.py`; **virtual slots** `pool_proxy/virtual_slots.py`.
- **Units** `pool_proxy/units.py` models units, park modes and placements; the `/units` view
  comes from `scheduler.snapshot()` in `/stats`.

Three policies may *ask* for a setup switch, but only `GlobalScheduler.switch_setup` executes:

- `pool_proxy/ondemand.py` — a product that is not in the active setup;
- `pool_proxy/loadswitch.py` — sustained overload of the product that is present;
- `pool_proxy/traffic.py` — the demand mix picks the profile (shadow first).

## Modes and the engine

For a router backend, `ModeManager` (`pool_proxy/modes.py`) decides and executes model-set
swaps:

- `resolve` `:117` maps a client model to a canonical loaded name;
- `decide` `:162` is the hysteresis (demand window, dwell, min requests, margin, busy
  threshold); `_decide_low` adds the low-band variant;
- `enter` `:276` is the dispatch gate: a request waits (bounded by `switch_timeout_s`) for
  its model to be servable;
- `switch` `:466` executes drain → save slots → unload → load → restore → reopen, with
  rollback; `_drain` `:542` waits for `active == 0`.

`EngineClient` (`pool_proxy/engine.py:284`) is the single HTTP client to engines: it resolves
the target, builds timeouts, opens chat requests, reads `/slots`, and builds slot-operation
paths. If you need a new engine call, add it here, not in the callers.

## KV: slots, snapshots, vault, tiers

- **Slot operations** `pool_proxy/slotops.py`: the fail-closed client of the engine's
  save/restore/erase protocol with a SQLite ledger. The ledger is restart state, not a
  power-loss durability promise.
- **Dirty KV** `pool_proxy/kv/dirty.py`: deferred saves, epoch fences, exit by proof.
- **Snapshots** `pool_proxy/kv/snapshot.py`: file namespaces, sidecars, space floor, privacy
  predicate.
- **Privacy** `pool_proxy/kvprivacy.py:1-8`: sticky marks in SQLite, cleared only with
  confirmed destruction.
- **Cold codec** `pool_proxy/blobv4.py` (engine envelope reader), `coldcodec.py`
  (self-describing `KVQC` envelope), `turboquant.py` / `tqfast.py` / `tqkern.c` (codec and
  kernels), `codec_backend.py` (declared and verified at boot).
- **Tiers (D2)** `pool_proxy/kvtiers.py`, `kvtier_api.py`, `kvtier_plugin.py`,
  `kvtier_boot.py`: the core only talks to the narrow interface; with the flags off nothing
  of the plugin is imported.
- **Virtual slots** `pool_proxy/virtual_slots.py`: pure policy (`vram|host|absent`), no I/O.

## Observability

- `pool_proxy/obs/metrics.py:130` (`Metrics`) is the Prometheus exporter; `_safe` `:358-366`
  swallows a failing metric and counts it in `pool_metrics_errors_total`.
- `pool_proxy/obs/request_log.py:1-25`: best-effort, content-free per-request telemetry,
  written by a dedicated thread, drops counted.
- `pool_proxy/obs/counters.py` persists counters to `counters.json`; `fences.py` and
  `canary.py` are the fence-time and canary-exposure owners; `logredact.py` scrubs
  authorization material before logs are formatted.
- `pool_proxy/obs/paths.py:1-16`: the state directory (`POOL_PROXY_STATE_DIR` or
  `/var/lib/pool-proxy`).

## Media, STT, embed, testjobs

- `pool_proxy/media/service.py` registers media routes at `:206-215`: TTS `:150`, media STT
  `:161`, Comfy submit `:170`, Comfy job `:194`, stats `:203`. Products live in
  `media/voice.py` and `media/comfy.py`, the board broker in `media/broker.py`, backends in
  `media/backend.py`. Inert unless `settings.media.enabled`.
- The handlers do not read `Authorization`: the media gate is in `_client_auth`
  (`http/endpoints.py:70-100`). All five routes need the client key, and startup refuses an
  enabled media block with no named, non-empty key variable.
- `pool_proxy/nontext.py` is the explicit low-priority passthrough for declared non-text
  routes.
- `pool_proxy/stt.py` is the speech-to-text product (GPU legs, CPU floor, hedge);
  `pool_proxy/embed.py` the on-demand embedding product.
- `pool_proxy/testjobs.py` (job scheduler) and `testjobs_runtime.py` (executor clients and
  routes at `:828-836`, token check `:282-289`). Off by default.

## Config

- `pool_proxy/config/schema.py:2127` (`Config`) and `:1850-1854` (`Settings`; subsystem blocks
  are dataclasses with their own defaults). `BackendCfg` is at `:43`, `ModePolicy` at `:16`.
- `pool_proxy/config/validate.py:1787` (`from_dict`) is the strict loader: unknown keys are
  refused (`_build`, `:35-40`); `_backend` `:57` validates each backend. The startup-only
  media-auth check lives in `require_media_client_key` in `pool_proxy/cli.py`; it is
  deliberately not part of `from_dict` so that an offline config can still be built without
  an environment.
- The docs generator `tools/gen_config_docs.py` produces the reference section of
  `docs/configuration.md` from the schema: if you add a key, document it in the schema and
  regenerate.

## Tests and gates

- `pytest -m fast` is the step gate (`pytest.ini`); the full suite is slower and some ledger
  tests need POSIX file locking.
- Structural tests worth knowing before you split a file: `tests/test_import_boundaries.py`,
  `tests/test_t2499_app_split.py`, `tests/test_suite_layout.py` and the module-size ratchet
  `tests/module-size-ratchet.json` (checked by `tests/test_f302_module_size_gate.py`).
- The contract fixtures under `tests/fixtures/contract/` are the frozen surface (routes,
  metrics names, reasons, stats tree). A change to the external surface is expected to show
  up there.

## Where to start, by task

| You want to… | Start at |
|---|---|
| Add or change an HTTP route | `http/routes.py:28`, the handler's owner module, then `tests/fixtures/contract/routes.json` |
| Change routing | `routing/pool.py:83-226`, `routing/slotselect.py:66`, `tests/test_pool.py` |
| Change admission or the queue | `routing/admission.py:175-590`, `scheduler/queue.py:398-576` |
| Change KV residency | `scheduler/vault.py`, `virtual_slots.py`, `kv/dirty.py`, `slotops.py` |
| Change a setup/mode policy | `modes.py` (mode), `ondemand.py` / `loadswitch.py` / `traffic.py` (setup) — never execute a switch yourself |
| Add a config key | `config/schema.py` + `config/validate.py`, then `tools/gen_config_docs.py` |
| Add a metric | `obs/metrics.py`, then the contract fixture |

Line pointers name the place to start reading, not a promise that they stay stable across
refactors; the module and symbol are the durable part.
