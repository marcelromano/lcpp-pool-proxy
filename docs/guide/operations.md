# Operations

This is the on-call page: what to watch, how to take a board out without losing work, how to
change the park's setup, and what each refusal means. Everything here is something the
running process exposes; nothing requires reading the code, though the pointers are at the
bottom if you want to.

## The five things you can read

| Endpoint | Auth | What it answers |
|---|---|---|
| `GET /health` | none | Is the pool ready and is at least one backend up? |
| `GET /stats` | client key* | One JSON with everything aggregated: drain, health, setups, queue, vault, seats, STT, embed, startup. |
| `GET /metrics` | client key* | The same facts as Prometheus text, for scraping and alerts. |
| `GET /slots` | client key* | Per-session residency: `vram`, `host` or `absent`, plus per-backend slot occupancy. |
| `GET /pool/plan?product=…` | client key* | What the pool *would* do for a hypothetical request, read-only. |

\* only when `settings.client_key_env` is set. `/health` is always open, but `/pool/media/*`
is different: those routes always require the client key (see
[security](security.md)).

### `/health`

`200 {"status":"ok","backends_up":[...],"backends_down":[...]}` when at least one backend is
healthy and not blocked; `503` with `{"status":"down", ...}` when none is. It also returns
`503` while the app has not finished starting, or when the KV tier worker has a last error
(the body carries the reason). It is the readiness signal a load balancer should use.

### `/stats`

One JSON object. The keys you will use most:

| Key | Meaning |
|---|---|
| `drain` | Per backend: `paused`, `ttl_s`, `inflight`, `queued`, `fenced`. |
| `health` | Per backend: `state` (`ok`/`held`/`absent`), reason, streak, age of the last good sample. |
| `flags` | Which optional features are on (handoff tier, prefetch, audit, prefix-hash exact…). |
| `scheduler` | Present when the unit scheduler is on: setup, switching target, last switch, queue, vault, GPU windows, shadows, traffic, load switch… |
| `units` | Park mode, active product per unit, drains, waiting demand. |
| `seats` | Admission-by-seat view: seats, used, free, lost seats, waits. |
| `stt`, `embed` | The on-demand sidecars: config in force, warm/loading, current refusal, counters. |
| `tiers`, `phases`, `budget`, `recent` | KV tier plugin: enabled, phase timings, budget and recent samples. |
| `startup` | `timed_out: true` means a named startup step was aborted at its deadline. |
| `error` | Only if an optional block failed to build; the rest of the body is still served. |

Nothing here contains prompt text: sizes, hashes, labels and counts only.

### `/metrics`

Prometheus text. A few families worth putting on a dashboard:

- `pool_requests_total`, `pool_request_duration_seconds`, `pool_http_requests_total`,
  `pool_route_decisions_total` — traffic and where it went. In
  `pool_route_decisions_total`, the `reason` label carries the same value as
  `X-Pool-Reason`.
- `pool_backend_up`, `pool_inflight`, `pool_queue_depth`, `pool_service_seconds_avg`,
  `pool_ttft_p95_seconds` — per-board capacity and latency.
- `pool_prefix_reused_tokens_observed_total`, `pool_prefix_reused_tokens_estimated_total`,
  `pool_probe_seconds` — is prefix reuse actually happening, and what the probe costs.
- `pool_metrics_errors_total` — the expositor never crashes the pool; a metric that fails is
  swallowed and counted here. Non-zero means you are missing data, not that the pool is down.
- `pool_scheduler_virtual_evictions_total`, `pool_scheduler_vault_saves_total`,
  `pool_kv_lost_total{reason}` — KV parks and the taxonomy of KV that was lost.
- `pool_fence_episodes_total`, `pool_fence_seconds_total` — time boards spend fenced.
- `pool_seats_total`, `pool_seats_used`, `pool_seats_free`, `pool_seat_lost_total` — the
  admission-by-seat view.
- `pool_kv_tier_enabled`, `pool_kv_tier_activation_blocked` and `pool_kv_tier_backends` are
  always present; the remaining `pool_kv_tier_*` series appear when the tier plugin runs.
  `pool_stt_*`, `pool_media_*`, `pool_embed_up`, `pool_shadow_*`,
  `pool_setup_switches_total`, `pool_setup_switch_seconds`, `pool_load_switch_*` and
  `pool_traffic_*` appear with their subsystems.

The authoritative list is whatever the process prints; the code that builds it is
`pool_proxy/obs/metrics.py` plus the per-subsystem exporters.

## Draining a board

Use it before stopping an engine by hand, before a GPU window, or when a board misbehaves.

```bash
curl -s -XPOST localhost:8100/pool/drain \
  -H "Authorization: Bearer $POOL_DRAIN_KEY" \
  -H 'content-type: application/json' \
  -d '{"backend":"gpu-a","ttl_s":600,"wait_s":120}'
```

- Select exactly one board, by `backend` name or by configured `engine_id`.
- `ttl_s` must be within 1..7200; `wait_s` must satisfy `0 < wait_s < ttl_s`.
- `200` = drained: the board is paused, in-flight turns are done, deferred saves were flushed.
- `409` = not drained in time; the body lists `blockers` (`inflight`, `queued`, `slot_busy`,
  `dirty_fenced`, `operation_blocked`, `slotops_*`, `snapshot_pending`, `mode_switching`, …).
  Read them; do not force.
- `401` = no key configured, or the wrong one. With no `POOL_DRAIN_KEY` in the environment
  nobody can drain (fail-closed).

Resume:

```bash
curl -s -XPOST localhost:8100/pool/resume \
  -H "Authorization: Bearer $POOL_DRAIN_KEY" \
  -H 'content-type: application/json' -d '{"backend":"gpu-a"}'
```

`resume` is idempotent and hands the board back to the scheduler immediately. It releases the
drain lease only: it never releases a dirty-KV or writer fence. Those end by proof (a
published snapshot, a confirmed epoch change), not by an operator asking.

A drain deliberately **does not** reset health, dirty KV or writer fences. That is why it is
safe, and why a board can still be fenced after a successful drain.

## Changing the park setup

The setup is the set of products mounted across the bench. Switching it is a big operation
(drain, save KV, stop engines, start engines, restore sessions), so the endpoint accepts and
runs it in the background.

```bash
curl -s localhost:8100/pool/setup -H "Authorization: Bearer $POOL_SETUP_KEY"   # read state
curl -s -XPOST localhost:8100/pool/setup \
  -H "Authorization: Bearer $POOL_SETUP_KEY" -H 'content-type: application/json' \
  -d '{"setup":"example-setup-a","reason":"manual"}'                          # 202 accepted
```

Follow it in `/stats`:

- `scheduler.setup` — active setup;
- `scheduler.switching` — the target while a switch runs (`null` = none);
- `scheduler.last_switch` — `{from,to,reason,ok,error,seconds,...}` of the last one;
- `scheduler.setup_pending` / `last_refusal` — a declared setup that could not be taken yet,
  and why.

Status codes: `202` accepted, `400` unknown target, `401` no/wrong key, `409` refused right
now (`Retry-After`), `503` during a switch already in progress. Two keys are accepted:
`POOL_SETUP_KEY` and `POOL_DRAIN_KEY` (whoever can drain can choose the setup). With neither
in the environment, the endpoint is closed.

Three policies can also switch the setup on their own. They only *decide*; the switch always
runs in the scheduler:

- **on demand** (`units.on_demand`): a request for a product the active setup does not have;
- **load switch** (`units.load_switch`): sustained overload of the product that is present
  while another board is idle; can run in shadow (decides, does not execute);
- **traffic** (`units.traffic`): the demand mix picks the profile; can run in shadow.

`/stats.scheduler.load_switch`, `.traffic` and the `pool_load_switch_*` / `pool_traffic_*`
metrics are how you audit a decision after the fact.

## Purging the vault

`POST /pool/vault/purge` (authenticated with `POOL_DRAIN_KEY`) discards vault snapshots by
backend/product/family/identity and is a **dry run by default**: it reports what it would
delete. Filters are validated by the owner of the policy (`scheduler/vaultpurge.py`), and
`older_than` accepts seconds or `6h`/`30m`/`2d`-style strings. Use it to reclaim tmpfs or to
retire a model's snapshots; never as a way to "free a slot" that is fenced.

## Restarting and rolling back

There is no hot reload. To change config or code: restart the service.

```bash
systemctl restart pool-proxy
journalctl -u pool-proxy -f
```

State that survives a restart: slot-operation ledgers, `counters.json`, the vault index, the
request log. State that does not: in-memory queues, affinity mirrors and slot ownership. The
vault-owner lock prevents two instances from sharing vault directories; a restarting
instance waits for the old process to exit.

Rollback levers that do not need a config edit: `POOL_COUNTERS=0`,
`POOL_CODEC_PREFLIGHT=0`, `POOL_VAULT_OWNER=0` (only if the instance owns no vault), plus the
per-feature kill switches in the config (`plan_endpoint`, schema normalize, shadow mode
flags, …).

## Failure playbook

| What you see | What it means | What to do |
|---|---|---|
| Every route `401` | `client_key_env` is set but its variable is missing/empty, or the client sent no bearer | Export the key, or restart with the variable set. |
| `403` on `/pool/media/*` | No `client_key_env` is configured; media always needs the client key | Set `settings.client_key_env` and export its variable; then restart. |
| Process exits with code `5` | `settings.media.enabled` is true but `client_key_env` is missing or its variable has no value | Read the message on stderr, fix the setting or export the value. |
| `503` + `X-Pool-Reason: starting` | Startup steps have not finished (see `/stats.startup`) | Wait; check `journalctl` for the step that timed out. |
| `503` + `setup_unavailable` | The active setup has no product for this model | `POST /pool/setup` for a setup that has it, or enable an on-demand policy. |
| `503` + `queue_timeout` | The global queue deadline expired | Check queue depth, a draining/fenced board, and whether one product is monopolizing the park. |
| `503` + `no_loaded_board` | A router backend has no model loaded | Check the router process and `modes` state in `/stats`. |
| `503` + `gpu_window` / `gpu_window:setup_warmup` | A gpu-run ticket owns the board | Wait for the window; it is a reservation, not a fault. |
| `503` + `upstream_error` | The engine is unreachable or returned a transport failure | Check the engine; the backend has been marked hard-failed. |
| `503` + `dirty_snapshot` | Dirty KV could not be snapshotted; resident KV was preserved | Wait for the writer (`dirty_wait_s`), or resolve the fence. Never delete the state files. |
| `503` + `model_unavailable` | A mode switch failed or timed out | Read the mode state and the router logs. |
| `503` + `ctx_insufficient` | The request does not fit any board's context | Shrink the request or mount a bigger context. |
| `/health` `503` with `status: down` | No backend healthy/ready, or startup incomplete | Look at `backends_down` and `/stats.health`. |
| `/stats` has an `error` field | An optional block failed to build; the rest still works | Fix the optional subsystem's config; the pool keeps serving. |
| `pool_metrics_errors_total` climbing | Some metric fails to render | A bug in the exporter; data is missing, the pool is fine. |

Golden rule: `X-Pool-Reason` plus `Retry-After` is the contract. If a refusal has no reason,
that is a bug worth reporting.

## Housekeeping

- **Disk:** the request log grows (`<state>/request-log.jsonl`); the cold vault is bounded by
  its TTL and cap; the tmpfs vault is bounded by `vault.max_bytes` and the mount.
- **Request log gate:** `python -m pool_proxy.request_log_gate <log> [--days N] [--json]`
  summarizes real traffic vs. campaign traffic offline, without network.
- **Logs:** the process redacts authorization material before formatting, so a key should
  never appear in the journal. If you see one, treat it as a security bug (see
  [security](security.md)).

## Where this comes from

- 🟢 `pool_proxy/http/endpoints.py:101`, `:109`, `:113`, `:218`, `:247` — `/health`, `/v1/models`, `/stats`, `/slots`, `/metrics`.
- 🟢 `pool_proxy/obs/metrics.py:130` (`class Metrics`) and `:358-366` (`_safe`, errors counted).
- 🟢 `tests/fixtures/contract/metrics-names.json` — sampled authoritative metric names.
- 🟢 `pool_proxy/http/drain.py:1-20`, `:86-160` — drain/resume contract, blockers, no fence reset.
- 🟢 `pool_proxy/http/setup.py:1-15`, `:81-150` — setup keys, 202, refusals, `/stats` follow-up.
- 🟢 `pool_proxy/http/vault.py:25-95` and `pool_proxy/scheduler/vaultpurge.py` (filters, `older_than`).
- 🟢 `pool_proxy/http/plan.py:1-22`, `:38-80` — plan endpoint and its status codes.
- 🟢 `pool_proxy/scheduler/queue.py:398-460` — backpressure and queue deadline (`503`, never `429`).
- 🟢 `pool_proxy/routing/admission.py:419-440`, `:460-500` — refusal bodies and `X-Pool-Reason`.
- 🟢 `pool_proxy/cli.py:34-75` and `pool_proxy/obs/paths.py:1-16` — restart and state-directory behaviour.
- 🟢 `pool_proxy/cli.py` — `require_media_client_key` and exit code 5.
- 🟢 `pool_proxy/vault_guard.py:1-26` — vault-owner lock.
- 🟢 `pool_proxy/request_log_gate.py:1-17` and its CLI in `:27-29`/`:271`.
- 🟢 `pool_proxy/obs/logredact.py:1-20` and `pool_proxy/http/routes.py:33` — log redaction installed at boot.
- 🟡 Exact Prometheus series counts depend on labels and enabled flags; treat any count as runtime-dependent.
