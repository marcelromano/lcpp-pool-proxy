# Operations

How to run it, how to watch it, and what to do when it misbehaves. This page assumes the
concepts from [concepts](concepts.md); the behaviour is in [architecture](architecture.md).

---

## Deployment shape

One process, one systemd unit.

```ini
# deploy/pool-proxy.service (trimmed)
[Service]
Type=exec
EnvironmentFile=/etc/pool-proxy.env
ExecStart=/opt/pool-proxy/.venv/bin/python -m pool_proxy -c /opt/pool-proxy/deploy/config.yaml
WorkingDirectory=/opt/pool-proxy
Restart=on-failure
RestartSec=10
DynamicUser=yes
NoNewPrivileges=yes
ProtectSystem=strict
ProtectHome=yes
```

What the unit needs to be able to reach:

| Requirement | Why |
|---|---|
| `EnvironmentFile` with every `key_env`, `POOL_DRAIN_KEY`, `POOL_SETUP_KEY` | keys never live in the config file |
| Writable state directory (`POOL_PROXY_STATE_DIR`) | ledgers, counter snapshot, request log, kill switches |
| Writable snapshot stores (hot/cold) | parking, handoff, tiers |
| Network to every backend, to the health bridges and to the window/executor endpoints | routing, health, reservations |
| Outbound SSH to the actuator command target, **only if** `units.actuator.enabled` | setup switching |

Optional drop-ins ship in `deploy/pool-proxy.service.d/` (handoff, cold tiers, priority,
test jobs) so a feature can be enabled by a file, not by editing the unit.

**Restart is the only way to apply config.** A restart drops in-flight turns. That is why the
drain exists and why the pool is normally restarted inside a maintenance window.

---

## Deploy

1. **Drain.** `POST /pool/drain` per backend with a `ttl_s` that comfortably covers the window.
   `200 {"drained":true}` means: no reservations, no in-flight turns, no slot holds, deferred
   dirty saves flushed, no pending slot operations. `409` means **do not stop anything** — the
   pause stays until resume or TTL, and the reason is in the body.
2. **Restart.**
   ```bash
   systemctl restart pool-proxy
   ```
3. **Verify**, in this order:
   ```bash
   curl -s localhost:8100/health    # 200 with a non-empty backends_up
   curl -s localhost:8100/stats     # look at .startup, .health, .drain
   curl -s localhost:8100/slots     # residency per session
   ```
   Boot has a budget (`start_timeout_s`, default 120 s). If a step hangs, the pool stays in
   `starting` (503 to clients) and `/stats.startup` names the step — that is by design: a
   half-started pool must not accept work.
4. **Resume.** `POST /pool/resume` per backend (or let the TTL expire).

Health endpoint semantics, because they are easy to misread:

| Response | Meaning | Operator action |
|---|---|---|
| `200 {"status":"ok","backends_up":[…]}` | At least one backend is healthy and unfenced | none |
| `503 {"status":"down",…}` | No backend is routable — all absent, fenced, drained or still starting | check `/stats.health` and `/stats.drain` before concluding the service is broken |
| `503` during boot | Pool is `starting` (start budget not finished) | wait; if it persists, read `/stats.startup` |

A 503 health response is a *legitimate* state, not necessarily a crashed service. Load balancers
and deploy scripts must treat it accordingly (accept "alive but no capacity" separately from
"not listening").

### Config goes through the repo, never through the live file (t2493)

`deploy/*.yaml` in the destination is **deployed**, not edited. Editing the live file (as the
`deploy-stt.py --apply` flag allowed for the STT chain on 29/11; the flag was removed in t2499 and
the script only validates) puts the production ahead of the repo, and the next `apply` overwrites it
— that is exactly how the t2474 STT config was lost on 30/11. The flow is: change
`containers/pool-proxy/deploy/config-*.yaml` in the repo → commit →
`scripts/deploy/pool-proxy.sh deploy` (= `check` → `apply --restart --yes` → `check`).

`scripts/deploy/pool-proxy.sh apply` refuses to extract when a `deploy/*.yaml` **or** a
`pool_proxy/**` file of the destination differs from the manifest of the **last deploy** (local
edit or deletion):

| exit | meaning | what to do |
|---|---|---|
| `20` | drift: the file(s) are listed, **nothing was written** | `apply --adopt-local` (copies the live file to `work/deploy-adopt/<comp>-<ts>/` for review), merge into the repo, commit, re-run |
| `21` | `--adopt-local` copied the live file(s) and stopped **before** deploying | merge/commit, then `deploy --yes` |
| `22` | the config of the candidate was refused by the destination's parser: nothing restarted, extraction rolled back | fix the YAML in the repo, commit, re-run |
| `0` | no drift (or `--force-drift`, which overwrites the local edit and records it in `/var/lib/deploy/pool-proxy.log`) | — |

`deploy/setups/*.yaml` is watched too. Files that never went through a deploy are listed as a
note and preserved (they are not repo-owned). Test: `bash scripts/deploy/test_pool_proxy_drift.sh`.

**The gate, not the operator, looks for drift.** `pool-proxy.sh check` compares the deployed
manifest with `origin/master` (behind? outside the master?) and with the live files, exit `0`
clean / `8` gate failed / `2` inconclusive. On control-host `pool-proxy-gate.timer` runs the same check
daily at 06:20 and drops a `fila-ingest/1` item into `/var/lib/restart-loop-alert/dropbox`, which
the Windows repo harvests with `fila ingest`. The full command/exit-code table lives in
`scripts/deploy/README.md`; do not duplicate it here.

---

## Rollback

- **Config change:** revert the file and restart. Every hot-path feature also has a one-line
  switch (see [configuration § rollback](configuration.md#determinism-and-rollback)) — prefer
  the switch, it needs no deploy.
- **Binary change:** keep the previous release directory and systemd unit; `git checkout` the
  previous commit, reinstall, restart. The state directory is forward compatible for ledgers;
  snapshots are validated by contract, so an older binary refuses incompatible snapshots instead
  of corrupting them.
- **Draining-driven rollback:** if the new version fails its health check, resume the drained
  backends *after* rolling back, otherwise the pool stays fenced with the old code too.

---

## Maintenance operations

### Drain / resume

```
POST /pool/drain   {"backend":"big-board","ttl_s":3600,"wait_s":300}
POST /pool/resume  {"backend":"big-board"}
```

- Auth: `Authorization: Bearer $POOL_DRAIN_KEY` (missing key → 401; the routes are independent
  of test jobs).
- Bounded TTL (1–7200 s) and `0 < wait_s < ttl_s`.
- Drain closes admissions immediately and never cancels an in-flight turn or a post-response
  save.
- Drain does **not** reset health, erase private KV, clear dirty fences or invent ACKs. An
  unreadable ledger is never "drained".
- A restart loses the in-memory lease: do not restart the pool during a GPU window.

### Choosing a setup

```
GET  /pool/setup                 # current, declared, switching, last switch, on-demand state
POST /pool/setup {"setup":"S-FN"}  # pinned switch (operator)
```

Manual selection also **pins** the setup, which disables on-demand returning behaviour until
unpinned. A product that the active setup cannot serve gets `503 + Retry-After` immediately,
unless on-demand switching is enabled for it.

### Engine lifecycle rules

- The proxy never restarts a crashed engine on its own. It stops/starts engines only as part of
  an explicit setup switch (actuator) or an STT leg start/stop.
- A shared router-mode backend has exactly one controller: the proxy. Running a second
  load/unload loop against it (a script, another scheduler, a human) is how KV is lost.
- Never start an engine while a window ticket holds its board; the window tool's guard and the
  pool's fence both enforce this from their side.

### Stopping the process

The shutdown order lives in `pool_proxy/shutdown.py`: STT leg first, then the counter snapshot,
job runner, pending post-response saves, scheduler, units, swap, handoff, mode managers, TTL
tasks, health loop, KV tiers, and the HTTP session **last**. Each step is isolated — a step that
fails is named in the log and the rest still runs — and the session is closed even when a step
fails or the shutdown is cancelled, so a restart never leaves
`ERROR asyncio Unclosed client session` in the journal. A `stop` that logs
`stop: etapa '<name>' falhou` did its job: that named step is what to look at, the process went
down cleanly.

---

## Observability

### `/metrics` (Prometheus)

| Family | Answers |
|---|---|
| `pool_requests_total`, `pool_request_duration_seconds`, `pool_http_requests_total` | volume, latency, status codes by route |
| `pool_route_decisions_total{backend,reason}`, `pool_requests_total{backend,status}` | *why* traffic went where it did, and how it ended |
| `pool_backend_up`, `pool_inflight`, `pool_queue_depth`, `pool_service_seconds_avg` | per-backend load and health |
| `pool_prefix_reused_tokens_{estimated,observed}_total`, `pool_affinity_route_total`, `pool_affinity_result_total`, `pool_prefix_reusable_{requests,tokens}_total` | is prefix reuse actually happening |
| `pool_probe_seconds_{sum,count}`, `pool_probe_errors_total` | probe cost and failures (a probe must never be the bottleneck) |
| `pool_handoff_total{result}`, `pool_handoff_stage_seconds{stage}` | cold handoff outcomes and where time went |
| `pool_mode_switch_total{result}`, `pool_mode_slot_ops_total`, `pool_backend_mode`, `pool_mode_switching` | router-mode switching |
| `pool_unit_*`, `pool_scheduler_setup_switches_total`, `pool_setup_switches_total{from,to,reason}` | bench-level setups and *why* each switch happened |
| `pool_setup_switches_15m`, `pool_setup_flap_total{profile}` | setup flapping: switches in the last 15 min and how often the alert fired |
| `pool_scheduler_virtual_*`, `pool_virtual_reconcile_pending`, `pool_virtual_slots_view_timeout_total`, `pool_scheduler_vault_*` | sessions above `np`: parks, restores, refusals, pending reconciliation, vault pressure |
| `pool_scheduler_vault_saves_total{result,reason}` | every attempt to save resident KV: `result="refused",reason="engine"` is the engine rejecting the save (ENOSPC or terminal failure — the `save_recusado` of 30/11); `no_space` is the tmpfs guard, `precheck` the pool refusing before the POST, `envelope`/`transport` the wire failures. Persistent across restarts. |
| `pool_fence_episodes_total`, `pool_fence_episode_seconds`, `pool_fence_seconds_total` | how long boards spend fenced, by family |
| `pool_stt_total`, `pool_stt_hedges_{total,1h}`, `pool_stt_discarded_cpu_seconds_total`, `pool_stt_leg_*` | STT chain, hedge cost, board gate telemetry |
| `pool_health_bridge_journal_*` | bridge health (are the bridges themselves healthy) |
| `pool_canary_unexposed_seconds`, `pool_canary_exercises_total` | is a canary feature actually being exercised |
| `pool_state_layout_refusals_total` | snapshots refused for contract mismatch |
| `pool_schema_normalizations_total`, `pool_dirty_wait_total`, `pool_dirty_fence_release_total` | repair and backpressure behaviour |

Conventions worth knowing: counters that must survive restarts are also persisted to
`counters.json`; gauges report the last known value; and every label value is sanitized (no
quotes/newlines, empty becomes `unknown`).

### `/stats` (one JSON, humans and scripts)

Top-level blocks:

| Block | Contents |
|---|---|
| `health[]` | `state` (`ok`/`held`/`absent`), `reason`, `streak`, `absent_after`, `absent_hold_s`, `last_ok_s` |
| `drain[]` | `paused`, `ttl_s`, `inflight`, `queued`, `fenced` |
| `scheduler` | `setup`, `setup_declared`, `switching`, `switch_modes`, `last_switch`, `on_demand`, `gpu_windows`, `queue_depth`, `sessions_tracked`, `duplicate_requests_blocked`, `backpressure_*`, `vault` (incl. `saves` by result/reason, `floor` with the key that decided the tmpfs slack, `budget` — which now includes that same floor as `min_free_bytes`/`min_free_source` — and `index.orphan_grace_s`), `virtual_slots` (incl. `reconcile_pending`, `slots_view_timeouts`), `migrations`, `boards` |
| `units` | park mode, active product per unit, drains, waiting demand (when enabled) |
| `tiers`, `phases`, `budget` | KV tier activation, phase timings, budget samples |
| `stt` | `on_demand` in force (budgets per reason), `warm`, `requests`, `gpu_busy`/`cpu_busy`, `gpu_refusal`, `hedge` (enabled, ETA limit, last outcome, discarded CPU seconds, hedges/hour), `counters`, and `chain[]` when more than one leg exists |
| `startup` | boot watchdog: which step hung, whether it timed out |
| `flags` | KV-tier feature flags as configured |

Only aggregates and opaque labels — no prompts, no session content.

The vault blocks (`saves`, `floor`, `budget`, `index`) have a **stable shape**, and the values
that are contract are tested, not just the key names: the refusal reasons are the declared
vocabulary (zeros included), `refused_total` is their sum, the metric series
`pool_scheduler_vault_saves_total{result,reason}` counts the same numbers, `floor.source` is one
of `settings`/`vault`/`low_session`/`default`, and `index.orphan_grace_s` is the value the owner
resolved (60 s without the durable index, 300 s with it, an explicit config value wins). A
reason outside the vocabulary never adds a key here: it stays in the series and in a warning.

Canary exposure and fence timings are **metric families only** (`pool_canary_*`,
`pool_fence_*`); there is no `/stats` block for them.

### `/slots`

Per-session residency (`vram` / `host` / `absent`), slot occupancy per board, and the raw
engine slot view where available. Read-only; it never triggers a save or restore.

### Request log

```bash
python -m pool_proxy.request_log_gate /var/lib/pool-proxy/request-log.jsonl --days 7
python -m pool_proxy.request_log_gate … --days 0 --json --include-campaign
```

One JSON line per request, **content-free**: timestamp, model, backend, status, token counts,
timings, route reason, handoff outcome, origin labels (`model_group`, `campaign`), session
label, residency before/after, reusable-prefix numbers, draft depth. The gate separates real
traffic from benchmark campaigns and computes *avoidable* prefill (`max(0, min(reusable, prompt)
- cached)`) in tokens and seconds; green at ≥10 % of tokens or ≥5 s/h.

Benches stamp `X-Park-Campaign`; the pool consumes it and does not forward it upstream. Use
`--include-campaign` before drawing conclusions about production traffic.

### Counters and canaries

- `counters.json` is written periodically and read at boot: series that would otherwise reset
  silently keep their history.
- A canary that is enabled but never exercised reports it: `pool_canary_unexposed_seconds`.
  "Green because nothing happened" must be visible (metrics only; there is no `/stats` block).

---

## Failure playbook

| Symptom | First check | Action |
|---|---|---|
| `/health` 503, all boards down | `/stats.health` (`state`, `reason`), `/stats.drain` | If drained/paused: resume. If `absent` with `engine_not_on_gpu`: the engine fell back to CPU — restart the engine, the pool will not. If `absent` with `timeout`/`http_…`: check the bridge and the engine port. |
| Board flapping in and out | `pool_fence_episodes_total`, `pool_health_bridge_journal_*`, streak in `/stats.health` | A flapping bridge is usually a restarting telemetry service; hysteresis (`absent_after`, `health_failures`) exists for this. Fix the source, do not "fix" the board. |
| Clients get 503 with `Retry-After` | `X-Pool-Reason`, `/stats.queue_depth`, board slots | Queue full / no placement / window: read the reason. Long waits belong to `switch_timeout_s`, `queue_timeout_s` and the client timeout budget. |
| Dirty fence stuck | `/stats.drain` (`fenced`), logs for `fence de KV sujo liberado` | The fence drops when the save lands or the engine provably restarts. Never force it by editing state: restarting the engine *is* the proof, and it is safe because the KV is already considered lost. |
| Setup switch fails | `/stats.scheduler.last_switch`, `pool_scheduler_setup_switches_total{result}` | The scheduler rolls back automatically. If `result="unhealthy"`, the engines did not come back: fix the actuator/unit, the scheduler retries every `recover_interval_s`. |
| Setup switching back and forth (flapping) | `pool_setup_switches_15m` (>2 = flapping), `pool_setup_switches_total{reason}`, `/stats.scheduler.on_demand.profiles[].flapping` / `.switches_in_window` | Two real demands fighting over the boards: every fix here is a *policy* fix, not a speed fix. The knobs are `back_demand_persist_s` (back-product demand must persist), `back_min_idle_s` (do not drop a session in use), `min_switch_interval_s` (floor between switches) and `flap_cooldown_s` (production wins while the alert is armed). Alert: `pool_setup_switches_15m > 2`. When both products are hot, prefer a setup that keeps the expensive product mounted (e.g. `S-INK-35` instead of `S-INK`) over paying the same switch twice. |
| Sessions not parking / always cold | `pool_scheduler_virtual_*`, `/stats.scheduler.virtual_slots`, `pool_virtual_reconcile_pending` | `pending` boards were never read: fix `/slots` reachability, the health loop closes the pending state on the first good sample. Refusals carry reasons (`no_slot`, `budget`, `fence`, …). |
| Restore refused (`state_layout_mismatch`) | `pool_state_layout_refusals_total{reason}` | The engine's serialized layout differs from the blob's. Expected after an engine upgrade: the turn is cold by declaration. Do not disable `state_layout_legacy_refuse` outside a rollout window. |
| 503 and the engine refused the save (`save_recusado` in the journal) | `increase(pool_scheduler_vault_saves_total{result="refused",reason="engine"}[10m])`, `/stats.scheduler.vault.saves`, `/stats.scheduler.vault.budget`, `df -h /kvslots` | The tmpfs is full or the mount is broken. The guard rails are `vault.min_free_bytes` (one floor, t2509 #7), `vault.max_bytes`/`ttl_s` and `virtual_slots.min_park_tokens` (measured against the real slot KV since t2509 #2). Nothing restarts an engine. |
| Parked sessions keep coming back cold | `/stats.scheduler.vault.index` (`enabled`, `recovered`, `index_restored`, `orphan_grace_s`) | With the durable index on, a restart restores sessions instead of pruning them; the orphan grace is 300 s (60 s with the index off) so a slow save is not mistaken for garbage. `recovered: false` suspends pruning by design. |
| Boot hangs / never binds | `/stats.startup` (if reachable), logs | `start_timeout_s` bounds boot; the step that hung is named. Common causes: unreachable engine on `/slots`, a mount missing for tiers, an actuator path failing. |
| STT always answers from CPU | `/stats.stt` (`chain`, `budget`, `last`), `pool_stt_leg_*` | `gpu_refusal`/leg reason tells you which gate closed: window, busy, setup, disabled, board gate. A closed board gate is fail-closed by design. |
| Prefix reuse near zero | `pool_prefix_reused_tokens_estimated_total`, `pool_probe_errors_total`, `pool_affinity_route_total{outcome}` | If the probe is erroring, you are in estimate mode; if `outcome` is mostly `cold`, the workload really is cold or the session id is missing. |
| Latency worse after a config change | `pool_route_decisions_total`, `pool_service_seconds_avg` | Compare reason mix before/after. Most latency regressions here are `prefill_tps`/`decode_tps` values or a `weight` that flips the preferred board. |
| A restart reset a dashboard | `counters.json` mtime, `POOL_COUNTERS` | Counter persistence disabled or the state dir not writable. |
| Test jobs never run | `/pool/testjobs`, `testjobs.disable` file, board idleness | They only run in gaps; production traffic always wins. |

---

## Capacity and latency math

The budgets an operator tunes are multiplied, not added:

```
client timeout  >  queue_timeout_s / switch_timeout_s
                 + queueing + prefill + decode
                 + (handoff stage budget, if any)
```

- `switch_timeout_s` must exceed `min_mode_s` + dwell + load, otherwise requests time out mid
  switch and you get 503s that look like capacity problems.
- The handoff prefill budget is *derived*: `tokens / prefill_tps × margin + stage_overhead_s`.
  A big prompt can legitimately take minutes; the per-call `handoff_timeout_s` is only a floor.
- Batch (`low`) waits are supposed to be long (`low_wait_s`), interactive waits are not
  (`queue_timeout_s`). If both are set high, batch eats the bench.

---

## Do not

- Do not run two controllers against the same router-mode engine (proxy + script + human).
- Do not restart the pool during a GPU window or while drained backends are still expected to
  come back by TTL.
- Do not delete snapshot files or `counters.json` to "clean up": the first loses KV (silently
  cold turns), the second loses observability history.
- Do not hand-edit a slot-operation ledger. If one is stuck, restart the engine (a new epoch is
  the sanctioned proof) and let reconciliation run.
- Do not raise `np` in config without restarting the engine with matching slots; the proxy
  cannot detect the mismatch.
- Do not lower context size to fit a model "just a bit": the contract per product exists to make
  that decision explicit, with a measurement, not a rounding.
