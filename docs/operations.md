# Operations

How to run it, how to watch it, and what to do when it misbehaves. This page assumes the
concepts from [concepts](concepts.md); the behaviour is in [architecture](architecture.md).

---

## Deployment shape

One process, one systemd unit.

```ini
# containers/pool-proxy/deploy/pool-proxy.service (trimmed)
[Service]
Type=exec
EnvironmentFile=/etc/example/env-01.conf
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

Optional drop-ins ship in `containers/pool-proxy/deploy/pool-proxy.service.d/` (handoff, cold tiers, priority,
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

### Checklist de deploy de sidecars (F-876b)

1. Use a **config candidata efetiva** do control-host. Rode `tools/sidecar_smoke.py --config <yaml>` sem `--execute` e confira a cobertura: STT primário/backups, embed primário/fallback e mídia com unit. Compare cada destino com o inventário de CTs do deploy, incluindo o estudio-host quando houver sidecar de mídia nele. Um alvo habilitado ausente bloqueia o aceite.
2. Em cada CT do plano, confira `engine-ctl`, allowlist da unit e a chave **pública** do `pool-proxy-actuator` no `authorized_keys` do usuário remoto, com o forced-command e as restrições previstos. Confira no control-host a chave privada própria do `pool-proxy`, permissões, `known_hosts` e argv da config candidata. Não aceite sucesso com SSH administrativo.
3. Somente em janela autorizada: drene pedidos e impeça novas admissões ou trocas concorrentes durante o ciclo, confirme capacidade para subir cada sidecar e ausência de tickets conflitantes. Do control-host, no checkout do deploy, execute com o usuário do serviço e seu ambiente SSH:

   ```bash
   sudo -H -u pool-proxy -- /opt/pool-proxy/.venv/bin/python tools/sidecar_smoke.py --config <yaml> --execute
   ```

4. Guarde o resultado por host/unit. O smoke verifica todos os alvos antes da primeira mutação e exige as duas transições com a chave do atuador e retorno ao estado original. `rc=255` reprova o smoke; investigue autenticação, host key e conectividade. Se houver erro, timeout ou restauração incompleta, não reabra tráfego até verificar o estado das units e concluir o rollback do contrato. Após o smoke, valide saúde e remoção do fence antes de reabrir. O teste local com atuador simulado não substitui esta evidência.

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

### Discarding vault snapshots by backend / engine identity (F-523/t2653)

```
POST /pool/vault/purge {"backend":"amd-block-35b"}                       # dry-run: lists
POST /pool/vault/purge {"backend":"amd-block-35b","dry_run":false}      # executes
POST /pool/vault/purge {"backend":"amd-block-35b","state_layout":"ss-…"}  # only stale ones
POST /pool/vault/purge {"older_than":"6h","dry_run":false}              # only the idle ones
POST /pool/vault/purge {"state_layout":"ss-…","older_than":"30m","dry_run":false}  # both
```

Why it exists: when an engine changes in a way that makes its old v4 blobs unreadable, the
restore of a parked session either fails on the engine — which **clears the destination slot**
before the native reader refuses — or costs a cold prefill. Until this route, the only ways a
snapshot left the vault were the TTL (`vault.ttl_s`), the LRU under `vault.max_bytes` and the
orphan sweep; there was no way to say "discard only this backend's blobs".

- Auth: `Authorization: Bearer $POOL_DRAIN_KEY` (same maintenance key as `/pool/drain`:
  whoever may stop a board may discard its vault). Missing key → 401.
- `dry_run` is the **default**: the response lists what *would* leave (per session:
  `session_id`, `backend`, `product`, `family`, `state_layout`, `state_version`, `bytes`,
  `cold`) plus `matched: {sessions, bytes}`. Nothing on disk, in the index or in the history is
  touched.
- Filters, all optional but **at least one** is required (no filter → 400):
  - `backend` / `product` / `family` — scope: the blob was saved by that board / product /
    state-contract family (equality);
  - `state_layout` / `state_version` — the identity that is **current** now: what does not
    match it is stale. A blob whose identity cannot be proven (legacy row without a
    discriminator, cold-only copy, unreadable header) is counted in `skipped.unknown` and only
    leaves with `include_unknown: true`.
  - `older_than` (t2921) — **age**, independent of identity: `3600`, `"90s"`, `"30m"`, `"6h"`,
    `"2d"`. It is the same quantity as `vault.ttl_s` (`clock()` minus the session's last
    activity; each entry in the answer carries `idle_s`). Alone it means "discard what nobody
    touched for X"; combined with `state_layout`/`backend` it means "the stale blob that has
    already been parked for X" — the usual end-of-window cleanup.
- Sessions in flight are never touched: queue, admission lease, pending/running migration, or a
  setup switch in progress (→ `409` + `refused: switching`). They come back as
  `skipped.protected`.
- The whole snapshot **family** goes (`.bin` + `.dft`/`.ckpt`), plus the cold-tier generation
  when `vault.cold` is on. It never demotes: a "discard" that copied the blob to the cold tier
  would not have discarded anything.
- Recorded as `vault_history.reason='purge'`, which the existing readers already expose:
  `/stats.scheduler.vault.evictions_history.purge` (durable) and
  `pool_scheduler_vault_evictions_total{reason="purge"}`. Freed bytes:
  `pool_scheduler_vault_purge_bytes_total`. Last request:
  `/stats.scheduler.vault.purge`.
- Engine promotion (u-hip-35b §5f.4) uses it between the drain and the restart; wrapper:
  `scripts/deploy/vault-purge.sh` (`--apply` to execute, dry-run by default; `--older-than 6h`
  for the age axis).

#### Automatic expiry when the backend contract changes (t2921)

`units.scheduler.vault.expire_on_contract_change` (**default `false`**) makes the vault sweep
discard, on its own, the snapshot whose **proven** `state_layout` no longer matches the one the
backend's engine announces. The identity comes from the same `/props` + capability read the
rest of the pool does (`_facts_for`), recorded per backend and compared **in the sweep** (so the
turn path pays nothing); the discard uses the same policy as the verb above, with
`backend`+`state_layout` and the reason `purge_contract`.

- **Off (default)**: nothing is deleted. The pool still *measures* and *logs*: gauge
  `pool_scheduler_vault_stale_snapshots` (provably stale sessions — `absent` until a contract is
  read) and the block `/stats.scheduler.vault.purge.auto` (`enabled`, `stale_sessions`,
  `stale_bytes`, `contracts[]`, `last`). A tool change that leaves the vault full of blobs that
  will never come back is exactly the `6 h` TTL wait this closes.
- **On**: the sweep discards them. The history/metric label is `purge_contract`, distinct from
  the operator's `purge`, and the last **manual** request keeps its place in
  `vault.purge.last` (the automatic runs write to `vault.purge.auto`).
- A blob whose identity cannot be proven is **never** touched by the automatic path (only the
  manual verb with `include_unknown: true` discards it); sessions in flight and setup switches
  still protect everything.

### Choosing a setup

```
GET  /pool/setup                 # current, declared, switching, last switch, on-demand state
POST /pool/setup {"setup":"S-FN"}  # pinned switch (operator)
```

Manual selection also **pins** the setup, which disables on-demand returning behaviour until
unpinned. A product that the active setup cannot serve gets `503 + Retry-After` immediately,
unless on-demand switching is enabled for it.

A requested switch that the park cannot honour is **refused with a reason**, not accepted and
dropped: the answer is a 4xx with `Retry-After` and `error.reason` (F-719). The reasons are
`gpu_window` (a window ticket holds a board the new setup would have to start on: 409),
`sidecar_fence` (STT/embed still holding the board: 503), `drain_timeout` and `drain_failed`
(an in-flight request did not leave: 503) and `reload_failed` (the engine did not come up and
the park rolled back: 503). `GET /pool/setup` and `/stats.scheduler` carry the same story:
`last_refusal` is the reason of the most recent refusal and `setup_pending` is the **declared**
setup the park still owes after a refused switch to it (the worker reconciles on its own once
the board is free — do not repeat the POST by hand). `last_switch.error` is never null when
`last_switch.ok` is false.

After a gpu-run window closes, the switch back from the displaced setup goes to the
**declared** setup (or to the `back_setup` of the `on_demand` profile that owned the
interrupted one) — never to whichever setup happened to be effective before the window
(F-719: on 08/12 the park restored a stuck `S-Q4` and the production 35B stayed down).

Two automatic policies can move the bench, and both accept the manual pin as "a human is
driving": `units.on_demand` (a product that is missing has demand) and `units.load_switch`
(the product that is present is out of capacity — ADR 7). The load switch ships in
`mode: shadow`: it decides, logs and counts, and `POST /pool/setup` is still the only thing
that moves the park.

### Asking what the pool would do (`GET /pool/plan`)

```
GET /pool/plan?product=35b                       # o que aconteceria se eu pedisse 35b agora
GET /pool/plan?product=35b&backend=amd-block-35b  # so' essa placa
GET /pool/plan?product=35b&setup=S-35N            # o que aconteceria se eu pedisse a troca
GET /pool/plan?product=35b&tokens=32000&max_tokens=512
Authorization: Bearer $POOL_CLIENT_KEY           # a MESMA chave do /stats (client_key_env)
```

Read-only forecast of the decision the pool is making right now: `dry_run: true`, the
`candidates` (one per board that serves the product, with the **raw** `_rank_board` sort key,
`slots_free`, `ctx_max`, the eviction `victims` in `eviction_rank` order, the `victim` that
would actually go and `cost.park_s_est`), the `refusals` per board of the active setup
(`refusal` + `ticket: held|none|unknown`), the predicted `admission` (`lease` on which
board/slot, `queue`, `hold` for the switch, or `refuse` with the reason the 503 would
carry) and the predicted setup move `plan` (`action` in `switch_setup`,
`failover_on_demand`, `idle_return`, `none`; `reason` in the journal's vocabulary).

This endpoint **cannot change anything**: it calls the same pure functions the dispatch and
the setup switch call (`_rank_board`, `_victim_rank`/`eviction_rank`, `board_accepts`,
`GpuWindows.plan_pure`, `_idle_return_scan`, `restore_due`, `_preflight_refusal`) and never
`tick`, `note_demand`, `switch_setup`, `mark_failure`, a slot reservation or a counter. If
the forecast and the real `submit` disagree, the bug is in the forecast — the tests pin
the equivalence for three states (all eligible / window blocking / engine down).

Errors are data: unknown product/backend/setup = `404` with the known ones listed;
unreconciled state (the native queues or a board have not been read once) = `409` with
`computed_at: null` and **no** plan (unknown evidence stays unknown);
`settings.plan_endpoint: false` = `404` (one-line kill switch — no other route depends on
it, and `/stats` is unchanged). The truth remains the request: this is a forecast, not a
second source of truth.

### Waiting in-band: what the client sees during a queue or a switch (`wait_stream_s`)

Before t2877 a request that had to wait — global queue (up to `interactive_timeout_s`) or a
setup switch (measured: 62.6 s and 16.6 s in t2862) — received **zero bytes** until the
engine answered. The party that gave up was the client: LiteLLM's timeout, an nginx
`proxy_read_timeout`, an agent's HTTP client. `t2317` refused the *blind* wait (503 +
`Retry-After` for `inkling`), not the wait itself.

```yaml
settings:
  wait_stream_s: 30          # 0 (default) = off. Teto do tempo emitindo chunks
  wait_stream_after_s: 2     # silencio tolerado antes do 200 antecipado
  wait_stream_every_s: 1.5   # intervalo entre chunks (tambem e' o keep-alive)
```

With the switch on and `stream: true`, the pool answers `200 text/event-stream` after
`wait_stream_after_s` without an admission and writes one `chat.completion.chunk` per
`wait_stream_every_s` with the status in `delta.reasoning_content`:

```
data: {"object":"chat.completion.chunk","created":1790000000,"model":"local/27b",
       "choices":[{"index":0,"delta":{"reasoning_content":"fila #3"},"finish_reason":null}]}
```

Texts: `fila #N` (queue position, arrival order), `setup <from>→<to>` (setup switch in
progress), `on_demand <product>` (product waiting for an automatic switch), `aguardando`
(waiting with no better label). No prompt, session, vault path or key name ever enters a
chunk — the text is built from pure reads only (`GlobalScheduler.queue_position`,
`scheduler.switching`, `units.on_demand`).

The 200 is not a promise that something was served: if the admission fails **after** it, the
stream ends with an SSE error frame (`{"error": {"type": "pool_error_after_200", ...}}`) plus
`data: [DONE]`, and the HTTP status is **not** rewritten (it is already on the wire).

Observability:

* `pool_wait_stream_total{resultado}` — `servido` (admission landed and the engine wrote into
the same stream), `erro_apos_200` (the audit counter: a 200 that never delivered), or
`cliente_saiu` (transport died while waiting);
* `pool_wait_stream_seconds{resultado}` — histogram of the time the client spent in-band
(buckets 2/5/10/20/30/60/120/300 s);
* `X-Pool-Wait-Stream: 1` on the response headers of a stream that started as wait;
* the request log/metrics keep recording the wire status (200), never the fantasy of a 503.

What it does **not** do: it does not change `hold`/`wait_s` of any profile (t2317 stays as
is), it does not touch `stream: false`, `/v1/embeddings`, `/v1/ocr` or STT, and it does not
change any timeout. Measured with LiteLLM 1.98 in front (`work/t2877/`, t2877): with a 60 s
switch and a 15 s LiteLLM timeout the stream died 1/1 without the flag and completed 1/1 with
it, at **zero** TTFT cost when the admission is immediate.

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
| `pool_setup_switch_seconds{from,to,result}` | **measured cost** of a switch (drain → migrate → stop/start → re-admit), as a histogram (F-240/t2514). Use it to size `wait_s`/`min_switch_interval_s` instead of hand-written constants: 29/11 measured 74–118 s per switch. `last_switch.seconds` in `/stats` carries the same number for the last one. |
| `pool_load_switch_active{product,mode}`, `pool_load_switch_shadow{product}`, `pool_load_switch_signal{product,signal}` | F-416/t2578: is the park in the overload setup now, is the policy in `shadow` (`1` = decides and does not execute), and the **window that justifies it** — `busy_ratio`, `queue_depth`, `queue_wait_s`, `evictions` of the product. These are the numbers to calibrate the thresholds against; without them a load decision is not auditable from a dashboard. |
| `pool_load_switch_decisions_total{product,setup,reason,result}` | the load policy's decisions, split by **reason** (`load`, `load-back-demand`, `load-back-idle`, `load-back-maxhold`) and **outcome** (`decided` = the policy asked, `shadow` = would have and nothing executed, `applied`, `failed`). `result="shadow"` climbing with `applied` at zero is the healthy shadow stage. |
| `pool_traffic_share{product}`, `pool_traffic_requests{product}`, `pool_traffic_unserved{product}`, `pool_traffic_profile{setup}`, `pool_traffic_target{setup}`, `pool_traffic_blocked{reason}`, `pool_traffic_shadow` | t2941: the demand **signal** per product (`share` = fraction of requests in the window, `requests`, and the `503 setup_unavailable` count that counts as demand even with zero arrivals), where the park is now (`profile`) and where the policy wants it (`target`), the guard holding the switch (`blocked`), and whether `units.traffic.mode` is `shadow`. `share` is the number to calibrate `active_min_share`/`share_min` against. |
| `pool_traffic_decisions_total{from,target,reason,result}` | the traffic policy's decisions: `reason` is the matrix line (`solo:<product>`, `shared:<a+b>`, `rest`) and `result` is the outcome (`decided`, `shadow`, `applied`, `failed`). `result="shadow"` climbing with `applied` at zero is the healthy stage 1 of `docs/politica-trafego.md`. A shadow decision is counted **per edge** (new target/reason), not per scheduler cycle: `shadow_decisions` in `/stats` is the number to compare with the 200-decision criterion, and `shadow_holds` is how long the same opinion has been held. |
| `pool_traffic_shadow_agreement_total{origin,result}` | t2942: while the traffic policy is in `shadow` **alongside** the current owner (`on_demand`/`load_switch`), every switch the owner performs is compared with what the policy wanted — `origin` is who switched (`on_demand`, `load_switch`, `other` for `/pool/setup`, gpu-run window and declared reconcile) and `result` is `agree` (same setup), `disagree` (another setup) or `no_decision` (the policy had no opinion yet). `agree` ≈ `disagree` means the matrix disagrees with the real policy: do **not** flip it to `active`. The same block is in `/stats.scheduler.traffic.agreement`. |
| `pool_shadow_configured{shadow}`, `pool_shadow_quiet_s{shadow}`, `pool_shadow_evaluations_total{shadow}` | health of the three shadows (`kv_value`, `placement`, `load_switch`): is the flag on, how long since the last evaluation was **requested**, and how many evaluations were recorded. `configured=1` with `quiet_s >= 24 h` is the "live and blind" alert. |
| `pool_shadow_ticks_total{shadow}`, `pool_shadow_decisions_total{shadow}`, `pool_shadow_blocked_by_total{shadow,reason}` | t2824: the third state between "does not run" and "runs and decides" — `ticks` are evaluated cycles, `decisions_since_boot` are the ones that would have changed something (real eviction, migration, switch), and the histogram says **why** every other tick did not. `configured=1`, `ticks>0`, `decisions=0` for 72 h is an item in the `pool-proxy-gate` (with the modal reason); the same block is in `/stats.scheduler.shadows`. |
| `pool_shadow_would_refuse_total{shadow="kv_value"}` | t2824: sessions the `admit_floor` would refuse (`P(continue) x P(return)` below the threshold) — the cheapest leaf of the value policy (do not promote what does not come back), until now invisible. |
| `pool_board_kv_evictions_total{backend}` | t2824: **cumulative** KV evictions per board (`BoardState.evicted_lru`: engine unified eviction + slot rebinding). Until now this counter only existed as a 300 s window delta, so the load detector's third signal could be structurally zero for days without appearing on any panel. |
| `pool_scheduler_virtual_*`, `pool_virtual_reconcile_pending`, `pool_virtual_slots_view_timeout_total`, `pool_scheduler_vault_*` | sessions above `np`: parks, restores, refusals, pending reconciliation, vault pressure. `pool_scheduler_virtual_evictions_total{result="discarded",reason="empty"}` (t2520) = the engine had already emptied that slot (`kv_vazio`): released without a save, no refusal. |
| `pool_unit_state_ops_total{op="save",result="empty"}` | t2520: the save was **not attempted** because `/slots` said the slot is empty. Distinct from `refused:…` (which is an alert): nothing was lost, there was nothing to save. |
| `pool_scheduler_vault_saves_total{result,reason}` | every attempt to save resident KV: `result="refused",reason="engine"` is the engine rejecting the save (ENOSPC or terminal failure — the `save_recusado` of 30/11); `no_space` is the tmpfs guard, `precheck` the pool refusing before the POST, `envelope`/`transport` the wire failures. Persistent across restarts. |
| `pool_kv_lost_total{reason}` | KV the pool **lost** (not attempted), by reason — the single series the hourly alert reads (F-415/t2519#8). `save_recusado` = the engine refused the save, `host_cap` = admission refused the victim at the vault cap, `park_failed` = the park did not complete after the POST; `no_victim`/`no_kv_persist`/`no_space`/`too_large`/`victim_busy`/`other` complete the taxonomy (closed label set). Persistent across restarts. |
| `pool_scheduler_dispatch_failures_total{backend,type}`, `pool_scheduler_product_fallbacks_total{product,fallback}` | t2523: dispatches that failed **after** reserving the slot (contention: park/save, v4 migration, transport — the 503 `dispatch_failed`), by board and exception class, persisted across restarts; and calls of a product alias served by its fallback (`local/aux` 35b → 27b outside `S-MIX`). |
| `pool_scheduler_vault_guard_active`, `pool_scheduler_vault_guard_dir_active{dir}` | t2523/F-423: `1` = every configured vault directory is locked by this process (F-238/F-422), `0` = degraded, **absent** = pool without a vault (nothing to protect). Same fact as `/stats.scheduler.vault.guard` and the boot line `guard: ativo (N dirs)`. Since F-427/t2529 the per-directory series says **which** directory lost the lock (`1` locked here, `0` without the lock or guard disabled by `POOL_VAULT_OWNER=0`); the aggregate stays for dashboards and the `== 0` rule. |
| `pool_fence_episodes_total`, `pool_fence_episode_seconds`, `pool_fence_seconds_total` | how long boards spend fenced, by family |
| `pool_stt_total`, `pool_stt_hedges_{total,1h}`, `pool_stt_discarded_cpu_seconds_total`, `pool_stt_leg_*` | STT chain, hedge cost, board gate telemetry |
| `pool_health_bridge_journal_*` | bridge health (are the bridges themselves healthy) |
| `pool_gpu_vram_free_bytes{backend,unit}`, `pool_gpu_vram_total_bytes`, `pool_gpu_temp_celsius`, `pool_gpu_power_watts`, `pool_gpu_engine_on_gpu{backend}`, `pool_gpu_sample_age_seconds` | L5/t2875: **per-board telemetry**, the same numbers the health loop uses (`/stats.health`, `_build_board`) mirrored for alerting — until t2875 they existed only in the JSON, so nothing automatic could look at a card. `vram_free = total - used` in **bytes**; temperature is the hottest sensor in the payload (`temp_max_c`, i.e. `mem` on the RX); `power` is absent when the bridge does not publish it (`0` is a legitimate value, so absence is never encoded as `0`). **A stale sample publishes only `pool_gpu_sample_age_seconds`**: once the reading is older than the bridge's `absent_hold_s`, the other gauges disappear (absence, not zero — the phantom-alert risk of the lever). The stable identity is `unit` (the same card shows up under more than one backend during a setup switch), so aggregate by `unit`, never by index. `render()` only reads the last sample: the scrape never triggers a collection (cadence = the health loop's). Kill switch: `settings.metrics_gpu_gauges: false`. |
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
| `scheduler` | `setup`, `setup_declared`, `switching`, `switch_modes`, `last_switch`, `on_demand`, `load_switch`, `traffic` (t2941: `owner` — who owns the switch now, t2942 —, `mode`, `shadow`, `demand{product}`, `active`, `target`, `reason`, `blocked_by`, `blocked_by_counts`, `sessions`, `ticks`, `shadow_decisions`, `shadow_holds`, `agreement{agree,disagree,no_decision,agree_ratio,by_origin,last}`, `flap_until_s`), `gpu_windows`, `queue_depth`, `sessions_tracked`, `duplicate_requests_blocked`, `backpressure_*`, `vault` (incl. `saves` by result/reason, `floor` with the key that decided the tmpfs slack, `budget` — which now includes that same floor as `min_free_bytes`/`min_free_source` — and `index.orphan_grace_s`), `virtual_slots` (incl. `reconcile_pending`, `slots_view_timeouts`), `migrations`, `boards` |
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

## Staging / second instance: the vault tmpfs has one live owner (F-238/t2514)

A second pool-proxy on the same host (staging, a measurement in another port, a canary) used
to inherit `settings.handoff_source_dir`/`handoff_target_dir` from the live config. The vault
index is **in-process**: the staging `sweep_vault` → `prune_orphan_snapshots` deleted every
`unit-*.bin` its own (empty) index did not cite — 19 production snapshots in the first cycle
on 29/11 (t2487 §7). The guard: the process takes an OS lock (`flock`/`msvcrt.locking`) on
each configured vault directory before serving. A second live owner makes the boot **fail
loudly**:

```
vault_guard: cofre: /kvslots/handoff ja' tem um dono VIVO (pid=…, instance='…',
state_dir='/var/lib/pool-proxy' …); este pool recusa subir.
```

Exit code is `3` (`pool_proxy.vault_guard.EXIT_OWNER_CONFLICT`). The fix for the operator is
to give the instance its **own** dirs, e.g.:

```yaml
settings:
  handoff_source_dir: /root/tNNNN/kvslots      # never the live /kvslots
  handoff_target_dir: /root/tNNNN/kvslots
```

plus `POOL_PROXY_STATE_DIR=/root/tNNNN/state`. The lock file is the dotfile
`.pool-owner.lock` **inside** the vault directory (F-422/t2522; and inside
`units.scheduler.vault.cold.dir` when the cold plugin is on). It used to live in the
**parent** directory, and that is exactly where production cannot write: `/kvslots` is
`root:root 755` and the unit only has `ReadWritePaths=/kvslots-cold -/kvslots/handoff
/var/lib/pool-proxy`, while `/kvslots/handoff` is `root:kvslots 2770`. The deploy e5c0c99
(01/12) logged `vault_guard: nao abri /kvslots/handoff-<hash>.pool-owner.lock (OSError);
diretorio fica sem trava` and the F-238 protection stayed **inactive on the host it
protects**. Inside the vault the file is in the writable path, and the `unit-*.bin`
namespace stays clean: the prune, the byte accounting, the durable index and the cold-tier
reconciliation ignore it (`vault_guard.is_owner_file`); deleting the file would not release
the open lock, it would only let the next instance create a fresh file there and become a
second owner — so nothing removes it. The OS releases the lock when the process dies (crash
included), so a leftover file from a previous boot is evidence, not a false positive. As
defence in depth, `prune_orphan_snapshots` itself refuses to prune when it sees a foreign
live owner (and its probe no longer creates the file when there is none).
`POOL_VAULT_OWNER=0` disables the boot guard (only for a pool with no vault at all).

A guard that degrades never takes the pool down, so its state is also **readable over HTTP**:
`/stats.scheduler.vault.guard` carries `state` (`ativo`/`inativo`), `reason`, the one-line
`line` (`guard: ativo` / `guard: inativo (sem permissao de escrita (PermissionError))`) and
`dirs[]` with the lock path, whether this process holds it and the error. Check it after any
deploy that touches the unit or the mount:

```bash
curl -s -H "x-pool-key: $KEY" http://127.0.0.1:8080/stats \
  | jq -r '.scheduler.vault.guard.line'
```

The journal has the same fact as a `WARNING` (`cofre … ficara' SEM TRAVA: …; guard INATIVO`),
as a **boot line** (`guard: ativo (2 dirs)` / `guard: inativo (<motivo>)`, F-424/t2523) and
as the gauge `pool_scheduler_vault_guard_active` (`1` locked, `0` degraded, **absent** when
the pool has no vault) and, since F-427/t2529, by directory
(`pool_scheduler_vault_guard_dir_active{dir}`: `1` locked here, `0` without the lock or guard
disabled by env). The boot line is also at `/stats.startup.guard_line`. The pre-deploy
gate runs a **smoke** of this path (`tools/guard_smoke.py`, §"Pre-deploy gate"): it boots the
real guard against a temporary vault and fails the gate on `guard: inativo` when the config
requires a vault — the fast suite runs in `tmp_path` and would never have caught F-422.

## The cold vault in production: the queue gate and its preflight (t2749)

The cold tier (`units.scheduler.vault.cold`) went live on 06/12 01:27 UTC with `enabled: true`
and the two-level cascade (`/kvslots-cold-ssd/vault` → `/kvslots-cold/vault`). Three things
changed with it, and each one exists because a step was done by hand and nobody could see it:

### The drop-ins are installed by a scripted installer, not by `scp`

```bash
bash scripts/deploy/install-pool-proxy-units.sh --dry-run   # plan; writes nothing
bash scripts/deploy/install-pool-proxy-units.sh            # unit + drop-ins (no restart)
bash scripts/deploy/install-pool-proxy-units.sh --verify   # hash of what is installed
```

`containers/pool-proxy/deploy/pool-proxy.service.d/INSTALL.list` declares what ships. The installer **refuses**
(rc 2) when the directory has a `*.conf` that the list does not mention — a new drop-in can
neither stay behind in the repo (the `d3-cold-ssd.conf` of t2741 was copied by hand and the
SSD level stayed read-only until the next restart: `vaultcold: expire falhou (Read-only file
system: '/kvslots-cold-ssd/vault')` every 30 s in the journal) nor ride along silently when it
changes `ExecStart` (`!handoff.conf` is declared as *not installed* for that reason). Drop-ins
the host has and the repo does not (today `r1.conf` and `t2275-config.conf`, which point at the
live config) are reported and never removed. The installer only runs `systemctl daemon-reload`:
a drop-in takes effect on the next restart, and a restart is a drain window.

### The pool preflight checks writes as the service user, in every level

`bash scripts/deploy/pool-proxy.sh check` (the daily gate on the control-host timer) now ends with one
line per level of the live cascade:

```
  cofre frio : niveis (escrita do usuario do servico)
    ok    nivel 0 /kvslots-cold-ssd/vault: escrita ok (uid 63035, gid 63035, grupos 1500,63035)
    ok    nivel 1 /kvslots-cold/vault: escrita ok (uid 63035, gid 63035, grupos 1500,63035)
```

The probe runs with the **live process identity** (`setpriv` with the unit's `UID`/`GID` and
the supplementary groups read from `/proc/<pid>/status`) and creates/removes a 0-byte
`.preflight-cold.XXXXXX` — root being able to write proves nothing for a `DynamicUser=yes` unit
with `SupplementaryGroups=kvslots`, and the SSD level was `root:root` when the tier went live.
A level without write access is a gate failure (rc 8, the level named in the verdict); the
service being stopped is only an announced inconclusive (no live identity to probe).

### G5 is a queue gate, not demote latency

The t2720 criterion was "median `demote` ≤ 6 s for 3.4 GiB". t2741 measured the real volume:
16.85 s on the SSD and 23.85 s on the tank with incompressible data (the "2.4 s" were page
cache) — and it does not matter, because the `demote` is **asynchronous**: the hot file is only
released once the copy publishes `ready`, so that latency never reaches the client. What the
client pays is the `promote` (restore), and what bounds it is the **queue**:

| clause | number | where |
|---|---|---|
| **F1 queue is bounded** | `max_inflight > 0` and `inflight_peak <= max_inflight` | `vault.cold.max_inflight` (default 8; above it the eviction falls back to today's `unlink()`, counted in `inflight_refusals`) |
| **F2 bytes are bounded** | `pending_peak_bytes <= max_inflight × largest generation` | `/stats.scheduler.vault.cold.{pending_peak_bytes,max_generation_bytes}` |
| **F3 the client does not wait for the copy** | `promote_wait.p95_s <= 30 s` and `promote_timeouts == 0` | `/stats.scheduler.vault.cold.promote_wait` (nearest-rank over the last 256 restores; `promote_copy` is the copy alone) |

The rule lives in one pure function, `tools/coldgate.py::g5_queue_gate`, shared by the replay
(`tools/coldreplay.py`, key `G5_fila`), the live `/stats` and the observation below:

```bash
curl -s -H "x-pool-key: $KEY" http://127.0.0.1:8100/stats > /tmp/stats.json
python tools/coldgate.py --stats-json /tmp/stats.json        # rc 0 green · 1 failed · 3 inconclusive
```

No promote sampled yet means **inconclusive**, never green: absence of evidence is not a
restore that fit. The `demote` p50/p95 stays in the report as I/O cost of the volume (it is
what calibrates `max_inflight` and `io_threads`), not as a gate.

### `prefetch` can wait for a real queue wait (`prefetch_on_wait`)

Since t2716 the cold read starts at **enqueue**, on the assumption that the queue wait covers
the copy. With `vault.cold.prefetch_on_wait: true` (default `false`) the enqueue does nothing
and the read starts once the request has really waited `prefetch_wait_s` seconds in the global
queue — measured on the request's own clock, never a prediction. `/stats` splits the trigger
(`prefetch_by_trigger: {enqueue, wait}`) so the two policies can be compared before the flag
changes.

### Observing production

```bash
journalctl -u pool-proxy --since "2026-12-06 01:27" --no-pager -o short-iso > /tmp/pp.log
python tools/cold_observe.py --stats-json /tmp/stats.json --journal /tmp/pp.log \
    --desde 2026-12-06T01:27:00Z            # markdown table + verdict; rc 1 on anomaly
```

The table carries demotes, promotes, expired, failures, quarantine, timeouts, the queue peaks,
`promote` p50/p95 (wait and copy), prefetch hits by trigger, codec laps, per-level occupancy
against cap and free-space floor, journal counts (refused demotes, 503 by route) and the gate
verdict. The window length comes from the journal itself, so a short window is **declared**
(`< 12 h`) instead of being silently reported as an observation.

## Alerts in the owner's channel (F-241/t2514, F-419/F-423/t2523, F-428/t2529, F-415/t2623, t2654, t2741, L5/t2875)

`tools/pp_alert.py` evaluates eight rules and writes one `fila-ingest/1` item per rule to
`/var/lib/alertas-fila/dropbox` (the channel `restart-loop-alert.sh`/`alerta_fila.sh`
already use; the Windows repo collects it with `fila ingest`). Install the timer (the
coordinator does it, never by hand on the live file):

```bash
install -m 0644 containers/pool-proxy/deploy/pp-alert.service containers/pool-proxy/deploy/pp-alert.timer /etc/systemd/system/
systemctl daemon-reload && systemctl enable --now pp-alert.timer
/usr/bin/python3 /opt/pool-proxy/tools/pp_alert.py --dry-run   # prova antes de ligar
```

| Rule | Metric | Threshold | Item (`motivo`) |
|---|---|---|---|
| setup flapping (F-241) | `pool_setup_switches_15m` | `> 2` in 15 min | `pool_setup_switches_15m` |
| dispatch failing inside contention (F-419) | `sum(pool_scheduler_dispatch_failures_total)` | `> 2` in 10 min | `pool_scheduler_dispatch_failures_total` |
| vault guard degraded (F-423) | `pool_scheduler_vault_guard_active` | `== 0` (absent = no vault, no alert) | `pool_scheduler_vault_guard_active` |
| KV lost in the last hour (F-415/t2623) | `increase(pool_kv_lost_total{reason=~"save_recusado|host_cap|park_failed"}[1h])` | `> 0` (any lost KV in the hour; `--max-kv-lost` to raise) | `pool_kv_lost_total` |
| embedder unavailable (t2654) | `pool_embed_up` | `== 0` for `--embed-min-down` **consecutive** readings (default 2; absent = product not configured, no alert) | `pool_embed_up` |
| cold-vault codec laps (t2741/t2738 #1) | `pool_scheduler_vault_codec_laps_max` | `> 2` (`--max-codec-laps`); absent = cold tier off, no alert. 1 h cooldown (the count only grows per demote/promote cycle of the same session) | `pool_scheduler_vault_codec_laps_max` |
| board VRAM low (L5/t2875) | `pool_gpu_vram_free_bytes{backend,unit}` + `pool_gpu_sample_age_seconds` | `< --min-gpu-vram-gib` (default 0.5 GiB) **and** age `<= --gpu-max-age-s` (default 60 s) | `pool_gpu_vram_free_bytes` |
| pp_alert itself blind (F-428) | `pp_alert_last_ok` (textfile) / rc 3 · rc 4 | `time() - pp_alert_last_ok > 900` (external); rc 3/4 also emits `pool:alert:pp_alert` | `pp_alert:read_error` / `pp_alert:no_metrics` / `pp_alert:publish_error` |

It only reads `/metrics` (key from `POOL_CLIENT_KEY`) and writes dropbox items: it never
switches setups, restarts engines or touches config. Cooldown is 900 s **per key** so a long
defect is one item, not thirty an hour. The item text carries numbers, metric/label names
and the verdict only (no key, no prompt). The 10 min window of F-419 is measured by the
script itself (`<estado>/dispatch-failures.json`, a 10 min sample history) because the
counter is monotonic and the timer runs every 2 min; the first sample after a fresh state
dir is the baseline, not an alert. Since F-427 the guard item names the directories that
lost the lock (`pool_scheduler_vault_guard_dir_active{dir} == 0`). The VRAM rule (t2875)
uses a **0.5 GiB** default on purpose: the RX with the 27B mounted operates around 1 GiB
free (real bridge payload: 18.9 of 19.98 GiB used), so a 1 GiB floor would fire in normal
operation; raise it with `--min-gpu-vram-gib` only with a measured reason. It is
**fail-closed on freshness**: a low reading without a fresh
`pool_gpu_sample_age_seconds` beside it (stale sample, or an older exporter that publishes
`free` without `age`) does not alert — a stale gauge becoming a phantom alarm is the
lever's declared risk. The exporter itself already stops publishing the numbers of an
expired sample, so `free` present implies a fresh reading. The item is **one per card**
(`unit`), carrying the worst reading of it, because a setup switch puts the same card
under two backends.

F-415/t2623 uses the same sample-history mechanism with a **1 h** window
(`<estado>/kv-lost.json`, one column per reason) and a cooldown equal to the window, so the
hourly item is not repeated four times for the same picture. Its threshold defaults to `0`
(any of the three reasons in the hour) instead of `2` like flapping/dispatch: none of the
three is normal operation noise — each one means prefill paid again. An **absent**
`pool_kv_lost_total` (pool older than this series) never alerts.

### The alerting alert (F-428/t2529)

A `oneshot` service with `SuccessExitStatus=0 10` and a timer keeps saying `active
(waiting)` even when every run exits 3 (could not read `/metrics`) or 4 (could not publish):
the owner's channel just goes quiet, which is indistinguishable from "no problem". Every
run therefore writes `<estado>/pp-alert.prom`, a textfile for the expositor (node_exporter
textfile collector), with:

| Metric | Meaning |
|---|---|
| `pp_alert_last_ok` | epoch of the last run that **evaluated** `/metrics` (0/10). It does not advance on rc 3/4. |
| `pp_alert_last_run`, `pp_alert_last_rc` | epoch and exit code of the last run (any result). |
| `pp_alert_runs_total{result="ok|read_error|no_metrics|publish_error"}` | runs by outcome, persisted across restarts. |
| `pp_alert_items_total{rule="flap|dispatch|guard|kv_lost|shadow|embed|codec_laps|gpu|self"}` | items actually published per rule. |

The alert that catches a dead/blind watchdog lives **outside** it (Prometheus):
`time() - pp_alert_last_ok > 900` (the timer runs every 2 min; 15 min without an OK run
means the watchdog is gone). rc 3/4 additionally tries to publish its own item
(`pool:alert:pp_alert`, best-effort and with cooldown: an unwritable dropbox cannot report
itself, and rc 4 never recurses into a second publish).

## Pre-deploy gate: the fast suite + the guard smoke (F-275/t2514, F-424/t2523)

Before shipping a pool change, run the fast suite as a gate:

```bash
python3 tools/predeploy_gate.py                 # rc 0 green · 10 red · 11 timeout · 12 cannot run
python3 tools/predeploy_gate.py --json          # schema predeploy-gate/1 (for the deploy script)
python3 tools/predeploy_gate.py --fatia tests/test_t2487_ondemand_hysteresis.py   # narrower
python3 tools/guard_smoke.py                    # só o smoke do guard (diagnóstico)
```

It runs `pytest -q -m fast -p no:cacheprovider` and, on Windows, treats the documented
Windows failures as an **environment baseline** — a new failure is what fails the gate. On the
CT the baseline is empty. The plugin of KV in tiers is POSIX-only: its files import `kvtiers`,
which needs `fcntl`, so they use `pytest.importorskip("fcntl")` and show up as `skipped`
(with the reason) instead of an import error; `--ignore` (`POSIX_ONLY`) remains for a file
that cannot do that.

After the suite, the gate runs `tools/guard_smoke.py` (F-424/t2523): the real `config.load`
of the live config (`deploy/config-t2318-combined.yaml` in this tree, `--config` to point
elsewhere), the vault directories **remapped to a `mkdtemp`**, and a real `vault_guard`
boot. `guard: inativo` on a config that requires a vault is **red (10)** with the reason in
the output (usually directory owner/mode or `ReadWritePaths`); a smoke that cannot run is
`12`, never green by omission. `--sem-guard` skips the check (only for a tree/config without
a vault).

Since t2518 (F-398) the baseline is **data in the repository**, not a tuple in the tool:
`tests/baseline-windows.txt` (the current environment failures, one nodeid per line, `#`
comments) and `tests/baseline-posix.txt` (empty: on the CT every failure is a regression).
`--baseline FILE` still wins. `tests/test_t2518_predeploy_baseline.py` guards the data: every
line points at a test that exists, the two files do not overlap, and the header says where
the numbers came from. To regenerate after a platform change: run the gate, confirm each
remaining failure is environmental, rewrite the file and commit it with the reason.
`scripts/deploy/pool-proxy.sh` (t2516) can call it with `--json` and refuse
to `apply` on `rc != 0`.

### The gate on the control-host (t2885/F-714): `--remoto CT-ID`

Windows is a smoke: the fast suite there runs with ~25 **environment** baseline failures and a
flaky test passed locally on 08/12 and only fell on the CT (t2879). The official environment is
the CT that runs the pool, so the gate also runs there:

```bash
python tools/predeploy_gate.py --remoto CT-ID                 # same verdict/rc, on the CT
python tools/predeploy_gate.py --remoto CT-ID --json          # schema predeploy-gate/1 + "remote"
python tools/predeploy_gate.py --remoto CT-ID --ref <sha>     # the commit being promoted
python tools/predeploy_gate.py --remoto CT-ID --dry-run       # print the ssh/git argv only
```

What it does (each step is **one** `ssh`, never `bash -s`): `mktemp -d` on the CT, `git archive
<ref>` of the repository (without `ai_docs`/`work`/`runs`, the same `PREDEPLOY_GATE_EXCLUDE` of
the deploy) piped into `tar -x` there, then one `pytest` per suite with the **pool venv of the
CT** (`/opt/pool-proxy/.venv/bin/python`): the pool fast suite (`-m fast`) plus the suites of
the packages that cite the pool (`containers/amd/*/tests`, `containers/amd/health-bridge/tests`
— **without** `-m fast`, they mark nothing). The temp directory is removed at the end
(`--keep-remote` keeps it for diagnosis). Nothing is written to `/opt/pool-proxy`: the CT only
hosts the process, and the gate never deploys.

The baseline is a **third** file, `tests/baseline-CT-ID.txt` (empty as of 08/12: pool fast suite
and the four package suites were green there), kept apart from the Windows and POSIX lists so one
cannot hide a regression on the other. `--baseline FILE` still wins. Overrides for a rehearsal
on another CT: `--remote-host` / `--remote-python` (or `POOL_GATE_REMOTE_HOST` /
`POOL_GATE_REMOTE_PYTHON`). The guard/cofre and codec smokes are host-specific and are **not**
evaluated in remote mode (the output says so).

### The deploy config contract is data now (t2885/F-714)

Every delivery that touches the deploy file (`deploy/config-t2318-combined.yaml`) declares ITS
leaves in `tests/fixtures/contract/entregas/<entrega>.json` — `added` (against the t2275
reference), `removed`/`changed` (each with the `bases` it was declared against: `live-t2275`,
`live-CT-ID`, `canario-g4b`, `candidato-t2317`) and `motivo`/`rollback` (mandatory). Both
contract tests (`test_t2318_combined_config.py`, `test_t2487_inkling_35.py`) read the same
registry, so promoting a delivery is **one JSON file** instead of three edits across two test
modules (t2865 needed three). `tests/test_t2885_entregas.py` guards the registry: no dead
declaration (leaf absent from the deploy), no `changed` whose `antes`/`depois` does not match the
configs, ids equal to the file name, and no leaf declared by two deliveries.

### `/stats.scheduler.switch_cost` (t2885/F-714)

The setup switch cost and the GGUF prefetch (t2841) used to be visible only as
`last_switch.seconds` (one sample) and as a process histogram in `/metrics`. The `/stats` block
is additive and has a stable shape (`null`/zero before the first switch): windowed `switches`,
`ok`, `failed`, `last_s`, `p50_s`, `p95_s` and `gguf_prefetch {fired, ok, fail, skipped, last_s,
last_error}`. A prefetch that fails is not fatal (the switch goes green) but it now shows up as
`fail` with the `last_error` — the 19.9 s -> 4.5-6.3 s engine load gain measured in t2839 §3
simply did not happen when the CT had an old `engine-ctl`, and nothing turned red. The contract
snapshots (`tests/fixtures/contract/stats-tree*.json`) were regenerated in the same step
(`POOL_CONTRACT_RECORD=1 python -m pytest -q tests/test_contract_surface.py`).

`engine-ctl --version` (same task) answers "which copy is installed there": `engine-ctl <N>
ct=<ctid> host=<hostname> verbs=... units=<allowlist>`, before any ticket/router guard and
without touching a unit, the GPU, the queue or systemd — including through the SSH
forced-command (`SSH_ORIGINAL_COMMAND=--version`).

## The fast suite has a measured, time-limited cut (F-401/t2518)

Which test files are too slow for `-m fast` is data, not a dict in `tests/conftest.py`:
`tests/cortados.json` holds, per file, the reason, the measured seconds, where/when it was
measured, and a **review date** (`revisao` + `validade_dias`). `tests/conftest.py` derives
`SLOW_FILES` from that file (one source), and `tests/test_cortados.py` fails when a marked
file is undeclared, an entry became fiction, the review expired or the conftest dict
diverged from the JSON.

```bash
python tools/revisar_lentos.py                 # measure slow vs fast front, print the table
python tools/revisar_lentos.py --atualizar     # CT only: rewrite seconds/medido_em/revisao
python tools/revisar_lentos.py --json          # schema revisar-lentos/1 (for a cron/CI)
```

The runner refuses to update on a red suite and outside Linux (the official measurement is on
the CT; on Windows process spawn inflates every number). It flags *drift* when a file costs
more than `max(1.5x declared, declared + 5 s)` — an early warning that the cut changed shape,
not a failure.

## The KV plugin's tests stop their auditor threads (F-449/t2529)

`TierStore` starts one daemon thread `kvtier-audit` per store on the **first audit submit**
and only `stop_audit()` ends it (the boot calls it on shutdown, `kvtier_boot.py`). The plugin
tests created stores and never stopped them: the threads outlived the test, kept sweeping the
queue (the tests set `audit_sweep_s` to 20–50 ms) and whatever ran next paid the GIL. That is
why `t1780`/`t1782`/`t1784` cost ~2x more inside the full suite than alone; with 24 leaked
auditors injected, the same three files take ~37% longer.

* the fix is in the **tests**: each `make_store()` calls `threads_probe.registrar(store)` and
the autouse fixture in `tests/threads_probe.py` runs `stop_audit()` at the end of the test
(loaded by `tests/conftest.py`);
* the instrumentation is `POOL_TEST_THREADS=1` — `threading.active_count()` before/after
every test, plus a per-file report at the end of the session (`POOL_TEST_THREADS_SEM_TEARDOWN=1`
measures without stopping, i.e. reproduces the leak for an A/B);
* `tests/test_t2529_audit_threads.py` pins the contract: the thread only appears after a
submit, `stop_audit()` really ends it, and the three plugin files must keep registering the
store (a new `make_store()` without `registrar(store)` fails the guard).

## Vault ceiling is measured on the whole snapshot family (F-258/t2514)

A v4 snapshot is a family: `<file>.bin` + `.dft` (draft) + `.ckpt` (context). The vault used
to measure and delete only the `.bin`, so `pool_scheduler_vault_bytes` (and the
`max_bytes` ceiling) under-reported the tmpfs and the sidecars of an evicted snapshot were
never deleted. Now `_snapshot_size_of` uses `snaps.size` (the single owner of the family
accounting, the same one the low-band sessions use), eviction/pruning remove the whole family,
the orphan prune also removes sidecars whose `.bin` is gone, and the reclaim estimate carries
a documented reserve (`KV_RECLAIM_RESERVE`, `KV_RECLAIM_SIDECAR_BYTES`) when it comes from the
model instead of a measured size. After a park, if the **measured** size overshoots the
ceiling, the scheduler evicts idle snapshots right away (never the one just parked) instead of
waiting for the next sweep; if even that cannot fit, `pool_scheduler_vault_evictions_total
{reason="over_cap"}` and a WARNING record it.

---

## Failure playbook

| Symptom | First check | Action |
|---|---|---|
| `/health` 503, all boards down | `/stats.health` (`state`, `reason`), `/stats.drain` | If drained/paused: resume. If `absent` with `engine_not_on_gpu`: the engine fell back to CPU — restart the engine, the pool will not. If `absent` with `timeout`/`http_…`: check the bridge and the engine port. |
| Board flapping in and out | `pool_fence_episodes_total`, `pool_health_bridge_journal_*`, streak in `/stats.health` | A flapping bridge is usually a restarting telemetry service; hysteresis (`absent_after`, `health_failures`) exists for this. Fix the source, do not "fix" the board. |
| Board VRAM nearly full or hot | `pool_gpu_vram_free_bytes`, `pool_gpu_temp_celsius`, `pool_gpu_power_watts`, `pool_gpu_sample_age_seconds`, `/stats.health` | L5/t2875: these are the same numbers of the health sample, now in `/metrics`. A low `free` **with** a small age is a real card pressure (`ctx`/`np`/setup decision, and the `tools/pp_alert.py` VRAM rule opens an owner item); a **large** age means the bridge stopped answering — every other `pool_gpu_*` for that backend disappears on purpose, fix the bridge/telemetry and do not read the last numbers as current. |
| Clients get 503 with `Retry-After` | `X-Pool-Reason`, `/stats.queue_depth`, board slots | Queue full / no placement / window: read the reason. Long waits belong to `switch_timeout_s`, `queue_timeout_s` and the client timeout budget. `X-Pool-Reason: dispatch_failed` (t2520) = the park/migration of the eviction failed inside the dispatch (save refused, restore refused, transport). It is a **503**, never a 500: retrying is the right client move and the journal has the `RuntimeError/TimeoutError/OSError` with the reason. Since t2523 it is also counted (`pool_scheduler_dispatch_failures_total{backend,type}`, persisted) and `tools/pp_alert.py` opens an owner item on `> 2` in 10 min. |
| Parked sessions bounce between slots | `/stats.scheduler.virtual_slots.stats` (`parks`, `discarded_small`, `discarded_empty`), journal `sessoes virtuais:` | t2520: the victim is chosen by eviction cost (empty → disposable one-shot → smallest snapshot → LRU), so a short one-shot no longer parks a hot long session; `discarded_empty` counts slots the engine had already emptied (nothing to save). A high `parks` with `host_cap`/`no_victim` refusals is real capacity pressure: more `np`/ctx is a different decision, not a policy tweak. |
| Dirty fence stuck | `/stats.drain` (`fenced`), logs for `fence de KV sujo liberado` | The fence drops when the save lands or the engine provably restarts. Never force it by editing state: restarting the engine *is* the proof, and it is safe because the KV is already considered lost. |
| Setup switch fails | `/stats.scheduler.last_switch`, `pool_scheduler_setup_switches_total{result}` | The scheduler rolls back automatically. If `result="unhealthy"`, the engines did not come back: fix the actuator/unit, the scheduler retries every `recover_interval_s`. |
| Setup switching back and forth (flapping) | `pool_setup_switches_15m` (>2 = flapping), `pool_setup_switches_total{reason}`, `/stats.scheduler.on_demand.profiles[].flapping` / `.switches_in_window` | Two real demands fighting over the boards: every fix here is a *policy* fix, not a speed fix. The knobs are `back_demand_persist_s` (back-product demand must persist), `back_min_idle_s` (do not drop a session in use), `min_switch_interval_s` (floor between switches) and `flap_cooldown_s` (production wins while the alert is armed). Alert: `pool_setup_switches_15m > 2` — `tools/pp_alert.py` turns that rule into a `fila-ingest/1` item in the owner's channel (`/var/lib/alertas-fila/dropbox`, the same durable channel as `restart-loop-alert.sh`), with a cooldown; install it with `containers/pool-proxy/deploy/pp-alert.{service,timer}` (§"Alerts in the owner's channel"). `/stats.scheduler.on_demand.profiles[].last_decision` now carries the reason **per profile** (`setup`, `reason`, `age_s`, `outcome`), so the *why* of a return is visible over HTTP and not only in the journal (F-243/t2514). When both products are hot, prefer a setup that keeps the expensive product mounted (e.g. `S-INK-35` instead of `S-INK`) over paying the same switch twice. |
| The park switched to the overload setup on its own (or should have) | `/stats.scheduler.load_switch` (`in_overload`, `overloaded`, `blocked_by`, `window`, `last_decision`, `demand`, `lost_last_use_s`), `pool_load_switch_*` | F-416/t2578: read `blocked_by` **first** — it names exactly which guard is holding the switch (`sem_sobrecarga`, `confirmando`, `cooldown`, `min_dwell`, `lost_inflight:35b`, `lost_in_use:35b`, `foreign_queue:<product>`, `gpu_window`, `floor_ctx:35b:<backend>:<ctx>`). In `mode: shadow` nothing is executed by design; `pool_load_switch_decisions_total{result="shadow"}` counts what it would have done. While `in_overload` is true the dropped product answers `503 + Retry-After` (`setup_unavailable`); the return is automatic (`load-back-demand`/`load-back-idle`/`load-back-maxhold`) — do not `POST /pool/setup` to "help", that pins the setup and silences the policy. |
| The park did not follow the traffic (or switched on its own) | `/stats.scheduler.traffic` (`owner`, `demand`, `active`, `target`, `blocked_by`, `blocked_by_counts`, `sessions`, `cooldown_left_s`, `flap_until_s`, `agreement`), `pool_traffic_*` | t2941: read `blocked_by` **first** — it names the guard: `amostrando`/`settling` (window still filling), `cooldown`, `min_dwell`, `flap`, `pinned` (a `POST /pool/setup` silences the policy), `gpu_window`, `foreign_queue:<product>`, `live_session:<product>` (a session in use would be dropped), `session_too_big:<product>:<tokens>> <ctx>` (the destination slot cannot hold it), `conflict:<a+b>` (the mix has no declared profile — a config decision, not a bug). `target == setup` with `in_profile` means it agrees. In `mode: shadow` nothing is executed by design; check `owner` to see who is actually switching (t2942: `on_demand`/`load_switch` stay the owners next to a shadow) and `agreement` to see whether the shadow would have done the same. Do not `POST /pool/setup` to "help": that pins the setup. |
| Sessions not parking / always cold | `pool_scheduler_virtual_*`, `/stats.scheduler.virtual_slots`, `pool_virtual_reconcile_pending` | `pending` boards were never read: fix `/slots` reachability, the health loop closes the pending state on the first good sample. Refusals carry reasons (`no_slot`, `budget`, `fence`, …). |
| Restore refused (`state_layout_mismatch`) | `pool_state_layout_refusals_total{reason}` | The engine's serialized layout differs from the blob's. Expected after an engine upgrade: the turn is cold by declaration. Do not disable `state_layout_legacy_refuse` outside a rollout window. |
| 503 and the engine refused the save (`save_recusado` in the journal) | `increase(pool_scheduler_vault_saves_total{result="refused",reason="engine"}[10m])`, `/stats.scheduler.vault.saves`, `/stats.scheduler.vault.budget`, `df -h /kvslots` | The tmpfs is full or the mount is broken. The guard rails are `vault.min_free_bytes` (one floor, t2509 #7), `vault.max_bytes`/`ttl_s` and `virtual_slots.min_park_tokens` (measured against the real slot KV since t2509 #2). Nothing restarts an engine. |
| Parked sessions keep coming back cold | `/stats.scheduler.vault.index` (`enabled`, `recovered`, `index_restored`, `orphan_grace_s`) | With the durable index on, a restart restores sessions instead of pruning them; the orphan grace is 300 s (60 s with the index off) so a slow save is not mistaken for garbage. `recovered: false` suspends pruning by design. |
| Vault dir has no owner lock (`guard: inativo`) | `/stats.scheduler.vault.guard` (`state`, `reason`, `disabled`, `dirs[].held`/`.error`), `/stats.startup.guard_line`, `pool_scheduler_vault_guard_active`, `pool_scheduler_vault_guard_dir_active{dir}`, journal `vault_guard: cofre … ficara' SEM TRAVA` / boot line `guard: ativo (N dirs)` | F-422/t2522: the lock is `<dir>/.pool-owner.lock` and needs write permission **on the vault directory** (`/kvslots/handoff` is `root:kvslots 2770`; the unit's `ReadWritePaths` must include it). The pool keeps serving without the lock (the F-238 protection is what is off): fix the directory's owner/mode or the unit, not the guard. Since t2523/F-423 the gauge is `0` and `tools/pp_alert.py` opens an owner item on `== 0` (series absent = pool without a vault, no alarm), and the pre-deploy gate runs the same boot as a smoke (`tools/guard_smoke.py`). `inativo (desligado por POOL_VAULT_OWNER=0)` is the kill switch, not a failure. |
| Secret-looking header value in the journal | `grep -c 'Authorization' /var/log/...` (should be 0 values), `logredact` filter installed at boot | t2520: the aiohttp parser logs the offending header **line** on `BadHttpMessage` ("Missing expected CR after header value", `LineTooLong … when reading: b'…'`) and the header **name** on `Duplicate 'X' header found`. `App.build()` installs a `logging.Filter` (`pool_proxy/obs/logredact.py`) on `aiohttp.server`/`aiohttp.access` that redacts `Authorization`/`x-api-key`/`api-key`/`Bearer …`/`sk-…`/`?api_key=` **before** any handler formats the record (message, args and traceback). No configuration; a false positive costs one `<redacted>`. t2523/F-420 locks the three parser shapes as a contract (`tests/test_t2523_logredact_contrato.py`). |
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
