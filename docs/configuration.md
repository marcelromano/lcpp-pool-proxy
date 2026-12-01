# Configuration

One YAML file, validated at startup, with **no hot reload**: a change means a restart (and a
restart drops in-flight turns — see [operations](operations.md#deploy)).

```bash
python -m pool_proxy -c config.yaml [--host 0.0.0.0] [--port 8100]
```

Two rules shape the whole file:

- **Strict.** An unknown key is an error. A typo cannot silently do nothing; it stops the
  process with the offending path.
- **Secrets by reference.** Every credential is a *name of an environment variable*
  (`key_env`, `token_env`, `ctl_key_env`). No key material in the file, ever.

Defaults below are the ones in `pool_proxy/config/schema.py`. "Opt-in" means the default is
off and the feature is inert until you turn it on.

The tables on this page are organised **by subject**, written by hand, and explain the *why*. The
guarantee that no key is missing is mechanical and lives in the appendix
[Referência de chaves (gerada do schema)](#referência-de-chaves-gerada-do-schema): it is generated
from `pool_proxy/config/schema.py` by `tools/gen_config_docs.py`, and `tests/test_config_doc.py`
fails when a key exists in the schema and not in this page. Change the schema, run
`python tools/gen_config_docs.py --write` from `containers/pool-proxy/` — and if the change needs
explaining, write the sentence in the curated table above, where a human will read it.

---

## Shape

```yaml
host: 0.0.0.0
port: 8100
models: ["qwen3.8-27b"]     # what /v1/models advertises

settings: { ... }           # one flat block, plus nested blocks (units, stt, testjobs, ...)
backends:
  - name: board-a
    url: http://board-a:8001
    key_env: POOL_KEY_A
    np: 1
    ctx_max: 260000
    prefill_tps: 1000
    decode_tps: 68
    vision: true
```

`config.example.yaml` is a working starting point with the most common blocks commented out.

---

## Top level

| Key | Default | Meaning |
|---|---|---|
| `host` | `0.0.0.0` | Bind address. |
| `port` | `8100` | Bind port. |
| `models` | `["pool"]` | Model ids advertised by `/v1/models`. |
| `backends` | `[]` | The upstreams (see below). |
| `settings` | `{}` | Everything else. |

---

## `backends[]`

| Key | Default | Meaning |
|---|---|---|
| `name` | required | Backend id. Appears in metrics labels, `/stats` and `X-Pool-Backend`. |
| `url` | required | Base URL of the OpenAI-compatible engine. |
| `key_env` | `""` | Name of the env var holding this backend's key. Empty = no auth header. |
| `np` | `1` | Concurrent slots = concurrency limit. |
| `ctx_max` | `0` | Context per slot. `0` = unknown (no context-based rejection). |
| `kv_unified_ctx` | `0` | `>0`: the engine shares one KV pool of this size across slots; oversized requests evict other slots. |
| `prefill_tps` / `decode_tps` | `500` / `30` | Speeds used by the cost model. Measure them; the model is only as good as these numbers. |
| `weight` | `1.0` | `>1` makes the backend cheaper in the cost model (preferred), `<1` more expensive. |
| `vision` | `false` | Accepts images. Requests with images are only routed to `vision` backends. |
| `overflow` | `false` | Spill target only; excluded from normal routing and from probing. |
| `models` | `[]` | For a direct engine: which client model names it serves. Empty = all. |
| `slot_pick` | `"proxy"` | `proxy`: the proxy pins `id_slot` and forces `cache_prompt`. `engine`: without measured reuse, the engine picks the slot by longest common prefix (use for backends without slot operations). |
| `permit_wait` | `"legacy"` | `legacy`: wait for a permit with `queue_timeout_s`. `deadline`: wait bounded by the request's remaining global-queue deadline. |
| `slotops_ledger_dir` | `<state>/slot-operations` | Per-backend ledger directory for slot operations. |
| `engine_id`, `engine_owner` | `""` | Identity expected from a direct engine endpoint (and the principal allowed to operate on it). |
| `model_engine_ids`, `model_engine_owners` | `{}` | Same, per child model in router mode. |
| `model_state_formats`, `model_gguf_paths` | `{}` | Per-model state format and read-only GGUF path (used by the state contract checks). |
| `handoff_model_path`, `handoff_gguf_path` | `""` | Path as announced by `/props`, and the same file mounted read-only in the proxy for hashing. |
| `handoff_state_format` | `""` | Declared operational contract (build/ABI, K/V, rotation, patches). |
| `handoff_model`, `handoff_preset` | `""`, `{}` | Handoff destination inside a router: canonical model and the preset options it must declare. |

### Router-mode backends

| Key | Default | Meaning |
|---|---|---|
| `router` | `false` | This backend is `llama-server` in router mode (parent loads/unloads children). |
| `modes` | `{}` | `mode name → [models loaded together]`. Only one mode is active. |
| `default_mode` | `""` | Mode applied at startup when the loaded set matches no declared mode. |
| `default_model` | `""` | Model used when the request names a model the router does not know. |
| `model_aliases` | `{}` | Client model name → canonical model name. |
| `no_slot_save` | `[]` | Models without a slot-save path: skip `/slots`, save and restore for them. |
| `nontext_modes`, `nontext_idle_s` | `[]`, `0` | Optional return from a non-text mode to the default mode after idleness. |

### `mode_policy` (per router backend)

Controls *when* a router-mode backend may swap model sets. The short version: swap when the
current mode cannot serve the demand in front of it and doing so would not disturb work in
flight.

| Key | Default | Meaning |
|---|---|---|
| `demand_window_s` | `300` | Sliding window used to measure demand per requested model. |
| `switch_min_requests` | `1` | Minimum waiting requests for the other mode inside the window. |
| `switch_min_dwell_s` | `60` | Those requests must span at least this long (a short burst does not switch). |
| `min_mode_s` | `600` | Minimum time in the current mode. |
| `switch_margin_requests` | `0` | `>0`: with the current mode in use, waiting demand must exceed recent demand of the current mode by this margin. |
| `busy_threshold_requests` | `2` | Current mode counts as "below threshold" under this many requests in the window. |
| `drain_timeout_s` | `120` | Wait for in-flight turns; on timeout the switch is aborted and nothing is unloaded. |
| `switch_timeout_s` | `120` | How long a request may wait for a model that is not loaded yet. |
| `load_timeout_s` / `unload_timeout_s` | `300` / `180` | Bounds per load/unload (keep unload above the engine's stop timeout). |
| `op_timeout_s` | `60` | HTTP timeout for management and slot save/restore calls. |
| `poll_s` / `eval_interval_s` | `0.5` / `5` | Polling and decision intervals. |
| `fail_backoff_s` | `30` | Pause after a failed or aborted switch. |
| `recover_interval_s` | `30` | Retry interval for a backend marked unhealthy. |
| `save_slots` / `save_min_tokens` | `true` / `256` | Save slots before unloading, if their cache is at least this large. |
| `swap_estimate_s` | `30` | Initial cost penalty for a model that is not loaded (becomes an EMA of measured swaps). |
| `alive_check_s` | `15` | Verify the current mode's models are still running (`0` disables). |
| `low_switch`, `low_switch_dwell_s`, `low_switch_min_requests` | `false`, `60`, `1` | Allow *batch* demand to trigger a mode switch, and its conditions. |

---

## `settings` — routing

| Key | Default | Meaning |
|---|---|---|
| `affinity_max_wait_s` | `30` | Affinity only wins if the estimated wait fits this. |
| `spill_after_s` | `60` | Estimated wait above this spills to the overflow backend. |
| `queue_timeout_s` | `120` | Real maximum wait for a slot before spilling/503. |
| `long_prompt_tokens` | `3000` | Cold prompt above this goes to the highest `prefill_tps` backend. |
| `chars_per_token` | `3.5` | Fallback token estimate when the probe cannot tokenize. |
| `image_tokens` | `1000` | Token estimate added for an image. |
| `default_max_tokens` | `512` | Assume this when the request omits `max_tokens`. |
| `default_service_s` | `10` | Initial average service time per request (feeds the cost model). |
| `ema_alpha` | `0.2` | Smoothing for observed service time. |
| `max_attempts` | `3` | Route attempts before giving up. |
| `connect_timeout_s` | `5` | Upstream connect timeout. |
| `affinity_capacity` | `50000` | Size of the prefix-affinity table. |

## `settings` — health and startup

| Key | Default | Meaning |
|---|---|---|
| `health_interval_s` | `10` | Health loop period. |
| `health_timeout_s` | `5` | Per-sample timeout. |
| `health_failures` | `2` | Consecutive bad samples to mark a board `absent` (direct path). `1` = fail-closed immediately. |
| `health_absent_hold_s` | `45` | How long the last good sample keeps a doubtful board eligible (`0` disables hysteresis). |
| `start_timeout_s` | `120` | Total boot budget. On timeout the remaining steps are aborted, the pool stays in `starting` (503) and `/stats.startup` names the step that hung. |

## `settings` — prefix probe

| Key | Default | Meaning |
|---|---|---|
| `probe_enabled` | `true` | Use the engine's slot/prefix telemetry when available. |
| `probe_slots_ttl_s` | `1.5` | Cache for `/slots`. Since the park floor reads the real slot KV, the same cache serves a burst of evictions (one round trip per batch, not per victim); `0` disables it. |
| `probe_slots_timeout_s` | `0.8` | `/slots` goes through the server's queue: keep this short. |
| `probe_tokenize_timeout_s` | `3.0` | Tokenization call timeout. |
| `probe_cache_size` | `256` | LRU entries for tokenized bodies. |
| `probe_recheck_s` | `300` | Retest interval for a backend marked "no capability". |

## `settings` — the low (batch) band

| Key | Default | Meaning |
|---|---|---|
| `low_priority_header` | `x-pool-priority` | Header that selects the band; value `low`. |
| `low_idle_s` | `15` | The board must be free of foreground work for this long. |
| `low_max_inflight` | `1` | Concurrent low requests per backend (capped by `np`). |
| `low_sticky_tokens` | `8192` | If the slot owner has at least this much reusable cache, wait for it. |
| `low_sticky_wait_s` | `30` | …for at most this long. |
| `low_wait_s` | `1800` | Maximum total wait of a low request for a gap. |
| `low_poll_s` | `2.0` | Gap re-check interval. |
| `low_session` | `false` | Persist low-band session KV between turns (snapshots). |
| `low_session_min_tokens` | `8192` | Only snapshot sessions with at least this much cache. |
| `low_session_max_bytes` | `6 GiB` | Real usage cap of session snapshots (LRU eviction). |
| `low_session_ttl_s` | `7200` | Snapshot age limit (`<=0` disables). |
| `low_session_save_every_tokens` | `0` | `>0`: defer the save until the session file is this many tokens behind (marks the slot dirty). |
| `low_session_min_free_bytes` | `2 GiB` | **Legado** (t2509 #7): a folga do tmpfs agora é uma só — `settings.min_free_bytes` (§"Vault v4"). O nome continua aceito e, quando difere do default, decide a folga de **todos** os escritores. |
| `min_free_bytes` | `0` | Folga única do tmpfs (t2509 #7). `0` = não declarada: resolve por `vault.min_free_bytes` (quando difere do default) ou `low_session_min_free_bytes`, senão 2 GiB. Vale para o cofre **e** para as sessões da faixa low; `/stats.scheduler.vault.floor` diz o valor e a chave (`source`). |
| `low_session_save_from` | `[]` | Backends where saving a session is safe (splits/offload caveats). |
| `low_handoff`, `low_handoff_min_tokens`, `low_handoff_est_factor`, `low_handoff_wait_s` | `false`, `8192`, `1.0`, `0.0` | Optional prefill-on-fast-board path for low traffic. |

## `settings` — dirty KV and fences

| Key | Default | Meaning |
|---|---|---|
| `dirty_wait_s` | `120` | Instead of an immediate 503, wait this long for a writer/slot to settle (`0` = old behaviour). |
| `dirty_poll_s` | `0.5` | Re-check interval for that wait. |
| `fence_epoch_exit` | `true` | Release a dirty fence when the engine is proven to have restarted. `false` = fence until explicit reconciliation. |
| `state_layout_legacy_refuse` | `true` | Refuse a snapshot with no layout ID against an engine that publishes one. `false` = try once (rollout window). |

## `settings` — request bodies and auth

| Key | Default | Meaning |
|---|---|---|
| `schema_normalize` | `true` | Repair tool/response JSON Schemas before forwarding. `false` = one-key rollback. |
| `schema_minmax_cap` | `1000` | Clamp for `minItems`/`maxItems` style bounds the engine cannot convert. |
| `model_body_defaults` | `{}` | Per-model body defaults injected with `setdefault` (client always wins). |
| `client_key_env` | `""` | Name of the env var holding the bearer key clients must present. Empty = no client auth. |
| `nontext_enabled` | `false` | Enable `/v1/embeddings` and `/v1/ocr` proxying. |
| `nontext_routes` | `{}` | Route → upstream configuration for non-text products. |
| `nontext_wait_s`, `nontext_max_queue` | `600`, `32` | Wait and queue bounds for non-text work. |
| `contention_handoff` | `false` | Enable the hot/contention handoff (keeps a conversation on its slot). |
| `contention_disable_file` | `<state>/contention.disabled` | File kill switch for it; its presence disables the feature. |
| `contention_slot_sticky` | `true` | Next turn inherits the conversation's slot instead of the LRU slot. |

## `settings` — cold handoff (27B shape)

Opt-in, off by default.

| Key | Default | Meaning |
|---|---|---|
| `handoff_enabled` | `false` | Master switch. |
| `handoff_source` / `handoff_target` | `""` | Backends that prefill and decode. |
| `handoff_models` | `[]` | Client model names allowed on this path (no architecture guessing). |
| `handoff_min_tokens` | `8192` | Cold prompt must be at least this large. |
| `handoff_timeout_s` | `180` | Per-HTTP-call limit (also the floor of the prefill budget). |
| `handoff_prefill_margin` | `1.6` | Prefill budget = tokens / `prefill_tps` × margin + overhead. |
| `handoff_stage_overhead_s` | `60` | Slack for template/lease/transfer/restore in that budget. |
| `handoff_quiesce_s` | `5` | After a failure, wait for the source slot to leave `is_processing`. |
| `handoff_transport` | `shared` | `shared` (same filesystem visible on both ends) or `copy` (proxy copies between mounted directories). |
| `handoff_source_dir` / `handoff_target_dir` | `""` | Snapshot directories as seen by the proxy. |
| `handoff_switch_overlap` | `true` | Router destination: switch/load the model while the source is still prefilling. |

`settings.handoff_35b` is the timed-window variant (large model taking the fast board) and has
its own block: `enabled`, `models`, `router_model`, `min_tokens`, `max_cached_tokens`,
`source`, `target`, `ctl_url`, `ctl_key_env`, `ctl_timeout_s`, `open_timeout_s`,
`close_timeout_s`, `lease_timeout_s`, `reconcile_timeout_s`, `tokens_timeout_s`,
`stage_timeout_s`, `open_ttl_s`, `hold_wait_s`, `health_interval_s`, `engine_id`,
`engine_owner`, `source_np`, `target_np`, `source_ctx_slot`, `expected_preset`,
`prefills_tps`, `prefill_margin`, `stage_overhead_s`, `ledger_dir`.

## `settings` — KV tiers

> **`kv_tiers_*` NAO e' o caminho do cofre v4** (t2503/F-298; sugestao #8 da t2501). Estas
> flags continuam inertes/incompletas: o D2 exige `save_budget_v1` **e**
> `snapshot_namespace_v1` anunciados pela engine, e **nenhuma** engine do parque anuncia os
> dois. Num parque real o handshake falha, `tiers` fica `null` no `/stats` e o boot aborta em
> `abort` quando `kv_tiers_enabled: true`. O cofre de snapshots v4 (`unit-*.bin`) e' outra
> coisa: mora em `settings.units.scheduler.vault` (ver §"Vault v4").
>
> `deploy/config-handoff-router.yaml` tem `kv_tiers_enabled: true` e **nao e' a config viva**
> (a viva do control-host e' `config-t2318-combined.yaml`): aquele bloco e' config morta, mantida so'
> como referencia historica dos testes. Nao aponte o `-c` para ele sem saber disto.

A store between VRAM and cold disk, used for parking and (optionally) for handoff restores.
Everything here is inert while `kv_tiers_enabled: false`.

| Key | Default | Meaning |
|---|---|---|
| `kv_tiers_enabled` | `false` | Master switch. |
| `kv_tiers_hot` / `kv_tiers_cold` | `/kvslots/handoff/tiers` / `/kvslots-cold` | Hot (fast) and cold stores. |
| `kv_tiers_hot_bytes` / `kv_tiers_cold_bytes` | `8 GiB` / `256 GiB` | Store budgets. |
| `kv_tiers_margin_bytes`, `kv_tiers_low_water_bytes`, `kv_tiers_save_bytes` | `256 MiB`, `6 GiB`, `4 GiB` | Headroom, low-water mark and per-operation save budget. |
| `kv_tiers_require_mounts` | `true` | Refuse to activate if the stores are not mounted. |
| `kv_tiers_handshake_timeout_s` / `kv_tiers_retry_s` | `15` / `120` | Per-backend capability handshake and retry interval. |
| `kv_tiers_phase_log`, `kv_tiers_phase_samples` | `true`, `400` | Phase timing instrumentation for `/stats`. |
| `kv_tiers_stat_verify`, `kv_tiers_demote_outside_lock` | `false`, `false` | Cheaper verify path and demotion outside the global lock (opt-in improvements). |
| `kv_tiers_prefetch*` | off | Pre-fetch a snapshot into page cache / tmpfs before restore. |
| `kv_tiers_handoff` | `false` | Route the 27B handoff restore through the tier (pin + verify + commit) instead of the flat path. |
| `hot_ttl_s` / `cold_ttl_s` | `7200` / `172800` | Snapshot lifetimes. |

## `settings.stt`

| Key | Default | Meaning |
|---|---|---|
| `cpu_url` | `""` | CPU transcription endpoint (the floor of the chain). |
| `cpu_timeout_s` | `260` | CPU leg timeout. |
| `max_file_bytes`, `upload_timeout_s`, `max_requests` | `25 MiB`, `30`, `4` | Upload limits. |
| `one_engine` | `true` | Never run two GPU whisper engines at the same time; the starting leg stops the others and refuses if another leg has work in flight. |
| `backup` | `[]` | Extra GPU legs, tried in order when the previous one refuses. |

`settings.stt.on_demand` (the primary GPU leg) and each `backup[]` entry:

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | This leg is active. |
| `url`, `unit`, `companion`, `service` | `""`, `u-3090`, `""`, `whisper-turbo` | Endpoint and identity of the sidecar. |
| `setups` | `["S-MIX"]` | Setups in which this leg may run. |
| `ready_s`, `inference_s`, `idle_s` | `4`, `35`, `120` | Startup wait, expected inference time, and idle shutdown. |
| `wait_s` | `3` | Default GPU wait budget before the CPU answer is delivered. |
| `wait_window_s`, `wait_busy_s` | unset | Per-reason budget override (`null` = `wait_s`; `0` = do not wait for that reason). |
| `hedge` | `true` | Start the CPU leg in parallel with the wait for the GPU. |
| `hedge_gpu_eta_s` | `0` | If the GPU declares a longer ETA than this and the CPU is ready, deliver the CPU (`0` = no limit). |
| `idle_policy`, `idle_max_s` | `idle`, `1800` | Keep the sidecar warm while a window holds the board, with an absolute cap. |
| `name` | `""` | Leg name published in `X-Pool-STT-Backend` and `/stats.stt.chain`. |
| `probe_url`, `min_free_mib`, `min_free_inflight_mib`, `max_junction_c` | `""`, `0`, `0`, `0` | Board gate before starting/using the leg (unknown telemetry = fail-closed). |
| `adopt_warm` | `false` | Use an already-running sidecar this pool does not own. |

## `settings.testjobs`

Opt-in job runner on idle boards.

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Master switch. |
| `header`, `token_env`, `token_file`, `token_credential` | `x-pool-test-token`, `""`, `""`, `""` | Its own credential (never the pool key). |
| `job_root` | `<state>/testjobs` | Commands may only come from under this directory. |
| `disable_file` | `<state>/testjobs.disable` | File kill switch. |
| `max_jobs` | `32` | Queue cap. |
| `policy` | see schema | Idleness, budgets, retry-after and settle timings. |
| `boards` | `{}` | Per-board executor, holds, VRAM probe, daily budget. |

## `settings.units`

The heterogeneous bench model. **Inert while `units.enabled: false`.**

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Master switch. |
| `default_mode` | `M-sep` | Park mode applied at startup. |
| `units` | `{}` | `unit → {arch, vram_gib, shared, rpc, host, thermal_gate, …}`. |
| `modes` | `{}` | `park mode → {placements[], block, description}`. |
| `products` | `{}` | `product → {ctx_min, prefer[units], models[]}`. |
| `policy` | see schema | Demand/hysteresis/timing for mode switches (`demand_window_s`, `min_mode_s`, `drain_timeout_s`, `fail_backoff_s`, …). |
| `admission` | off | RAM/CPU admission for offloaded placements: `mem_floor_mib`, `cpu_load_max`, `sample_ttl_s`, `fail_open`. |
| `handoff` | off | v4 handoff between units: `min_tokens`, `family`, `kv_layout`, `state_version`, `state_versions_aceitos`, K/V types, `allow_same_unit`, `per_product`. |
| `actuator` | off | The only component allowed to stop/start engines: `command` argv template, timeouts, `engines` map. |
| `on_demand` | off | Per-product setup switching (see below). |
| `mode_min_s`, `mode_dwell_s`, `mode_switch_timeout_s`, `drain_timeout_s`, `mode_fail_backoff_s`, `eval_interval_s` | `120`, `10`, `180`, `180`, `120`, `5` | Bench-level switch timing. |

### `settings.units.on_demand`

```yaml
settings:
  units:
    on_demand:
      enabled: true
      profiles:
        - product: flashnext      # demand for this product triggers the switch
          setup: S-FN             # setup to switch to
          back_setup: S-MIX       # setup to come back to (empty = units.default_mode)
          wait_s: 900             # how long a request may wait for the switch
          dwell_s: 0              # demand must persist this long before switching
          defer_max_s: 120        # cap on waiting for in-flight turns of products that leave
          min_dwell_s: 60         # minimum time in the new setup before returning
          idle_s: 600             # return after this much idleness of the new product
          hold: true              # true = request waits; false = 503 + Retry-After, switch in background
          retry_after_s: 30       # used when hold: false
          demand_ttl_s: 600       # how long the remembered demand stays valid
          # t2487 — cost charged from whoever asks to come BACK (all opt-in; 0 = old behaviour)
          back_demand_persist_s: 0   # back-product demand must be queued this long already
          back_min_idle_s: 0         # ...and the current setup's own product unused this long
          min_switch_interval_s: 0   # floor between two automatic switches, both directions
          flap_window_s: 900         # > flap_max_switches switches in this window = flapping
          flap_max_switches: 2
          flap_cooldown_s: 0         # flapping blocks ENTRY into `setup` for this long
```

`back_demand_persist_s` is the age of the oldest queued request of the *back* product (the
`hold` keeps it queued up to `wait_s`), not "since the cycle first looked": a single turn
that the client abandons does not pay a switch. `flap_cooldown_s` makes the production setup
(`back_setup`) win while the detector is armed; the on-demand client keeps getting the
`503 + Retry-After` that `hold: false` already declares, now carrying the remaining cooldown.

### `settings.units.scheduler`

Board state, health bridges, GPU windows, vault and virtual slots.

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | The global scheduler (queue + leases + migration). |
| `max_queue_depth` | `128` | Global queue cap (backpressure above it). |
| `interactive_timeout_s` / `batch_timeout_s` | `120` / `1800` | Per-band queue deadlines. |
| `batch_max_wait_boost_s` | `30` | Priority boost for long-waiting batch requests. |
| `max_consecutive_interactive` | `4` | Fairness: how many interactive turns before batch may run. |
| `migration_saturation_wait_s` | `5` | Wait before deciding a migration is worth it. |
| `allow_cold_fallback` | `true` | Allow a cold prefill when state cannot be moved. |
| `checkpoint_on_turn` | `true` | Snapshot at end of turn (feeds the vault). |
| `require_engine_on_gpu` / `health_fail_closed` | `true` / `false` | Board eligibility needs proof the engine is on the GPU; strict fail-closed mode. |
| `rx_thermal_gate`, `rx_thermal_power_cap_w`, `rx_thermal_sclk_mhz`, `rx_thermal_sclk_levels` | `true`, `238`, `2075`, `["2"]` | Thermal envelope gate for the AMD board. |
| `gpu_log_paths`, `gpu_vram_min_gib`, `rx_sysfs_root`, `rx_expected_uuid` | `{}`, `0.5`, `""`, `""` | Local telemetry sources (when no bridge is configured). |
| `health_bridge_url`, `health_bridge_engines`, `health_bridge_timeout_s`, `health_bridge_max_age_s`, `health_bridge_expected_uuid` | `""`, `{}`, `2`, `10`, `""` | Single-bridge form. |
| `health_bridges[]` | `[]` | Preferred multi-bridge form: `url`, `engines{backend→unit}`, `timeout_s`, `max_age_s`, `expected_uuid`, `absent_after`, `absent_hold_s`. Takes precedence over the single-bridge form. |
| `gpu_window_*` | see schema | The reservation tool integration: queue sources, poll interval, demand hold, idle return, product priorities. |
| `request_id_ttl_s`, `request_id_max_entries` | `300`, `4096` | Duplicate suppression. |
| `vault` | `max_bytes 20 GiB`, `ttl_s 6 h`, `sweep_s 30` | The session snapshot vault (see §"Vault v4"). |
| `virtual_slots` | off | See next table. |

### Vault v4 — orçamento do tmpfs, índice durável e tier frio (t2503/F-298)

O cofre guarda **um** `unit-*.bin` por sessão no tmpfs de `/kvslots/handoff` (32 GiB no
control-host) e apaga o snapshot quando o TTL/teto aperta. A t2501 mediu o custo disso (66 despejos
= 49,41 GiB em 7 dias; 88 snapshots perdidos por restart; 158 `503` com o cofre cheio).

`units.scheduler.vault`:

| Key | Default | Meaning |
|---|---|---|
| `max_bytes` / `ttl_s` / `sweep_s` | `20 GiB` / `6 h` / `30` | Teto, TTL e cadência do cofre **no tmpfs** (t2155). |
| `tmpfs_bytes` | `0` | Tamanho declarado do `/kvslots`. `>0` liga a validação `cofre + low_session + folga ≤ tmpfs_bytes` (sugestão #7 da t2501). `0` = não declarado: a conta só aparece em `/stats.scheduler.vault.budget` e o boot compara com o mount real. |
| `handoff_slack_bytes` | `2 GiB` | Folga do handoff legado no mesmo tmpfs (t2154). |
| `min_free_bytes` | `2 GiB` | **Guarda de folga viva** antes de qualquer save/park: sem ela o save não chama a engine — despeja LRU e, se ainda faltar, recusa (`no_space`). `0` desliga (30/11 18:21: `/kvslots` em 32/32 GiB, ENOSPC no 27B e no 35B). **Compatibilidade (t2509 #7):** diferente do default, este valor decide a folga de *todos* os escritores de snapshot; com ele no default vale `low_session_min_free_bytes` e a chave nova `settings.min_free_bytes` vence as duas. O valor resolvido e a chave aparecem em `/stats.scheduler.vault.floor`. |
| `index.enabled` | `false` | **Índice durável** do cofre (`snapshot_index`, `kind=session`) em `<estado>/vault-index/pool-vault-index.sqlite3`: o boot recupera as sessões e o `prune_orphan_snapshots` só poda **depois** do recover (t2501 sugestões #3/#5). |
| `index.history` | `true` | Histórico de despejos por motivo, persistido (sobrevive ao restart; t2501 sugestão #1). Independente de `enabled`. |
| `index.dir` | `""` | Diretório do sqlite (`""` = `<estado>/vault-index`). Fica em **disco**, não no tmpfs do cofre. |
| `index.max_rows` | `20000` | Teto do histórico (as linhas mais velhas saem). |
| `index.orphan_grace_s` | `0` | **Carencia da poda de órfãos** (`prune_orphan_snapshots`). `0` = automático: **60 s** com o índice desligado e **300 s** com ele ligado (t2509 #4). Com o índice, a posse é a lista gravada no sqlite, mas o arquivo nasce no tmpfs **antes** da linha (`_vault_index_put` só depois do save — até ~20 s para 262k no 35B, mais a cadência de 30 s da varredura); a janela maior evita tratar um save lento como órfão. Nome citado pelo índice nunca é podado. |
| `cold.enabled` | `false` | **Plugin do tier frio**: em vez de `unlink()`, demove o snapshot para `/kvslots-cold` (geração imutável) e devolve ao tmpfs no restore. Kill switch = `false`. |
| `cold.dir` | `/kvslots-cold/vault` | Namespace próprio (não colide com o do `kv_tiers_cold`). |
| `cold.cap_bytes` / `cold.ttl_s` | `96 GiB` / `48 h` | Teto e TTL do frio; apaga **só** o expirado (nunca por pressão). 48 h cobre 100% dos retornos observados. |
| `cold.verify_async` | `true` | sha256 da cópia calculado fora do caminho quente; divergência = quarentena (`.quarantine/`), nunca restore silencioso. |

Rollback: `cold.enabled: false` volta ao `unlink()` de hoje (o diretório frio não é tocado) e
`index.enabled: false` volta ao índice só em memória. Nenhuma das duas reinicia engine.

**Saves do snapshot residente (t2509 #1).** Toda tentativa de save — do cofre (`_park_session`,
checkpoint pós-turno) e do router de unidade (handoff/migração, o mesmo `SlotStateStore`) — entra
em `/stats.scheduler.vault.saves` com forma estável:

```json
{"ok": 12, "refused": {"engine": 0, "envelope": 0, "precheck": 0, "no_space": 0, "transport": 0},
 "refused_total": 0}
```

`engine` é o **`save_recusado`** da engine (o POST `action=save` recusado — foi o ENOSPC de
30/11 18:21); `no_space` é a guarda do tmpfs; `precheck` são as recusas do pool antes de chamar a
engine; `envelope` é a operação terminal sem `completed`; `transport` é erro de rede/timeout. A
mesma contagem vira a série persistida (sobrevive ao restart)
`pool_scheduler_vault_saves_total{result="ok|refused",reason="…"}`; o alerta recomendado é
`increase(pool_scheduler_vault_saves_total{result="refused",reason="engine"}[10m]) > 0` — antes
disso a única leitura era `grep` no journal do 27B/35B.

**Piso de park pelos tokens reais (t2509 #2).** `virtual_slots.min_park_tokens` compara agora o
KV **medido** do slot (`/slots`: `n_prompt_tokens`/`n_cached_tokens` ou `kv_capacity`), não o
estimado do pedido (`est_prompt_tokens + max_tokens`). Um one-shot do Hermes tem estimado acima do
piso e KV real de ~560 tokens: antes ele estacionava, agora é descartado. Sem leitura confiável de
`/slots` (backend sob fence, tarefa em voo, slot fora da lista, nenhum contador) vale o registro do
cofre — a regra nunca descarta por dúvida — e o log diz a origem do número (`task`,
`kv_capacity` ou `registro`).

`settings.units.scheduler.virtual_slots`:

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Sessions above `np` (park/restore). |
| `host_cap_bytes` | `0` | Byte cap for the parked set (`0` = inherit the vault cap). |
| `max_park_bytes` | `3.5 GiB` | Largest single snapshot the policy will park. |
| `min_park_tokens` | `4096` | Vítima abaixo disso **não** é estacionada: o slot é liberado sem save (one-shots do Hermes: ~560 tokens → ~200 MB de arquivo cada por causa do overhead fixo de 188,5 MiB do 35B). Desde a t2509 #2 o número comparado é o KV **real** do slot (lido do `/slots`), não o estimado do pedido; sem leitura confiável vale o registro do cofre. `0` desliga; tokens desconhecidos (0) não são descartados. |
| `restore_mbps` / `save_mbps` | `950` / `1030` | Measured throughput used for admission decisions. |
| `profile` | `""` | Speed profile (`amd_pair`, `3090`, `mi50`, `cross`); empty = `amd_pair`. |
| `kv_bytes_per_token` | `0` | `0` = derive from the product shape. |
| `backends` / `products` | `[]` | Restrict the policy (empty = all). |
| `refuse_on_save_failure` | `true` | A failed park is a refusal, not a silent KV loss. |
| `reconcile_timeout_s` | `5` | Deadline for one `/slots` read during reconciliation (`0` disables). |
| `boot_timeout_s` | `20` | Deadline for the whole boot reconciliation (`0` disables). |
| `reconcile_parallel` | `true` | Read all boards in parallel (`false` = sequential, for rollback). |

---

## Environment variables

| Variable | Effect |
|---|---|
| `POOL_PROXY_STATE_DIR` | State directory (default `/var/lib/pool-proxy`). |
| `POOL_REQUEST_LOG` | Path of the request log (default `<state>/request-log.jsonl`). |
| `POOL_COUNTERS_FILE` | Path of the counter snapshot (default `<state>/counters.json`). |
| `POOL_COUNTERS` | `0` disables counter persistence (rollback without changing the binary). |
| `POOL_DRAIN_KEY` | Bearer key for `POST /pool/drain` and `/pool/resume`. |
| `POOL_SETUP_KEY` | Bearer key for `POST /pool/setup` (falls back to `POOL_DRAIN_KEY`). |
| any `key_env` you configure | Backend API key. |
| any `token_env` you configure | Test-job token. |
| any `ctl_key_env` you configure | Timed-window control service key. |

---

## Sizing guidance

- `prefill_tps` / `decode_tps` are the knobs that decide routing. Measure them on the real
  prompts (they differ by context length); a wrong value quietly sends work to the wrong board.
- `queue_timeout_s` and `switch_timeout_s` add up to the worst-case latency your client sees.
  Keep the sum below the client's own timeout.
- `low_wait_s` should be large (batch is patient); `low_max_inflight` should stay small (batch
  must not eat the slot a foreground turn is about to need).
- `np` on a router-mode backend must match the slots the engine was started with; the proxy
  cannot detect the mismatch, and a mismatch shows up as slot collisions.
- Anything you enable for the first time: set a TTL/hold/idle value *before* the first
  production turn, because the defaults are tuned for a bench with light traffic.

## Determinism and rollback

Every feature that touches a hot path has a config-level switch:

| Feature | Rollback |
|---|---|
| Prefix probe | `probe_enabled: false` |
| Virtual slots | `units.scheduler.virtual_slots.enabled: false` |
| Parallel reconciliation | `reconcile_parallel: false` |
| Schema repair | `schema_normalize: false` |
| Dirty backpressure | `dirty_wait_s: 0` |
| Hot handoff | `contention_handoff: false` (or touch the disable file) |
| Cold handoff | `handoff_enabled: false` |
| Setup switching | `units.actuator.enabled: false` / `units.on_demand.enabled: false` |
| Bench model | `units.enabled: false` |
| STT GPU leg | `stt.on_demand.enabled: false` (CPU floor only) |
| STT hedge | `stt.on_demand.hedge: false` |
| Counter persistence | `POOL_COUNTERS=0` |

---

<!-- BEGIN GERADO: referência de chaves (tools/gen_config_docs.py) -->
<!-- NÃO EDITE À MÃO: `python tools/gen_config_docs.py --write` regrava este trecho a partir
     de `pool_proxy/config/schema.py`; `tests/test_config_doc.py` reprova a página quando ela
     fica atrás do schema. Prosa e tabelas por assunto, fora dos marcadores, são à mão. -->
## Referência de chaves (gerada do schema)

Esta seção é **gerada** de `pool_proxy/config/schema.py` por `tools/gen_config_docs.py --write`: 29 dataclasses, 445 chaves, na ordem em que o módulo as declara. O caminho no YAML é o do bloco (o `Config` é a raiz); chave fora desta lista **reprova no boot** (o parser é estrito). As tabelas por assunto acima continuam sendo a leitura recomendada — aqui está a garantia de que nenhuma chave ficou sem documento.

### `Config`

Caminho no YAML: (raiz do arquivo)

| Chave | Tipo | Default | Papel (comentário do schema) |
|---|---|---|---|
| `backends` | `list[BackendCfg]` | — | — |
| `settings` | [`Settings`](#settings) | `Settings()` | — |
| `models` | `list[str]` | `['pool']` | — |
| `host` | `str` | `'0.0.0.0'` | — |
| `port` | `int` | `8100` | — |

### `ModePolicy`

Caminho no YAML: `backends[].mode_policy`

Politica de troca de modo de um backend em router mode (tempos em segundos).

| Chave | Tipo | Default | Papel (comentário do schema) |
|---|---|---|---|
| `demand_window_s` | `float` | `300` | janela deslizante de demanda por modelo pedido |
| `switch_min_dwell_s` | `float` | `60` | demanda do outro modo tem de se estender por este intervalo |
| `switch_min_requests` | `int` | `1` | minimo de pedidos do outro modo na janela |
| `min_mode_s` | `float` | `600` | tempo minimo no modo atual |
| `switch_margin_requests` | `int` | `0` | >0: com o modo atual em uso (pedido em voo), a demanda esperando deve ser >= demanda dele + margem (1 = empate nao troca) |
| `busy_threshold_requests` | `int` | `2` | modo atual com menos pedidos que isto na janela conta como "abaixo do limiar" |
| `drain_timeout_s` | `float` | `120` | espera pelos pedidos em voo antes de abortar a troca |
| `switch_timeout_s` | `float` | `120` | espera maxima de um pedido por modelo indisponivel |
| `load_timeout_s` | `float` | `300` | — |
| `unload_timeout_s` | `float` | `180` | MI50: stop-timeout do preset = 120 |
| `op_timeout_s` | `float` | `60` | timeout HTTP das chamadas de gerencia e de slot save/restore |
| `poll_s` | `float` | `0.5` | — |
| `eval_interval_s` | `float` | `5` | — |
| `fail_backoff_s` | `float` | `30` | pausa apos troca que falhou/abortou |
| `recover_interval_s` | `float` | `30` | tentativas de recuperar backend marcado unhealthy |
| `save_slots` | `bool` | `true` | — |
| `save_min_tokens` | `int` | `256` | so salva slot com cache >= isto |
| `swap_estimate_s` | `float` | `30` | penalidade inicial de custo para modelo nao carregado |
| `alive_check_s` | `float` | `15` | confere no router se os modelos do modo atual seguem rodando (0 = nunca) |
| `low_switch` | `bool` | `false` | demanda da faixa low pode trocar o modo (so com o router sem uso de primeiro plano) |
| `low_switch_dwell_s` | `float` | `60` | a demanda low tem de esperar pelo menos isto antes de trocar |
| `low_switch_min_requests` | `int` | `1` | minimo de pedidos low esperando pelo outro modo |

### `BackendCfg`

Caminho no YAML: `backends[]`

| Chave | Tipo | Default | Papel (comentário do schema) |
|---|---|---|---|
| `name` | `str` | — | — |
| `url` | `str` | — | — |
| `engine_id` | `str` | `''` | stable configured ID for a direct engine endpoint |
| `engine_owner` | `str` | `''` | expected authenticated proxy principal at a direct endpoint |
| `model_engine_ids` | `dict[str, str]` | `{}` | exact child IDs in router mode |
| `model_engine_owners` | `dict[str, str]` | `{}` | authenticated proxy principal per child |
| `model_state_formats` | `dict[str, str]` | `{}` | — |
| `model_gguf_paths` | `dict[str, str]` | `{}` | proxy read-only paths, per canonical model |
| `slotops_ledger_dir` | `str` | `state_path('slot-operations')` | — |
| `key_env` | `str` | `''` | nome da variavel de ambiente com a chave (nunca a chave) |
| `vision` | `bool` | `false` | — |
| `ctx_max` | `int` | `0` | 0 = sem limite conhecido |
| `kv_unified_ctx` | `int` | `0` | >0: KV unificado compartilhado pelos slots (tokens); a faixa low libera slots para caber |
| `np` | `int` | `1` | slots = concorrencia maxima |
| `weight` | `float` | `1` | >1 favorece o backend no custo |
| `prefill_tps` | `float` | `500` | — |
| `decode_tps` | `float` | `30` | — |
| `overflow` | `bool` | `false` | destino de spill; fora do roteamento normal |
| `models` | `list[str]` | `[]` | backend direto: modelos do cliente que ele serve (vazio = todos) |
| `router` | `bool` | `false` | llama-server em router mode (varios modelos, um arranjo ativo por vez) |
| `modes` | `dict[str, list[str]]` | `{}` | modo -> modelos carregados nele |
| `default_mode` | `str` | `''` | — |
| `nontext_idle_s` | `float` | `0` | opt-in: return from nontext modes to default after idle |
| `nontext_modes` | `list[str]` | `[]` | — |
| `default_model` | `str` | `''` | modelo usado quando o pedido nao nomeia um modelo conhecido do router |
| `model_aliases` | `dict[str, str]` | `{}` | alias do cliente -> nome canonico |
| `no_slot_save` | `list[str]` | `[]` | modelos sem --slot-save-path: nao salvar/restaurar slots |
| `slot_pick` | `str` | `'proxy'` | t2196/FN8b: quem escolhe o slot do turno. # "proxy" (default, contrato historico): o proxy fixa `id_slot` no pedido e forca # `cache_prompt: true`; e' o que os backends do S-MIX/handoff precisam (slot-ops, # save/restore e cofre v4 dependem do slot que o proxy reservou). # "engine": SEM prova de prefixo nesta sessao (lease.cache_reuse_tokens == 0) o proxy NAO # manda `id_slot` e preserva o `cache_prompt` do cliente — o engine escolhe o slot # por LCP ("selected slot by LCP similarity"), que e o que o bench direto faz e o # que sustenta o reuso com `--cache-ram`. Com prova de prefixo o slot e' fixado # como sempre. So para backend sem slot-ops/cofre (ex.: rx-flashnext). |
| `permit_wait` | `str` | `'legacy'` | t2196/FN8b: espera pelo permit do backend (`np`) depois que o scheduler JA deu o lease. # "legacy" (default): `queue_timeout_s` proprio (120 s) — um pedido que esperou na fila # global pode morrer aqui antes do prazo dele (medido na t2195: 503 em 153 s). # "deadline": a espera e' limitada pelo prazo restante do pedido na fila global # (`interactive_timeout_s`/`batch_timeout_s`) — um unico teto de admissao. |
| `mode_policy` | [`ModePolicy`](#modepolicy) | `ModePolicy()` | — |
| `handoff_model_path` | `str` | `''` | caminho exato anunciado em /props |
| `handoff_gguf_path` | `str` | `''` | mesmo GGUF, montado read-only no proxy para SHA256 |
| `handoff_state_format` | `str` | `''` | contrato verificado: build/ABI, K/V, rotacao e patches |
| `handoff_model` | `str` | `''` | destino router: modelo canonico (secao do preset) que recebe o handoff |
| `handoff_preset` | `dict[str, str]` | `{}` | destino router: opcoes que o preset do modelo deve declarar (cache-type-k, cache-type-v, kv-unified...) |

### `Handoff35`

Caminho no YAML: `settings.handoff_35b`

Handoff do 35B: prefill na 3090 (engine de troca) -> decode no mi50-35b.

| Chave | Tipo | Default | Papel (comentário do schema) |
|---|---|---|---|
| `enabled` | `bool` | `false` | — |
| `models` | `list[str]` | `['qwen3.6-35b', 'batch/35b']` | aliases do cliente que disparam o handoff (o gate exige o modelo 35B) |
| `router_model` | `str` | `'mi50-35b'` | nome canonico do destino no router |
| `min_tokens` | `int` | `64000` | gate: prompt estimado/exato |
| `max_cached_tokens` | `int` | `8192` | cache util no MI50: acima disto nao vale a troca |
| `source` | `str` | `'rtx3090-27b'` | backend que cede a placa (parado com dreno) |
| `target` | `str` | `'mi50-router'` | backend que decodifica |
| `ctl_url` | `str` | `'http://10.0.0.66:8017'` | prefill35-ctl no LXC rtx3090-host |
| `ctl_key_env` | `str` | `'POOL_KEY_PREFILL35'` | — |
| `ctl_timeout_s` | `float` | `120` | — |
| `open_timeout_s` | `float` | `300` | stop 27B + load 35B (~13 s medidos; folga p/ VRAM fria) |
| `close_timeout_s` | `float` | `300` | stop 35B + volta do 27B + prova POST |
| `lease_timeout_s` | `float` | `150` | troca de modo m27->m35 no router |
| `reconcile_timeout_s` | `float` | `20` | — |
| `tokens_timeout_s` | `float` | `120` | — |
| `stage_timeout_s` | `float` | `180` | chamadas de slot/capacidade |
| `open_ttl_s` | `float` | `900` | TTL da janela no ctl (sem heartbeat => 27B volta) |
| `hold_wait_s` | `float` | `90` | fila curta dos pedidos 27B durante a janela |
| `health_interval_s` | `float` | `30` | /state do ctl (janela orfa, readiness) |
| `engine_id` | `str` | `'prefill35-3090'` | --slot-operation-engine-id do engine de prefill |
| `engine_owner` | `str` | `'proxy'` | — |
| `source_np` | `int` | `2` | — |
| `target_np` | `int` | `2` | — |
| `source_ctx_slot` | `int` | `131072` | ctx/slot do engine de prefill (-c 262144 -np 2) |
| `expected_preset` | `dict[str, str]` | `{'cache-type-k': 'q8_0', 'cache-type-v': 'q8_0'}` | — |
| `prefills_tps` | `float` | `1800` | prefill medido do 35B na 3090 (t1520: 1797-2426 t/s) |
| `prefill_margin` | `float` | `1.6` | — |
| `stage_overhead_s` | `float` | `90` | — |
| `ledger_dir` | `str` | `state_path('slot-operations')` | — |

### `TestJobsPolicy`

Caminho no YAML: `settings.testjobs.policy`

Limiares do escalonador de jobs de teste (t1761/prototipo, decisoes D1-D7).

| Chave | Tipo | Default | Papel (comentário do schema) |
|---|---|---|---|
| `min_idle_s` | `float` | `300` | — |
| `ttft_p95_ceiling_s` | `float` | `30` | — |
| `cpu_min_idle_s` | `float` | `15` | — |
| `queue_short_s` | `float` | `20` | — |
| `retry_after_s` | `float` | `15` | — |
| `retry_after_max_s` | `float` | `60` | — |
| `drain_s` | `float` | `20` | — |
| `kill_grace_s` | `float` | `10` | — |
| `settle_s` | `float` | `10` | — |
| `tick_s` | `float` | `2` | ciclo do escalonador |
| `ttft_window_n` | `int` | `50` | amostras de TTFT (prompt_ms) para o p95 |
| `require_engine_stopped` | `bool` | `false` | — |
| `cpu_requires_healthy` | `bool` | `true` | CPU nao depende da engine (job roda no host do pool) |

### `TestJobsBoard`

Caminho no YAML: `settings.testjobs.boards.<chave>`

Placa vista pelo escalonador: quais backends a compoem e como o lease e guardado.

| Chave | Tipo | Default | Papel (comentário do schema) |
|---|---|---|---|
| `backends` | `list[str]` | `[]` | — |
| `holds` | `str` | `'file'` | file (pool-local) \| ticket (formato nativo do gpu-run) |
| `holds_dir` | `str` | `state_path('testjobs', 'holds')` | — |
| `max_daily_s` | `float` | `3600` | orcamento diario da placa (soma dos budget_s) |
| `vram_cmd` | `list[str]` | `[]` | sonda local opcional: primeiro inteiro = MiB livres |
| `vram_timeout_s` | `float` | `3` | — |
| `vram_cache_s` | `float` | `30` | — |
| `cpu_weight` | `int` | `0` | D6: >0 tenta systemd-run --scope -p CPUWeight=N; senao nice |
| `cpu_max_inflight` | `int` | `1` | 1 job de CPU por placa (nao roubar prefill de varios) |
| `allow_gpu_jobs` | `bool` | `false` | t1767: executor co-localizado com a placa (mi50-host/rtx3090-host). Sem ele o pool no control-host nao tem # como rodar um job de GPU (t1762 §5.1): `allow_gpu_jobs` so pode ser true com executor. |
| `executor_url` | `str` | `''` | ex.: http://10.0.0.65:8110 (so IP interno) |
| `executor_job_root` | `str` | `''` | allowlist do comando NO CT da placa (mesma regra do job_root) |
| `executor_timeout_s` | `float` | `10` | teto por chamada HTTP ao executor |
| `executor_probe_s` | `float` | `3` | cache do /health do executor (sinal de admissao) |

### `TestJobsCfg`

Caminho no YAML: `settings.testjobs`

Bloco ``settings.testjobs`` (D5: escalonador in-process no pool-proxy).

| Chave | Tipo | Default | Papel (comentário do schema) |
|---|---|---|---|
| `enabled` | `bool` | `false` | — |
| `disable_file` | `str` | `state_path('testjobs.disable')` | D7: kill switch em runtime; sob `settings.testjobs`, mas o arquivo mora no diretorio de estado # (F4: `POOL_PROXY_STATE_DIR` manda, como nos ledgers). |
| `header` | `str` | `'x-pool-test-token'` | D7: chave propria, nunca a do pool |
| `token_env` | `str` | `''` | nome da variavel (nunca a chave) |
| `token_file` | `str` | `''` | arquivo da chave (chmod 600), alternativa ao env |
| `token_credential` | `str` | `''` | systemd LoadCredential=<nome>: o arquivo da chave fica 600 root e so o servico le |
| `job_root` | `str` | `state_path('testjobs')` | comandos so daqui para baixo |
| `max_jobs` | `int` | `32` | teto de jobs simultaneos na fila (memoria) |
| `policy` | [`TestJobsPolicy`](#testjobspolicy) | `TestJobsPolicy()` | — |
| `boards` | `dict[str, TestJobsBoard]` | `{}` | — |

### `UnitCfg`

Caminho no YAML: `settings.units.units.<chave>`

Unidade fisica do parque (uma placa, com o que ela hospeda).

| Chave | Tipo | Default | Papel (comentário do schema) |
|---|---|---|---|
| `arch` | `str` | `'cuda'` | cuda \| hip |
| `vram_gib` | `float` | `0` | — |
| `shared` | `bool` | `false` | produtos alternam por modo nesta unidade (troca + drain) |
| `rpc` | `str` | `''` | "" \| server \| client (bloco M-RPC: estagio por ggml-rpc) |
| `host` | `str` | `''` | node/NUMA ou LXC da unidade (rotulo; nao decide rota) |
| `thermal_gate` | `bool` | `false` | gate termico obrigatorio (RX 7900 XT: 238 W / 2075 MHz) |
| `thermal_power_cap_w` | `float` | `238` | — |
| `thermal_sclk_mhz` | `int` | `2075` | — |

### `PlacementCfg`

Caminho no YAML: `settings.units.modes.<chave>.placements[]`

Um produto servido por um backend do pool usando um conjunto de unidades.

| Chave | Tipo | Default | Papel (comentário do schema) |
|---|---|---|---|
| `product` | `str` | — | — |
| `backend` | `str` | — | — |
| `units` | `list[str]` | `[]` | — |
| `model` | `str` | `''` | modelo canonico/anunciado pelo backend (vazio = slot do router) |
| `ctx` | `int` | `0` | contrato de contexto do produto neste backend (tokens) |
| `offload` | `bool` | `false` | engine com experts em RAM: passa pela admissao RAM/CPU |
| `working_set_mib` | `float` | `0` | RAM propria da engine de offload (hospedado + cache) |

### `ParkModeCfg`

Caminho no YAML: `settings.units.modes.<chave>`

Modo de operacao do parque: o conjunto de placements que rodam juntos.

| Chave | Tipo | Default | Papel (comentário do schema) |
|---|---|---|---|
| `placements` | `list[PlacementCfg]` | `[]` | — |
| `block` | `bool` | `false` | — |
| `description` | `str` | `''` | — |

### `ProductCfg`

Caminho no YAML: `settings.units.products.<chave>`

Contrato minimo e preferencia de unidade por produto.

| Chave | Tipo | Default | Papel (comentário do schema) |
|---|---|---|---|
| `ctx_min` | `int` | `0` | — |
| `prefer` | `list[str]` | `[]` | ordem de preferencia das unidades |
| `models` | `list[str]` | `[]` | aliases publicos mapeados a este produto |

### `UnitModePolicy`

Caminho no YAML: `settings.units.policy`

Histerese da troca de produto na unidade compartilhada (S2: 'router de unidade').

| Chave | Tipo | Default | Papel (comentário do schema) |
|---|---|---|---|
| `demand_window_s` | `float` | `300` | — |
| `switch_min_dwell_s` | `float` | `10` | — |
| `switch_min_requests` | `int` | `1` | — |
| `min_mode_s` | `float` | `120` | — |
| `busy_threshold_requests` | `int` | `4` | — |
| `drain_timeout_s` | `float` | `180` | — |
| `switch_timeout_s` | `float` | `180` | — |
| `fail_backoff_s` | `float` | `120` | — |
| `eval_interval_s` | `float` | `5` | — |

### `AdmissionCfg`

Caminho no YAML: `settings.units.admission`

Admissao por RAM/CPU para backends com offload (experts/weights fora da VRAM).

| Chave | Tipo | Default | Papel (comentário do schema) |
|---|---|---|---|
| `enabled` | `bool` | `false` | — |
| `mem_floor_mib` | `float` | `4096` | RAM livre exigida DEPOIS do `working_set_mib` do placement |
| `cpu_load_max` | `float` | `0.85` | load1/ncpu maximo no node da unidade |
| `sample_ttl_s` | `float` | `1` | validade da amostra do host |
| `fail_open` | `bool` | `false` | — |
| `offload_backends` | `list[str]` | `[]` | backends marcados sem `offload` no placement |

### `ProductContractCfg`

Caminho no YAML: `settings.units.handoff.per_product.<chave>`

Contrato de estado v4 por produto (ex.: 27b usa q8_0/q4_0; 35b usa q8_0/q8_0).

| Chave | Tipo | Default | Papel (comentário do schema) |
|---|---|---|---|
| `family` | `str` | `'mainline-v1.0.0+fork'` | — |
| `kv_layout` | `str` | `'upstream-v1.0.0-rotation'` | — |
| `state_version` | `int` | `4` | — |
| `state_versions_aceitos` | `list[int]` | `[]` | — |
| `cache_type_k` | `str` | `'q8_0'` | — |
| `cache_type_v` | `str` | `'q4_0'` | — |
| `allow_cold_fallback` | `bool` | `true` | — |

### `HandoffV4Cfg`

Caminho no YAML: `settings.units.handoff`

Contrato de estado v4 e gate do handoff entre unidades.

| Chave | Tipo | Default | Papel (comentário do schema) |
|---|---|---|---|
| `enabled` | `bool` | `false` | — |
| `min_tokens` | `int` | `8192` | — |
| `family` | `str` | `'mainline-v1.0.0+fork'` | — |
| `kv_layout` | `str` | `'upstream-v1.0.0-rotation'` | — |
| `state_version` | `int` | `4` | — |
| `state_versions_aceitos` | `list[int]` | `[]` | — |
| `cache_type_k` | `str` | `'q8_0'` | — |
| `cache_type_v` | `str` | `'q4_0'` | — |
| `allow_same_unit` | `bool` | `false` | por padrao o handoff e **entre** unidades |
| `timeout_s` | `float` | `180` | — |
| `per_product` | `dict[str, ProductContractCfg]` | `{}` | — |

### `VaultIndexCfg`

Caminho no YAML: `settings.units.scheduler.vault.index`

t2503/F-298: indice **duravel** do cofre, reusando a tabela `snapshot_index`.

| Chave | Tipo | Default | Papel (comentário do schema) |
|---|---|---|---|
| `enabled` | `bool` | `false` | — |
| `history` | `bool` | `true` | — |
| `dir` | `str` | `''` | vazio = `<estado>/vault-index` |
| `max_rows` | `int` | `20000` | teto de linhas do historico (poda as mais velhas) |
| `orphan_grace_s` | `float` | `0` | t2509 #4: carencia da poda de orfaos (`prune_orphan_snapshots`) quando o indice #: esta' ligado. `0` = automatico: **300 s** com o indice (o padrao de 60 s continua #: com ele desligado). Com o indice, a posse e' decidida pela lista gravada no sqlite, #: mas o arquivo existe no tmpfs ANTES da linha (o `_vault_index_put` acontece depois #: do save — ate ~20 s para 262k no 35B, mais a cadencia de 30 s da varredura): uma #: janela maior impede que um save em curso pareca orfao. Nome citado pelo indice #: nunca e' podado em nenhum dos casos. |

### `VaultColdCfg`

Caminho no YAML: `settings.units.scheduler.vault.cold`

t2503/F-298: rebaixamento do cofre para o tier frio (plugin, flag OFF).

| Chave | Tipo | Default | Papel (comentário do schema) |
|---|---|---|---|
| `enabled` | `bool` | `false` | — |
| `dir` | `str` | `'/kvslots-cold/vault'` | namespace proprio (nao colide com o do tier) |
| `cap_bytes` | `int` | `96 * 1024 ** 3` | 96 GiB (pior semana medida = 49,41 GiB) |
| `ttl_s` | `float` | `48 * 3600` | 48 h cobre 100% dos retornos observados (t2501 §1.5) |
| `verify_async` | `bool` | `true` | sha256 fora do caminho quente; falha = quarentena |

### `VaultCfg`

Caminho no YAML: `settings.units.scheduler.vault`

Cofre de snapshots v4 do scheduler: TTL, LRU e teto em bytes (t2155).

| Chave | Tipo | Default | Papel (comentário do schema) |
|---|---|---|---|
| `max_bytes` | `int` | `20 * 1024 ** 3` | 20 GiB |
| `ttl_s` | `float` | `6 * 3600` | 6 h desde o ultimo acesso |
| `sweep_s` | `float` | `30` | intervalo da varredura no ciclo do scheduler |
| `tmpfs_bytes` | `int` | `0` | t2503/F-298: orcamento explicito do tmpfs (sugestao #7 da t2501). `tmpfs_bytes` = 0 # desliga a validacao de config (o App ainda confere contra `statvfs` e avisa). |
| `handoff_slack_bytes` | `int` | `2 * 1024 ** 3` | folga do handoff legado (t2154) |
| `min_free_bytes` | `int` | `2 * 1024 ** 3` | t2503 passo 0 (b): folga **viva** exigida no tmpfs antes de qualquer save/park do #: cofre. Sem ela o save nao chama a engine: despeja LRU e, se ainda faltar, recusa #: (`no_space`). Em 30/11 18:21 o `/kvslots` chegou a 32/32 GiB e o save caiu em ENOSPC #: (27B e 35B) com 503 para o cliente. `0` desliga a guarda (comportamento anterior). #: O default espelha `settings.low_session_min_free_bytes` (a mesma folga do handoff). |
| `index` | [`VaultIndexCfg`](#vaultindexcfg) | `VaultIndexCfg()` | — |
| `cold` | [`VaultColdCfg`](#vaultcoldcfg) | `VaultColdCfg()` | — |

### `VirtSlotsCfg`

Caminho no YAML: `settings.units.scheduler.virtual_slots`

G4b/t2299: N sessoes acima de `np` (sessoes virtuais), DESLIGADO por padrao.

| Chave | Tipo | Default | Papel (comentário do schema) |
|---|---|---|---|
| `enabled` | `bool` | `false` | — |
| `host_cap_bytes` | `int` | `0` | 0 = teto do cofre (vault.max_bytes) |
| `min_park_tokens` | `int` | `4096` | t2503 passo 0 (a): sessao menor que isto **nao** e' estacionada no cofre — o slot e' #: liberado sem save. O Hermes faz ~100 chamadas one-shot/2 h (prompt ~560 tokens) e cada #: uma virava uma sessao que estacionava ~200 MB (o overhead fixo de 188,5 MiB do 35B #: medido na t2311): 61 arquivos = 13,6 GiB de tmpfs em 30/11. `0` desliga a regra #: (comportamento anterior) e tokens desconhecidos (0) tambem nao sao descartados. |
| `max_park_bytes` | `int` | `3758096384` | Teto por sessao despejada (0 = sem teto). Default = pior caso medido do 35B: o slot #: cheio (262 144 tokens) tem 3 433 MiB de snapshot (`188,5 MiB + 12 980 B/token`) e #: volta em ~3,8 s (~950 MB/s); 3,5 GiB = 3 758 096 384 B cobrem o teto com folga. |
| `restore_mbps` | `float` | `950` | medido no par AMD (J1/t2311); 0 = perfil abaixo |
| `save_mbps` | `float` | `1030` | medido no par AMD (J1/t2311) |
| `profile` | `str` | `''` | "amd_pair" \| "3090" \| "mi50" \| "cross" (vazio = amd_pair) |
| `kv_bytes_per_token` | `int` | `0` | 0 = forma do produto (35B/27B) |
| `backends` | `list[str]` | `[]` | vazio = todas as placas |
| `products` | `list[str]` | `[]` | vazio = todos os produtos |
| `refuse_on_save_failure` | `bool` | `true` | save do despejo falhou => recusa, nao perde KV |
| `reconcile_timeout_s` | `float` | `5` | t2446/F-148: prazo de **uma** leitura de `/slots` na reconciliacao # (`reconcile_virtual_sessions` -> `slot_view`). Placa/engine ausente que aceita a # conexao TCP e nunca responde nao pode segurar o boot do pool: estourar aqui vale o # mesmo que "nao sei" (`None`), a placa fica **pendente** e o laco de saude repete. # 0 desliga o prazo (comportamento anterior a t2446). |
| `boot_timeout_s` | `float` | `20` | t2446/F-148: prazo **total** da reconciliacao no boot (`App._start`). Sem ele, um # parque com N placas mudas somaria `reconcile_timeout_s` por placa e ainda atrasaria a # subida. Estourar encerra a reconciliacao com as placas nao lidas PENDENTES (nunca # "ok"). 0 desliga o prazo total. |
| `reconcile_parallel` | `bool` | `true` | t2460/F-151: reconcilia as placas **em paralelo** (uma leitura de `/slots` por placa, # `asyncio.gather`). Com o laco sequencial o tempo era N x `reconcile_timeout_s` e podia # estourar `boot_timeout_s` marcando pendente placa nem tentada; em paralelo e' ~1 x. # `false` volta ao laco sequencial (rollback de deploy). |

### `HealthBridgeCfg`

Caminho no YAML: `settings.units.scheduler.health_bridges[]`

Uma ponte HTTP read-only de saude (R1c/t2156): rx-host :8010 e rtx3090-host :8011.

| Chave | Tipo | Default | Papel (comentário do schema) |
|---|---|---|---|
| `url` | `str` | `''` | — |
| `engines` | `dict[str, str]` | `{}` | — |
| `timeout_s` | `float` | `2` | — |
| `max_age_s` | `float` | `10` | — |
| `expected_uuid` | `str` | `''` | — |
| `min_vram_gib` | `float` | `0.5` | — |
| `absent_after` | `int` | `DEFAULT_BRIDGE_ABSENT_AFTER` | Amostras **sem prova** seguidas para marcar a placa `absent` (>=1; 1 = sem histerese). |
| `absent_hold_s` | `float` | `DEFAULT_BRIDGE_ABSENT_HOLD_S` | Teto de tempo (s) que a ultima amostra boa pode ser mantida viva enquanto o streak #: de falhas nao fecha. Curto de proposito: histerese e' ponte, nao mascara. |

### `SchedulerCfg`

Caminho no YAML: `settings.units.scheduler`

Escalonador global por sessao, estado das placas e migracao any-to-any (R0).

| Chave | Tipo | Default | Papel (comentário do schema) |
|---|---|---|---|
| `enabled` | `bool` | `false` | — |
| `max_queue_depth` | `int` | `128` | — |
| `interactive_timeout_s` | `float` | `120` | — |
| `batch_timeout_s` | `float` | `1800` | — |
| `batch_max_wait_boost_s` | `float` | `30` | — |
| `max_consecutive_interactive` | `int` | `4` | — |
| `migration_saturation_wait_s` | `float` | `5` | — |
| `allow_cold_fallback` | `bool` | `true` | — |
| `checkpoint_on_turn` | `bool` | `true` | — |
| `require_engine_on_gpu` | `bool` | `true` | — |
| `health_fail_closed` | `bool` | `false` | — |
| `rx_thermal_gate` | `bool` | `true` | — |
| `rx_thermal_power_cap_w` | `float` | `238` | — |
| `rx_thermal_sclk_mhz` | `int` | `2075` | — |
| `rx_thermal_sclk_levels` | `list[str]` | `['2']` | t2160: niveis de `pp_dpm_sclk` que contam como regime nominal. O indice do topo varia # com driver/kernel (t2143: nivel 1 neste host), entao aceitar so "2" reprovava a placa # em todo pico de clock e o scheduler a via ABSENT (migracao `board_down` espuria). "S" # (repouso) continua aceito por codigo e um nivel fora da lista ainda vale pelo MHz. |
| `rx_thermal_units` | `list[str]` | `['u-rx']` | — |
| `rx_sysfs_root` | `str` | `''` | — |
| `rx_expected_uuid` | `str` | `''` | — |
| `gpu_log_paths` | `dict[str, str]` | `{}` | — |
| `gpu_vram_min_gib` | `float` | `0.5` | — |
| `health_bridge_url` | `str` | `''` | R1a: ponte HTTP read-only no rx-host (sysfs da RX + estado das engines). Quando # preenchida, o pool-proxy le a saude/termica dela em vez do sysfs local (que o # control-host nao monta). `health_bridge_engines` mapeia backend do pool -> unit do rx-host. |
| `health_bridge_engines` | `dict[str, str]` | `{}` | — |
| `health_bridge_timeout_s` | `float` | `2` | — |
| `health_bridge_max_age_s` | `float` | `10` | — |
| `health_bridge_expected_uuid` | `str` | `''` | — |
| `health_bridge_absent_after` | `int` | `DEFAULT_BRIDGE_ABSENT_AFTER` | t2413/F-086: histerese do coletor da ponte tambem na forma ANTIGA (uma ponte). # Os mesmos knobs por ponte em `HealthBridgeCfg.absent_after`/`absent_hold_s`. |
| `health_bridge_absent_hold_s` | `float` | `DEFAULT_BRIDGE_ABSENT_HOLD_S` | — |
| `health_bridges` | `list[HealthBridgeCfg]` | `[]` | t2156/R1c: forma MULTIPLA da ponte (uma por maquina de GPU). A forma antiga # (`health_bridge_*` acima) continua valendo para uma unica ponte; quando as duas # aparecem, `health_bridges` manda e a antiga e ignorada (validado em `validate.py`). |
| `gpu_queue_sources` | `dict[str, str]` | `{}` | gpu-run: unidade -> nome da placa em settings.testjobs.boards (executor HTTP). |
| `gpu_window_restore_s` | `float` | `30` | — |
| `gpu_window_unknown_retry_s` | `int` | `60` | — |
| `gpu_window_poll_s` | `float` | `0.5` | t2275: coalescencia minima entre duas leituras NAO forçadas das filas nativas # (o worker do scheduler roda a cada 250 ms e cada request tambem observa). As # portas que podem subir/descer engine (`switch_setup`, `/pool/gpu-window`) # leem SEMPRE com force, entao o piso de frescor continua sendo o do ACK. |
| `gpu_window_demand_hold_s` | `float` | `90` | t2318 (adendo do dono): o failover passa a ser SOB DEMANDA. Ticket na RX nao sobe # mais o 35B na 3090 por si so; quem dispara o deslocamento e' uma REQUISICAO do 35B # que chega durante a janela. O primeiro pedido espera a troca (em fila) em vez de # levar 503 enquanto houver plano — `gpu_window_demand_hold_s` e' o teto dessa espera. # F-056: troca medida 22,8 s + admissão |
| `gpu_window_idle_return_s` | `float` | `300` | A volta ao 27B na 3090 tambem e' sob demanda: exige `idle_s` sem pedido do 35B E um # pedido do 27B. Enquanto ninguem pedir o 27B, o 35B pode ficar na placa. |
| `gpu_window_products` | `dict[str, dict]` | `{}` | produto -> {priority, min_ctx, min_np, enabled, allow_displace} |
| `request_id_ttl_s` | `float` | `300` | — |
| `request_id_max_entries` | `int` | `4096` | — |
| `vault` | [`VaultCfg`](#vaultcfg) | `VaultCfg()` | t2155/R1d: cofre de snapshots v4 (TTL 6 h, teto 20 GiB, LRU por ultimo acesso). |
| `virtual_slots` | [`VirtSlotsCfg`](#virtslotscfg) | `VirtSlotsCfg()` | G4b/t2299: sessoes virtuais acima de `np` (flag OFF por padrao; ver VirtSlotsCfg). |

### `ActuatorEngineCfg`

Caminho no YAML: `settings.units.actuator.engines.<chave>`

Uma engine que o pool sabe subir/descer (t2160): backend -> (host ssh, unit).

| Chave | Tipo | Default | Papel (comentário do schema) |
|---|---|---|---|
| `host` | `str` | `''` | — |
| `unit` | `str` | `''` | — |

### `ActuatorCfg`

Caminho no YAML: `settings.units.actuator`

Atuador de engines da troca de setup (t2160). Desligado por padrao.

| Chave | Tipo | Default | Papel (comentário do schema) |
|---|---|---|---|
| `enabled` | `bool` | `false` | — |
| `start_timeout_s` | `float` | `300` | espera o /health da engine nova |
| `stop_timeout_s` | `float` | `150` | espera a unit sair (SIGTERM gracioso) |
| `action_timeout_s` | `float` | `90` | teto de cada `engine-ctl unit <action>` |
| `command` | `list[str]` | `['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', '{host}', 'unit', '{action}', '{unit}']` | argv com `{host}`, `{action}` (start\|stop) e `{unit}`; nunca passa por shell. |
| `engines` | `dict[str, ActuatorEngineCfg]` | `{}` | — |

### `OnDemandSetupCfg`

Caminho no YAML: `settings.units.on_demand.profiles[]`

Um PERFIL da troca automatica de setup por demanda (t2198/P1; lista na t2317).

| Chave | Tipo | Default | Papel (comentário do schema) |
|---|---|---|---|
| `enabled` | `bool` | `false` | — |
| `product` | `str` | `''` | produto cuja demanda dispara a troca (ex.: flashnext) |
| `setup` | `str` | `''` | setup de destino (ex.: S-FN) |
| `back_setup` | `str` | `''` | setup de volta (vazio = `units.default_mode`) |
| `wait_s` | `float` | `900` | Prazo do pedido que espera a troca na fila global. Tem de cobrir a troca medida # (~300 s quando a 3090 esta ocupada, t2191 §4) e ficar abaixo do timeout do cliente # (LiteLLM `request_timeout: 1200`). |
| `dwell_s` | `float` | `0` | a demanda espera isto antes de pedir a troca (0 = ja) |
| `defer_max_s` | `float` | `120` | Teto da espera pelo setup atual ficar sem trabalho nos produtos que ele perde # (ex.: turno de 35B em voo): passado isto, troca de qualquer forma. |
| `min_dwell_s` | `float` | `60` | tempo minimo no setup de destino antes de voltar |
| `idle_s` | `float` | `600` | ociosidade no setup de destino antes de voltar |
| `hold` | `bool` | `true` | t2317: `hold=false` responde 503 + Retry-After e troca em segundo plano; a demanda # sobrevive `demand_ttl_s` (tempo maximo para a troca terminar e o cliente voltar). |
| `retry_after_s` | `int` | `30` | — |
| `demand_ttl_s` | `float` | `600` | — |
| `back_demand_persist_s` | `float` | `0` | ---- t2487: histerese da VOLTA (anti-flap) -------------------------------- # O incidente de 29/11 (4 trocas medidas em 9 min, 74-118 s cada) tem uma causa unica: # um pedido do produto do setup de VOLTA que entra na fila durante o setup novo (o 35B # que o `hold` segura por `wait_s`) derrubava o setup assim que `min_dwell_s` passava — # `idle_s` nunca chegava a valer. Os tres campos abaixo sao o custo da troca cobrado # de quem pede a volta; zero em todos eles = comportamento antigo (t2198/t2317). #: A volta por demanda do setup de volta (`on-demand-back`) so' acontece quando essa #: demanda JA' esta' na fila ha' pelo menos isto (persistencia real, nao um turno #: isolado). E' a idade do pedido mais antigo do produto de volta, nao "desde que o #: ciclo olhou". 0 = volta no primeiro ciclo apos `min_dwell_s` (comportamento antigo). |
| `back_min_idle_s` | `float` | `0` | A volta (por demanda OU por ociosidade) tambem espera o produto EXCLUSIVO do setup #: atual ficar isto sem uso: nao se derruba uma sessao viva do dono por um turno de #: outro produto. 0 = nao olha o uso (comportamento antigo). |
| `min_switch_interval_s` | `float` | `0` | Piso de tempo entre DUAS trocas automaticas deste perfil, contado do FIM da #: anterior; vale nas duas direcoes. 0 = desligado. Ver `flap_*` para o cooldown. |
| `flap_window_s` | `float` | `900` | Detector de flapping: mais de `flap_max_switches` trocas em `flap_window_s` sao #: flapping (a definicao operacional da metrica, 2 em 15 min). Ao disparar, a ENTRADA #: no setup sob demanda fica bloqueada `flap_cooldown_s`: quem manda no parque e' a #: producao (`back_setup`) e o cliente do produto sob demanda leva o 503 + Retry-After #: que o perfil ja' declara. 0 = sem cooldown. |
| `flap_max_switches` | `int` | `2` | — |
| `flap_cooldown_s` | `float` | `0` | — |

### `OnDemandCfg`

Caminho no YAML: `settings.units.on_demand`

Bloco `units.on_demand` (t2198/P1; lista de perfis na t2317).

| Chave | Tipo | Default | Papel (comentário do schema) |
|---|---|---|---|
| `enabled` | `bool` | `false` | — |
| `profiles` | `list[OnDemandSetupCfg]` | `[]` | — |

### `UnitsCfg`

Caminho no YAML: `settings.units`

Router de unidade (R7): unidades, modos de bloco, produtos, admissao e handoff v4.

| Chave | Tipo | Default | Papel (comentário do schema) |
|---|---|---|---|
| `enabled` | `bool` | `false` | — |
| `default_mode` | `str` | `'M-sep'` | — |
| `units` | `dict[str, UnitCfg]` | `{}` | — |
| `modes` | `dict[str, ParkModeCfg]` | `{}` | — |
| `products` | `dict[str, ProductCfg]` | `{}` | — |
| `policy` | [`UnitModePolicy`](#unitmodepolicy) | `UnitModePolicy()` | — |
| `admission` | [`AdmissionCfg`](#admissioncfg) | `AdmissionCfg()` | — |
| `handoff` | [`HandoffV4Cfg`](#handoffv4cfg) | `HandoffV4Cfg()` | — |
| `scheduler` | [`SchedulerCfg`](#schedulercfg) | `SchedulerCfg()` | — |
| `actuator` | [`ActuatorCfg`](#actuatorcfg) | `ActuatorCfg()` | t2160: atuador de engines para a troca de setup (desligado = so fence, como antes). |
| `on_demand` | [`OnDemandCfg`](#ondemandcfg) | `OnDemandCfg()` | t2198/P1 + t2317: troca automatica de setup por demanda (S-MIX <-> S-FN, S-MIX <-> # S-INK). Opt-in; `on_demand.profiles` e a lista de perfis (um por produto). |
| `mode_min_s` | `float` | `120` | tempo minimo no modo do parque antes de outro bloco |
| `mode_dwell_s` | `float` | `10` | demanda esperando pelo bloco alvo ha quanto tempo |
| `mode_switch_timeout_s` | `float` | `180` | espera maxima de um pedido por produto indisponivel |
| `drain_timeout_s` | `float` | `180` | espera pelos pedidos em voo antes de tomar o bloco |
| `mode_fail_backoff_s` | `float` | `120` | — |
| `eval_interval_s` | `float` | `5` | — |

### `SttOnDemandCfg`

Caminho no YAML: `settings.stt.on_demand`

Sidecar STT na GPU do companheiro, sob demanda (t2437/t2441).

| Chave | Tipo | Default | Papel (comentário do schema) |
|---|---|---|---|
| `enabled` | `bool` | `false` | — |
| `url` | `str` | `''` | — |
| `unit` | `str` | `'u-3090'` | — |
| `companion` | `str` | `'rtx3090-27b'` | — |
| `host` | `str` | `''` | — |
| `service` | `str` | `'whisper-turbo'` | — |
| `setups` | `list[str]` | `['S-MIX']` | — |
| `idle_s` | `float` | `120` | — |
| `ready_s` | `float` | `4` | — |
| `inference_s` | `float` | `35` | — |
| `wait_s` | `float` | `3` | t2471/D-01 (F-184): 10 -> 3 s. Com o hedge em producao (t2447) o prazo deixou de ser # "prazo + CPU" e virou so' prazo: o CPU fica pronto em 5,5-6,5 s e e' entregue no # instante do prazo. `busy` e' um turno do 27B (segundos, vale esperar) e `window` e' # duracao arbitraria (nao vale), por isso o orcamento tem dois motivos # (`wait_window_s`/`wait_busy_s`, `None` = este valor). 0 desliga a espera de TODOS os # motivos (comportamento da t2437). |
| `wait_window_s` | `float \| None` | `null` | t2471/D-01: orcamento por motivo. `None` = usa `wait_s`; 0 = nao espera por AQUELE # motivo (fallback imediato, como na t2437). |
| `wait_busy_s` | `float \| None` | `null` | — |
| `hedge` | `bool` | `true` | t2447: hedge — dispara a CPU (`ggml-small`) JA' na recusa transitoria (`window`/`busy`) # e espera a GPU em paralelo ate' `wait_s`. Se a placa liberar dentro do prazo a resposta # e' a DA GPU (o CPU erra ~5x mais, t2432), mesmo que o CPU ja' tenha terminado; se nao # liberar, o CPU e' entregue assim que ele termina. `false` volta ao comportamento da # t2441 (esperar e so' depois ir para a CPU). |
| `hedge_gpu_eta_s` | `float` | `0` | t2447: teto opcional da ETA declarada pela fila (`GpuWindows.remaining_s`) para o hedge # valer. 0 = sem limite. Serve para nao pagar o caso "GPU libera perto do fim": com o CPU # ja' pronto e a janela declarando fechar longe, a resposta sai pelo CPU na hora. |
| `idle_policy` | `str` | `'idle'` | t2471/D-02 (F-184): TTL do sidecar quente por POLITICA. `idle` = t2441 (derruba # depois de `idle_s` sem pedido). `window` = mantem quente ate' a janela `gpu-run` # pedir a unidade (e' a janela que precisa da VRAM, nao a ociosidade), com `idle_max_s` # como teto absoluto de seguranca. Em ambos os casos o `fence` (troca de setup, stop) # continua derrubando o sidecar na hora. |
| `idle_max_s` | `float` | `1800` | — |
| `name` | `str` | `''` | t2474: nome da perna na cadeia (`X-Pool-STT-Backend` e `/stats.stt.chain`). Vazio = # o nome do servico. A perna primaria precisa continuar respondendo `whisper-turbo` # enquanto houver cliente lendo o header. |
| `probe_url` | `str` | `''` | t2474: PORTAO DA PLACA da perna (default desligado = comportamento da t2437..t2471). # A MI50 do mi50-host divide os 16 GiB com o 35B do rx-host: a perna so' sobe se a ponte # read-only publicar `vram_free_mib >= min_free_mib` e `junction_c < max_junction_c` # (e o vigia de juncao sem alerta). Leitura ausente/ilegivel = `gate_unknown` # (fail-closed): a cadeia responde pela proxima perna / CPU. |
| `min_free_mib` | `int` | `0` | — |
| `min_free_inflight_mib` | `int` | `0` | t2474: piso de VRAM livre EM VOO (com o sidecar quente). E' outro numero: o piso de #: subida vale ANTES de carregar o modelo (~2 GiB de delta, t2467/t2474); em voo o que #: precisa sobrar e' a reserva do VIZINHO (o 35B). 0 = sem piso em voo. |
| `max_junction_c` | `float` | `0` | — |
| `warm_min_free_mib` | `int` | `0` | t2480/F-219: ALERTA de VRAM do COMPANHEIRO com este sidecar quente (MiB; 0 = off). #: E' o mesmo numero da unit do sidecar (`WHISPER_MIN_FREE_MIB=4096` no rtx3090-host): com o #: sidecar quente ja' consumindo ~2 GiB, abaixo disso o proximo `start` falharia e o 27B #: pode estar a caminho do OOM. So' observa (`pool_stt_leg_warm_vram_low` + warning): nao #: derruba nada — quem derruba o sidecar em voo e' o `min_free_inflight_mib`. |
| `adopt_warm` | `bool` | `false` | t2474: adota um sidecar de TERCEIRO que ja' responde `/health` (staging/medicao ou #: unit gerida fora do pool): nao sobe/derruba, so' usa (com o veto de juncao e o piso #: em voo). `false` (default) = o pool e' o dono do sidecar e reconcilia parando antes. |

### `SttCfg`

Caminho no YAML: `settings.stt`

| Chave | Tipo | Default | Papel (comentário do schema) |
|---|---|---|---|
| `cpu_url` | `str` | `''` | — |
| `cpu_timeout_s` | `float` | `260` | — |
| `ffmpeg_path` | `str` | `''` | optional WAV normalization for compressed uploads |
| `upload_timeout_s` | `float` | `30` | — |
| `max_file_bytes` | `int` | `25 * 1024 ** 2` | — |
| `max_requests` | `int` | `4` | — |
| `on_demand` | [`SttOnDemandCfg`](#sttondemandcfg) | `SttOnDemandCfg()` | — |
| `backup` | `list[SttOnDemandCfg]` | `[]` | t2474: cadeia de pernas de GPU tentadas DEPOIS de `on_demand`, na ordem declarada # (ex.: `whisper-turbo-mi50` na MI50 do mi50-host). A proxima perna so' e' tentada quando # a anterior recusa/esta' indisponivel; o CPU (`cpu_url`) e' o piso e o hedge (t2447) # dispara a perna da CPU quando TODAS as pernas de GPU recusam. |
| `one_engine` | `bool` | `true` | t2474: regra do dono (29/11) — nunca 3090 e MI50 com o whisper ligado ao mesmo # tempo. `true` (default) faz a perna que vai subir derrubar as outras (`stop`) e # recusar (`exclusive`) se alguma estiver com pedido em voo. `false` so' para medicao # de duas pernas simultaneas. |

### `Settings`

Caminho no YAML: `settings`

| Chave | Tipo | Default | Papel (comentário do schema) |
|---|---|---|---|
| `stt` | [`SttCfg`](#sttcfg) | `SttCfg()` | — |
| `kv_tiers_enabled` | `bool` | `false` | — |
| `kv_tiers_hot` | `str` | `'/kvslots/handoff/tiers'` | — |
| `kv_tiers_cold` | `str` | `'/kvslots-cold'` | — |
| `kv_tiers_hot_bytes` | `int` | `8 * 1024 ** 3` | — |
| `kv_tiers_cold_bytes` | `int` | `256 * 1024 ** 3` | — |
| `kv_tiers_margin_bytes` | `int` | `256 * 1024 ** 2` | — |
| `kv_tiers_low_water_bytes` | `int` | `6 * 1024 ** 3` | — |
| `kv_tiers_save_bytes` | `int` | `4 * 1024 ** 3` | — |
| `kv_tiers_require_mounts` | `bool` | `true` | — |
| `kv_tiers_migrate_policy` | `bool` | `false` | — |
| `kv_tiers_retry_s` | `float` | `120` | t1754: intervalo de nova tentativa de ativacao do D2 (backend que voltou) |
| `kv_tiers_handshake_timeout_s` | `float` | `15` | t1754: prazo do handshake D2 por backend (estourar = fora do D2) |
| `kv_tiers_inflight_accounting` | `bool` | `false` | t1780/P1: 'copia em voo' entra na demanda (nunca no veredito duro). Default OFF. |
| `kv_tiers_prefix_protect` | `bool` | `false` | t1780/P3: primeiro passo da demotion poupa o prefixo quente. Default OFF. |
| `kv_tiers_prefix_spare_age_s` | `int` | `3600` | — |
| `kv_tiers_phase_log` | `bool` | `true` | t1780/P5: instrumentacao de fases (log estruturado + /stats). Nao muda comportamento. |
| `kv_tiers_phase_samples` | `int` | `400` | — |
| `kv_tiers_stat_verify` | `bool` | `false` | t1782: caminho quente do restore checa tamanho/inode/mtime contra o snapshot # imutavel e manda o sha256 completo para auditoria assincrona, fora do flock. # Default OFF: o hash completo continua no caminho quente, como antes. |
| `kv_tiers_demote_outside_lock` | `bool` | `false` | t1782: copia+fsync da demotion fora do flock global (commit atomico no ledger). # Default OFF: a demotion mantem o lock global durante a copia, como antes. |
| `kv_tiers_audit_queue` | `int` | `64` | Tamanho da fila da auditoria assincrona (melhor-esforco; nunca bloqueia restore). |
| `kv_tiers_audit_retry_s` | `float` | `30` | t1784: a fila de auditoria ganhou retry com backoff e varredura periodica # (divida da t1782: job descartado/erro ficava so com a prova de identidade). |
| `kv_tiers_audit_sweep_s` | `float` | `3600` | — |
| `kv_tiers_prefetch` | `bool` | `false` | t1784/P2: pre-busca do trio (page cache/tmpfs) enquanto a requisicao espera. # Default OFF. 'pagecache' le o trio e aquece as paginas; 'tmpfs' materializa # tambem uma copia residente em tmpfs (verificavel) para o mesmo job. |
| `kv_tiers_prefetch_mode` | `str` | `'pagecache'` | — |
| `kv_tiers_prefetch_wait_s` | `float` | `0` | 0 = nao bloqueia o restore (so aquece) |
| `kv_tiers_prefetch_chunk_bytes` | `int` | `4 * 1024 ** 2` | — |
| `kv_tiers_prefetch_max_bytes` | `int` | `4 * 1024 ** 3` | — |
| `kv_tiers_prefetch_queue` | `int` | `8` | — |
| `kv_tiers_prefetch_tmpfs` | `str` | `''` | vazio = raiz quente do tier |
| `kv_tiers_handoff` | `bool` | `false` | t1784/P2(a): o handoff de texto do 27B passa a usar o TIER tambem no restore # (pin+verify+commit), em vez do caminho flat legado. Exige os DOIS backends # (origem e destino) com o contrato snapshot_namespace_v1. Default OFF. |
| `hot_ttl_s` | `int` | `7200` | — |
| `cold_ttl_s` | `int` | `172800` | — |
| `nontext_enabled` | `bool` | `false` | — |
| `affinity_max_wait_s` | `float` | `30` | afinidade so se a espera estimada couber |
| `spill_after_s` | `float` | `60` | espera estimada acima disto -> overflow |
| `queue_timeout_s` | `float` | `120` | espera real maxima por slot |
| `long_prompt_tokens` | `int` | `3000` | prompt frio acima disto -> maior prefill_tps |
| `chars_per_token` | `float` | `3.5` | — |
| `image_tokens` | `int` | `1000` | — |
| `default_max_tokens` | `int` | `512` | — |
| `default_service_s` | `float` | `10` | tempo medio inicial por requisicao |
| `ema_alpha` | `float` | `0.2` | — |
| `health_interval_s` | `float` | `10` | — |
| `health_timeout_s` | `float` | `5` | — |
| `start_timeout_s` | `float` | `120` | t2471/F-199: prazo TOTAL do `App._start` (modes.sync/units.sync/probe.detect/ #: swap35.reconcile/testjobs.start/...). Um `await` pendurado no boot acontece ANTES do #: bind do aiohttp: o pool fica sem porta e sem log util. Estourar o prazo aborta as #: etapas restantes, deixa o `_started` em `False` (fail-closed: os pedidos recebem 503 #: `starting`) e publica a etapa em voo no `/stats.startup` + no log. 0 desliga. |
| `health_failures` | `int` | `2` | amostras seguidas sem saude para marcar down (= `absent_after` da t2413) |
| `health_absent_hold_s` | `float` | `DEFAULT_BRIDGE_ABSENT_HOLD_S` | t2416/F-088: teto de tempo da **ultima amostra boa** no caminho direto de saude (o #: `Pool.mark_failure`/`App.check_all`, usado quando nao ha ponte). Mesma semantica/valor #: do `absent_after`/`absent_hold_s` do coletor da ponte (t2413/F-086): `held` exige #: `fails < health_failures` **e** ultima boa dentro de `health_absent_hold_s`. `0` desliga #: a histerese (fail-closed na 1a amostra, como antes da t2413 do lado da ponte). |
| `connect_timeout_s` | `float` | `5` | — |
| `max_attempts` | `int` | `3` | — |
| `affinity_capacity` | `int` | `50000` | — |
| `probe_enabled` | `bool` | `true` | SlotProbe exp24 (sem exp24 cai no espelho local) |
| `probe_slots_timeout_s` | `float` | `0.8` | /slots passa pela fila do servidor: timeout baixo |
| `probe_slots_ttl_s` | `float` | `1.5` | Cache do `/slots` do `ServerSlotProbe` — e, desde a t2511, tambem do piso de park do #: cofre (`virtual_slots.min_park_tokens`): num lote de despejos a mesma leitura decide #: sobre N vitimas, entao N despejos custam 1 RTT em vez de N. `0` desliga o cache. |
| `probe_tokenize_timeout_s` | `float` | `3` | — |
| `probe_cache_size` | `int` | `256` | LRU de tokenizacao por hash do corpo |
| `probe_recheck_s` | `float` | `300` | reteste de backend marcado sem exp24 |
| `low_priority_header` | `str` | `'x-pool-priority'` | valor "low" -> faixa de baixa prioridade |
| `low_idle_s` | `float` | `15` | sem pedido de PRIMEIRO PLANO ha pelo menos isto para aceitar um pedido low |
| `low_max_inflight` | `int` | `1` | pedidos low simultaneos por backend (limitado a np); low seguido de low nao espera |
| `low_sticky_tokens` | `int` | `8192` | dono do cache com pelo menos isto reaproveitavel: esperar por ele |
| `low_sticky_wait_s` | `float` | `30` | ... ate isto; depois a migracao de KV (sessao) cobre a troca de backend |
| `low_session` | `bool` | `false` | KV de sessao dos workers low persiste entre turnos (sessions.py) |
| `low_session_min_tokens` | `int` | `8192` | so salva/restaura estados com pelo menos isto |
| `low_session_max_bytes` | `int` | `6 * 1024 ** 3` | teto do uso REAL dos sess-* (inclui .ckpt) no tmpfs; despejo LRU |
| `low_session_ttl_s` | `int` | `7200` | expiracao por idade dos sess-* (segundos); <=0 desliga |
| `state_layout_legacy_refuse` | `bool` | `true` | t2405/F-055: blob de sessao SEM identificador de layout (`state_layout`) contra um engine que # publica identificador. `True` (default) recusa antes de tentar: a procedencia do blob nao pode # ser provada e a restore condenada so custa um cold prefill com erro no log. `False` deixa # tentar uma vez (janela de rollout, engine como rede de seguranca). |
| `low_session_save_every_tokens` | `int` | `0` | >0: so salva quando o arquivo da sessao esta >= N tokens atras; o slot |
| `low_handoff` | `bool` | `false` | faixa low: prefill do que falta na origem do handoff (3090), decode no destino |
| `low_handoff_min_tokens` | `int` | `8192` | — |
| `low_handoff_est_factor` | `float` | `1` | estimativa sem tokenizar sai 30-40% abaixo do real em contexto de agente |
| `low_handoff_wait_s` | `float` | `0` | espera a origem ociosa (turnos low na 3090 duram segundos; prefill frio nas MI50, minutos) # tokens a prefillar no destino (estimativa - estado restauravel) para valer |
| `low_session_min_free_bytes` | `int` | `2 * 1024 ** 3` | folga minima no tmpfs antes de salvar (LEGADO: ver min_free_bytes) |
| `min_free_bytes` | `int` | `0` | t2509 #7 (sugestao #7 da t2501): a folga do tmpfs em UM lugar. `0` = nao declarada: #: o valor sai de `units.scheduler.vault.min_free_bytes` (quando difere do default) ou #: de `low_session_min_free_bytes` (nome legado) e, sem nenhum dos dois, do default de #: 2 GiB — a resolucao mora em `kv/snapshot.py::min_free_bytes` e aparece no #: `/stats.scheduler.vault.floor` com a chave que decidiu (`source`). Vale para todo #: escritor de snapshot (cofre e sessoes da faixa low): antes eram dois numeros com o #: mesmo significado e a divergencia encheu o tmpfs na t2154. |
| `low_session_save_from` | `list[str]` | `[]` | backends cujo save e seguro (MI50 split tensor: assert t43) |
| `low_wait_s` | `float` | `1800` | espera maxima de um pedido low por um vao (inclui janelas de GPU) |
| `low_poll_s` | `float` | `2` | — |
| `dirty_wait_s` | `float` | `120` | t1856: backpressure de KV sujo. Em vez de 503 imediato ("dirty snapshot unavailable; resident KV # preserved"), o pedido espera o writer/save terminar e o slot exclusivo sair, ate `dirty_wait_s`. # 0 = comportamento antigo (503 imediato). Vale para: `no exclusively owned low slot`, save em # andamento (postsave/writer pos-resposta) e writer pendente/fence de slot sujo. |
| `dirty_poll_s` | `float` | `0.5` | intervalo de re-checagem da espera acima |
| `fence_epoch_exit` | `bool` | `true` | t1856: saida do fence quando a engine/epoch provou reinicio (o KV residente ja foi perdido). # Registra a perda (WARNING com sid/slot/tokens), preserva snapshot anterior em disco e devolve o # backend ao roteamento. false = fence ate reconciliacao explicita (comportamento t1628 puro). |
| `schema_normalize` | `bool` | `true` | t1526: reparo dos JSON Schemas de tools/response_format antes do forward (caminho unico). # `schema_normalize: false` desliga tudo (rollback de 1 linha, sem trocar codigo). |
| `schema_minmax_cap` | `int` | `1000` | teto medido: maxItems 1000 ok, 2000 = 400 do conversor |
| `model_body_defaults` | `dict[str, dict[str, object]]` | `{}` | t2423/F-095: defaults de CORPO por modelo da fachada (`alias -> {campo: valor}`), #: injetados no `chat()` com `setdefault` — **o cliente sempre vence**, a mesma #: semantica do `extra_body` do render do :4000 (t1524). Uso vigente: #: `inkling-2-mini-doc: {"speculative.n_max": 1}` — o MESMO engine do `inkling-2-mini` #: (sem segunda engine, preset intacto) com profundidade de draft 1, que a t2399 mediu #: como o otimo de documento longo (+9,7% sobre sem draft contra -14,7% do n=4). |
| `client_key_env` | `str` | `''` | variavel com a chave exigida dos clientes (vazio = sem auth) |
| `nontext_routes` | `dict[str, dict[str, str]]` | `{}` | — |
| `nontext_wait_s` | `float` | `600` | — |
| `nontext_max_queue` | `int` | `32` | — |
| `contention_handoff` | `bool` | `false` | opt-in; runtime kill switch is a local file |
| `contention_disable_file` | `str` | `state_path('contention.disabled')` | F4: kill switch do handoff quente no diretorio de estado (respeita POOL_PROXY_STATE_DIR) |
| `contention_slot_sticky` | `bool` | `true` | t1843: turno seguinte herda o slot da conversa (nao o LRU) |
| `handoff_enabled` | `bool` | `false` | — |
| `handoff_source` | `str` | `''` | — |
| `handoff_target` | `str` | `''` | — |
| `handoff_models` | `list[str]` | `[]` | — |
| `handoff_min_tokens` | `int` | `8192` | — |
| `handoff_timeout_s` | `float` | `180` | — |
| `handoff_prefill_margin` | `float` | `1.6` | orcamento do prefill da origem = tokens/prefill_tps * isto + folga; |
| `handoff_stage_overhead_s` | `float` | `60` | folga no mesmo orcamento para template/lease/transfer/restore |
| `handoff_quiesce_s` | `float` | `5` | apos falha: espera o slot da origem sair de is_processing (reuso LCP do caminho normal) |
| `handoff_transport` | `str` | `'shared'` | shared ou copy (diretorios montados no proxy) |
| `handoff_source_dir` | `str` | `''` | — |
| `handoff_target_dir` | `str` | `''` | — |
| `handoff_switch_overlap` | `bool` | `true` | destino router: troca/carga do modelo durante o prefill da origem |
| `handoff_35b` | [`Handoff35`](#handoff35) | `Handoff35()` | — |
| `testjobs` | [`TestJobsCfg`](#testjobscfg) | `TestJobsCfg()` | — |
| `units` | [`UnitsCfg`](#unitscfg) | `UnitsCfg()` | t2098/R7: router de unidade do arranjo 3090 + RX + 1 MI50. Inerte sem `enabled`. |

<!-- END GERADO -->
