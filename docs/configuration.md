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
from `pool_proxy/config/schema.py` by `tools/gen_config_docs.py`. Each field has a semantic
explanation from its schema comment, or a contextual fallback from its dataclass purpose; the
AST-based `tests/test_config_doc.py` rejects empty/name-only descriptions as well as missing keys.
Change the schema, run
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

`config.example.yaml` is a minimal valid example: two direct engines, a few routing settings
and one commented router backend. Optional blocks (`units`, `scheduler`, `vault`, `stt`,
`embed`, `media`, `testjobs`) are not shown there; see the sections below for each of them.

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

### Compatibilidade opt-in com engine Strata (por backend)

Um backend hibrido (Strata) convive com backends llama.cpp. Cada opcao abaixo e' por backend e
nasce desligada: com todas no default o comportamento e' identico ao de antes, e cada recusa e'
explicita (sem fallback silencioso).

| Key | Default | Meaning |
|---|---|---|
| `strata_dialect` | `false` | `engine.strata_dialect`: quando `/apply-template` responde 404, o probe e a contagem do handoff usam `POST /tokenize` nativo com `messages` (`count`/`tokens`). |
| `health_readiness_path` | `""` | `health.readiness_path`: le readiness de outro caminho (ex.: `/pool/readiness`) e classifica o 200 por `loaded`/`stage`; vazio mantem `/health`. |
| `health_loaded_field` | `""` | `health.loaded_field`: campo booleano do 200 de `/health`; `false` vira `loading` em vez de `ok`. Ocioso (`loaded:false`) mantem o backend saudavel/roteavel e nao expira; vazio desliga. |
| `slotops_strata_compat` | `false` | `slotops.strata_compat`: `condemned` vira terminal fracassado (nunca sucesso), `400/501 kind=unsupported` (inclusive capability 501) vira `no_slot_save` e `erase` recusado (400/501) vira `erase_unsupported` (log + `pool_erase_unsupported_total`, sem contar apagado; marca privada e slot seguem reusaveis, sem fence); envelope estrito segue igual. |
| `prefill_completion_path` | `"/completion"` | `prefill.completion_path`: `/v1/completions` manda `max_tokens: 0` (e `prompt`/`cache_prompt`) no prefill do handoff/swap35; default mantem o corpo llama. |
| `state_contract_require_published` | `false` | `state_contract.require_published`: exige `state_contract` em `/props` e `/slot-operations`; ausente/parcial recusa handoff/vault em vez de cair em LEGACY (Strata). |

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

### F-965 — política de pressão e retenção do Qwen4

`settings.qwen4_pressure_balance` (default `false`) ativa a política específica de escolha para o produto `qwen4`; não muda o roteamento dos demais produtos. A implementação `scheduler/pressure.py` estima `service_s = prompt_tokens/prefill_tps + decode_tokens/decode_tps` por backend e pressão (`service_s × (slots ocupados + fila) / slots totais`). Sem histórico de sessão, um candidato que exigiria estacionar KV pode receber o custo estimado de save+restore; se ambos exigem park, esse custo entra na comparação. `service_s` é um escore comparativo, **não** uma previsão garantida de ETA.

A política preserva a afinidade quando o KV residente paga a espera estimada, com margem `qwen4_affinity_hysteresis_s`; a retenção de KV residente pode prevalecer sobre afinidade expirada/TTL enquanto o slot segue admissível. Quando turnos de mesma prioridade disputam os últimos slots físicos, `qwen4_pressure_balance` também permite priorizar cache residente ou hint de snapshot/cofre; a espera fria acima de `batch_max_wait_boost_s` impede ultrapassagem indefinida. O hint não autoriza reutilização por si só: dispatch valida identidade, layout/versão e cache real. `virtual_slots.min_park_tokens` controla descarte de KV curto.

`settings.units.scheduler.virtual_slots` permite mais sessões lógicas que slots físicos por meio de estacionar/restaurar KV. No caminho v4, snapshots compatíveis ficam no cofre e são restaurados sob demanda; limites, backends/produtos, tamanho mínimo, throughput e falha fechada são controlados pelos campos na tabela abaixo. Para o arranjo Qwen4 S-Q4, a configuração versionada em `deploy/config-t2318-combined.yaml` restringe a política aos backends `backend-d` e `backend-cd` e ao produto `qwen4`. A flag geral mantém default desligado: habilitação em produção depende da configuração/deploy vigente.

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
| `client_key_env` | `""` | Name of the env var holding the bearer key clients must present. Empty = no client auth on most routes; `/pool/media/*` refuses with `403` instead (F-1139). |
| `nontext_enabled` | `false` | Enable `/v1/embeddings` and `/v1/ocr` proxying. |
| `nontext_routes` | `{}` | Route → upstream configuration for non-text products. |
| `nontext_wait_s`, `nontext_max_queue` | `600`, `32` | Wait and queue bounds for non-text work. |
| `contention_handoff` | `false` | Enable the hot/contention handoff (keeps a conversation on its slot). |
| `contention_disable_file` | `<state>/contention.disabled` | File kill switch for it; its presence disables the feature. |
| `contention_slot_sticky` | `true` | Next turn inherits the conversation's slot instead of the LRU slot. |

With `settings.media.enabled: true`, set `client_key_env` to a real environment variable:
all five `/pool/media/*` routes use the client key and fail closed with
`403` with an explicit JSON error while it is empty. The other `/pool/*` routes keep
their own handler keys, and `/pool/plan` keeps the client key. See the
[authentication-by-route table](../SECURITY.md#authentication-by-route).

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

## `settings.embed`

T2654: the embedding product (`POST /v1/embeddings`) with the embedder loaded **on demand**
(BGE-M3 on the 3090, unit `bge-m3-embed-nvidia`), like the STT sidecar. Dormant unless
`on_demand.enabled` is set: with the block off, `/v1/embeddings` is exactly the old `nontext`
proxy.

| Key | Default | Meaning |
|---|---|---|
| `models` | `["bge-m3"]` | Model names this product answers (by request body, not by path). A name also declared in `nontext_routes` is refused at boot — one route, one owner. |
| `dimension` | `1024` | Vector length checked on every response; a mismatch is `502` (`0` = do not check). The OpenViking index dimension is create-only, so a swapped embedder must fail loudly. |
| `timeout_s` | `60` | Client deadline (the LiteLLM alias uses the same number). Must cover `wait_s + on_demand.inference_s`. |
| `max_requests` | `4` | Concurrent requests before `429`. |

`settings.embed.on_demand`:

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | The pool owns the unit. Requires `client_key_env`, `units`+`scheduler`+`actuator`, the unit in `gpu_queue_sources` and the testjob credential — the same infrastructure as the STT sidecar. |
| `name` | `bge-m3` | Product name in the `X-Pool-Embed-Backend` header and `/stats.embed`. |
| `url`, `host`, `unit`, `service` | `""`, `""`, `u-3090`, `bge-m3-embed-nvidia` | Endpoint and identity of the sidecar. The service must be a unit of its own (never an engine: the actuator would stop the 27B). |
| `companion` | `backend-au` | Pool backend that shares the board; with it in flight the request waits/refuses (`busy`). |
| `setups` | `["S-MIX"]` | Setups in which the embedder may run. |
| `ready_s`, `inference_s`, `idle_s` | `20`, `15`, `300` | Startup wait (GGUF load), per-request upstream timeout, and idle unload. |
| `wait_s` | `20` | Short queue while the unit **loads** (`0` = do not wait). Requests arriving during a load share a single `start`. |
| `wait_window_s`, `wait_busy_s` | `0`, unset | Per-reason budget. `0` on `window` = `503 + Retry-After` immediately (a `gpu-run` window has arbitrary length); `null` inherits `wait_s`. |
| `max_queue` | `8` | Depth of the loading queue (`503` above it). |
| `retry_after_s` | `10` | Base `Retry-After` for refusals; the queue ticket ETA may raise it. |
| `idle_policy`, `idle_max_s` | `idle`, `1800` | Unload on idleness, or keep warm until a window needs the board (absolute cap). |
| `adopt_warm` | `false` | Use an embedder this pool does not own (staging/measurement). |
| `probe_url`, `min_free_mib`, `min_free_inflight_mib`, `max_junction_c` | `""`, `0`, `0`, `0` | Board gate before loading and while warm (unknown telemetry = fail-closed). |
| `warm_min_free_mib` | `0` | Alert floor for the companion's free VRAM while the embedder is warm (`pool_embed_warm_vram_low`; observation only). |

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
| `products` | `{}` | `product → {ctx_min, prefer[units], models[], fallback_products[]}`. `models` are the public aliases of that product; `fallback_products` (t2523/F-421) may serve a call whose product is not in the active setup — one hop, before the 503 `setup_unavailable`, never a setup switch. |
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
          # t2487 — cost charged from whoever asks to come BACK (F-239: default AUTO)
          back_demand_persist_s: -1  # AUTO: hold:false -> 2*min_dwell_s; hold:true -> 0
          back_min_idle_s: -1        # AUTO: hold:false -> min_dwell_s; hold:true -> 0
          min_switch_interval_s: -1  # AUTO: hold:false -> retry_after_s; hold:true -> 0
          flap_window_s: 900         # > flap_max_switches switches in this window = flapping
          flap_max_switches: 2
          flap_cooldown_s: 0         # flapping blocks ENTRY into `setup` for this long
```

`back_demand_persist_s` is the age of the oldest queued request of the *back* product (the
`hold` keeps it queued up to `wait_s`), not "since the cycle first looked": a single turn
that the client abandons does not pay a switch. `flap_cooldown_s` makes the production setup
(`back_setup`) win while the detector is armed; the on-demand client keeps getting the
`503 + Retry-After` that `hold: false` already declares, now carrying the remaining cooldown.

**F-239/t2514 — the three hysteresis keys default to `AUTO` (`-1`).** A `hold: false`
profile is the one that does *not* keep the client queued: it answers `503 + Retry-After`
and switches in the background. Returning in `min_dwell_s` for any request of the back
product is exactly the 29/11 incident (4 switches in 9 min, 74–118 s each, t2487): the cost
of the switch does not fit the deadline the profile itself promises. So, for `hold: false`:
`back_demand_persist_s = 2 * min_dwell_s`, `back_min_idle_s = min_dwell_s` and
`min_switch_interval_s = retry_after_s`. `hold: true` profiles resolve to `0` (nothing
changes for the `flashnext` that already existed), and **any written value wins, including
`0`** (the explicit rollback to the pre-t2487 behaviour).

### `settings.units.load_switch`

```yaml
settings:
  units:
    load_switch:
      enabled: true
      mode: shadow          # shadow (default) = decide, log, count; active = switch
      product: "27b"        # the product that is out of CAPACITY
      setup: S-AG           # overload setup (gives the product a second board)
      back_setup: S-MIX     # setup to come back to (empty = units.default_mode)
      window_s: 300         # sliding window of the signal
      sample_s: 5           # one sample every 5 s
      min_samples: 20       # a freshly opened window is not evidence
      busy_ratio: 0.85      # mean slot occupancy of the product in the window
      queue_wait_s: 20      # oldest queued request of the product...
      queue_depth: 1        # ...with at least this many waiting
      evictions: 5          # LRU evictions of the product's KV inside the window (t2823:
                            # the slot-reuse eviction counts too, so the threshold rose)
      confirm_s: 180        # overload must hold this long without a false sample
      lost_idle_s: 120      # the product the target setup DROPS must be idle this long
      cooldown_s: 900       # floor between two switches of this block, both directions
      min_dwell_s: 300      # minimum time in `setup` before returning
      return_calm_s: 300    # not-overloaded this long = calm
      return_queue_idle_s: 30
      return_demand_s: 30   # 503s of the dropped product older than this...
      return_demand_hits: 2 # ...and at least this many, ask for the return
      max_hold_s: 1800      # ceiling in the overload setup, even under load (0 = off)
      floor_ctx: 0          # ctx/slot floor for the dropped product (0 = no floor)
      floor_np: 0           # np floor for the dropped product (0 = no floor)
```

The second automatic switch axis (ADR 7, F-416): `on_demand` answers "a product nobody has is
being asked for", this block answers "the product that is here is out of slots". Both setups
must serve `product` (the switch changes *capacity*, not availability), the target must drop
at least one product of the back setup (that is the gain), and the two blocks cannot own the
same target setup. While the park is in `setup`, requests for a dropped product answer
`503 + Retry-After` (`setup_unavailable`) and those refusals are what `return_demand_*`
listens to. `floor_ctx`/`floor_np` refuse any pair that leaves the dropped product below the
authorised floor — writing `380000` against today's `S-MIX` (262 144 tokens/slot) refuses
every switch, visibly, in `blocked_by`. A manual `POST /pool/setup` (pinned) silences the
policy, and so does an active `gpu-run` window over a board of the target setup.

### `settings.units.traffic`

```yaml
settings:
  units:
    scheduler:
      policy: traffic      # mode (default) = on_demand + load_switch; traffic = this block
    traffic:
      mode: shadow          # shadow (default) = decide, log, count; active = switch
      rest_setup: S-MIX     # profile for ZERO traffic (empty = stay where you are)
      window_s: 300         # sliding window of the demand signal
      sample_s: 5           # one sample every 5 s
      min_samples: 12       # a freshly opened window is not evidence
      active_min_share: 0.1 # 1 request in 10 already counts as demand
      share_min: 0.9        # above this one product DOMINATES and the rest is noise
      solo_min_requests: 1
      unserved_min: 1       # 503 `setup_unavailable` of the product counts as demand
      settle_s: 120         # the target mix must hold this long before switching
      cooldown_s: 900       # floor between two switches, both directions (3 x 92.5 s)
      min_dwell_s: 300
      max_hold_s: 1800      # past this, `settle_s` is no longer required
      live_grace_s: 600     # a live session of a product the target DROPS blocks the swap
      flap_max_swaps: 4
      flap_window_s: 3600
      flap_cooldown_s: 1800
      profiles:
        - {setup: S-Q4,  products: [qwen4]}         # solo: qwen4 takes both ends
        - {setup: S-AG,  products: ["27b"]}         # solo: two 27B replicas
        - {setup: S-MIX, products: ["35b"]}         # solo: the pair serves the 35B
        - {setup: S-MIX, products: ["27b", "35b"]}  # shared
        - {setup: S-INK-35, products: [inkling, "35b"]}
```

The owner's decision (09/12): **there is no "default" model and no "default" setup**. The
proxy exists to alternate profiles according to the traffic mix — one product alone takes as
much of the bench as it can get, two or more take a shared preset, and zero traffic goes to
the declared resting profile. `profiles[]` *is* that matrix, and it is the only place a
target setup is declared: `products` is the intent, and validation refuses a profile whose
series is not served by its setup. A mix with no profile never switches (`conflict:<a+b>` in
`/stats.scheduler.traffic.blocked_by`) — the policy does not invent targets.

`units.scheduler.policy: traffic` turns this block on. In `mode: active` it is the **single
owner** of automatic setup switches: `on_demand`/`load_switch` enabled at the same time is
refused, exactly like the existing "two owners of the same switch" rule between those two.
In `mode: shadow` the policy decides, publishes (`/stats.scheduler.traffic`,
`pool_traffic_*`) and touches nothing — and it **runs alongside** `on_demand`/`load_switch`,
which stay the real owners: switching to shadow no longer forces the park to give up the
automatic switches it already has (t2942). While in shadow every switch the owner performs is
compared with what the policy wanted, by origin: `pool_traffic_shadow_agreement_total`
`{origin,result}` and `/stats.scheduler.traffic.agreement` report `agree` (same setup),
`disagree` (another setup) and `no_decision` (the policy had no opinion yet) — that is the
number that decides whether it is safe to make it the owner. Cost guards are measured, not
guessed: `cooldown_s` defaults to 3× the worst
measured cycle (92.5 s, t2932 §7), `min_dwell_s` covers a 250k prefill on the short end
(t2934 §1), and the flap trio is the 29/11 guard. A live session of a product the target
would lose blocks the switch (`live_session:<product>`) and so does a session that does not
fit the destination slot (`session_too_big:<product>:<tokens>`); a manual `POST /pool/setup`
(pinned) silences the policy. Full design, matrix and staged activation plan:
[politica-trafego.md](politica-trafego.md).

### `settings.units.scheduler`

Board state, health bridges, GPU windows, vault and virtual slots.

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | The global scheduler (queue + leases + migration). |
| `policy` | `mode` | Owner of automatic setup switching: `mode` = `on_demand` + `load_switch`; `traffic` = `units.traffic` (no `default_mode` as a product concept). `traffic` + `units.traffic.mode: shadow` observes alongside those two; `traffic` + `mode: active` refuses them (single owner). |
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

**Dono único do diretório (F-238/F-399/F-422).** O cofre e o `cold.dir` têm **um dono vivo
por vez**: o boot trava um arquivo de SO (`.pool-owner.lock`, dotfile) **dentro** de cada
diretório e a segunda instância sai com `rc 3`. O arquivo mora dentro (e não no diretório
pai) porque em produção o pai (`/kvslots`, `root:root 755`) está fora dos `ReadWritePaths`
da unit — era lá que o lock não abria (deploy e5c0c99) e o guard ficava inativo. Ele **não**
é snapshot: poda de órfãos, contagem de bytes, índice durável e reconciliação do frio o
ignoram (namespace do cofre é `unit-*`; `/stats.scheduler.vault.guard` diz `ativo`/`inativo`
com o motivo). Detalhe operacional em `docs/operations.md`.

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
disso a única leitura era `grep` no journal do 27B/35B. Desde o F-415 (t2623) esse motivo também
entra na série agregada do KV perdido, `pool_kv_lost_total{reason}` (com `host_cap`/`park_failed`
e o resto da taxonomia de recusas), que é o que o alerta horário do `tools/pp_alert.py` lê.

**Piso de park pelos tokens reais (t2509 #2).** `virtual_slots.min_park_tokens` compara agora o
KV **medido** do slot (`/slots`: `n_prompt_tokens`/`n_cached_tokens` ou `kv_capacity`), não o
estimado do pedido (`est_prompt_tokens + max_tokens`). Um one-shot do Hermes tem estimado acima do
piso e KV real de ~560 tokens: antes ele estacionava, agora é descartado. Sem leitura confiável de
`/slots` (backend sob fence, tarefa em voo, slot fora da lista, nenhum contador) vale o registro do
cofre — a regra nunca descarta por dúvida — e o log diz a origem do número (`task`,
`kv_capacity` ou `registro`).

**Slot que a engine já esvaziou (t2520).** `kv_capacity.used_cells: 0` é **dado**: a engine está
afirmando que o slot não tem KV (evicção do `--cache-ram`, restore que não restaurou, restart sem
troca de epoch). Antes isso era tratado como "sem leitura" e o despejo tentava salvar o slot
vazio: journal `sem_tokens (kv_vazio: …)` a cada troca de slot do 27B e, no caminho do despejo,
`park_failed` → 503 num pedido que só precisava seguir frio. Agora o slot é liberado sem save
(`pool_scheduler_virtual_evictions_total{result="discarded",reason="empty"}`,
`/stats.scheduler.virtual_slots.stats.discarded_empty`) e o `/slots` conhecido-vazio **não** entra
mais no fallback do registro. A leitura só acontece com `min_park_tokens > 0`; com `0` (rollback)
o caminho é o anterior (sem `/slots` no despejo).

**A vítima é a mais barata, não só a mais velha (t2520).** Com todos os slots ocupados, a ordem é
custo de despejo e depois LRU: slot vazio → one-shot abaixo do piso (descartável) → menor
snapshot medido → save a estimar. Sem isso, um one-shot curto que chegava despejava a sessão
longa mais antiga (~280 MB no 27B, ~1 GiB no 35B) mesmo com uma vítima descartável na mesma placa.
Medido na bancada (`tests/test_t2520_pool_contention.py`): 1 save de ~570 MB → 0 saves, sessão
longa mantida no slot.

`settings.units.scheduler.virtual_slots`:

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Sessions above `np` (park/restore). |
| `host_cap_bytes` | `0` | Byte cap for the parked set (`0` = inherit the vault cap). |
| `max_park_bytes` | `3.5 GiB` | Largest single snapshot the policy will park. |
| `min_park_tokens` | `4096` | Vítima abaixo disso **não** é estacionada: o slot é liberado sem save (one-shots do Hermes: ~560 tokens → ~200 MB de arquivo cada por causa do overhead fixo de 188,5 MiB do 35B). Desde a t2509 #2 o número comparado é o KV **real** do slot (lido do `/slots`), não o estimado do pedido; sem leitura confiável vale o registro do cofre. `0` desliga; tokens desconhecidos (0) não são descartados. Desde a t2520 o `kv_vazio` (engine afirmando slot vazio) também libera sem save. |
| `restore_mbps` / `save_mbps` | `950` / `1030` | Measured throughput used for admission decisions. |
| `profile` | `""` | Speed profile (`amd_pair`, `3090`, `backend-e`, `cross`); empty = `amd_pair`. |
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
| Embedder on demand | `embed.on_demand.enabled: false` (back to the `nontext` proxy) |
| Counter persistence | `POOL_COUNTERS=0` |

---

<!-- BEGIN GERADO: referência de chaves (tools/gen_config_docs.py) -->
<!-- NÃO EDITE À MÃO: `python tools/gen_config_docs.py --write` regrava este trecho a partir
     de `pool_proxy/config/schema.py`; `tests/test_config_doc.py` reprova a página quando ela
     fica atrás do schema e sem descrição semântica. Prosa e tabelas por assunto, fora dos
     marcadores, são à mão. -->
## Referência de chaves (gerada do schema)

Esta seção é **gerada** de `pool_proxy/config/schema.py` por `tools/gen_config_docs.py --write`: 46 dataclasses, 712 chaves, na ordem em que o módulo as declara. O caminho no YAML é o do bloco (o `Config` é a raiz); chave fora desta lista **reprova no boot** (o parser é estrito). As tabelas por assunto acima continuam sendo a leitura recomendada — aqui está a garantia de que nenhuma chave ficou sem descrição.

### `Config`

Caminho no YAML: (raiz do arquivo)

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `backends` | `list[BackendCfg]` | — | Parâmetro de `backends` no contexto: Configuração do pool-proxy |
| `settings` | [`Settings`](#settings) | `Settings()` | Parâmetro de `settings` no contexto: Configuração do pool-proxy |
| `models` | `list[str]` | `['pool']` | Parâmetro de `models` no contexto: Configuração do pool-proxy |
| `host` | `str` | `'0.0.0.0'` | Parâmetro de `host` no contexto: Configuração do pool-proxy |
| `port` | `int` | `8100` | Parâmetro de `port` no contexto: Configuração do pool-proxy |

### `ModePolicy`

Caminho no YAML: `backends[].mode_policy`

Politica de troca de modo de um backend em router mode (tempos em segundos).

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `demand_window_s` | `float` | `300` | janela deslizante de demanda por modelo pedido |
| `switch_min_dwell_s` | `float` | `60` | demanda do outro modo tem de se estender por este intervalo |
| `switch_min_requests` | `int` | `1` | minimo de pedidos do outro modo na janela |
| `min_mode_s` | `float` | `600` | tempo minimo no modo atual |
| `switch_margin_requests` | `int` | `0` | >0: com o modo atual em uso (pedido em voo), a demanda esperando deve ser >= demanda dele + margem (1 = empate nao troca) |
| `busy_threshold_requests` | `int` | `2` | modo atual com menos pedidos que isto na janela conta como "abaixo do limiar" |
| `drain_timeout_s` | `float` | `120` | espera pelos pedidos em voo antes de abortar a troca |
| `switch_timeout_s` | `float` | `120` | espera maxima de um pedido por modelo indisponivel |
| `load_timeout_s` | `float` | `300` | Parâmetro de `load_timeout_s` no contexto: Politica de troca de modo de um backend em router mode (tempos em segundos). |
| `unload_timeout_s` | `float` | `180` | backend-e: stop-timeout do preset = 120 |
| `op_timeout_s` | `float` | `60` | timeout HTTP das chamadas de gerencia e de slot save/restore |
| `poll_s` | `float` | `0.5` | Parâmetro de `poll_s` no contexto: Politica de troca de modo de um backend em router mode (tempos em segundos). |
| `eval_interval_s` | `float` | `5` | Parâmetro de `eval_interval_s` no contexto: Politica de troca de modo de um backend em router mode (tempos em segundos). |
| `fail_backoff_s` | `float` | `30` | pausa apos troca que falhou/abortou |
| `recover_interval_s` | `float` | `30` | tentativas de recuperar backend marcado unhealthy |
| `save_slots` | `bool` | `true` | Parâmetro de `save_slots` no contexto: Politica de troca de modo de um backend em router mode (tempos em segundos). |
| `save_min_tokens` | `int` | `256` | so salva slot com cache >= isto |
| `swap_estimate_s` | `float` | `30` | penalidade inicial de custo para modelo nao carregado |
| `alive_check_s` | `float` | `15` | confere no router se os modelos do modo atual seguem rodando (0 = nunca) |
| `low_switch` | `bool` | `false` | demanda da faixa low pode trocar o modo (so com o router sem uso de primeiro plano) |
| `low_switch_dwell_s` | `float` | `60` | a demanda low tem de esperar pelo menos isto antes de trocar |
| `low_switch_min_requests` | `int` | `1` | minimo de pedidos low esperando pelo outro modo |

### `BackendCfg`

Caminho no YAML: `backends[]`

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `name` | `str` | — | Parâmetro de `name` no contexto: Configuração do pool-proxy |
| `url` | `str` | — | Parâmetro de `url` no contexto: Configuração do pool-proxy |
| `engine_id` | `str` | `''` | stable configured ID for a direct engine endpoint |
| `engine_owner` | `str` | `''` | expected authenticated proxy principal at a direct endpoint |
| `model_engine_ids` | `dict[str, str]` | `{}` | exact child IDs in router mode |
| `model_engine_owners` | `dict[str, str]` | `{}` | authenticated proxy principal per child |
| `model_state_formats` | `dict[str, str]` | `{}` | Parâmetro de `model_state_formats` no contexto: Configuração do pool-proxy |
| `model_gguf_paths` | `dict[str, str]` | `{}` | proxy read-only paths, per canonical model |
| `slotops_ledger_dir` | `str` | `state_path('slot-operations')` | Parâmetro de `slotops_ledger_dir` no contexto: Configuração do pool-proxy |
| `key_env` | `str` | `''` | nome da variavel de ambiente com a chave (nunca a chave) |
| `vision` | `bool` | `false` | Parâmetro de `vision` no contexto: Configuração do pool-proxy |
| `ctx_max` | `int` | `0` | 0 = sem limite conhecido |
| `kv_unified_ctx` | `int` | `0` | >0: KV unificado compartilhado pelos slots (tokens); a faixa low libera slots para caber |
| `np` | `int` | `1` | slots = concorrencia maxima |
| `weight` | `float` | `1` | >1 favorece o backend no custo |
| `prefill_tps` | `float` | `500` | Parâmetro de `prefill_tps` no contexto: Configuração do pool-proxy |
| `decode_tps` | `float` | `30` | Parâmetro de `decode_tps` no contexto: Configuração do pool-proxy |
| `overflow` | `bool` | `false` | destino de spill; fora do roteamento normal |
| `models` | `list[str]` | `[]` | backend direto: modelos do cliente que ele serve (vazio = todos) |
| `router` | `bool` | `false` | llama-server em router mode (varios modelos, um arranjo ativo por vez) |
| `modes` | `dict[str, list[str]]` | `{}` | modo -> modelos carregados nele |
| `default_mode` | `str` | `''` | Parâmetro de `default_mode` no contexto: Configuração do pool-proxy |
| `nontext_idle_s` | `float` | `0` | opt-in: return from nontext modes to default after idle |
| `nontext_modes` | `list[str]` | `[]` | Parâmetro de `nontext_modes` no contexto: Configuração do pool-proxy |
| `default_model` | `str` | `''` | modelo usado quando o pedido nao nomeia um modelo conhecido do router |
| `model_aliases` | `dict[str, str]` | `{}` | alias do cliente -> nome canonico |
| `no_slot_save` | `list[str]` | `[]` | modelos sem --slot-save-path: nao salvar/restaurar slots |
| `slot_pick` | `str` | `'proxy'` | t2196/FN8b: quem escolhe o slot do turno. # "proxy" (default, contrato historico): o proxy fixa `id_slot` no pedido e forca # `cache_prompt: true`; e' o que os backends do S-MIX/handoff precisam (slot-ops, # save/restore e cofre v4 dependem do slot que o proxy reservou). # "engine": SEM prova de prefixo nesta sessao (lease.cache_reuse_tokens == 0) o proxy NAO # manda `id_slot` e preserva o `cache_prompt` do cliente — o engine escolhe o slot # por LCP ("selected slot by LCP similarity"), que e o que o bench direto faz e o # que sustenta o reuso com `--cache-ram`. Com prova de prefixo o slot e' fixado # como sempre. So para backend sem slot-ops/cofre (ex.: rx-flashnext). |
| `permit_wait` | `str` | `'legacy'` | t2196/FN8b: espera pelo permit do backend (`np`) depois que o scheduler JA deu o lease. # "legacy" (default): `queue_timeout_s` proprio (120 s) — um pedido que esperou na fila # global pode morrer aqui antes do prazo dele (medido na t2195: 503 em 153 s). # "deadline": a espera e' limitada pelo prazo restante do pedido na fila global # (`interactive_timeout_s`/`batch_timeout_s`) — um unico teto de admissao. |
| `mode_policy` | [`ModePolicy`](#modepolicy) | `ModePolicy()` | Parâmetro de `mode_policy` no contexto: Configuração do pool-proxy |
| `handoff_model_path` | `str` | `''` | caminho exato anunciado em /props |
| `handoff_gguf_path` | `str` | `''` | mesmo GGUF, montado read-only no proxy para SHA256 |
| `handoff_state_format` | `str` | `''` | contrato verificado: build/ABI, K/V, rotacao e patches |
| `handoff_model` | `str` | `''` | destino router: modelo canonico (secao do preset) que recebe o handoff |
| `handoff_preset` | `dict[str, str]` | `{}` | destino router: opcoes que o preset do modelo deve declarar (cache-type-k, cache-type-v, kv-unified...) |
| `handoff_require_descriptor` | `bool` | `false` | t2916: exige que as DUAS pontas do handoff publiquem `state_layout_descriptor` em #: `/props.state_contract` e que os campos de geometria/preset batam (`arch`, `kv_unified`, #: `n_seq_max`, `rs_seq`, `rs_replay` e o par de tipos de KV por camada). Comparado ANTES do #: save/POST: divergir da' `state_layout_descriptor_mismatch(<campo>)` em `X-Pool-Reason` em #: vez de um restore que o engine recusa depois do prefill pago. #: `True` SO' onde as duas pontas declaram o MESMO perfil especulativo (`draft-mtp`): sem MTP #: o descritor nao tem `rs_*` (o `state_layout` cai em LEGACY) e a comparacao recusaria um par #: que hoje funciona (o caso do 27B/35B). Default `False` = comportamento anterior. |
| `handoff_engine_identity` | `str` | `'off'` | t2616/C10: a identidade do handoff (`model_path`, `ctx_slot`/`np` e o sha256 do GGUF) #: sai da CONFIG hoje (`units.endpoint_facts`). Duas copias do mesmo arquivo em paths #: diferentes — ou dois quants de forma identica — passam no gate e o restore carrega KV alheio. Valores: #: `off` — comportamento anterior (identidade so' da config); #: `prefer` — usa o que a engine PROVA em `/props` quando ela publica `model_path` e o #: ctx/slot real; sem prova, cai na config; #: `require` — fail-closed: sem `model_path` do engine igual ao da config e sem ctx/slot #: real >= o configurado, `endpoint_facts` devolve `None` (migracao/restore #: recusados com motivo, em vez de restaurar KV no modelo errado). |
| `strata_dialect` | `bool` | `false` | engine.strata_dialect: /apply-template 404 usa /tokenize nativo de chat (Strata), OFF por padrao |
| `health_readiness_path` | `str` | `''` | health.readiness_path: GET alternativo (ex.: /pool/readiness), vazio = /health |
| `health_loaded_field` | `str` | `''` | health.loaded_field: campo booleano do 200 (false = loading), vazio = desligado |
| `slotops_strata_compat` | `bool` | `false` | slotops.strata_compat: condemned=failed, 400/501 unsupported=no_slot_save e erase recusado=erase_unsupported |
| `prefill_completion_path` | `str` | `'/completion'` | prefill.completion_path: /completion ou /v1/completions |
| `state_contract_require_published` | `bool` | `false` | state_contract.require_published: exige contrato em /props e /slot-operations |
| `engine_kind` | `str` | `''` | engine.kind: ""/"fork" (llama.cpp) ou "strata" (hibrida: exige contrato publicado; handoff so entre o mesmo kind) |

### `Handoff35`

Caminho no YAML: `settings.handoff_35b`

Handoff do 35B: prefill na 3090 (engine de troca) -> decode no backend-l.

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `enabled` | `bool` | `false` | Parâmetro de `enabled` no contexto: Handoff do 35B: prefill na 3090 (engine de troca) -> decode no backend-l. |
| `models` | `list[str]` | `['qwen3.6-35b', 'batch/35b']` | aliases do cliente que disparam o handoff (o gate exige o modelo 35B) |
| `router_model` | `str` | `'backend-l'` | nome canonico do destino no router |
| `min_tokens` | `int` | `64000` | gate: prompt estimado/exato |
| `max_cached_tokens` | `int` | `8192` | cache util no backend-e: acima disto nao vale a troca |
| `source` | `str` | `'backend-au'` | backend que cede a placa (parado com dreno) |
| `target` | `str` | `'backend-u'` | backend que decodifica |
| `ctl_url` | `str` | `'http://192.0.2.1:8017'` | prefill35-ctl no LXC backend-bz |
| `ctl_key_env` | `str` | `'POOL_KEY_PREFILL35'` | Parâmetro de `ctl_key_env` no contexto: Handoff do 35B: prefill na 3090 (engine de troca) -> decode no backend-l. |
| `ctl_timeout_s` | `float` | `120` | Parâmetro de `ctl_timeout_s` no contexto: Handoff do 35B: prefill na 3090 (engine de troca) -> decode no backend-l. |
| `open_timeout_s` | `float` | `300` | stop 27B + load 35B (~13 s medidos; folga p/ VRAM fria) |
| `close_timeout_s` | `float` | `300` | stop 35B + volta do 27B + prova POST |
| `lease_timeout_s` | `float` | `150` | troca de modo m27->m35 no router |
| `reconcile_timeout_s` | `float` | `20` | Parâmetro de `reconcile_timeout_s` no contexto: Handoff do 35B: prefill na 3090 (engine de troca) -> decode no backend-l. |
| `tokens_timeout_s` | `float` | `120` | Parâmetro de `tokens_timeout_s` no contexto: Handoff do 35B: prefill na 3090 (engine de troca) -> decode no backend-l. |
| `stage_timeout_s` | `float` | `180` | chamadas de slot/capacidade |
| `open_ttl_s` | `float` | `900` | TTL da janela no ctl (sem heartbeat => 27B volta) |
| `hold_wait_s` | `float` | `90` | fila curta dos pedidos 27B durante a janela |
| `health_interval_s` | `float` | `30` | /state do ctl (janela orfa, readiness) |
| `engine_id` | `str` | `'prefill35-3090'` | --slot-operation-engine-id do engine de prefill |
| `engine_owner` | `str` | `'proxy'` | Parâmetro de `engine_owner` no contexto: Handoff do 35B: prefill na 3090 (engine de troca) -> decode no backend-l. |
| `source_np` | `int` | `2` | Parâmetro de `source_np` no contexto: Handoff do 35B: prefill na 3090 (engine de troca) -> decode no backend-l. |
| `target_np` | `int` | `2` | Parâmetro de `target_np` no contexto: Handoff do 35B: prefill na 3090 (engine de troca) -> decode no backend-l. |
| `source_ctx_slot` | `int` | `131072` | ctx/slot do engine de prefill (-c 262144 -np 2) |
| `expected_preset` | `dict[str, str]` | `{'cache-type-k': 'q8_0', 'cache-type-v': 'q8_0'}` | Parâmetro de `expected_preset` no contexto: Handoff do 35B: prefill na 3090 (engine de troca) -> decode no backend-l. |
| `prefills_tps` | `float` | `1800` | prefill medido do 35B na 3090 (t1520: 1797-2426 t/s) |
| `prefill_margin` | `float` | `1.6` | Parâmetro de `prefill_margin` no contexto: Handoff do 35B: prefill na 3090 (engine de troca) -> decode no backend-l. |
| `stage_overhead_s` | `float` | `90` | Parâmetro de `stage_overhead_s` no contexto: Handoff do 35B: prefill na 3090 (engine de troca) -> decode no backend-l. |
| `ledger_dir` | `str` | `state_path('slot-operations')` | Parâmetro de `ledger_dir` no contexto: Handoff do 35B: prefill na 3090 (engine de troca) -> decode no backend-l. |

### `TestJobsPolicy`

Caminho no YAML: `settings.testjobs.policy`

Limiares do escalonador de jobs de teste (t1761/prototipo, decisoes D1-D7).

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `min_idle_s` | `float` | `300` | Parâmetro de `min_idle_s` no contexto: Limiares do escalonador de jobs de teste (t1761/prototipo, decisoes D1-D7). |
| `ttft_p95_ceiling_s` | `float` | `30` | Parâmetro de `ttft_p95_ceiling_s` no contexto: Limiares do escalonador de jobs de teste (t1761/prototipo, decisoes D1-D7). |
| `cpu_min_idle_s` | `float` | `15` | Parâmetro de `cpu_min_idle_s` no contexto: Limiares do escalonador de jobs de teste (t1761/prototipo, decisoes D1-D7). |
| `queue_short_s` | `float` | `20` | Parâmetro de `queue_short_s` no contexto: Limiares do escalonador de jobs de teste (t1761/prototipo, decisoes D1-D7). |
| `retry_after_s` | `float` | `15` | Parâmetro de `retry_after_s` no contexto: Limiares do escalonador de jobs de teste (t1761/prototipo, decisoes D1-D7). |
| `retry_after_max_s` | `float` | `60` | Parâmetro de `retry_after_max_s` no contexto: Limiares do escalonador de jobs de teste (t1761/prototipo, decisoes D1-D7). |
| `drain_s` | `float` | `20` | Parâmetro de `drain_s` no contexto: Limiares do escalonador de jobs de teste (t1761/prototipo, decisoes D1-D7). |
| `kill_grace_s` | `float` | `10` | Parâmetro de `kill_grace_s` no contexto: Limiares do escalonador de jobs de teste (t1761/prototipo, decisoes D1-D7). |
| `settle_s` | `float` | `10` | Parâmetro de `settle_s` no contexto: Limiares do escalonador de jobs de teste (t1761/prototipo, decisoes D1-D7). |
| `tick_s` | `float` | `2` | ciclo do escalonador |
| `ttft_window_n` | `int` | `50` | amostras de TTFT (prompt_ms) para o p95 |
| `require_engine_stopped` | `bool` | `false` | Parâmetro de `require_engine_stopped` no contexto: Limiares do escalonador de jobs de teste (t1761/prototipo, decisoes D1-D7). |
| `cpu_requires_healthy` | `bool` | `true` | CPU nao depende da engine (job roda no host do pool) |

### `TestJobsBoard`

Caminho no YAML: `settings.testjobs.boards.<chave>`

Placa vista pelo escalonador: quais backends a compoem e como o lease e guardado.

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `backends` | `list[str]` | `[]` | Parâmetro de `backends` no contexto: Placa vista pelo escalonador: quais backends a compoem e como o lease e guardado. |
| `holds` | `str` | `'file'` | file (pool-local) \| ticket (formato nativo do gpu-run) |
| `holds_dir` | `str` | `state_path('testjobs', 'holds')` | Parâmetro de `holds_dir` no contexto: Placa vista pelo escalonador: quais backends a compoem e como o lease e guardado. |
| `max_daily_s` | `float` | `3600` | orcamento diario da placa (soma dos budget_s) |
| `vram_cmd` | `list[str]` | `[]` | sonda local opcional: primeiro inteiro = MiB livres |
| `vram_timeout_s` | `float` | `3` | Parâmetro de `vram_timeout_s` no contexto: Placa vista pelo escalonador: quais backends a compoem e como o lease e guardado. |
| `vram_cache_s` | `float` | `30` | Parâmetro de `vram_cache_s` no contexto: Placa vista pelo escalonador: quais backends a compoem e como o lease e guardado. |
| `cpu_weight` | `int` | `0` | D6: >0 tenta systemd-run --scope -p CPUWeight=N; senao nice |
| `cpu_max_inflight` | `int` | `1` | 1 job de CPU por placa (nao roubar prefill de varios) |
| `allow_gpu_jobs` | `bool` | `false` | t1767: executor co-localizado com a placa (backend-r/backend-bz). Sem ele o pool no control-host nao tem # como rodar um job de GPU (t1762 §5.1): `allow_gpu_jobs` so pode ser true com executor. |
| `executor_url` | `str` | `''` | ex.: http://192.0.2.1:8110 (so IP interno) |
| `executor_job_root` | `str` | `''` | allowlist do comando NO CT da placa (mesma regra do job_root) |
| `executor_timeout_s` | `float` | `10` | teto por chamada HTTP ao executor |
| `executor_probe_s` | `float` | `3` | cache do /health do executor (sinal de admissao) |

### `TestJobsCfg`

Caminho no YAML: `settings.testjobs`

Bloco ``settings.testjobs`` (D5: escalonador in-process no pool-proxy).

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `enabled` | `bool` | `false` | Parâmetro de `enabled` no contexto: Bloco ``settings.testjobs`` (D5: escalonador in-process no pool-proxy). |
| `disable_file` | `str` | `state_path('testjobs.disable')` | D7: kill switch em runtime; sob `settings.testjobs`, mas o arquivo mora no diretorio de estado # (F4: `POOL_PROXY_STATE_DIR` manda, como nos ledgers). |
| `header` | `str` | `'x-pool-test-token'` | D7: chave propria, nunca a do pool |
| `token_env` | `str` | `''` | nome da variavel (nunca a chave) |
| `token_file` | `str` | `''` | arquivo da chave (chmod 600), alternativa ao env |
| `token_credential` | `str` | `''` | systemd LoadCredential=<nome>: o arquivo da chave fica 600 root e so o servico le |
| `job_root` | `str` | `state_path('testjobs')` | comandos so daqui para baixo |
| `max_jobs` | `int` | `32` | teto de jobs simultaneos na fila (memoria) |
| `policy` | [`TestJobsPolicy`](#testjobspolicy) | `TestJobsPolicy()` | Parâmetro de `policy` no contexto: Bloco ``settings.testjobs`` (D5: escalonador in-process no pool-proxy). |
| `boards` | `dict[str, TestJobsBoard]` | `{}` | Parâmetro de `boards` no contexto: Bloco ``settings.testjobs`` (D5: escalonador in-process no pool-proxy). |

### `UnitCfg`

Caminho no YAML: `settings.units.units.<chave>`

Unidade fisica do parque (uma placa, com o que ela hospeda).

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `arch` | `str` | `'cuda'` | cuda \| hip |
| `vram_gib` | `float` | `0` | Parâmetro de `vram_gib` no contexto: Unidade fisica do parque (uma placa, com o que ela hospeda). |
| `shared` | `bool` | `false` | produtos alternam por modo nesta unidade (troca + drain) |
| `rpc` | `str` | `''` | "" \| server \| client (bloco M-RPC: estagio por ggml-rpc) |
| `host` | `str` | `''` | node/NUMA ou LXC da unidade (rotulo; nao decide rota) |
| `thermal_gate` | `bool` | `false` | gate termico obrigatorio (RX 7900 XT: 238 W / 2075 MHz) |
| `thermal_power_cap_w` | `float` | `238` | Parâmetro de `thermal_power_cap_w` no contexto: Unidade fisica do parque (uma placa, com o que ela hospeda). |
| `thermal_sclk_mhz` | `int` | `2075` | Parâmetro de `thermal_sclk_mhz` no contexto: Unidade fisica do parque (uma placa, com o que ela hospeda). |

### `PlacementCfg`

Caminho no YAML: `settings.units.modes.<chave>.placements[]`

Um produto servido por um backend do pool usando um conjunto de unidades.

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `product` | `str` | — | Parâmetro de `product` no contexto: Um produto servido por um backend do pool usando um conjunto de unidades. |
| `backend` | `str` | — | Parâmetro de `backend` no contexto: Um produto servido por um backend do pool usando um conjunto de unidades. |
| `units` | `list[str]` | `[]` | Parâmetro de `units` no contexto: Um produto servido por um backend do pool usando um conjunto de unidades. |
| `model` | `str` | `''` | modelo canonico/anunciado pelo backend (vazio = slot do router) |
| `ctx` | `int` | `0` | contrato de contexto do produto neste backend (tokens) |
| `offload` | `bool` | `false` | engine com experts em RAM: passa pela admissao RAM/CPU |
| `working_set_mib` | `float` | `0` | RAM propria da engine de offload (hospedado + cache) |

### `ParkModeCfg`

Caminho no YAML: `settings.units.modes.<chave>`

Modo de operacao do parque: o conjunto de placements que rodam juntos.

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `placements` | `list[PlacementCfg]` | `[]` | Parâmetro de `placements` no contexto: Modo de operacao do parque: o conjunto de placements que rodam juntos. |
| `block` | `bool` | `false` | Parâmetro de `block` no contexto: Modo de operacao do parque: o conjunto de placements que rodam juntos. |
| `description` | `str` | `''` | Parâmetro de `description` no contexto: Modo de operacao do parque: o conjunto de placements que rodam juntos. |

### `ProductCfg`

Caminho no YAML: `settings.units.products.<chave>`

Contrato minimo e preferencia de unidade por produto.

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `ctx_min` | `int` | `0` | Parâmetro de `ctx_min` no contexto: Contrato minimo e preferencia de unidade por produto. |
| `prefer` | `list[str]` | `[]` | ordem de preferencia das unidades |
| `models` | `list[str]` | `[]` | aliases publicos mapeados a este produto |
| `fallback_products` | `list[str]` | `[]` | F-421/t2523: produtos que podem SERVIR uma chamada deste quando o produto pedido nao #: esta no setup ativo (ex.: alias `local/aux` do 35b caindo no 27b fora do S-MIX). So' #: entra na rota de admissao (`_chat_scheduled`), **antes** do 503 `setup_unavailable`: #: nao troca setup, nao muda produto de sessao em voo. Vazio = comportamento anterior. |
| `ctx_presets` | `list[int]` | `[]` | t2616/C13: ctx POR SLOT que este produto declara nos presets (ex.: `[131072]` no Inkling, #: `[16384, 131072]` num produto multi-placa). Com a lista preenchida, `config.validate` #: exige que **todo** `placement.ctx` do modo esteja nela: e' o que impede um preset de #: prometer ctx que a engine nao entrega quando o `ctx_min` do produto precisa ser baixo #: (o piso unico sozinho nao cobre produto com mais de um preset). Vazio = sem assercao. |
| `any_loaded` | `bool` | `false` | t2689: produto PSEUDO — nao tem placa: `models` dele (ex.: `local/quick`) e' resolvido na #: admissao para o produto da plACA MAIS OCIOSA que JA ESTEJA CARREGADA no setup ativo #: (`GlobalScheduler.least_busy_loaded`). E' o auxiliar de aprovacao do Hermes: nunca espera #: troca de setup, nunca registra demanda de `on_demand` e nunca enfileira produto ausente — #: se nada esta' carregado, 503 na hora com `X-Pool-Reason: no_loaded_board`. |
| `preset_overflow` | `dict[str, Any] \| None` | `null` | t2839: DEGRAU DE CONTEXTO do MESMO alias — um pedido que **nao cabe** no preset padrao #: do produto e' servido pelo preset LONGO, resolvido na admissao `{above_tokens: N, #: product: <outro produto>}` (ex.: `inkling` -> `inkling-long` acima de 131 072 tokens). #: E' o que dispensa um SEGUNDO alias de contexto longo na fachada: o cliente pede o nome #: de sempre e o pool escolhe o perfil pelo tamanho do pedido. O produto alvo tem de #: declarar um preset >= `above_tokens` e ter perfil `on_demand` (e' ele quem faz a troca #: e quem devolve o parque pela ociosidade). Ausente = comportamento anterior (o pedido #: grande leva o `503 ctx_insufficient` da t2689, na hora). |

### `UnitModePolicy`

Caminho no YAML: `settings.units.policy`

Histerese da troca de produto na unidade compartilhada (S2: 'router de unidade').

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `demand_window_s` | `float` | `300` | Parâmetro de `demand_window_s` no contexto: Histerese da troca de produto na unidade compartilhada (S2: 'router de unidade'). |
| `switch_min_dwell_s` | `float` | `10` | Parâmetro de `switch_min_dwell_s` no contexto: Histerese da troca de produto na unidade compartilhada (S2: 'router de unidade'). |
| `switch_min_requests` | `int` | `1` | Parâmetro de `switch_min_requests` no contexto: Histerese da troca de produto na unidade compartilhada (S2: 'router de unidade'). |
| `min_mode_s` | `float` | `120` | Parâmetro de `min_mode_s` no contexto: Histerese da troca de produto na unidade compartilhada (S2: 'router de unidade'). |
| `busy_threshold_requests` | `int` | `4` | Parâmetro de `busy_threshold_requests` no contexto: Histerese da troca de produto na unidade compartilhada (S2: 'router de unidade'). |
| `drain_timeout_s` | `float` | `180` | Parâmetro de `drain_timeout_s` no contexto: Histerese da troca de produto na unidade compartilhada (S2: 'router de unidade'). |
| `switch_timeout_s` | `float` | `180` | Parâmetro de `switch_timeout_s` no contexto: Histerese da troca de produto na unidade compartilhada (S2: 'router de unidade'). |
| `fail_backoff_s` | `float` | `120` | Parâmetro de `fail_backoff_s` no contexto: Histerese da troca de produto na unidade compartilhada (S2: 'router de unidade'). |
| `eval_interval_s` | `float` | `5` | Parâmetro de `eval_interval_s` no contexto: Histerese da troca de produto na unidade compartilhada (S2: 'router de unidade'). |

### `AdmissionCfg`

Caminho no YAML: `settings.units.admission`

Admissao por RAM/CPU para backends com offload (experts/weights fora da VRAM).

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `enabled` | `bool` | `false` | Parâmetro de `enabled` no contexto: Admissao por RAM/CPU para backends com offload (experts/weights fora da VRAM). |
| `mem_floor_mib` | `float` | `4096` | RAM livre exigida DEPOIS do `working_set_mib` do placement |
| `cpu_load_max` | `float` | `0.85` | load1/ncpu maximo no node da unidade |
| `sample_ttl_s` | `float` | `1` | validade da amostra do host |
| `fail_open` | `bool` | `false` | Parâmetro de `fail_open` no contexto: Admissao por RAM/CPU para backends com offload (experts/weights fora da VRAM). |
| `offload_backends` | `list[str]` | `[]` | backends marcados sem `offload` no placement |

### `ProductContractCfg`

Caminho no YAML: `settings.units.handoff.per_product.<chave>`

Contrato de estado v4 por produto (ex.: 27b usa q8_0/q4_0; 35b usa q8_0/q8_0).

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `family` | `str` | `'mainline-v1.0.0+fork'` | Parâmetro de `family` no contexto: Contrato de estado v4 por produto (ex.: 27b usa q8_0/q4_0; 35b usa q8_0/q8_0). |
| `kv_layout` | `str` | `'upstream-v1.0.0-rotation'` | Parâmetro de `kv_layout` no contexto: Contrato de estado v4 por produto (ex.: 27b usa q8_0/q4_0; 35b usa q8_0/q8_0). |
| `state_version` | `int` | `4` | Parâmetro de `state_version` no contexto: Contrato de estado v4 por produto (ex.: 27b usa q8_0/q4_0; 35b usa q8_0/q8_0). |
| `state_versions_aceitos` | `list[int]` | `[]` | Parâmetro de `state_versions_aceitos` no contexto: Contrato de estado v4 por produto (ex.: 27b usa q8_0/q4_0; 35b usa q8_0/q8_0). |
| `cache_type_k` | `str` | `'q8_0'` | Parâmetro de `cache_type_k` no contexto: Contrato de estado v4 por produto (ex.: 27b usa q8_0/q4_0; 35b usa q8_0/q8_0). |
| `cache_type_v` | `str` | `'q4_0'` | Parâmetro de `cache_type_v` no contexto: Contrato de estado v4 por produto (ex.: 27b usa q8_0/q4_0; 35b usa q8_0/q8_0). |
| `allow_cold_fallback` | `bool` | `true` | Parâmetro de `allow_cold_fallback` no contexto: Contrato de estado v4 por produto (ex.: 27b usa q8_0/q4_0; 35b usa q8_0/q8_0). |
| `handoff_max_tokens` | `int` | `0` | teto inclusivo do prefixo salvo; 0 = sem teto adicional |

### `HandoffV4Cfg`

Caminho no YAML: `settings.units.handoff`

Contrato de estado v4 e gate do handoff entre unidades.

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `enabled` | `bool` | `false` | Parâmetro de `enabled` no contexto: Contrato de estado v4 e gate do handoff entre unidades. |
| `min_tokens` | `int` | `8192` | Parâmetro de `min_tokens` no contexto: Contrato de estado v4 e gate do handoff entre unidades. |
| `family` | `str` | `'mainline-v1.0.0+fork'` | Parâmetro de `family` no contexto: Contrato de estado v4 e gate do handoff entre unidades. |
| `kv_layout` | `str` | `'upstream-v1.0.0-rotation'` | Parâmetro de `kv_layout` no contexto: Contrato de estado v4 e gate do handoff entre unidades. |
| `state_version` | `int` | `4` | Parâmetro de `state_version` no contexto: Contrato de estado v4 e gate do handoff entre unidades. |
| `state_versions_aceitos` | `list[int]` | `[]` | Parâmetro de `state_versions_aceitos` no contexto: Contrato de estado v4 e gate do handoff entre unidades. |
| `cache_type_k` | `str` | `'q8_0'` | Parâmetro de `cache_type_k` no contexto: Contrato de estado v4 e gate do handoff entre unidades. |
| `cache_type_v` | `str` | `'q4_0'` | Parâmetro de `cache_type_v` no contexto: Contrato de estado v4 e gate do handoff entre unidades. |
| `allow_same_unit` | `bool` | `false` | por padrao o handoff e **entre** unidades |
| `timeout_s` | `float` | `180` | Parâmetro de `timeout_s` no contexto: Contrato de estado v4 e gate do handoff entre unidades. |
| `per_product` | `dict[str, ProductContractCfg]` | `{}` | Parâmetro de `per_product` no contexto: Contrato de estado v4 e gate do handoff entre unidades. |

### `VaultIndexCfg`

Caminho no YAML: `settings.units.scheduler.vault.index`

t2503/F-298: indice **duravel** do cofre, reusando a tabela `snapshot_index`.

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `enabled` | `bool` | `false` | Parâmetro de `enabled` no contexto: t2503/F-298: indice **duravel** do cofre, reusando a tabela `snapshot_index`. |
| `location` | `bool` | `false` | G19 (OFF) |
| `history` | `bool` | `true` | Parâmetro de `history` no contexto: t2503/F-298: indice **duravel** do cofre, reusando a tabela `snapshot_index`. |
| `dir` | `str` | `''` | vazio = `<estado>/vault-index` |
| `max_rows` | `int` | `20000` | teto de linhas do historico (poda as mais velhas) |
| `orphan_grace_s` | `float` | `0` | t2509 #4: carencia da poda de orfaos (`prune_orphan_snapshots`) quando o indice #: esta' ligado. `0` = automatico: **300 s** com o indice (o padrao de 60 s continua #: com ele desligado). Com o indice, a posse e' decidida pela lista gravada no sqlite, #: mas o arquivo existe no tmpfs ANTES da linha (o `_vault_index_put` acontece depois #: do save — ate ~20 s para 262k no 35B, mais a cadencia de 30 s da varredura): uma #: janela maior impede que um save em curso pareca orfao. Nome citado pelo indice #: nunca e' podado em nenhum dos casos. |

### `VaultColdTierCfg`

Caminho no YAML: `settings.units.scheduler.vault.cold.tiers[]`

t2728: **um nivel** da cascata do cofre frio (`vault.cold.tiers`).

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `dir` | `str` | `''` | Parâmetro de `dir` no contexto: t2728: **um nivel** da cascata do cofre frio (`vault.cold.tiers`). |
| `cap_bytes` | `int` | `96 * 1024 ** 3` | Parâmetro de `cap_bytes` no contexto: t2728: **um nivel** da cascata do cofre frio (`vault.cold.tiers`). |
| `min_free_bytes` | `int` | `0` | Parâmetro de `min_free_bytes` no contexto: t2728: **um nivel** da cascata do cofre frio (`vault.cold.tiers`). |

### `VaultColdCfg`

Caminho no YAML: `settings.units.scheduler.vault.cold`

t2503/F-298: rebaixamento do cofre para o tier frio (plugin, flag OFF).

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `enabled` | `bool` | `false` | Parâmetro de `enabled` no contexto: t2503/F-298: rebaixamento do cofre para o tier frio (plugin, flag OFF). |
| `dir` | `str` | `'/kvslots-cold/vault'` | namespace proprio (nao colide com o do tier) |
| `cap_bytes` | `int` | `96 * 1024 ** 3` | 96 GiB (pior semana medida = 49,41 GiB) |
| `ttl_s` | `float` | `48 * 3600` | 48 h cobre 100% dos retornos observados (t2501 §1.5) |
| `verify_async` | `bool` | `true` | sha256 durante a copia; falha = quarentena |
| `verify_reread` | `bool` | `false` | t2720 (#2 do brief `t-pool-admissao-p3`): a partir daqui o `demote` calcula o sha256 #: **durante** a copia (uma passada so', como o `promote` ja' fazia) e guarda no ledger. #: A t2716 mediu o preco da segunda leitura: demote 14,2 s -> 2,4 s (6x) com os mesmos #: bytes verificados. `verify_async` continua sendo o liga/desliga do digest (sem ele a #: promocao nao tem contra o que comparar). #: `verify_reread: true` devolve a **releitura independente** de antes (uma segunda #: passada de sha256 no arquivo frio depois do `os.replace`): e' o rollback de quem nao #: aceita confiar no stream, ao custo dos ~12 s medidos. |
| `io_threads` | `int` | `3` | -- t2716 (P1 da auditoria TRT-LLM): o tier frio operacional ------------------ #: Threads de copia (`disk_io_threads` do TRT-LLM, la' 0-256). A t2501 mediu 264 MB/s #: numa thread FIFO unica: 13 s para 3,4 GiB sempre no pior momento. Com 3-4 threads a #: fila de I/O deixa de ser o gargalo (medido na t2716: tabela 1/2/4/8). #: t2732 (item 5.4): o knob e' de **prioridade**, nao de banda -- a banda e' do volume. A #: fila e' `IO_READ(0) > IO_WRITE(1) > IO_VERIFY(2)` (promote > demote > verify) e o ganho #: medido na t2716 e' o promote furando a fila de demotes (p50/p95), nao MB/s agregado. #: Fixe 3 e meca banda com `bench_digest.py` no volume, nunca por thread. |
| `write_through` | `bool` | `false` | `disk_write_through`: a copia fria nasce **antes** da pressao, na varredura do cofre #: com o tmpfs ainda folgado, e o arquivo quente **fica** (duplicata contabilizada em #: `protected_copy_fraction`). Quando a eviccao chega, a geracao ja' esta' `ready` e o #: tmpfs e' liberado sem pagar a copia. Se o frio estiver cheio, a copia e' pulada e a #: escrita acontece na eviccao (regra do TRT-LLM). |
| `write_through_idle_s` | `float` | `900` | Ociosidade a partir da qual a varredura copia adiantado (`write_through`). `0` desliga #: a copia adiantada mesmo com `write_through: true` (a copia volta a nascer da eviccao). |
| `keep_after_promote` | `bool` | `true` | `disk_keep_copy_after_restore`: a promocao **nao** apaga a geracao fria (a geracao e' #: imutavel, entao a copia continua valida); o `unlink` do frio fica com o TTL/teto. #: `false` restaura o comportamento da t2503 ("o KV vive num lugar so'"). |
| `protected_copy_fraction` | `float` | `1` | `disk_protected_copy_fraction` (0-1, default 1.0): quanto do `cap_bytes` as copias #: **duplicadas** (sessao tambem quente, efeito de `write_through`/`keep_after_promote`) #: podem ocupar a frente das copias unicas. Sem isso o teto de 96 GiB deixa de #: significar "quantas sessoes cabem". Sob pressao as duplicatas saem primeiro. |
| `offload_min_priority` | `float` | `0` | `cold_tier_offload_min_priority` do TRT-LLM (0-100, la' default 30): abaixo do #: limiar a sessao **nao** vai ao frio, cai no `unlink()` de hoje. E' a generalizacao do #: `min_park_tokens` que resolveu os one-shots do Hermes (100 chamadas/2 h de ~560 #: tokens ocupando o disco que guarda quem volta). `0` desliga (toda sessao pode ir). #: A prioridade da sessao esta' em `vaultcold.session_priority` (banda x tokens salvos). |
| `promote_timeout_s` | `float` | `300` | Prazo de UMA promocao no pool de I/O antes de a sessao cair no prefill. `0` = sem #: prazo (espera a fila). O restore e' o caminho critico do cliente: um prazo estourado #: nunca restaura bytes parciais, so' desiste. |
| `max_inflight` | `int` | `8` | -- t2749: o gate de FILA (substitui o G5 de mediana de `demote`) --------------- #: Teto de **reservas de escrita em voo** (jobs de demote enfileirados + copiando). #: Acima dele a eviccao nao enfileira: cai no `unlink()` de hoje — a fila nao pode crescer #: contra o tmpfs, e a conta de bytes fica fechada por construcao #: (`pending_bytes <= max_inflight * maior sessao`). `0` = sem teto (comportamento da #: t2741). Default 8 = as 3 threads de I/O + a espera curta que o volume mediu. #: E' o F1 do gate de fila (`tools/coldgate.py`): `inflight_peak <= max_inflight`. |
| `prefetch_on_wait` | `bool` | `false` | t2749: o `prefetch` dispara na **espera real** da fila, nao em todo enfileiramento #: (sugestao #4 da t2741: o replay simulava 5 s de espera). Flag OFF = comportamento de #: hoje (`enqueue`); ON = o adiantamento so' comeca depois de `prefetch_wait_s` medidos #: no relogio do proprio pedido — nunca uma espera prevista. |
| `prefetch_wait_s` | `float` | `5` | Limiar (s) da espera REAL para o `prefetch` com `prefetch_on_wait: true`. A copia no #: SSD leva ~2 s para 3,4 GiB e no tank ~24 s (t2741 §4): abaixo disso o adiantamento nao #: teria tempo de terminar antes do despacho. |
| `tiers` | `list[VaultColdTierCfg]` | `[]` | -- t2728: cofre frio em CASCATA (SSD -> tank) ------------------------------- #: Os niveis, do mais quente ao mais frio. **Vazio = um nivel** (compatibilidade total: #: `dir`/`cap_bytes` continuam valendo como o unico nivel; a config de 1 nivel de hoje #: nao muda de comportamento). Com `tiers` declarado, `dir`/`cap_bytes` do bloco passam a #: ser **derivados do nivel 0** (e recusados se declarados em conflito). |
| `descent_enabled` | `bool` | `true` | Cascata: sob **pressao de teto** do nivel i, a geracao de menor score desce ao nivel #: i+1 por copia crua (sem decodificar, sem novo sha256: a geracao e' imutavel). `false` #: volta ao comportamento de anteontem: o nivel cheio recusa e o proximo aceita direto. #: O **piso** (`min_free_bytes`) nunca desce nada: ele so' recusa a escrita naquele nivel. |
| `codec` | `str` | `'none'` | -- t2734/P2 (auditoria TRT-LLM): codec das linhas q8_0 do store -------- #: `none` (default) = copia crua de hoje, caminho intocado. `tq2`/`tq3`/`tq4`/`tq5` = #: envelope `KVQC` com TurboQuant de 2/3/4/5 bits por coordenada nas linhas q8_0 do #: `store data`; cabecalho, tokens, posicoes, estado recorrente (GDN), fitter e o KV do #: draft MTP atravessam byte a byte. NMSE medido em 24 000 vetores reais do 35B #: (`work/t2734/relatorio.md`): 3 bits ~0,033 (gate 0,04 **passa**), 4 bits ~0,0093 #: (gate 0,005 **nao** passa), 5 bits ~0,0025 (passa). Recusa do codec (blob que nao e' #: estado v4, linha != q8_0, V transposto, geometria) cai na copia crua. |
| `codec_dim` | `int` | `128` | `head_dim` do modelo: o envelope fecha vetores desse tamanho dentro de cada linha. #: 128 e' o do 35B (linha q8_0 de 544 B = 4 vetores); 64 tambem tem codebook congelado. |
| `codec_seed` | `int` | `0` | Semente da rotacao de Haar (muda a matriz, nao a qualidade: deterministica). |
| `codec_first_n` | `int` | `256` | Pontas preservadas em q8_0: `first_n` posicoes do comeco (sink) e `last_n` do fim #: (recencia — o rabo do prompt e' onde o `draft-mtp` do 35B e' sensivel). Mesma regra #: `mixed_precision_first_n/last_n` do TRT-LLM (§4.4 da auditoria). |
| `codec_last_n` | `int` | `512` | Parâmetro de `codec_last_n` no contexto: t2503/F-298: rebaixamento do cofre para o tier frio (plugin, flag OFF). |
| `codec_verbatim_blocks` | `list[str]` | `[]` | t2735/P2b: blocos **inteiros** protegidos em q8_0, independentes da posicao. Formato #: `"camada:k\|v"` (as duas pontas da camada com `"camada"`). O rabo do prompt ja' e' #: coberto por `codec_last_n`; o KV do draft MTP nao tem posicao propria no stream, entao #: a protecao dele e' por bloco. Default vazio (nada muda em relacao ao t2734). |
| `codec_recurrent` | `str` | `'none'` | t2735/P2b: codec do **estado recorrente** (GDN) — 72,8 MB por copia no 35B, 4 copias #: no blob (payload + 3 checkpoints de contexto) = 60 % do arquivo. `none` (default) = #: bytes crus; `bf16` = metade dos bytes no F32 (NMSE ~2,8e-6 medido; e' arredondamento #: de mantissa). Exige o kernel nativo (`pool_proxy/tqkern.c`) ou numpy; sem os dois o #: codec **nao** e' aplicado (a cauda fica crua, nada quebra). #: t2759: vale tambem com `codec: none` — o envelope **cru** (codec id 0) leva so' o #: recorrente, com as linhas q8_0 atravessando verbatim. E' a combinacao aprovada por #: margem na t2753 (2,491x no 35B contra 1,664x do corte puro); rollback = `none`. |
| `codec_checkpoints` | `str` | `'all'` | t2738: `SCKP` retidos: `all` (default) ou `last` (maior `pos_max`; sem codec vira #: `trim_checkpoints`, sem recompressao; com `codec_recurrent: bf16` (t2759) vai no envelope). |

### `VaultRetentionCfg`

Caminho no YAML: `settings.units.scheduler.vault.retention`

t2716 #4: retencao **quente** kvq-ready (criterio do dono, 05/12).

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `enabled` | `bool` | `false` | Parâmetro de `enabled` no contexto: t2716 #4: retencao **quente** kvq-ready (criterio do dono, 05/12). |
| `long_session_tokens` | `int` | `131072` | "Sessao longa": tokens (o que decide o tamanho do blob). Default = 128k tokens, o #: ponto em que o v4 do 35B passa de ~1,7 GiB (188,5 MiB + 12 980 B/token, t2311). |
| `max_long_sessions` | `int` | `3` | Quantas sessoes longas podem ficar no tmpfs (dono: 2-3). Acima disso o excedente e' #: despejado por ordem de probabilidade de hit, mesmo antes do TTL/LRU. |
| `hit_window_s` | `float` | `6 * 3600` | Janela de "alta probabilidade de hit": a sessao voltou mais de uma vez #: (`min_turns`) e ficou ociosa menos que isto (default = TTL do cofre). |
| `min_turns` | `int` | `2` | Turnos minimos para "volta" (`dispatch_count`); 1 = bastou um turno anterior. |

### `VaultPoolCfg`

Caminho no YAML: `settings.units.scheduler.vault.pool`

t2724 #1: orcamento **unico** do tmpfs por classes (flag OFF).

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `enabled` | `bool` | `false` | Parâmetro de `enabled` no contexto: t2724 #1: orcamento **unico** do tmpfs por classes (flag OFF). |
| `tmpfs_bytes` | `int` | `0` | Tamanho do `/kvslots` declarado **no pool** (0 = usa `vault.tmpfs_bytes`). Declarar #: aqui liga a validacao do pool; com os dois em 0 so' o mount real (statvfs) responde. |
| `handoff_slack_bytes` | `int` | `0` | Pisos duros. 0 = herda `vault.handoff_slack_bytes` / `vault.min_free_bytes`. |
| `min_free_bytes` | `int` | `0` | Parâmetro de `min_free_bytes` no contexto: t2724 #1: orcamento **unico** do tmpfs por classes (flag OFF). |
| `classes` | `dict[str, dict]` | `{}` | `{nome: {floor_bytes, ceiling_bytes, of}}`; ver o docstring. |

### `VaultValueCfg`

Caminho no YAML: `settings.units.scheduler.vault.value`

t2724 #2: retencao por **valor** (prefill-segundos evitados por byte), flag OFF.

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `enabled` | `bool` | `false` | Parâmetro de `enabled` no contexto: t2724 #2: retencao por **valor** (prefill-segundos evitados por byte), flag OFF. |
| `min_score` | `float` | `0` | Piso de valor: `score` abaixo disto = `unlink` (nao vai ao frio). |
| `rhythm_factor` | `float` | `2` | Quanto a meia-vida rapida acompanha o ritmo da PROPRIA sessao (x mediana dos #: intervalos entre turnos dela). 0 = default medido (2,0). |
| `half_slow_s` | `float` | `21600` | Meia-vida da cauda lenta de P(volta), em segundos (0 = 6 h medida). |
| `restore_mbps` | `float` | `0` | MB/s do promote (custo de trazer a copia fria de volta). 0 = `virtual_slots.restore_mbps` #: ou o medido do par AMD (950 MB/s). t2728: com o cofre em cascata e a medicao por nivel #: ligada, o valor MEDIDO daquele nivel (SSD x tank) tem precedencia sobre este. |
| `write_mbps` | `float` | `0` | t2728 (sugestao #1 da t2724): MB/s da **escrita** da copia fria. `0` (default) = custo #: de escrita fora do score (comportamento da t2724). Com um numero, uma sessao cujo #: prefill evitado nao paga a copia (`benefit_s <= bytes/write_mbps`) sai com `unlink` #: em vez de ocupar o frio. Medido na t2728: SSD ~300 MB/s (t2725), tank ~? (dados #: incompressiveis, `ai_docs/reports/t2728/`). |
| `prefill_tps` | `dict[str, float]` | `{}` | tok/s de prefill por produto (`{produto: tok/s}`); 0/vazio = default medido (t2637). |

### `VaultCfg`

Caminho no YAML: `settings.units.scheduler.vault`

Cofre de snapshots v4 do scheduler: TTL, LRU e teto em bytes (t2155).

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `max_bytes` | `int` | `20 * 1024 ** 3` | Parâmetro de `max_bytes` no contexto: Cofre de snapshots v4 do scheduler: TTL, LRU e teto em bytes (t2155). |
| `ttl_s` | `float` | `6 * 3600` | 6 h desde o ultimo acesso |
| `sweep_s` | `float` | `30` | intervalo da varredura no ciclo do scheduler |
| `tmpfs_bytes` | `int` | `0` | t2503/F-298: orcamento explicito do tmpfs (sugestao #7 da t2501). `tmpfs_bytes` = 0 # desliga a validacao de config (o App ainda confere contra `statvfs` e avisa). |
| `handoff_slack_bytes` | `int` | `2 * 1024 ** 3` | folga do handoff legado (t2154) |
| `min_free_bytes` | `int` | `2 * 1024 ** 3` | t2503 passo 0 (b): folga **viva** exigida no tmpfs antes de qualquer save/park do #: cofre. Sem ela o save nao chama a engine: despeja LRU e, se ainda faltar, recusa #: (`no_space`). Em 30/11 18:21 o `/kvslots` chegou a 32/32 GiB e o save caiu em ENOSPC #: (27B e 35B) com 503 para o cliente. `0` desliga a guarda (comportamento anterior). #: O default espelha `settings.low_session_min_free_bytes` (a mesma folga do handoff). |
| `expire_on_contract_change` | `bool` | `false` | t2921/F-523: descarte AUTOMATICO do snapshot cujo `state_layout` nao casa com o que a #: engine do backend anuncia (`_facts_for`) — a troca de build/fork que muda o formato de #: estado deixa blobs que nunca voltam ocupando o tmpfs de 32 GiB (blob 130k do Qwen4 = #: 2 GB). OFF por padrao: a expiracao automatica apaga arquivo sem ninguem pedir, entao #: ela e' o passo 2 do procedimento de promocao, nao o default. Desligada, o pool ainda #: CONTA e LOGA o obsoleto (`pool_scheduler_vault_stale_snapshots`, `vault.purge.auto`) e #: o descarte fica com `POST /pool/vault/purge`. |
| `index` | [`VaultIndexCfg`](#vaultindexcfg) | `VaultIndexCfg()` | Parâmetro de `index` no contexto: Cofre de snapshots v4 do scheduler: TTL, LRU e teto em bytes (t2155). |
| `cold` | [`VaultColdCfg`](#vaultcoldcfg) | `VaultColdCfg()` | Parâmetro de `cold` no contexto: Cofre de snapshots v4 do scheduler: TTL, LRU e teto em bytes (t2155). |
| `retention` | [`VaultRetentionCfg`](#vaultretentioncfg) | `VaultRetentionCfg()` | t2716 #4: criterio de retencao quente (ativo ou alta chance de hit, N longas). |
| `pool` | [`VaultPoolCfg`](#vaultpoolcfg) | `VaultPoolCfg()` | t2724 #1: orcamento unico do tmpfs por classes (flag OFF = conta da t2720). |
| `value` | [`VaultValueCfg`](#vaultvaluecfg) | `VaultValueCfg()` | t2724 #2: retencao por valor (`score` por prefill-segundos por byte); flag OFF = LRU. |

### `VirtSlotsCfg`

Caminho no YAML: `settings.units.scheduler.virtual_slots`

G4b/t2299: N sessoes acima de `np` (sessoes virtuais), DESLIGADO por padrao.

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `enabled` | `bool` | `false` | Parâmetro de `enabled` no contexto: G4b/t2299: N sessoes acima de `np` (sessoes virtuais), DESLIGADO por padrao. |
| `host_cap_bytes` | `int` | `0` | 0 = teto do cofre (vault.max_bytes) |
| `min_park_tokens` | `int` | `4096` | t2503 passo 0 (a): sessao menor que isto **nao** e' estacionada no cofre — o slot e' #: liberado sem save. O Hermes faz ~100 chamadas one-shot/2 h (prompt ~560 tokens) e cada #: uma virava uma sessao que estacionava ~200 MB (o overhead fixo de 188,5 MiB do 35B #: medido na t2311): 61 arquivos = 13,6 GiB de tmpfs em 30/11. `0` desliga a regra #: (comportamento anterior) e tokens desconhecidos (0) tambem nao sao descartados. |
| `max_park_bytes` | `int` | `3758096384` | Teto por sessao despejada (0 = sem teto). Default = pior caso medido do 35B: o slot #: cheio (262 144 tokens) tem 3 433 MiB de snapshot (`188,5 MiB + 12 980 B/token`) e #: volta em ~3,8 s (~950 MB/s); 3,5 GiB = 3 758 096 384 B cobrem o teto com folga. |
| `restore_mbps` | `float` | `950` | medido no par AMD (J1/t2311); 0 = perfil abaixo |
| `save_mbps` | `float` | `1030` | medido no par AMD (J1/t2311) |
| `profile` | `str` | `''` | "amd_pair" \| "3090" \| "backend-e" \| "cross" (vazio = amd_pair) |
| `kv_bytes_per_token` | `int` | `0` | 0 = forma do produto (35B/27B) |
| `backends` | `list[str]` | `[]` | vazio = todas as placas |
| `products` | `list[str]` | `[]` | vazio = todos os produtos |
| `refuse_on_save_failure` | `bool` | `true` | save do despejo falhou => recusa, nao perde KV |
| `kv_bytes_products` | `dict[str, dict]` | `{}` | t2616/C7: forma do snapshot v4 **por produto** — `{produto: {base_bytes, bytes_per_token}}` #: (aceita tambem `draft_bytes`, somado ao termo fixo). Sem isto o modelo de `kv_bytes` so' #: conhece 35B (`188,5 MiB + 12 980 B/token`) e 27B (`34 816 B/token`), entao um produto com #: outra forma (Inkling: `17 KiB/token` de KV nao-SWA + ~265 MiB fixos + ~16,6 MiB do draft) #: era estimado pelo modelo ERRADO: a admissao liberava espaco que o arquivo real nao cabia #: (ENOSPC do `/kvslots`) e o `max_park_bytes` recusava o park de um slot cheio #: (`too_large`), degradando a sessao para prefill frio em silencio. Produto ausente aqui #: cai nos modelos medidos de 35B/27B (`kv_bytes_per_token` para os demais). |
| `max_park_bytes_products` | `dict[str, int]` | `{}` | t2616/C7: teto do park **por produto** (`{produto: bytes}`). `max_park_bytes` continua #: sendo o teto global (default = pior caso medido do 35B, 3,5 GiB); um produto cujo slot #: cheio nao cabe nesse teto declara o proprio (Inkling 131k = 4,63 GiB no limite superior). |
| `reconcile_timeout_s` | `float` | `5` | t2446/F-148: prazo de **uma** leitura de `/slots` na reconciliacao # (`reconcile_virtual_sessions` -> `slot_view`). Placa/engine ausente que aceita a # conexao TCP e nunca responde nao pode segurar o boot do pool: estourar aqui vale o # mesmo que "nao sei" (`None`), a placa fica **pendente** e o laco de saude repete. # 0 desliga o prazo (comportamento anterior a t2446). |
| `boot_timeout_s` | `float` | `20` | t2446/F-148: prazo **total** da reconciliacao no boot (`App._start`). Sem ele, um # parque com N placas mudas somaria `reconcile_timeout_s` por placa e ainda atrasaria a # subida. Estourar encerra a reconciliacao com as placas nao lidas PENDENTES (nunca # "ok"). 0 desliga o prazo total. |
| `reconcile_parallel` | `bool` | `true` | t2460/F-151: reconcilia as placas **em paralelo** (uma leitura de `/slots` por placa, # `asyncio.gather`). Com o laco sequencial o tempo era N x `reconcile_timeout_s` e podia # estourar `boot_timeout_s` marcando pendente placa nem tentada; em paralelo e' ~1 x. # `false` volta ao laco sequencial (rollback de deploy). |
| `victim_wait_s` | `float` | `30` | F-687/t2835: **teto em segundos** da espera por vitima ocupada (`victim_busy`). #: A recusa transitoria (a vitima estava num turno em voo) deixa de virar 503 imediato: #: o pedido volta para a fila global e e' reescalonado ate' este teto (ou ate' o prazo #: da fila, o que vier antes). `0` desliga e volta ao 503 imediato de antes; `host_cap` #: continua imediato de qualquer jeito (e' teto de bytes, nao muda em segundos). |
| `victim_wait_retry_s` | `float` | `2` | F-687/t2835: intervalo minimo entre duas tentativas de despacho de um pedido em #: espera por vitima. Sem ele o laco da fila (10 ms) tentaria despejar a vitima ~100x/s. |

### `HealthBridgeCfg`

Caminho no YAML: `settings.units.scheduler.health_bridges[]`

Uma ponte HTTP read-only de saude (R1c/t2156): rx-host :8010 e backend-bz :8011.

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `url` | `str` | `''` | Parâmetro de `url` no contexto: Uma ponte HTTP read-only de saude (R1c/t2156): rx-host :8010 e backend-bz :8011. |
| `engines` | `dict[str, str]` | `{}` | Parâmetro de `engines` no contexto: Uma ponte HTTP read-only de saude (R1c/t2156): rx-host :8010 e backend-bz :8011. |
| `timeout_s` | `float` | `2` | Parâmetro de `timeout_s` no contexto: Uma ponte HTTP read-only de saude (R1c/t2156): rx-host :8010 e backend-bz :8011. |
| `max_age_s` | `float` | `10` | Parâmetro de `max_age_s` no contexto: Uma ponte HTTP read-only de saude (R1c/t2156): rx-host :8010 e backend-bz :8011. |
| `expected_uuid` | `str` | `''` | Parâmetro de `expected_uuid` no contexto: Uma ponte HTTP read-only de saude (R1c/t2156): rx-host :8010 e backend-bz :8011. |
| `min_vram_gib` | `float` | `0.5` | Parâmetro de `min_vram_gib` no contexto: Uma ponte HTTP read-only de saude (R1c/t2156): rx-host :8010 e backend-bz :8011. |
| `absent_after` | `int` | `DEFAULT_BRIDGE_ABSENT_AFTER` | Amostras **sem prova** seguidas para marcar a placa `absent` (>=1; 1 = sem histerese). |
| `absent_hold_s` | `float` | `DEFAULT_BRIDGE_ABSENT_HOLD_S` | Teto de tempo (s) que a ultima amostra boa pode ser mantida viva enquanto o streak #: de falhas nao fecha. Curto de proposito: histerese e' ponte, nao mascara. |

### `SchedulerCfg`

Caminho no YAML: `settings.units.scheduler`

Escalonador global por sessao, estado das placas e migracao any-to-any (R0).

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `enabled` | `bool` | `false` | Parâmetro de `enabled` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `policy` | `str` | `'mode'` | t2941: DONO da troca automatica de setup. `mode` (default) = `units.on_demand` + #: `units.load_switch`, como desde a t2198/t2578. `traffic` = `units.traffic` escolhe o #: perfil pela mistura de demanda (ver `docs/politica-trafego.md`); os outros dois ficam #: inertes e a validacao recusa os tres ligados ao mesmo tempo (dois donos da mesma troca). |
| `modular` | `str` | `'off'` | F-870: planner por placas modulares (`pool_proxy/modular.py`). `off` (default) = nao #: instanciado; `shadow` = decide e loga divergencia; `active` = executa so' alvos que sao #: uma combinacao nomeada (setup de `units.modes`). Bloco de dados: `units.modular`. |
| `modular_slots` | `bool` | `false` | F-936: enable guarded slot actuation and exact boot adoption. Off by default. |
| `max_queue_depth` | `int` | `128` | Parâmetro de `max_queue_depth` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `interactive_timeout_s` | `float` | `120` | Parâmetro de `interactive_timeout_s` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `batch_timeout_s` | `float` | `1800` | Parâmetro de `batch_timeout_s` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `batch_max_wait_boost_s` | `float` | `30` | Parâmetro de `batch_max_wait_boost_s` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `max_consecutive_interactive` | `int` | `4` | Parâmetro de `max_consecutive_interactive` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `migration_saturation_wait_s` | `float` | `5` | Parâmetro de `migration_saturation_wait_s` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `migration_econ` | `dict` | `{}` | MIGRACAO-KV: decisao migrar x recomputar x esperar (`scheduler/migrate_econ.py`). #: Vazio/`mode: off` = comportamento atual. `shadow` so' registra no request-log. |
| `qwen4_pressure_balance` | `bool` | `false` | Parâmetro de `qwen4_pressure_balance` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `qwen4_observed_decode` | `bool` | `false` | F-943: use observed output size for pressure only, never for context admission. |
| `qwen4_agentic_queue_s` | `float` | `0` | F-943: opt-in bounded queue budget for Qwen4 AGENTIC_BATCH (0 = legacy). |
| `qwen4_spillover_wait_s` | `float` | `5` | Parâmetro de `qwen4_spillover_wait_s` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `qwen4_affinity_idle_s` | `float` | `120` | Parâmetro de `qwen4_affinity_idle_s` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `qwen4_affinity_hysteresis_s` | `float` | `0.5` | Parâmetro de `qwen4_affinity_hysteresis_s` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `allow_cold_fallback` | `bool` | `true` | Parâmetro de `allow_cold_fallback` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `checkpoint_on_turn` | `bool` | `true` | Parâmetro de `checkpoint_on_turn` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `checkpoint_limits` | `dict[str, dict]` | `{}` | t2616/C8: teto/intervalo do checkpoint pos-turno **por produto** — #: `{produto: {max_bytes, min_interval_s}}`. `checkpoint_on_turn: true` grava um save #: COMPLETO por turno (`scheduler/vault.py::complete_turn`); num slot de 131k do Inkling o #: blob e' 2,4–4,6 GiB, e o tmpfs do `/kvslots` tem 32 GiB compartilhados — um punhado de #: turnos enche o cofre (o ENOSPC de 30/11). Com o teto, o checkpoint e' PULADO com log e #: contador (`scheduler_vault_saves{result="refused",reason="precheck"}`): o KV segue em #: VRAM e o proximo despejo/troca de setup salva de novo, como antes do turno. #: `min_interval_s` limita a frequencia do save completo (0 = todo turno). |
| `checkpoint_defer_busy` | `bool` | `false` | Politica 1 (T5, OFF): adia o save do turno com fila/vizinho na placa |
| `checkpoint_defer_max_s` | `float` | `60` | Teto (s) sem copia sob vizinho/fila (0 = salva sempre) |
| `checkpoint_idle_delay_s` | `float` | `0` | Prazo (s) sem novo uso com a placa ociosa (0 = imediato) |
| `require_engine_on_gpu` | `bool` | `true` | Parâmetro de `require_engine_on_gpu` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `health_fail_closed` | `bool` | `false` | Parâmetro de `health_fail_closed` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `rx_thermal_gate` | `bool` | `true` | Parâmetro de `rx_thermal_gate` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `rx_thermal_power_cap_w` | `float` | `238` | Parâmetro de `rx_thermal_power_cap_w` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `rx_thermal_sclk_mhz` | `int` | `2075` | Parâmetro de `rx_thermal_sclk_mhz` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `rx_thermal_sclk_levels` | `list[str]` | `['2']` | t2160: niveis de `pp_dpm_sclk` que contam como regime nominal. O indice do topo varia # com driver/kernel (t2143: nivel 1 neste host), entao aceitar so "2" reprovava a placa # em todo pico de clock e o scheduler a via ABSENT (migracao `board_down` espuria). "S" # (repouso) continua aceito por codigo e um nivel fora da lista ainda vale pelo MHz. |
| `rx_thermal_units` | `list[str]` | `['u-rx']` | Parâmetro de `rx_thermal_units` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `rx_sysfs_root` | `str` | `''` | Parâmetro de `rx_sysfs_root` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `rx_expected_uuid` | `str` | `''` | Parâmetro de `rx_expected_uuid` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `gpu_log_paths` | `dict[str, str]` | `{}` | Parâmetro de `gpu_log_paths` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `gpu_vram_min_gib` | `float` | `0.5` | Parâmetro de `gpu_vram_min_gib` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `health_bridge_url` | `str` | `''` | R1a: ponte HTTP read-only no rx-host (sysfs da RX + estado das engines). Quando # preenchida, o pool-proxy le a saude/termica dela em vez do sysfs local (que o # control-host nao monta). `health_bridge_engines` mapeia backend do pool -> unit do rx-host. |
| `health_bridge_engines` | `dict[str, str]` | `{}` | Parâmetro de `health_bridge_engines` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `health_bridge_timeout_s` | `float` | `2` | Parâmetro de `health_bridge_timeout_s` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `health_bridge_max_age_s` | `float` | `10` | Parâmetro de `health_bridge_max_age_s` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `health_bridge_expected_uuid` | `str` | `''` | Parâmetro de `health_bridge_expected_uuid` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `health_bridge_absent_after` | `int` | `DEFAULT_BRIDGE_ABSENT_AFTER` | t2413/F-086: histerese do coletor da ponte tambem na forma ANTIGA (uma ponte). # Os mesmos knobs por ponte em `HealthBridgeCfg.absent_after`/`absent_hold_s`. |
| `health_bridge_absent_hold_s` | `float` | `DEFAULT_BRIDGE_ABSENT_HOLD_S` | Parâmetro de `health_bridge_absent_hold_s` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `health_bridges` | `list[HealthBridgeCfg]` | `[]` | t2156/R1c: forma MULTIPLA da ponte (uma por maquina de GPU). A forma antiga # (`health_bridge_*` acima) continua valendo para uma unica ponte; quando as duas # aparecem, `health_bridges` manda e a antiga e ignorada (validado em `validate.py`). |
| `gpu_queue_sources` | `dict[str, str]` | `{}` | gpu-run: unidade -> nome da placa em settings.testjobs.boards (executor HTTP). |
| `gpu_window_restore_s` | `float` | `30` | Parâmetro de `gpu_window_restore_s` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `gpu_window_unknown_retry_s` | `int` | `60` | Parâmetro de `gpu_window_unknown_retry_s` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `gpu_window_poll_s` | `float` | `0.5` | t2275: coalescencia minima entre duas leituras NAO forçadas das filas nativas # (o worker do scheduler roda a cada 250 ms e cada request tambem observa). As # portas que podem subir/descer engine (`switch_setup`, `/pool/gpu-window`) # leem SEMPRE com force, entao o piso de frescor continua sendo o do ACK. |
| `gpu_window_demand_hold_s` | `float` | `90` | t2318 (adendo do dono): o failover passa a ser SOB DEMANDA. Ticket na RX nao sobe # mais o 35B na 3090 por si so; quem dispara o deslocamento e' uma REQUISICAO do 35B # que chega durante a janela. O primeiro pedido espera a troca (em fila) em vez de # levar 503 enquanto houver plano — `gpu_window_demand_hold_s` e' o teto dessa espera. # F-056: troca medida 22,8 s + admissão |
| `gpu_window_idle_return_s` | `float` | `300` | A volta ao 27B na 3090 tambem e' sob demanda: exige `idle_s` sem pedido do 35B E um # pedido do 27B. Enquanto ninguem pedir o 27B, o 35B pode ficar na placa. |
| `gpu_window_products` | `dict[str, dict]` | `{}` | produto -> {priority, min_ctx, min_np, enabled, allow_displace} |
| `request_id_ttl_s` | `float` | `300` | Parâmetro de `request_id_ttl_s` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `request_id_max_entries` | `int` | `4096` | Parâmetro de `request_id_max_entries` no contexto: Escalonador global por sessao, estado das placas e migracao any-to-any (R0). |
| `vault` | [`VaultCfg`](#vaultcfg) | `VaultCfg()` | t2155/R1d: cofre de snapshots v4 (TTL 6 h, teto 20 GiB, LRU por ultimo acesso). |
| `virtual_slots` | [`VirtSlotsCfg`](#virtslotscfg) | `VirtSlotsCfg()` | G4b/t2299: sessoes virtuais acima de `np` (flag OFF por padrao; ver VirtSlotsCfg). |

### `ActuatorEngineCfg`

Caminho no YAML: `settings.units.actuator.engines.<chave>`

Uma engine que o pool sabe subir/descer (t2160): backend -> (host ssh, unit).

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `host` | `str` | `''` | Parâmetro de `host` no contexto: Uma engine que o pool sabe subir/descer (t2160): backend -> (host ssh, unit). |
| `unit` | `str` | `''` | Parâmetro de `unit` no contexto: Uma engine que o pool sabe subir/descer (t2160): backend -> (host ssh, unit). |

### `ActuatorCfg`

Caminho no YAML: `settings.units.actuator`

Atuador de engines da troca de setup (t2160). Desligado por padrao.

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `enabled` | `bool` | `false` | Parâmetro de `enabled` no contexto: Atuador de engines da troca de setup (t2160). Desligado por padrao. |
| `start_timeout_s` | `float` | `300` | espera o /health da engine nova |
| `stop_timeout_s` | `float` | `150` | espera a unit sair (SIGTERM gracioso) |
| `action_timeout_s` | `float` | `90` | teto de cada `engine-ctl unit <action>` |
| `command` | `list[str]` | `['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', '{host}', 'unit', '{action}', '{unit}']` | argv com `{host}`, `{action}` (start\|stop) e `{unit}`; nunca passa por shell. |
| `engines` | `dict[str, ActuatorEngineCfg]` | `{}` | Parâmetro de `engines` no contexto: Atuador de engines da troca de setup (t2160). Desligado por padrao. |

### `OnDemandSetupCfg`

Caminho no YAML: `settings.units.on_demand.profiles[]`

Um PERFIL da troca automatica de setup por demanda (t2198/P1; lista na t2317).

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `enabled` | `bool` | `false` | Parâmetro de `enabled` no contexto: Um PERFIL da troca automatica de setup por demanda (t2198/P1; lista na t2317). |
| `product` | `str` | `''` | produto cuja demanda dispara a troca (ex.: flashnext) |
| `setup` | `str` | `''` | setup de destino (ex.: S-FN) |
| `back_setup` | `str` | `''` | setup de volta (vazio = `units.default_mode`) |
| `wait_s` | `float` | `900` | Prazo do pedido que espera a troca na fila global. Tem de cobrir a troca medida # (~300 s quando a 3090 esta ocupada, t2191 §4) e ficar abaixo do timeout do cliente # (LiteLLM `request_timeout: 1200`). |
| `dwell_s` | `float` | `0` | a demanda espera isto antes de pedir a troca (0 = ja) |
| `defer_max_s` | `float` | `120` | Teto da espera pelo setup atual ficar sem trabalho nos produtos que ele perde # (ex.: turno de 35B em voo): passado isto, troca de qualquer forma. |
| `min_dwell_s` | `float` | `60` | tempo minimo no setup de destino antes de voltar |
| `idle_s` | `float` | `600` | ociosidade no setup de destino antes de voltar |
| `hold` | `bool` | `true` | t2317: `hold=false` responde 503 + Retry-After e troca em segundo plano; a demanda # sobrevive `demand_ttl_s` (tempo maximo para a troca terminar e o cliente voltar). |
| `retry_after_s` | `int` | `30` | Parâmetro de `retry_after_s` no contexto: Um PERFIL da troca automatica de setup por demanda (t2198/P1; lista na t2317). |
| `demand_ttl_s` | `float` | `600` | Parâmetro de `demand_ttl_s` no contexto: Um PERFIL da troca automatica de setup por demanda (t2198/P1; lista na t2317). |
| `back_demand_persist_s` | `float` | `AUTO` | ---- t2487: histerese da VOLTA (anti-flap) -------------------------------- # O incidente de 29/11 (4 trocas medidas em 9 min, 74-118 s cada) tem uma causa unica: # um pedido do produto do setup de VOLTA que entra na fila durante o setup novo (o 35B # que o `hold` segura por `wait_s`) derrubava o setup assim que `min_dwell_s` passava — # `idle_s` nunca chegava a valer. Os tres campos abaixo sao o custo da troca cobrado # de quem pede a volta; zero em todos eles = comportamento antigo (t2198/t2317). #: A volta por demanda do setup de volta (`on-demand-back`) so' acontece quando essa #: demanda JA' esta' na fila ha' pelo menos isto (persistencia real, nao um turno #: isolado). E' a idade do pedido mais antigo do produto de volta, nao "desde que o #: ciclo olhou". `0` = volta no primeiro ciclo apos `min_dwell_s` (comportamento antigo). #: F-239/t2514: o default e' **auto** (`-1`) — em perfil `hold: false` vale #: `2 * min_dwell_s`; em `hold: true` vale 0 (o comportamento da t2317, inalterado). |
| `back_min_idle_s` | `float` | `AUTO` | A volta (por demanda OU por ociosidade) tambem espera o produto EXCLUSIVO do setup #: atual ficar isto sem uso: nao se derruba uma sessao viva do dono por um turno de #: outro produto. `0` = nao olha o uso. F-239/t2514: default **auto** (`-1`) — em #: `hold: false` vale `min_dwell_s`; em `hold: true` vale 0. |
| `min_switch_interval_s` | `float` | `AUTO` | Piso de tempo entre DUAS trocas automaticas deste perfil, contado do FIM da #: anterior; vale nas duas direcoes. 0 = desligado. Ver `flap_*` para o cooldown. #: F-239/t2514: default **auto** (`-1`) — em `hold: false` vale `retry_after_s` (quem #: ja' aceita 503 + Retry-After nunca deve pagar duas trocas dentro do prazo que ele #: mesmo promete); em `hold: true` vale 0. |
| `flap_window_s` | `float` | `900` | Detector de flapping: mais de `flap_max_switches` trocas em `flap_window_s` sao #: flapping (a definicao operacional da metrica, 2 em 15 min). Ao disparar, a ENTRADA #: no setup sob demanda fica bloqueada `flap_cooldown_s`: quem manda no parque e' a #: producao (`back_setup`) e o cliente do produto sob demanda leva o 503 + Retry-After #: que o perfil ja' declara. 0 = sem cooldown. |
| `flap_max_switches` | `int` | `2` | Parâmetro de `flap_max_switches` no contexto: Um PERFIL da troca automatica de setup por demanda (t2198/P1; lista na t2317). |
| `flap_cooldown_s` | `float` | `0` | Parâmetro de `flap_cooldown_s` no contexto: Um PERFIL da troca automatica de setup por demanda (t2198/P1; lista na t2317). |
| `extra_setups` | `list[str]` | `[]` | t2839: setups ALEM do par (`back_setup`/`setup`) de onde este perfil pode ser #: acordado. Serve a cadeia de presets do MESMO produto: com o parque no `S-INK-35` #: (preset padrao do Inkling) um pedido grande precisa montar o `S-INK-LONG` direto — #: sem isto o `_decide` so age a partir do `back_setup` (S-MIX) e o pedido leva 503. #: Vazio = comportamento anterior (so' o par). |
| `back_prev` | `bool` | `false` | t2839: a VOLTA devolve o parque ao setup de onde este perfil foi montado, quando ele #: for um dos `extra_setups` (ex.: de `S-INK-35` para `S-INK-LONG` e de volta ao #: `S-INK-35`, nao ao `S-MIX`): sem isso, cada turno pequeno depois de um longo pagaria #: DUAS trocas. `False` = sempre o `back_setup` (comportamento anterior). #: (t2840: quando a montagem foi no `fallback_setup`, a volta por `back_prev` continua #: sendo o `back_setup` — o fallback e' alternativa de entrada, nao degrau de preset.) |
| `fallback_setup` | `str` | `''` | t2840 (F-522): setup ALTERNATIVO de ENTRADA quando a placa do `setup` esta' cercada #: por janela `gpu-run`; mesmo produto/`back_setup`, volta por `idle_s`/`on-demand-back`. #: Vazio = comportamento anterior (so' o `setup`); compoe com `extra_setups`/`back_prev` #: da t2839 (o fallback e' alternativa de entrada, nao degrau de preset). |
| `entry_min_switch_interval_s` | `float` | `-1` | ---- fila-pool-switch (09/12): alavancas do tempo de troca, todas opt-in ---------- #: Piso so' da ENTRADA no setup sob demanda, contado do fim da troca anterior. `-1` = #: usa `min_switch_interval_s` (comportamento anterior). Medido 09/12 19:20-19:24: a #: volta `on-demand-back` (35B) terminou e o pedido de Qwen4 esperou 280 s pelo piso de #: 300 s; a VOLTA continua com o piso cheio (protege a producao), a ENTRADA nao. |
| `retry_after_estimate` | `bool` | `false` | `Retry-After` ESTIMADO (piso/cooldown que falta + mediana das trocas de entrada #: medidas neste processo, ou `switch_estimate_s` sem medida), limitado a #: [`retry_after_min_s`, `retry_after_s`] — o cooldown de flapping continua vencendo. #: `False` = o numero fixo `retry_after_s` (comportamento anterior). |
| `retry_after_min_s` | `float` | `15` | Parâmetro de `retry_after_min_s` no contexto: Um PERFIL da troca automatica de setup por demanda (t2198/P1; lista na t2317). |
| `switch_estimate_s` | `float` | `90` | Parâmetro de `switch_estimate_s` no contexto: Um PERFIL da troca automatica de setup por demanda (t2198/P1; lista na t2317). |
| `prefetch_on_hold` | `bool` | `false` | Aquece o GGUF dos placements do setup de entrada (page cache do CT) assim que ha' #: demanda BLOQUEADA (piso, `defer_max_s`, flapping): a troca que vier depois paga o #: prefetch quente (~4-5 s) e nao o frio (~16 s medidos no S-Q4). `False` = so' o #: prefetch da propria troca (t2841). |

### `OnDemandCfg`

Caminho no YAML: `settings.units.on_demand`

Bloco `units.on_demand` (t2198/P1; lista de perfis na t2317).

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `enabled` | `bool` | `false` | Parâmetro de `enabled` no contexto: Bloco `units.on_demand` (t2198/P1; lista de perfis na t2317). |
| `profiles` | `list[OnDemandSetupCfg]` | `[]` | Parâmetro de `profiles` no contexto: Bloco `units.on_demand` (t2198/P1; lista de perfis na t2317). |

### `LoadSwitchCfg`

Caminho no YAML: `settings.units.load_switch`

Bloco `units.load_switch` — troca de setup dirigida por CARGA (F-416/t2578).

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `enabled` | `bool` | `false` | Parâmetro de `enabled` no contexto: Bloco `units.load_switch` — troca de setup dirigida por CARGA (F-416/t2578). |
| `mode` | `str` | `'shadow'` | `shadow` (default) = so' decide e registra; `active` = executa a troca. |
| `product` | `str` | `''` | Produto sobrecarregado (ex.: `27b`). |
| `setup` | `str` | `''` | Setup de sobrecarga (ex.: `S-AG`: o 27B ganha a segunda placa). |
| `back_setup` | `str` | `''` | Setup de volta (vazio = `units.default_mode`). |
| `window_s` | `float` | `300` | ---- a janela de medicao --------------------------------------------- #: Tamanho da janela deslizante do sinal (fila/despejos). |
| `sample_s` | `float` | `5` | Intervalo minimo entre duas amostras (o ciclo do scheduler e' 0,25 s). |
| `min_samples` | `int` | `12` | Amostras minimas na janela para a condicao poder valer (janela recem-aberta nao decide). |
| `busy_ratio` | `float` | `0.85` | Ocupacao MEDIA dos slots do produto na janela (1,0 = todos os slots ocupados em #: todas as amostras). E' o sinal de saturacao: com np 2, 0,85 = quase sempre cheio. |
| `queue_wait_s` | `float` | `15` | Idade minima (s) do pedido mais antigo do produto na fila para contar como sobrecarga. |
| `queue_depth` | `int` | `1` | Profundidade minima da fila do produto para contar como sobrecarga (`queue_wait_s` E isto). |
| `evictions` | `int` | `1` | Despejos de KV do produto DENTRO da janela que ja' contam como sobrecarga. Conta os #: dois caminhos: o despejo unificado e o REUSO DE SLOT (t2823/F-516), que e' o que a viva #: faz. Com o reuso contado, 1 despejo em 300 s da' ~11 decisoes/semana (mais que o #: criterio 3 do runbook); 5 = 3,2/semana na janela de 03-07/12. |
| `confirm_s` | `float` | `120` | ---- histerese e cooldown -------------------------------------------- #: A condicao de sobrecarga tem de valer por isto, sem interrupcao, antes de trocar. |
| `lost_idle_s` | `float` | `120` | Ociosidade exigida dos produtos que o setup de destino PERDE (35B): sem turno em voo, #: sem pedido na fila e sem uso ha' `lost_idle_s`. |
| `cooldown_s` | `float` | `900` | Piso entre duas trocas automaticas deste bloco (fim de uma ate' o inicio da outra). |
| `min_dwell_s` | `float` | `300` | Tempo minimo no setup de sobrecarga antes de qualquer volta. |
| `return_calm_s` | `float` | `300` | Condicao de sobrecarga FALSA por isto (continuamente) conta como "acalmou". |
| `return_queue_idle_s` | `float` | `30` | Fila do produto vazia por isto antes de voltar. |
| `return_demand_s` | `float` | `30` | Demanda do produto perdido (503 `setup_unavailable` repetido) por isto pede a volta. |
| `return_demand_hits` | `int` | `2` | Recusas minimas do produto perdido DENTRO da janela para a volta por demanda (o #: cliente recebe `Retry-After: 30`, entao repetir e' o comportamento esperado). |
| `max_hold_s` | `float` | `1800` | Teto de permanencia no modo de sobrecarga: passado isto, volta mesmo com o 27B cheio #: (o 35B nao pode ficar fora do parque indefinidamente). 0 = sem teto. |
| `floor_ctx` | `int` | `0` | ---- piso do produto perdido ----------------------------------------- #: ctx POR SLOT minimo do produto perdido no setup de destino e no de volta (0 = sem piso). |
| `floor_np` | `int` | `0` | np minimo do backend do produto perdido (0 = sem piso). |

### `TrafficProfileCfg`

Caminho no YAML: `settings.units.traffic.profiles[]`

Um PERFIL da politica por TRAFEGO (t2941): um setup e os produtos que ele "serve".

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `setup` | `str` | `''` | Setup do parque que este perfil monta (tem de existir em `units.modes`). |
| `products` | `list[str]` | `[]` | Produtos que o perfil se propoe a servir (todos precisam de placement no setup). |
| `priority` | `int` | `0` | Desempate entre perfis que servem a MESMA mistura (maior vence; 0 = ordem declarada). |

### `TrafficCfg`

Caminho no YAML: `settings.units.traffic`

Bloco `units.traffic` — perfil de setup escolhido pelo TRAFEGO (t2941).

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `mode` | `str` | `'shadow'` | `shadow` (default) = decide e registra; `active` = executa a troca. |
| `profiles` | `list[TrafficProfileCfg]` | `[]` | Perfis declarados (setup + produtos que ele serve). Sem perfil para a mistura ativa #: a politica NAO troca: publica `blocked_by` e espera (nunca inventa um alvo). |
| `rest_setup` | `str` | `''` | Setup de REPOUSO (trafego zero). Vazio = "sem trafego, fica onde esta" — o unico #: papel que sobra para o que hoje se chama `units.default_mode` (ver o desenho, §7). |
| `window_s` | `float` | `300` | ---- janela de demanda ----------------------------------------------- #: Tamanho da janela deslizante do sinal (requisicoes/tokens/sessoes por produto). |
| `sample_s` | `float` | `5` | Intervalo minimo entre duas amostras (o ciclo do scheduler e' 0,25 s). |
| `min_samples` | `int` | `12` | Amostras minimas na janela para ela poder decidir (janela recem-aberta nao decide). |
| `share_min` | `float` | `0.9` | Fracao do trafego acima da qual UM produto DOMINA a janela: o resto e' ruido e o #: parque vai para o perfil solo-maximo dele. Com 0,9 um pedido isolado de outro produto #: em ~10 nao muda o perfil; com 0,75 muda (a matriz passa a pedir um compartilhado). |
| `active_min_share` | `float` | `0.1` | Fracao MINIMA para um produto contar como ATIVO. 0,1 = 1 pedido em 10 ja' e' trafego #: de verdade (o que separa "so' Qwen4" de "Qwen4 com um cliente de 27B pegando carona"). |
| `solo_min_requests` | `int` | `1` | Requisicoes minimas do produto na janela para ele contar como ativo (0 pedido, 0 #: demanda: um produto que ninguem chamou nao "vence" por divisao de zero). |
| `unserved_min` | `int` | `1` | Recusas (`503 setup_unavailable`) do produto na janela que ja' contam como demanda, #: mesmo sem pedido admitido (o cliente que repete esta' pedindo o produto). |
| `settle_s` | `float` | `120` | ---- histerese e custo ------------------------------------------------- #: A mistura alvo tem de se manter a MESMA por isto antes de pedir a troca. |
| `idle_s` | `float` | `900` | Trafego zero por isto devolve o parque ao `rest_setup` (vazio = nunca volta). |
| `cooldown_s` | `float` | `900` | Piso entre duas trocas automaticas desta politica, contado do FIM da anterior, nas #: DUAS direcoes. Default = 3x o pior ciclo medido sem gate termico (92,5 s, t2932 §7). |
| `min_dwell_s` | `float` | `300` | Tempo minimo no setup atual antes de qualquer troca (cobre o prefill de 250k na #: ponta curta, t2934 §1). |
| `max_hold_s` | `float` | `1800` | Teto de permanencia: passado isto no setup atual, a troca deixa de exigir #: `settle_s` completo (ainda passa por cooldown/min_dwell/flap). |
| `live_grace_s` | `float` | `600` | Sessao viva de produto que o alvo NAO serve bloqueia a troca se foi usada ha' menos #: que isto (prioridade da sessao viva sobre a politica). |
| `flap_max_swaps` | `int` | `4` | Anti-flap: acima de `flap_max_swaps` trocas em `flap_window_s` a politica declara #: flapping e so' aceita `rest_setup` por `flap_cooldown_s`. |
| `flap_window_s` | `float` | `3600` | Parâmetro de `flap_window_s` no contexto: Bloco `units.traffic` — perfil de setup escolhido pelo TRAFEGO (t2941). |
| `flap_cooldown_s` | `float` | `1800` | Parâmetro de `flap_cooldown_s` no contexto: Bloco `units.traffic` — perfil de setup escolhido pelo TRAFEGO (t2941). |
| `switch_cost_s` | `dict[str, float]` | `{}` | ---- fila-pool-switch C2: custo de troca MEDIDO por par de setups ---------------- #: Duracao medida da troca `A>B` em segundos (mediana do A1 de 09/12). Vazio = sem #: custo (comportamento anterior: so' o `cooldown_s` fixo). |
| `cooldown_cost_mult` | `float` | `0` | Com custo conhecido do par `atual>alvo`, o cooldown efetivo e' #: `max(cooldown_min_s, cooldown_cost_mult * custo)`, limitado por `cooldown_s`. #: 0 = desligado (cooldown fixo `cooldown_s`). |
| `cooldown_min_s` | `float` | `120` | Parâmetro de `cooldown_min_s` no contexto: Bloco `units.traffic` — perfil de setup escolhido pelo TRAFEGO (t2941). |
| `fallback_on_demand` | `bool` | `false` | ---- fila-pool-switch C3: ativacao controlada --------------------------------- #: Em `mode: active`, deixa o `units.on_demand` declarado e DORMENTE como rede: depois #: de `fallback_misses` erros SEGUIDOS (produto com demanda recusada esperando mais que #: `miss_wait_s` sem o parque servir) a politica volta a ser sombra e o `on_demand` #: reassume. `fallback_recover_s` > 0 religa o modo ativo depois desse tempo (0 = so' #: com restart). `False` = dono unico (validacao recusa `on_demand` ligado junto). |
| `fallback_misses` | `int` | `3` | Parâmetro de `fallback_misses` no contexto: Bloco `units.traffic` — perfil de setup escolhido pelo TRAFEGO (t2941). |
| `miss_wait_s` | `float` | `180` | Parâmetro de `miss_wait_s` no contexto: Bloco `units.traffic` — perfil de setup escolhido pelo TRAFEGO (t2941). |
| `fallback_recover_s` | `float` | `0` | Parâmetro de `fallback_recover_s` no contexto: Bloco `units.traffic` — perfil de setup escolhido pelo TRAFEGO (t2941). |

### `UnitsCfg`

Caminho no YAML: `settings.units`

Router de unidade (R7): unidades, modos de bloco, produtos, admissao e handoff v4.

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `enabled` | `bool` | `false` | Parâmetro de `enabled` no contexto: Router de unidade (R7): unidades, modos de bloco, produtos, admissao e handoff v4. |
| `default_mode` | `str` | `'M-sep'` | Parâmetro de `default_mode` no contexto: Router de unidade (R7): unidades, modos de bloco, produtos, admissao e handoff v4. |
| `units` | `dict[str, UnitCfg]` | `{}` | Parâmetro de `units` no contexto: Router de unidade (R7): unidades, modos de bloco, produtos, admissao e handoff v4. |
| `modes` | `dict[str, ParkModeCfg]` | `{}` | Parâmetro de `modes` no contexto: Router de unidade (R7): unidades, modos de bloco, produtos, admissao e handoff v4. |
| `products` | `dict[str, ProductCfg]` | `{}` | Parâmetro de `products` no contexto: Router de unidade (R7): unidades, modos de bloco, produtos, admissao e handoff v4. |
| `policy` | [`UnitModePolicy`](#unitmodepolicy) | `UnitModePolicy()` | Parâmetro de `policy` no contexto: Router de unidade (R7): unidades, modos de bloco, produtos, admissao e handoff v4. |
| `admission` | [`AdmissionCfg`](#admissioncfg) | `AdmissionCfg()` | Parâmetro de `admission` no contexto: Router de unidade (R7): unidades, modos de bloco, produtos, admissao e handoff v4. |
| `handoff` | [`HandoffV4Cfg`](#handoffv4cfg) | `HandoffV4Cfg()` | Parâmetro de `handoff` no contexto: Router de unidade (R7): unidades, modos de bloco, produtos, admissao e handoff v4. |
| `scheduler` | [`SchedulerCfg`](#schedulercfg) | `SchedulerCfg()` | Parâmetro de `scheduler` no contexto: Router de unidade (R7): unidades, modos de bloco, produtos, admissao e handoff v4. |
| `actuator` | [`ActuatorCfg`](#actuatorcfg) | `ActuatorCfg()` | t2160: atuador de engines para a troca de setup (desligado = so fence, como antes). |
| `on_demand` | [`OnDemandCfg`](#ondemandcfg) | `OnDemandCfg()` | t2198/P1 + t2317: troca automatica de setup por demanda (S-MIX <-> S-FN, S-MIX <-> # S-INK). Opt-in; `on_demand.profiles` e a lista de perfis (um por produto). |
| `load_switch` | [`LoadSwitchCfg`](#loadswitchcfg) | `LoadSwitchCfg()` | F-416/t2578: troca de setup dirigida por CARGA (S-MIX <-> S-AG sob sobrecarga do # 27B com o 35B ocioso). Opt-in; `mode: shadow` (default) so' decide e registra. |
| `traffic` | [`TrafficCfg`](#trafficcfg) | `TrafficCfg()` | t2941: troca de setup dirigida pelo TRAFEGO (perfil solo-maximo x compartilhado). # Inerte enquanto `scheduler.policy` nao for `traffic`. Em `mode: active` e' dono unico # da troca automatica (a validacao recusa `on_demand`/`load_switch` ligados junto); em # `mode: shadow` roda ao lado deles, que continuam donos (t2942). |
| `modular` | `dict` | `{}` | F-870: bloco CRU `units.modular` (slots/presets/exclusions/weights); traduzido e # validado por `pool_proxy.modular.build_cfg`. Vazio = tudo derivado de `modes`. |
| `mode_min_s` | `float` | `120` | tempo minimo no modo do parque antes de outro bloco |
| `mode_dwell_s` | `float` | `10` | demanda esperando pelo bloco alvo ha quanto tempo |
| `mode_switch_timeout_s` | `float` | `180` | espera maxima de um pedido por produto indisponivel |
| `drain_timeout_s` | `float` | `180` | espera pelos pedidos em voo antes de tomar o bloco |
| `mode_fail_backoff_s` | `float` | `120` | Parâmetro de `mode_fail_backoff_s` no contexto: Router de unidade (R7): unidades, modos de bloco, produtos, admissao e handoff v4. |
| `eval_interval_s` | `float` | `5` | Parâmetro de `eval_interval_s` no contexto: Router de unidade (R7): unidades, modos de bloco, produtos, admissao e handoff v4. |

### `SttOnDemandCfg`

Caminho no YAML: `settings.stt.on_demand`

Sidecar STT na GPU do companheiro, sob demanda (t2437/t2441).

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `enabled` | `bool` | `false` | Parâmetro de `enabled` no contexto: Sidecar STT na GPU do companheiro, sob demanda (t2437/t2441). |
| `url` | `str` | `''` | Parâmetro de `url` no contexto: Sidecar STT na GPU do companheiro, sob demanda (t2437/t2441). |
| `unit` | `str` | `'u-3090'` | Parâmetro de `unit` no contexto: Sidecar STT na GPU do companheiro, sob demanda (t2437/t2441). |
| `companion` | `str` | `'backend-au'` | Parâmetro de `companion` no contexto: Sidecar STT na GPU do companheiro, sob demanda (t2437/t2441). |
| `host` | `str` | `''` | Parâmetro de `host` no contexto: Sidecar STT na GPU do companheiro, sob demanda (t2437/t2441). |
| `service` | `str` | `'whisper-turbo'` | Parâmetro de `service` no contexto: Sidecar STT na GPU do companheiro, sob demanda (t2437/t2441). |
| `setups` | `list[str]` | `['S-MIX']` | Parâmetro de `setups` no contexto: Sidecar STT na GPU do companheiro, sob demanda (t2437/t2441). |
| `idle_s` | `float` | `120` | Parâmetro de `idle_s` no contexto: Sidecar STT na GPU do companheiro, sob demanda (t2437/t2441). |
| `ready_s` | `float` | `4` | Parâmetro de `ready_s` no contexto: Sidecar STT na GPU do companheiro, sob demanda (t2437/t2441). |
| `inference_s` | `float` | `35` | Parâmetro de `inference_s` no contexto: Sidecar STT na GPU do companheiro, sob demanda (t2437/t2441). |
| `wait_s` | `float` | `3` | t2471/D-01 (F-184): 10 -> 3 s. Com o hedge em producao (t2447) o prazo deixou de ser # "prazo + CPU" e virou so' prazo: o CPU fica pronto em 5,5-6,5 s e e' entregue no # instante do prazo. `busy` e' um turno do 27B (segundos, vale esperar) e `window` e' # duracao arbitraria (nao vale), por isso o orcamento tem dois motivos # (`wait_window_s`/`wait_busy_s`, `None` = este valor). 0 desliga a espera de TODOS os # motivos (comportamento da t2437). |
| `wait_window_s` | `float \| None` | `null` | t2471/D-01: orcamento por motivo. `None` = usa `wait_s`; 0 = nao espera por AQUELE # motivo (fallback imediato, como na t2437). |
| `wait_busy_s` | `float \| None` | `null` | Parâmetro de `wait_busy_s` no contexto: Sidecar STT na GPU do companheiro, sob demanda (t2437/t2441). |
| `hedge` | `bool` | `true` | t2447: hedge — dispara a CPU (`ggml-small`) JA' na recusa transitoria (`window`/`busy`) # e espera a GPU em paralelo ate' `wait_s`. Se a placa liberar dentro do prazo a resposta # e' a DA GPU (o CPU erra ~5x mais, t2432), mesmo que o CPU ja' tenha terminado; se nao # liberar, o CPU e' entregue assim que ele termina. `false` volta ao comportamento da # t2441 (esperar e so' depois ir para a CPU). |
| `hedge_gpu_eta_s` | `float` | `0` | t2447: teto opcional da ETA declarada pela fila (`GpuWindows.remaining_s`) para o hedge # valer. 0 = sem limite. Serve para nao pagar o caso "GPU libera perto do fim": com o CPU # ja' pronto e a janela declarando fechar longe, a resposta sai pelo CPU na hora. |
| `idle_policy` | `str` | `'idle'` | t2471/D-02 (F-184): TTL do sidecar quente por POLITICA. `idle` = t2441 (derruba # depois de `idle_s` sem pedido). `window` = mantem quente ate' a janela `gpu-run` # pedir a unidade (e' a janela que precisa da VRAM, nao a ociosidade), com `idle_max_s` # como teto absoluto de seguranca. Em ambos os casos o `fence` (troca de setup, stop) # continua derrubando o sidecar na hora. |
| `idle_max_s` | `float` | `1800` | Parâmetro de `idle_max_s` no contexto: Sidecar STT na GPU do companheiro, sob demanda (t2437/t2441). |
| `name` | `str` | `''` | t2474: nome da perna na cadeia (`X-Pool-STT-Backend` e `/stats.stt.chain`). Vazio = # o nome do servico. A perna primaria precisa continuar respondendo `whisper-turbo` # enquanto houver cliente lendo o header. |
| `probe_url` | `str` | `''` | t2474: PORTAO DA PLACA da perna (default desligado = comportamento da t2437..t2471). # A backend-e do backend-r divide os 16 GiB com o 35B do rx-host: a perna so' sobe se a ponte # read-only publicar `vram_free_mib >= min_free_mib` e `junction_c < max_junction_c` # (e o vigia de juncao sem alerta). Leitura ausente/ilegivel = `gate_unknown` # (fail-closed): a cadeia responde pela proxima perna / CPU. |
| `min_free_mib` | `int` | `0` | Parâmetro de `min_free_mib` no contexto: Sidecar STT na GPU do companheiro, sob demanda (t2437/t2441). |
| `min_free_inflight_mib` | `int` | `0` | t2474: piso de VRAM livre EM VOO (com o sidecar quente). E' outro numero: o piso de #: subida vale ANTES de carregar o modelo (~2 GiB de delta, t2467/t2474); em voo o que #: precisa sobrar e' a reserva do VIZINHO (o 35B). 0 = sem piso em voo. |
| `max_junction_c` | `float` | `0` | Parâmetro de `max_junction_c` no contexto: Sidecar STT na GPU do companheiro, sob demanda (t2437/t2441). |
| `warm_min_free_mib` | `int` | `0` | t2480/F-219: ALERTA de VRAM do COMPANHEIRO com este sidecar quente (MiB; 0 = off). #: E' o mesmo numero da unit do sidecar (`WHISPER_MIN_FREE_MIB=4096` no backend-bz): com o #: sidecar quente ja' consumindo ~2 GiB, abaixo disso o proximo `start` falharia e o 27B #: pode estar a caminho do OOM. So' observa (`pool_stt_leg_warm_vram_low` + warning): nao #: derruba nada — quem derruba o sidecar em voo e' o `min_free_inflight_mib`. |
| `adopt_warm` | `bool` | `false` | t2474: adota um sidecar de TERCEIRO que ja' responde `/health` (staging/medicao ou #: unit gerida fora do pool): nao sobe/derruba, so' usa (com o veto de juncao e o piso #: em voo). `false` (default) = o pool e' o dono do sidecar e reconcilia parando antes. |

### `SttCfg`

Caminho no YAML: `settings.stt`

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `cpu_url` | `str` | `''` | Parâmetro de `cpu_url` no contexto: Configuração do pool-proxy |
| `cpu_timeout_s` | `float` | `260` | Parâmetro de `cpu_timeout_s` no contexto: Configuração do pool-proxy |
| `ffmpeg_path` | `str` | `''` | optional WAV normalization for compressed uploads |
| `upload_timeout_s` | `float` | `30` | Parâmetro de `upload_timeout_s` no contexto: Configuração do pool-proxy |
| `max_file_bytes` | `int` | `25 * 1024 ** 2` | Parâmetro de `max_file_bytes` no contexto: Configuração do pool-proxy |
| `max_requests` | `int` | `4` | Parâmetro de `max_requests` no contexto: Configuração do pool-proxy |
| `on_demand` | [`SttOnDemandCfg`](#sttondemandcfg) | `SttOnDemandCfg()` | Parâmetro de `on_demand` no contexto: Configuração do pool-proxy |
| `backup` | `list[SttOnDemandCfg]` | `[]` | t2474: cadeia de pernas de GPU tentadas DEPOIS de `on_demand`, na ordem declarada # (ex.: `whisper-turbo-backend-e` na backend-e do backend-r). A proxima perna so' e' tentada quando # a anterior recusa/esta' indisponivel; o CPU (`cpu_url`) e' o piso e o hedge (t2447) # dispara a perna da CPU quando TODAS as pernas de GPU recusam. |
| `one_engine` | `bool` | `true` | t2474: regra do dono (29/11) — nunca 3090 e backend-e com o whisper ligado ao mesmo # tempo. `true` (default) faz a perna que vai subir derrubar as outras (`stop`) e # recusar (`exclusive`) se alguma estiver com pedido em voo. `false` so' para medicao # de duas pernas simultaneas. |

### `EmbedOnDemandCfg`

Caminho no YAML: `settings.embed.on_demand`

Embedder (BGE-M3) sob demanda numa placa — t2654.

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `enabled` | `bool` | `false` | Parâmetro de `enabled` no contexto: Embedder (BGE-M3) sob demanda numa placa — t2654. |
| `name` | `str` | `'bge-m3'` | Nome do produto/backend no header `X-Pool-Embed-Backend` e no `/stats`. |
| `url` | `str` | `''` | Parâmetro de `url` no contexto: Embedder (BGE-M3) sob demanda numa placa — t2654. |
| `host` | `str` | `''` | Parâmetro de `host` no contexto: Embedder (BGE-M3) sob demanda numa placa — t2654. |
| `unit` | `str` | `'u-3090'` | Parâmetro de `unit` no contexto: Embedder (BGE-M3) sob demanda numa placa — t2654. |
| `service` | `str` | `'bge-m3-embed-nvidia'` | Parâmetro de `service` no contexto: Embedder (BGE-M3) sob demanda numa placa — t2654. |
| `device` | `str` | `'gpu'` | `gpu` empresta a placa do companheiro (`window`/`busy`/VRAM valem); `cpu` (t2831) nao toca placa nenhuma. |
| `companion` | `str` | `'backend-au'` | Backend do pool que divide a placa: com ele em voo o pedido espera/recusa (vazio em `cpu`). |
| `setups` | `list[str]` | `['S-MIX']` | Setups em que a unit pode rodar (`[]` = sem gate de setup). |
| `idle_s` | `float` | `300` | TTL do embedder quente sem pedido (politica `idle`). |
| `ready_s` | `float` | `20` | Prazo para a unit responder `/health` depois do `start` (carga do GGUF na 3090). |
| `inference_s` | `float` | `15` | Teto de UM POST `/v1/embeddings` no backend (lote grande de texto). |
| `wait_s` | `float` | `20` | Fila curta: orcamento de espera pela CARGA da unit (0 = nao espera). |
| `wait_busy_s` | `float \| None` | `null` | Orcamento por MOTIVO (`None` = herda `wait_s`; 0 = nao espera por aquele motivo). |
| `wait_window_s` | `float \| None` | `0` | Parâmetro de `wait_window_s` no contexto: Embedder (BGE-M3) sob demanda numa placa — t2654. |
| `max_queue` | `int` | `8` | Profundidade da fila de quem chega enquanto a unit carrega (429 acima disso). |
| `retry_after_s` | `int` | `10` | `Retry-After` do 503 de recusa (segundos; a ETA da janela pode aumentar). |
| `idle_policy` | `str` | `'idle'` | Politica do embedder quente: `idle` (t2441) ou `window` (t2471/D-02). |
| `idle_max_s` | `float` | `1800` | Teto absoluto da politica `window` (s). |
| `adopt_warm` | `bool` | `false` | Adota um embedder de TERCEIRO que ja' responde `/health` (nao sobe/derruba). |
| `probe_url` | `str` | `''` | Portao da placa (ponte read-only): VRAM livre antes de carregar e em voo, juncao. |
| `min_free_mib` | `int` | `0` | Parâmetro de `min_free_mib` no contexto: Embedder (BGE-M3) sob demanda numa placa — t2654. |
| `min_free_inflight_mib` | `int` | `0` | Parâmetro de `min_free_inflight_mib` no contexto: Embedder (BGE-M3) sob demanda numa placa — t2654. |
| `max_junction_c` | `float` | `0` | Parâmetro de `max_junction_c` no contexto: Embedder (BGE-M3) sob demanda numa placa — t2654. |
| `warm_min_free_mib` | `int` | `0` | ALERTA de VRAM do companheiro com o embedder quente (MiB; 0 = off). |
| `max_input_tokens` | `int` | `0` | Teto de tokens POR ITEM que a unit aceita (o `-ub` dela; 0 = nao declara; t2831). |
| `fallback` | [`EmbedOnDemandCfg`](#embedondemandcfg) | `null` | Perna ALTERNATIVA (t2831): embedder `device: cpu` que atende quando a primaria recusa ou passa do teto. |

### `EmbedCfg`

Caminho no YAML: `settings.embed`

Produto de embedding do pool (`POST /v1/embeddings`) — t2654.

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `models` | `list[str]` | `['bge-m3']` | Parâmetro de `models` no contexto: Produto de embedding do pool (`POST /v1/embeddings`) — t2654. |
| `dimension` | `int` | `1024` | Parâmetro de `dimension` no contexto: Produto de embedding do pool (`POST /v1/embeddings`) — t2654. |
| `timeout_s` | `float` | `60` | Prazo do cliente (o alias `bge-m3` do LiteLLM usa o MESMO numero): tem de cobrir #: `on_demand.wait_s` + `on_demand.inference_s` — a validacao reprova se nao couber. |
| `max_requests` | `int` | `4` | Parâmetro de `max_requests` no contexto: Produto de embedding do pool (`POST /v1/embeddings`) — t2654. |
| `on_demand` | [`EmbedOnDemandCfg`](#embedondemandcfg) | `EmbedOnDemandCfg()` | Parâmetro de `on_demand` no contexto: Produto de embedding do pool (`POST /v1/embeddings`) — t2654. |

### `MediaBackendCfg`

Caminho no YAML: `settings.media.backends.<chave>`

Um executor de midia: uma unit systemd (opcao A da §3.2.3) + URL HTTP.

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `name` | `str` | `''` | Parâmetro de `name` no contexto: Um executor de midia: uma unit systemd (opcao A da §3.2.3) + URL HTTP. |
| `kind` | `str` | `'tts'` | Parâmetro de `kind` no contexto: Um executor de midia: uma unit systemd (opcao A da §3.2.3) + URL HTTP. |
| `host` | `str` | `''` | Alvo ssh do `engine-ctl` (mesmo transporte do atuador de engines). Vazio = sem unit. |
| `unit` | `str` | `''` | Unit systemd do backend (`estudio-voz-kokoro`, `comfyui-3090`). Vazio + `always_on`. |
| `url` | `str` | `''` | Base HTTP do executor (o `estudio-voz :8095` ou a instancia ComfyUI). |
| `health_path` | `str` | `'/health'` | Caminho do health do BACKEND (nao do servico): 200 = carregado e pronto. |
| `path` | `str` | `''` | Caminho de servico (sobrescreve o da rota do produto; ex.: `/v1/audio/speech`). |
| `card` | `str` | `CPU` | Placa (`units.*` do pool, ex.: `u-3090`) ou `cpu`. |
| `vram_mib` | `int` | `0` | VRAM de pico declarada (MiB). Vale para o lease da placa. |
| `always_on` | `bool` | `false` | Servico sempre no ar (sem start/stop; ex.: Piper do estudio). |
| `ready_s` | `float` | `120` | Teto do start (unit start -> health 200). |
| `words` | `bool` | `false` | Entrega `words[]`/timestamps por palavra (so STT; contrato da rota). |
| `model` | `str` | `''` | Campo `model` reescrito no corpo repassado (vazio = mantem o alias). |
| `coexist` | `list[str]` | `[]` | F-870: presets de engine com que este backend CO-RESIDE na placa (`coexist`). |

### `MediaAliasCfg`

Caminho no YAML: `settings.media.products.<chave>.aliases.<chave>`

Contrato de um alias: a cadeia e' explicita; o degrau nunca desce sem declarar.

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `chain` | `list[str]` | `[]` | Parâmetro de `chain` no contexto: Contrato de um alias: a cadeia e' explicita; o degrau nunca desce sem declarar. |
| `fallback` | `bool` | `false` | S1: aceita descer para os degraus seguintes da cadeia (ex.: CPU). Sem isso, so o 1o. |
| `clone` | `bool` | `false` | S2: voz clonada/consentida. Nunca cai (a validacao recusa `fallback` e cadeia > 1). |
| `words` | `bool` | `false` | STT: o alias promete `words[]`; todo backend da cadeia tem de entregar. |

### `ComfyWorkflowCfg`

Caminho no YAML: `settings.media.products.<chave>.workflows.<chave>`

Workflow ComfyUI declarado (o grafo vem no pedido; aqui o contrato de recurso).

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `vram_mib` | `int` | `0` | Parâmetro de `vram_mib` no contexto: Workflow ComfyUI declarado (o grafo vem no pedido; aqui o contrato de recurso). |
| `stages` | `list[str]` | `[]` | Estagios declarados (texto livre; ex.: text_encoder, diffusion, vae, upscale). |
| `cards` | `list[str]` | `[]` | Placas aceitas (vazio = qualquer instancia do produto). |
| `max_s` | `float` | `600` | Teto do job inteiro (s). |
| `video` | `bool` | `false` | Video: prioridade batch e nunca `hold` (sempre 202 + job_id). |

### `MediaProductCfg`

Caminho no YAML: `settings.media.products.<chave>`

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `name` | `str` | `''` | Parâmetro de `name` no contexto: Configuração do pool-proxy |
| `kind` | `str` | `'tts'` | Parâmetro de `kind` no contexto: Configuração do pool-proxy |
| `hold` | `bool` | `true` | O pedido que precisa subir o backend espera (`hold`) ou leva 503 na hora. |
| `wait_s` | `float` | `90` | orcamento enquanto o backend CARREGA |
| `wait_busy_s` | `float` | `20` | placa ocupada por turno de outro dono |
| `wait_window_s` | `float` | `0` | janela `gpu-run`: 0 = 503 imediato |
| `idle_s` | `float` | `300` | descarga por ociosidade (0 = nunca) |
| `retry_after_s` | `int` | `10` | Parâmetro de `retry_after_s` no contexto: Configuração do pool-proxy |
| `max_queue` | `int` | `8` | Parâmetro de `max_queue` no contexto: Configuração do pool-proxy |
| `request_timeout_s` | `float` | `300` | Teto de inferencia/repasse por pedido (s). |
| `setups` | `list[str]` | `[]` | Setups do pool em que o produto pode tomar placa (vazio = qualquer). |
| `aliases` | `dict[str, MediaAliasCfg]` | `{}` | Parâmetro de `aliases` no contexto: Configuração do pool-proxy |
| `instances` | `list[str]` | `[]` | comfy: instancias (backends `kind: comfy`) e workflows. |
| `workflows` | `dict[str, ComfyWorkflowCfg]` | `{}` | Parâmetro de `workflows` no contexto: Configuração do pool-proxy |
| `jobs_db` | `str` | `''` | SQLite local opcional para a fila ComfyUI. Vazio = apenas em memoria. |
| `max_jobs` | `int` | `32` | Parâmetro de `max_jobs` no contexto: Configuração do pool-proxy |
| `poll_s` | `float` | `2` | Parâmetro de `poll_s` no contexto: Configuração do pool-proxy |
| `kill_switch_dir` | `str` | `''` | Arquivo-por-workflow que desliga o workflow (`<dir>/<workflow>` existe = recusa). |

### `MediaCfg`

Caminho no YAML: `settings.media`

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `enabled` | `bool` | `false` | Parâmetro de `enabled` no contexto: Configuração do pool-proxy |
| `action_timeout_s` | `float` | `90` | Teto de cada `engine-ctl unit <acao>`. |
| `command` | `list[str]` | `['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', '{host}', 'unit', '{action}', '{unit}']` | argv do atuador (mesmo formato de `units.actuator.command`). |
| `cards` | `dict[str, int]` | `{}` | VRAM utilizavel por placa (MiB) para o lease; ausente = preset de `media/presets.py`. |
| `backends` | `dict[str, MediaBackendCfg]` | `{}` | nome do backend usado como chave |
| `products` | `dict[str, MediaProductCfg]` | `{}` | Parâmetro de `products` no contexto: Configuração do pool-proxy |

### `PdLimitsCfg`

Caminho no YAML: `settings.pd.limites.<chave>`

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `n_batch` | `int` | `0` | n_batch da engine (0 = sem fonte) |
| `n_ubatch` | `int` | `0` | n_ubatch da engine (1 <= ubatch <= batch) |

### `PdCfg`

Caminho no YAML: `settings.pd`

Bloco `/pd` (teto de prompt no lote misto); default desligado.

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `enabled` | `bool` | `false` | kill switch de boot; false = zero chamadas /pd |
| `kill_file` | `str` | `state_path('pd.disabled')` | kill switch runtime |
| `tick_s` | `float` | `1` | intervalo do laco por backend (s) |
| `timeout_s` | `float` | `0.8` | prazo por chamada GET/POST /pd (s) |
| `recheck_s` | `float` | `300` | reteste de engine sem suporte (s) |
| `max_prompt_tok` | `int` | `0` | teto configuravel; 0 = so' o espaco do lote |
| `limites` | `dict[str, PdLimitsCfg]` | `{}` | por backend |
| `lote_models` | `dict[str, str]` | `{}` | modelo -> classe |
| `share` | `dict[str, int]` | `{}` | classe -> share 0..95 (default 0) |
| `mode` | `str` | `'off'` | share automatico: off\|on\|auto |
| `share_on` | `int` | `25` | share aplicado em mode on/auto (0..95) |
| `min_prefill_tokens` | `int` | `4096` | piso de prefill longo (mode auto) |
| `min_dwell_s` | `float` | `15` | tempo minimo ligado antes de desligar (mode auto) |
| `cooldown_s` | `float` | `10` | espera minima entre toggles (mode auto) |
| `http_timeout_s` | `float \| None` | `null` | timeout do POST /pd do share; None = timeout_s |

### `PrivacyCfg`

Caminho no YAML: `settings.privacy`

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `purge_refused_by_session_header` | `bool` | `false` | P-012: recusa antes da fila com x-session-id explicito purga/marca sob esse id |
| `key_binding` | `str` | `'off'` | P-014: sessao vinculada a chave do cliente (off\|transition\|strict; strict exige client_key_env e pk1/k1) |

### `Settings`

Caminho no YAML: `settings`

| Chave | Tipo | Default | Descrição semântica |
|---|---|---|---|
| `privacy` | [`PrivacyCfg`](#privacycfg) | `PrivacyCfg()` | Parâmetro de `privacy` no contexto: Configuração do pool-proxy |
| `pd` | [`PdCfg`](#pdcfg) | `PdCfg()` | bloco /pd (default desligado) |
| `stt` | [`SttCfg`](#sttcfg) | `SttCfg()` | Parâmetro de `stt` no contexto: Configuração do pool-proxy |
| `embed` | [`EmbedCfg`](#embedcfg) | `EmbedCfg()` | Parâmetro de `embed` no contexto: Configuração do pool-proxy |
| `media` | [`MediaCfg`](#mediacfg) | `MediaCfg()` | F-106: produtos de midia (TTS/STT/ComfyUI) sob demanda. Default desligado. |
| `kv_tiers_enabled` | `bool` | `false` | Parâmetro de `kv_tiers_enabled` no contexto: Configuração do pool-proxy |
| `kv_tiers_hot` | `str` | `'/kvslots/handoff/tiers'` | Parâmetro de `kv_tiers_hot` no contexto: Configuração do pool-proxy |
| `kv_tiers_cold` | `str` | `'/kvslots-cold'` | Parâmetro de `kv_tiers_cold` no contexto: Configuração do pool-proxy |
| `kv_tiers_hot_bytes` | `int` | `8 * 1024 ** 3` | Parâmetro de `kv_tiers_hot_bytes` no contexto: Configuração do pool-proxy |
| `kv_tiers_cold_bytes` | `int` | `256 * 1024 ** 3` | Parâmetro de `kv_tiers_cold_bytes` no contexto: Configuração do pool-proxy |
| `kv_tiers_margin_bytes` | `int` | `256 * 1024 ** 2` | Parâmetro de `kv_tiers_margin_bytes` no contexto: Configuração do pool-proxy |
| `kv_tiers_low_water_bytes` | `int` | `6 * 1024 ** 3` | Parâmetro de `kv_tiers_low_water_bytes` no contexto: Configuração do pool-proxy |
| `kv_tiers_save_bytes` | `int` | `4 * 1024 ** 3` | Parâmetro de `kv_tiers_save_bytes` no contexto: Configuração do pool-proxy |
| `kv_tiers_require_mounts` | `bool` | `true` | Parâmetro de `kv_tiers_require_mounts` no contexto: Configuração do pool-proxy |
| `kv_tiers_migrate_policy` | `bool` | `false` | Parâmetro de `kv_tiers_migrate_policy` no contexto: Configuração do pool-proxy |
| `kv_tiers_retry_s` | `float` | `120` | t1754: intervalo de nova tentativa de ativacao do D2 (backend que voltou) |
| `kv_tiers_handshake_timeout_s` | `float` | `15` | t1754: prazo do handshake D2 por backend (estourar = fora do D2) |
| `kv_tiers_inflight_accounting` | `bool` | `false` | t1780/P1: 'copia em voo' entra na demanda (nunca no veredito duro). Default OFF. |
| `kv_tiers_prefix_protect` | `bool` | `false` | t1780/P3: primeiro passo da demotion poupa o prefixo quente. Default OFF. |
| `kv_tiers_prefix_spare_age_s` | `int` | `3600` | Parâmetro de `kv_tiers_prefix_spare_age_s` no contexto: Configuração do pool-proxy |
| `kv_tiers_phase_log` | `bool` | `true` | t1780/P5: instrumentacao de fases (log estruturado + /stats). Nao muda comportamento. |
| `kv_tiers_phase_samples` | `int` | `400` | Parâmetro de `kv_tiers_phase_samples` no contexto: Configuração do pool-proxy |
| `kv_tiers_stat_verify` | `bool` | `false` | t1782: caminho quente do restore checa tamanho/inode/mtime contra o snapshot # imutavel e manda o sha256 completo para auditoria assincrona, fora do flock. # Default OFF: o hash completo continua no caminho quente, como antes. |
| `kv_tiers_demote_outside_lock` | `bool` | `false` | t1782: copia+fsync da demotion fora do flock global (commit atomico no ledger). # Default OFF: a demotion mantem o lock global durante a copia, como antes. |
| `kv_tiers_audit_queue` | `int` | `64` | Tamanho da fila da auditoria assincrona (melhor-esforco; nunca bloqueia restore). |
| `kv_tiers_audit_retry_s` | `float` | `30` | t1784: a fila de auditoria ganhou retry com backoff e varredura periodica # (divida da t1782: job descartado/erro ficava so com a prova de identidade). |
| `kv_tiers_audit_sweep_s` | `float` | `3600` | Parâmetro de `kv_tiers_audit_sweep_s` no contexto: Configuração do pool-proxy |
| `kv_tiers_prefetch` | `bool` | `false` | t1784/P2: pre-busca do trio (page cache/tmpfs) enquanto a requisicao espera. # Default OFF. 'pagecache' le o trio e aquece as paginas; 'tmpfs' materializa # tambem uma copia residente em tmpfs (verificavel) para o mesmo job. |
| `kv_tiers_prefetch_mode` | `str` | `'pagecache'` | Parâmetro de `kv_tiers_prefetch_mode` no contexto: Configuração do pool-proxy |
| `kv_tiers_prefetch_wait_s` | `float` | `0` | 0 = nao bloqueia o restore (so aquece) |
| `kv_tiers_prefetch_chunk_bytes` | `int` | `4 * 1024 ** 2` | Parâmetro de `kv_tiers_prefetch_chunk_bytes` no contexto: Configuração do pool-proxy |
| `kv_tiers_prefetch_max_bytes` | `int` | `4 * 1024 ** 3` | Parâmetro de `kv_tiers_prefetch_max_bytes` no contexto: Configuração do pool-proxy |
| `kv_tiers_prefetch_queue` | `int` | `8` | Parâmetro de `kv_tiers_prefetch_queue` no contexto: Configuração do pool-proxy |
| `kv_tiers_prefetch_tmpfs` | `str` | `''` | vazio = raiz quente do tier |
| `kv_tiers_handoff` | `bool` | `false` | t1784/P2(a): o handoff de texto do 27B passa a usar o TIER tambem no restore # (pin+verify+commit), em vez do caminho flat legado. Exige os DOIS backends # (origem e destino) com o contrato snapshot_namespace_v1. Default OFF. |
| `kv_value_shadow` | `bool` | `false` | t2591: politica de retencao de KV por VALOR ESPERADO, em modo SHADOW (calcula e loga a # decisao que tomaria; nunca despeja/promove). Formula do dono (03/12): # `P(continuar\|turnos,ociosidade,padrao) x E[turnos restantes] x custo_frio(s) / bytes`. # Ver `pool_proxy/kvvalue.py` e `work/t2591/` (estudo + replay com log real do control-host). |
| `kv_value_horizon_s` | `int` | `21600` | horizonte de retorno considerado (6 h = vault.ttl_s) |
| `kv_value_admit_floor` | `float` | `0.25` | P(volta) abaixo disto = nao promover ao tier |
| `kv_value_prefill_tps` | `float \| dict[str, float]` | `0` | t2638: taxa de prefill frio em tok/s. ESCALAR (um valor para o parque todo) ou MAPA #: `produto -> tok/s`, que e' o que o parque mede de fato (t2637: 27b 654, 35b 2 106). #: Com um escalar so' o score do 27B subestima o custo frio ~2,3x e o do 35B superestima #: ~1,4x. 0/mapa vazio = default medido (`kvvalue.DEFAULT_PREFILL_TPS`). |
| `kv_value_probe_bytes` | `int` | `0` | t2638/F-516b: teto SINTETICO (bytes) do shadow de valor. >0 faz o shadow avaliar a #: cada varredura contra esse orcamento (registrando o que despejaria), sem tocar no #: cofre real: e' o que da' decisao diaria num cofre de 8 GiB que nunca enche. #: 0 (default) = desligado. Nao muda `vault.max_bytes` nem despeja nada. #: t2823: o valor tem de imitar o despejo REAL. 4 GiB davam `need` p50 de 3,66 GiB (5+ #: vitimas) contra ~0,5 GiB por evento real; a viva usa 7,5 GiB (`need` p50 0,20 GiB em #: 34 % das varreduras). |
| `kv_value_log_every_s` | `float` | `300` | 0 = loga toda varredura |
| `kv_value_max_candidates` | `int` | `64` | teto de sessoes listadas por linha de log |
| `placement_shadow` | `bool` | `false` | t2616/C14: planner de PLACEMENT/MIGRACAO em modo SHADOW. Ligado, a cada despacho que #: moveria sessao o pool calcula tambem o plano alternativo (placa/motivo/est_service_s/ #: blob/prefill evitado/tmpfs depois) e publica em `/stats.scheduler.shadow_plan` + uma #: linha de log estruturada; **nunca** executa nada diferente. Desligado (default), o #: objeto nem e' construido. Ver `pool_proxy/scheduler/shadow.py`. |
| `placement_shadow_log_every_s` | `float` | `300` | 0 = loga toda decisao |
| `placement_shadow_max_log` | `int` | `200` | teto de linhas guardadas no `/stats` |
| `hot_ttl_s` | `int` | `7200` | Parâmetro de `hot_ttl_s` no contexto: Configuração do pool-proxy |
| `cold_ttl_s` | `int` | `172800` | Parâmetro de `cold_ttl_s` no contexto: Configuração do pool-proxy |
| `nontext_enabled` | `bool` | `false` | Parâmetro de `nontext_enabled` no contexto: Configuração do pool-proxy |
| `affinity_max_wait_s` | `float` | `30` | afinidade so se a espera estimada couber |
| `spill_after_s` | `float` | `60` | espera estimada acima disto -> overflow |
| `queue_timeout_s` | `float` | `120` | espera real maxima por slot |
| `admission_by_seat` | `bool` | `false` | t2720/F-591 (P3 da auditoria TRT-LLM): admissao por **assento**. Conta os assentos #: (slots) por backend, limita a espera por um teto **derivado do custo real** (prefill #: frio do prompt, `spill_after_s` e a troca de setup medida) e trata o #: `503 kv_capacity_error` do engine como **assento perdido** — com UMA retentativa #: quando existe espera viavel — em vez de erro de cliente na primeira recusa. #: `false` (default) = comportamento de hoje, linha por linha. Ver `routing/seats.py`. |
| `admission_seat_min_s` | `float` | `1` | Piso do teto de espera por assento (s): abaixo disso nao vale a pena nem tentar #: esperar — o pedido segue o caminho de hoje. |
| `admission_seat_max_s` | `float` | `120` | Teto do teto (s). Nenhum componente derivado passa disto: `queue_timeout_s` continua #: sendo o prazo da fila, este e' o limite do assento. |
| `admission_seat_switch_s` | `float` | `0` | Custo **declarado** de uma troca de setup (s), usado como parcela do teto quando nao #: ha medicao (`F-240` mede 74-118 s no parque). `0` = usa so' o que foi medido. |
| `admission_seat_retries` | `int` | `1` | Retentativas depois de um `503 kv_capacity_error` (assento perdido). `1` = a auditoria #: do P3 ("no maximo uma"); `0` = conta a metrica e devolve a recusa como hoje. |
| `wait_stream_s` | `float` | `0` | L1/t2877: ESPERA IN-BAND. Com `stream: true` em `/v1/chat/completions`, se a admissao #: nao sair em `wait_stream_after_s` o pool abre `200 text/event-stream` e emite um #: `chat.completion.chunk` (`delta.reasoning_content`) a cada `wait_stream_every_s` com a #: posicao na fila / o passo da troca de setup, ate o teto `wait_stream_s` (passado o #: teto o stream fica em silencio, nunca em erro). **Kill switch: `0` (default) = sem #: espera in-band, comportamento de hoje byte a byte** — inclusive o caminho HTTP: com a #: flag desligada nenhum cabecalho, chunk ou metrica desta familia aparece. Ver #: `pool_proxy/http/wait_stream.py` e `ai_docs/reports/t2877/RESULT.md`. |
| `wait_stream_after_s` | `float` | `2` | Silencio tolerado antes do `200` antecipado: enquanto a admissao cabe nesse tempo o #: cliente recebe a resposta normal (nenhum byte extra). `0` = abre no primeiro instante #: (nao recomendado: paga um chunk de `reasoning_content` em todo turno). |
| `wait_stream_every_s` | `float` | `1.5` | Intervalo entre chunks de espera. E' tambem o "keep-alive" que impede um #: `proxy_read_timeout` de nginx/LiteLLM de matar a conexao durante a troca de setup. |
| `long_prompt_tokens` | `int` | `3000` | prompt frio acima disto -> maior prefill_tps |
| `chars_per_token` | `float` | `3.5` | Parâmetro de `chars_per_token` no contexto: Configuração do pool-proxy |
| `image_tokens` | `int` | `1000` | Parâmetro de `image_tokens` no contexto: Configuração do pool-proxy |
| `default_max_tokens` | `int` | `512` | Parâmetro de `default_max_tokens` no contexto: Configuração do pool-proxy |
| `default_service_s` | `float` | `10` | tempo medio inicial por requisicao |
| `ema_alpha` | `float` | `0.2` | Parâmetro de `ema_alpha` no contexto: Configuração do pool-proxy |
| `health_interval_s` | `float` | `10` | Parâmetro de `health_interval_s` no contexto: Configuração do pool-proxy |
| `health_timeout_s` | `float` | `5` | Parâmetro de `health_timeout_s` no contexto: Configuração do pool-proxy |
| `metrics_gpu_gauges` | `bool` | `true` | L5/t2875: gauges de PLACA e energia no `/metrics` (`pool_gpu_vram_free_bytes`, #: `..._total_bytes`, `..._temp_celsius`, `..._power_watts`, `..._engine_on_gpu`, #: `..._sample_age_seconds`). Ate' a t2875 esses numeros so' existiam no JSON do #: `/stats.health` e nenhum alerta automatico podia olhar placa. Kill switch: `false` #: tira a familia inteira do expositor sem tocar na ponte nem na amostra de saude. |
| `start_timeout_s` | `float` | `120` | t2471/F-199: prazo TOTAL do `App._start` (modes.sync/units.sync/probe.detect/ #: swap35.reconcile/testjobs.start/...). Um `await` pendurado no boot acontece ANTES do #: bind do aiohttp: o pool fica sem porta e sem log util. Estourar o prazo aborta as #: etapas restantes, deixa o `_started` em `False` (fail-closed: os pedidos recebem 503 #: `starting`) e publica a etapa em voo no `/stats.startup` + no log. 0 desliga. |
| `health_failures` | `int` | `2` | amostras seguidas sem saude para marcar down (= `absent_after` da t2413) |
| `health_absent_hold_s` | `float` | `DEFAULT_BRIDGE_ABSENT_HOLD_S` | t2416/F-088: teto de tempo da **ultima amostra boa** no caminho direto de saude (o #: `Pool.mark_failure`/`App.check_all`, usado quando nao ha ponte). Mesma semantica/valor #: do `absent_after`/`absent_hold_s` do coletor da ponte (t2413/F-086): `held` exige #: `fails < health_failures` **e** ultima boa dentro de `health_absent_hold_s`. `0` desliga #: a histerese (fail-closed na 1a amostra, como antes da t2413 do lado da ponte). |
| `engine_loading_hold` | `bool` | `true` | t2869: enquanto a engine carrega um modelo ela responde `503 {"error":{"message": #: "Loading model"}}` no `/health`. Com `True` (default) essa amostra e' `loading`: NAO #: conta em `health_failures`, nao zera a prova de saude e nunca arma `dirty_fenced` — #: a placa mantem o estado anterior e continua inelegivel para trafego. `False` volta ao #: comportamento antigo (qualquer nao-200 e' falha). |
| `loading_max_s` | `float` | `900` | t2869: teto do episodio de carga. Passado isto sem virar `ok`, a amostra volta a #: contar como falha (metrica `pool_engine_loading_expired_total`). `0` desliga o teto. |
| `start_timeout_max_s` | `float` | `-1` | t2869: teto ABSOLUTO da espera por `/health` que estica com progresso de carga #: (`units._wait_backend`), medido do inicio da espera. `-1` (default) = automatico, #: 3 x o prazo daquela espera (`actuator.start_timeout_s`/`start_timeout_s`); `0` = sem #: teto (so' o progresso manda); `> 0` = teto em segundos. |
| `connect_timeout_s` | `float` | `5` | Parâmetro de `connect_timeout_s` no contexto: Configuração do pool-proxy |
| `max_attempts` | `int` | `3` | Parâmetro de `max_attempts` no contexto: Configuração do pool-proxy |
| `affinity_capacity` | `int` | `50000` | Parâmetro de `affinity_capacity` no contexto: Configuração do pool-proxy |
| `probe_enabled` | `bool` | `true` | SlotProbe exp24 (sem exp24 cai no espelho local) |
| `probe_slots_timeout_s` | `float` | `0.8` | /slots passa pela fila do servidor: timeout baixo |
| `probe_slots_ttl_s` | `float` | `1.5` | Cache do `/slots` do `ServerSlotProbe` — e, desde a t2511, tambem do piso de park do #: cofre (`virtual_slots.min_park_tokens`): num lote de despejos a mesma leitura decide #: sobre N vitimas, entao N despejos custam 1 RTT em vez de N. `0` desliga o cache. |
| `probe_tokenize_timeout_s` | `float` | `3` | Parâmetro de `probe_tokenize_timeout_s` no contexto: Configuração do pool-proxy |
| `probe_cache_size` | `int` | `256` | LRU de tokenizacao por hash do corpo |
| `probe_recheck_s` | `float` | `300` | reteste de backend marcado sem exp24 |
| `probe_prefix_hash_exact` | `bool` | `false` | t2761: modo exato do probe (afinidade por prefix_hash); default OFF, ver architecture.md |
| `low_priority_header` | `str` | `'x-pool-priority'` | valor "low" -> faixa de baixa prioridade |
| `low_idle_s` | `float` | `15` | sem pedido de PRIMEIRO PLANO ha pelo menos isto para aceitar um pedido low |
| `low_max_inflight` | `int` | `1` | pedidos low simultaneos por backend (limitado a np); low seguido de low nao espera |
| `low_sticky_tokens` | `int` | `8192` | dono do cache com pelo menos isto reaproveitavel: esperar por ele |
| `low_sticky_wait_s` | `float` | `30` | ... ate isto; depois a migracao de KV (sessao) cobre a troca de backend |
| `low_session` | `bool` | `false` | KV de sessao dos workers low persiste entre turnos (sessions.py) |
| `low_session_min_tokens` | `int` | `8192` | so salva/restaura estados com pelo menos isto |
| `low_session_max_bytes` | `int` | `6 * 1024 ** 3` | teto do uso REAL dos sess-* (inclui .ckpt) no tmpfs; despejo LRU |
| `low_session_ttl_s` | `int` | `7200` | expiracao por idade dos sess-* (segundos); <=0 desliga |
| `state_layout_legacy_refuse` | `bool` | `true` | t2405/F-055 + t2597: blob de sessao SEM identificador de layout (`state_layout`) contra um # engine que publica identificador. `True` (default) recusa antes de tentar: a procedencia do # blob nao pode ser provada e a restore condenada so custa um cold prefill com erro no log. # `False` deixa tentar uma vez (janela de rollout, engine como rede de seguranca). # O sentido espelhado -- blob COM identificador contra engine que declara o envelope v4 sem # discriminante -- e' sempre recusado: o endpoint legado limpa o slot antes de o leitor nativo # recusar (t2595), entao essa flag nao abre aquela porta. |
| `low_session_save_every_tokens` | `int` | `0` | >0: so salva quando o arquivo da sessao esta >= N tokens atras; o slot |
| `low_handoff` | `bool` | `false` | faixa low: prefill do que falta na origem do handoff (3090), decode no destino |
| `low_handoff_min_tokens` | `int` | `8192` | Parâmetro de `low_handoff_min_tokens` no contexto: Configuração do pool-proxy |
| `low_handoff_est_factor` | `float` | `1` | estimativa sem tokenizar sai 30-40% abaixo do real em contexto de agente |
| `low_handoff_wait_s` | `float` | `0` | espera a origem ociosa (turnos low na 3090 duram segundos; prefill frio nas backend-e, minutos) |
| `low_session_min_free_bytes` | `int` | `2 * 1024 ** 3` | folga minima no tmpfs antes de salvar (LEGADO: ver min_free_bytes) |
| `min_free_bytes` | `int` | `0` | t2509 #7 (sugestao #7 da t2501): a folga do tmpfs em UM lugar. `0` = nao declarada: #: o valor sai de `units.scheduler.vault.min_free_bytes` (quando difere do default) ou #: de `low_session_min_free_bytes` (nome legado) e, sem nenhum dos dois, do default de #: 2 GiB — a resolucao mora em `kv/snapshot.py::min_free_bytes` e aparece no #: `/stats.scheduler.vault.floor` com a chave que decidiu (`source`). Vale para todo #: escritor de snapshot (cofre e sessoes da faixa low): antes eram dois numeros com o #: mesmo significado e a divergencia encheu o tmpfs na t2154. |
| `low_session_save_from` | `list[str]` | `[]` | backends cujo save e seguro (backend-e split tensor: assert t43) |
| `low_wait_s` | `float` | `1800` | espera maxima de um pedido low por um vao (inclui janelas de GPU) |
| `low_poll_s` | `float` | `2` | Parâmetro de `low_poll_s` no contexto: Configuração do pool-proxy |
| `dirty_wait_s` | `float` | `120` | t1856: backpressure de KV sujo. Em vez de 503 imediato ("dirty snapshot unavailable; resident KV # preserved"), o pedido espera o writer/save terminar e o slot exclusivo sair, ate `dirty_wait_s`. # 0 = comportamento antigo (503 imediato). Vale para: `no exclusively owned low slot`, save em # andamento (postsave/writer pos-resposta) e writer pendente/fence de slot sujo. |
| `dirty_poll_s` | `float` | `0.5` | intervalo de re-checagem da espera acima |
| `fence_epoch_exit` | `bool` | `true` | t1856: saida do fence quando a engine/epoch provou reinicio (o KV residente ja foi perdido). # Registra a perda (WARNING com sid/slot/tokens), preserva snapshot anterior em disco e devolve o # backend ao roteamento. false = fence ate reconciliacao explicita (comportamento t1628 puro). |
| `schema_normalize` | `bool` | `true` | t1526: reparo dos JSON Schemas de tools/response_format antes do forward (caminho unico). # `schema_normalize: false` desliga tudo (rollback de 1 linha, sem trocar codigo). |
| `schema_minmax_cap` | `int` | `1000` | teto medido: maxItems 1000 ok, 2000 = 400 do conversor |
| `model_body_defaults` | `dict[str, dict[str, object]]` | `{}` | t2423/F-095: defaults de CORPO por modelo da fachada (`alias -> {campo: valor}`), #: injetados no `chat()` com `setdefault` — **o cliente sempre vence** (t1524). Uso #: vigente: `inkling-2-mini-doc: {"speculative.n_max": 1}` (mesmo engine, draft 1, #: +9,7% em documento longo contra -14,7% do n=4 medido na t2399). |
| `client_key_env` | `str` | `''` | variavel com a chave exigida dos clientes (vazio = sem auth) |
| `plan_endpoint` | `bool` | `true` | t2876/L3: `GET /pool/plan` = previsao READ-ONLY; false = rota 404 (kill switch) |
| `nontext_routes` | `dict[str, dict[str, str]]` | `{}` | Parâmetro de `nontext_routes` no contexto: Configuração do pool-proxy |
| `nontext_wait_s` | `float` | `600` | Parâmetro de `nontext_wait_s` no contexto: Configuração do pool-proxy |
| `nontext_max_queue` | `int` | `32` | Parâmetro de `nontext_max_queue` no contexto: Configuração do pool-proxy |
| `contention_handoff` | `bool` | `false` | opt-in; runtime kill switch is a local file |
| `contention_disable_file` | `str` | `state_path('contention.disabled')` | F4: kill switch do handoff quente no diretorio de estado (respeita POOL_PROXY_STATE_DIR) |
| `contention_slot_sticky` | `bool` | `true` | t1843: turno seguinte herda o slot da conversa (nao o LRU) |
| `handoff_enabled` | `bool` | `false` | Parâmetro de `handoff_enabled` no contexto: Configuração do pool-proxy |
| `handoff_source` | `str` | `''` | Parâmetro de `handoff_source` no contexto: Configuração do pool-proxy |
| `handoff_target` | `str` | `''` | Parâmetro de `handoff_target` no contexto: Configuração do pool-proxy |
| `handoff_models` | `list[str]` | `[]` | Parâmetro de `handoff_models` no contexto: Configuração do pool-proxy |
| `handoff_min_tokens` | `int` | `8192` | Parâmetro de `handoff_min_tokens` no contexto: Configuração do pool-proxy |
| `handoff_timeout_s` | `float` | `180` | Parâmetro de `handoff_timeout_s` no contexto: Configuração do pool-proxy |
| `handoff_prefill_margin` | `float` | `1.6` | orcamento do prefill da origem = tokens/prefill_tps * isto + folga; |
| `handoff_stage_overhead_s` | `float` | `60` | folga no mesmo orcamento para template/lease/transfer/restore |
| `handoff_quiesce_s` | `float` | `5` | apos falha: espera o slot da origem sair de is_processing (reuso LCP do caminho normal) |
| `handoff_transport` | `str` | `'shared'` | shared ou copy (diretorios montados no proxy) |
| `handoff_source_dir` | `str` | `''` | Parâmetro de `handoff_source_dir` no contexto: Configuração do pool-proxy |
| `handoff_target_dir` | `str` | `''` | Parâmetro de `handoff_target_dir` no contexto: Configuração do pool-proxy |
| `handoff_switch_overlap` | `bool` | `true` | destino router: troca/carga do modelo durante o prefill da origem |
| `handoff_35b` | [`Handoff35`](#handoff35) | `Handoff35()` | Parâmetro de `handoff_35b` no contexto: Configuração do pool-proxy |
| `testjobs` | [`TestJobsCfg`](#testjobscfg) | `TestJobsCfg()` | Parâmetro de `testjobs` no contexto: Configuração do pool-proxy |
| `units` | [`UnitsCfg`](#unitscfg) | `UnitsCfg()` | t2098/R7: router de unidade do arranjo 3090 + RX + 1 backend-e. Inerte sem `enabled`. |

<!-- END GERADO -->
