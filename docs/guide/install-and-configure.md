# Install and configure

This page is for the operator who has a bench of `llama-server` instances and wants the pool
in front of them. It covers installing, the shape of the YAML, where secrets live, and how
to run the process. The exhaustive key reference stays in
[`docs/configuration.md`](../configuration.md) (generated
from the schema); this page explains how to think about it.

## What you need

- Python 3.11+ (the HTTP layer needs `aiohttp` 3.11 or newer).
- One or more reachable OpenAI-compatible `llama-server` instances, each with a URL and,
  usually, an API key.
- Nothing else: there is no database server. State is SQLite files and JSONL under the
  state directory.

```bash
python -m venv .venv && . .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# optional, dev only: pip install -r requirements-dev.txt
```

`numpy` is part of `requirements.txt` because it is the portable backend of the cold-vault
codec. The native kernel (`tools/build_tqkern.sh`) is preferred when its shared library is
discoverable at runtime; otherwise the numpy backend is used
(`pool_proxy/codec_backend.py:106-148`). If neither backend is present, the process refuses
to start when a codec key is enabled (see "Runtime switches" below).

## The config file

One YAML file, passed with `-c`. The top level is small:

| Key | Default | Meaning |
|---|---|---|
| `host` | `0.0.0.0` | Bind address. Prefer `127.0.0.1` unless you really mean to expose it. |
| `port` | `8100` | Bind port. |
| `models` | `["pool"]` | Model names advertised by `GET /v1/models`. |
| `settings` | `{}` | Every other knob (see below). All settings have defaults. |
| `backends` | — | **Required**, non-empty. The engines. |

The schema is strict: an unknown key is an error, not a warning. There is no hot reload;
editing the file means restarting the process.

### Backends

Each backend is one engine endpoint. The fields you will almost always set:

| Key | Default | Meaning |
|---|---|---|
| `name` | — | Unique name. It is what `X-Pool-Backend` reports and what `/stats` and the metrics label. |
| `url` | — | Base URL of the engine (`http://…:8001`). |
| `key_env` | `""` | **Name** of the environment variable holding this engine's key. Empty = no key. |
| `np` | `1` | Slots = maximum concurrency of this backend. Must match the engine's real `--parallel`. |
| `ctx_max` | `0` | Context ceiling per request; `0` = no known limit. |
| `weight` | `1.0` | `>1` makes this backend cheaper in the routing cost (favours it). |
| `prefill_tps` | `500.0` | Prefill speed, used by the cost estimate. Measure it; do not guess. |
| `decode_tps` | `30.0` | Decode speed, used by the cost estimate. |
| `vision` | `false` | Accepts image inputs. |
| `overflow` | `false` | Spill target only; it is never chosen by normal routing. |
| `models` | `[]` | Which client model names this backend serves; empty = all. |

Router-mode engines add: `router: true`, `modes` (mode → list of models), `default_mode`,
`default_model`, `model_aliases`, `no_slot_save` and `mode_policy` (the hysteresis and
timeouts of the swap). Two less common but important fields:

- `slot_pick` (`"proxy"` default, or `"engine"`): who chooses the slot. `proxy` always sends
  `id_slot` and forces `cache_prompt`; `engine` lets the engine choose by prefix similarity
  when the proxy has no prefix proof. Only for direct backends without slot operations.
- `permit_wait` (`"legacy"` default, or `"deadline"`): whether waiting for the backend's
  `np` permit uses its own `queue_timeout_s` or the request's remaining queue deadline.

A worked example with a direct engine and a router:

```yaml
host: 127.0.0.1
port: 8100
models: ["qwen3.8-27b", "qwen3.6-35b"]

settings:
  queue_timeout_s: 120
  probe_enabled: true
  probe_slots_timeout_s: 0.8

backends:
  - name: gpu-a                       # direct engine: one model, 1 slot
    url: http://127.0.0.1:8001
    key_env: POOL_KEY_A
    np: 1
    ctx_max: 32768
    prefill_tps: 1000
    decode_tps: 68

  - name: gpu-router                  # router mode: several models, one set at a time
    url: http://127.0.0.1:8010
    key_env: POOL_KEY_ROUTER
    router: true
    np: 2
    ctx_max: 32768
    prefill_tps: 140
    decode_tps: 31
    default_mode: m27
    default_model: qwen38-27b-a
    model_aliases: {qwen3.8-27b: qwen38-27b-a, qwen3.6-35b: qwen35-moe-2gpu}
    modes:
      m27: [qwen38-27b-a, qwen38-27b-b]
      m35: [qwen35-moe-2gpu]
    mode_policy:
      switch_min_requests: 3
      min_mode_s: 600
      drain_timeout_s: 120
```

### Settings

`settings` is where everything that is not a property of one engine lives. You do not need
any of it to boot. The blocks worth knowing, in the order you will meet them:

| Group | Keys you will meet first | Why it matters |
|---|---|---|
| Routing | `affinity_max_wait_s` (30), `spill_after_s` (60), `long_prompt_tokens` (3000), `chars_per_token` (3.5) | When to prefer affinity, when to spill to `overflow`, when a prompt counts as long. |
| Queue | `queue_timeout_s` (120), `interactive_timeout_s` (120), `batch_timeout_s` (1800), `max_queue_depth` (128), `max_attempts` (3) | Backpressure and deadlines. Queue full and queue timeout are `503`, never `429`. |
| Probe | `probe_enabled` (true), `probe_slots_timeout_s` (0.8), `probe_slots_ttl_s` (1.5) | `/slots` goes through the engine's own queue, so the read has a short timeout and a cache. |
| Health | `health_interval_s` (10), `health_failures` (2) | Hysteresis: doubt holds, evidence fails. |
| Low band | `low_priority_header` (`x-pool-priority`), `low_wait_s` (1800) | The `low` value of that header selects the low-priority band. |
| Client auth | `client_key_env` (`""` = no auth) | Variable name of the client bearer key. Empty leaves most routes unauthenticated, but media routes reject the request with `403`. |
| Plan | `plan_endpoint` (true) | Kill switch for `GET /pool/plan` (404 when false). |
| Waiting in-band | `wait_stream_s` (0 = off), `wait_stream_after_s`, `wait_stream_every_s` | For `stream: true`, send SSE position chunks while the request waits for admission. |
| Units | `settings.units.*` | The heterogeneous-park router, setups, scheduler, vault and policies. Off by default. |
| Media / STT / embed / testjobs | `settings.media`, `settings.stt`, `settings.embed`, `settings.testjobs` | Optional products; each block is off by default and only exists when enabled. |

If you enable `settings.media`, `settings.client_key_env` is **required**: name a variable
and export a non-empty value. The process exits with code 5 at startup otherwise. All five
media routes require the client key; `/v1/audio/speech` uses the same client key as `/v1/*`
because it is outside the `/pool/` prefix. See [security](security.md) for the whole matrix.

Rule of thumb: start with no `settings` at all, watch `/stats` and `/metrics`, then add the
few keys that explain what you see. The full list with defaults is
[`docs/configuration.md`](../configuration.md).

## Keys and secrets

Secrets are **environment only**; the YAML stores the *name* of the variable:

| Variable | Used by |
|---|---|
| whatever you name in `backends[].key_env` | the proxy → engine calls |
| whatever you name in `settings.client_key_env` (often `POOL_CLIENT_KEY`) | clients of `/v1/*`, `/metrics`, `/stats`, `/slots`, `/pool/plan`, and **all** media routes |
| `POOL_DRAIN_KEY` | `/pool/drain`, `/pool/resume`, `/pool/vault/purge`, and one of the accepted keys of `/pool/setup` |
| `POOL_SETUP_KEY` | `/pool/setup` (alternative to the drain key) |
| `POOL_F864_KEY` | the F-864 variant of `POST /pool/setup` (also requires a loopback peer) |
| `testjobs` token (`token_env` / `token_file` / systemd credential) | `/pool/testjobs*`, `/pool/gpu-window*`, `/pool/stats` |

The security policy promises that keys never appear in logs, metrics, `/stats`,
snapshots, state files or error bodies. Read [security](security.md) before choosing what to
export.

## Runtime switches (environment, not YAML)

These change process behaviour and are meant for rollback without editing the config:

| Variable | Default | Effect |
|---|---|---|
| `POOL_PROXY_STATE_DIR` | `/var/lib/pool-proxy` | Where ledgers, `counters.json` and the request log live. |
| `POOL_REQUEST_LOG` | `<state>/request-log.jsonl` | Where the request log is written. |
| `POOL_COUNTERS_FILE` | `<state>/counters.json` | Where persistent counters live. |
| `POOL_VAULT_OWNER=0` | `1` | Disables the vault-owner lock. Only for an instance that owns no vault. |
| `POOL_COUNTERS=0` | `1` | Do not persist counters across restarts. |
| `POOL_CODEC_PREFLIGHT=0` | `1` | Start even without a codec backend (an ERROR is logged and `/stats` reports `ok: false`). |

## Running it

```bash
python -m pool_proxy -c config.yaml            # host/port from the YAML
python -m pool_proxy -c config.yaml --host 127.0.0.1 --port 8100
```

On startup the process, in order:

1. validates media auth: when `settings.media.enabled` is true,
   `settings.client_key_env` must name a variable with a non-empty value; otherwise the
   process prints a clear error to stderr and exits with code 5;
2. acquires the **vault-owner lock** on the vault directories (a second instance on the same
   directories is refused with exit code 3, because it would prune the other's snapshots);
3. runs the **codec preflight** (exit code 4 when a codec key is enabled and no backend exists);
4. decides whether counters are persisted;
5. starts the aiohttp app, which runs the named startup steps with an overall deadline and a
   single retry of pending steps. If startup does not finish, `/health` and the chat route
   answer `503` with `X-Pool-Reason: starting`.

### Under systemd

`deploy/pool-proxy.service` runs the process as a `DynamicUser` with `ProtectSystem=strict`,
an `EnvironmentFile=/etc/example/env-01.conf` and `ExecStart=… -c deploy/config-park.yaml`.
Drop-ins in `deploy/pool-proxy.service.d/` add what the unit needs:

- `p0.conf`: `StateDirectory=pool-proxy` + `ReadWritePaths=/var/lib/pool-proxy`;
- `d2-cold.conf`, `d3-cold-ssd.conf`: the cold-vault directories;
- `testjobs.conf`: the testjobs token as a systemd credential (never a file permission);
- `handoff.conf`: shared handoff directories and supplementary groups. It also replaces
  `ExecStart`, which is why `INSTALL.list` marks it as **not installed** by the deploy.

`INSTALL.list` is the contract of what the deploy installs: a new drop-in that is not listed
there makes the installer refuse, so a candidate config cannot reach production by accident.

## First boot checklist

1. `curl -s localhost:8100/health` → `200` with `backends_up` non-empty (or `503` if an engine
   is really down; the body names which).
2. `curl -s localhost:8100/stats` → look at `drain`, `health` and, if enabled, `scheduler`.
3. One chat request against a model in `models`, and check `X-Pool-Backend` / `X-Pool-Reason`.
4. `curl -s localhost:8100/metrics | head` → Prometheus text, no error.
5. If media is enabled, one media request without the bearer → `401`; with no
   `client_key_env` the process should have refused to start with exit code 5.
6. Only then expose it to clients, and only behind loopback, a reverse proxy with auth, or a
   firewall (see [security](security.md)).

## Where this comes from

- 🟢 `pool_proxy/cli.py:26-30`, `:34-75` — argument parser and `main`.
- 🟢 `pool_proxy/cli.py` — `require_media_client_key` and exit code 5.
- 🟢 `pool_proxy/config/schema.py:2126-2132` — `Config` defaults (`host 0.0.0.0`, `port 8100`, `models ["pool"]`).
- 🟢 `pool_proxy/config/schema.py:42-113` — `BackendCfg` fields and defaults.
- 🟢 `pool_proxy/config/validate.py:57-103`, `:1787-1795` — backend validation and `from_dict`.
- 🟢 `pool_proxy/config/schema.py:1935-2028` — routing, queue, probe, health and low-band defaults.
- 🟢 `pool_proxy/config/schema.py:2084` — `client_key_env: str = ""`.
- 🟢 `pool_proxy/config/schema.py:1958-1973` — in-band wait stream settings (default off).
- 🟢 `deploy/pool-proxy.service` and `deploy/pool-proxy.service.d/*` + `INSTALL.list`.
- 🟢 `pool_proxy/vault_guard.py:1-26`, `:75` (`EXIT_OWNER_CONFLICT = 3`).
- 🟢 `pool_proxy/codec_backend.py:1-30`, `:47` (`EXIT_CODEC_NO_BACKEND = 4`).
- 🟢 `pool_proxy/obs/paths.py:1-16` and `pool_proxy/obs/request_log.py:178-179`.
- 🟢 `requirements.txt`, `requirements-dev.txt`.
- 🟡 `host: 127.0.0.1` in the examples is a recommendation, not a default: the default is `0.0.0.0`.
