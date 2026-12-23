# pool-proxy

One OpenAI-compatible front door for a small, heterogeneous LLM bench.

`pool-proxy` is an asyncio HTTP service that sits between your clients (or your LiteLLM
gateway) and the machines that actually run `llama.cpp` / `llama-server`. It picks which
board runs each request, keeps a conversation's KV cache where it already lives, and turns
"a few unequal GPUs that each hold one or two models at a time" into something that behaves
like a single pool.

It does not run inference. The proxy admits, routes and decides what happens to the KV
cache; the engine generates. The request body is passed upstream unchanged except for
`id_slot` and `cache_prompt`, which the proxy injects in the default `slot_pick: proxy` mode
(`pool_proxy/routing/admission.py:32-54`); the response is streamed back with the `X-Pool-*`
headers.

- **Stack:** Python 3.11+, `aiohttp`, `PyYAML` (and `numpy` for the optional cold-vault
  codec backend). No database server: ledgers are SQLite files, telemetry is JSONL,
  everything else is in memory.
- **Upstreams:** any OpenAI-compatible `llama-server`, either pinned to one model (an
  *engine*) or in *router mode* (one parent process, models loaded and unloaded on demand).
- **Downstream:** any OpenAI-compatible client.
- **Layout:** [`docs/`](docs/index.md) is the documentation set,
  [`docs/configuration.md`](docs/configuration.md) the reference for every key,
  [`CHANGELOG.md`](CHANGELOG.md) the release history (releases are tags) and
  [`SECURITY.md`](SECURITY.md) how to report a problem.

```
client ──► pool-proxy :8100 ──► engine A (fast board, 1 slot)
   ▲            │           ├──► engine B (big model, 2 slots)
   │            │           ├──► router   (one model set at a time, swaps on demand)
   │            │           └──► overflow (cloud or a bigger box, spill only)
   │            │
   │            ├── /metrics  /stats  /slots  /health      (observe)
   │            └── /pool/drain  /pool/setup  /pool/resume (operate)
   └── X-Pool-Backend, X-Pool-Reason, Retry-After
```

## Why it exists

A plain load balancer over several `llama-server` instances gets four things wrong on a
small bench, and each one costs real seconds:

1. **Prefix cache locality.** Nearly every turn of an agentic conversation re-sends the
   same long prefix. Rotating between boards throws that prefix cache away and pays the
   prefill again. The proxy routes by *which slot already holds the prefix*.
2. **Unequal boards.** One board does 1000 tok/s of prefill, another 140 tok/s. Least-busy
   is the wrong answer; the proxy routes by estimated time-to-first-token and
   time-to-finish, with per-backend weights.
3. **More sessions than slots.** A board exposes `np` slots. A conversation that falls out
   of a slot does not have to lose its KV: it can be saved to a *vault* and restored later.
4. **One model set at a time.** A router-mode engine can serve model set A or model set B,
   never both. Deciding *when* to swap, draining first, and getting sessions back afterwards
   is scheduling work, not proxy work.

On top of that, this proxy is the single place where admission control happens: every local
model request goes through one queue, so a batch worker cannot starve an interactive turn,
and every decision is observable.

## Who this is for

- **Operators** who install the service, write the YAML, and get paged when a board goes
  away: start with [install and configure](docs/guide/install-and-configure.md) and
  [operations](docs/guide/operations.md).
- **Developers** who are going to change the code: start with
  [concepts](docs/guide/concepts.md) and the
  [architecture tour](docs/guide/architecture-tour.md).
- **Security reviewers**: read [security](docs/guide/security.md) first. The short version
  is below, in "Before you expose it".

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

A minimal valid config (every key except `backends` has a default; `settings` is optional):

```yaml
# config.yaml
host: 127.0.0.1
port: 8100
models: ["qwen3.8-27b"]

backends:
  - name: gpu-a
    url: http://127.0.0.1:8001
    key_env: POOL_KEY_A        # the NAME of the variable; the key itself is never in YAML
    np: 1
    ctx_max: 32768
    prefill_tps: 1000
    decode_tps: 68

  - name: gpu-b
    url: http://127.0.0.1:8002
    key_env: POOL_KEY_B
    np: 2
    ctx_max: 32768
    prefill_tps: 140
    decode_tps: 31
```

```bash
export POOL_KEY_A=...          # names must match `key_env` in config.yaml
export POOL_KEY_B=...
python -m pool_proxy -c config.yaml     # --host/--port override the YAML; default bind :8100
```

```bash
curl -sD - localhost:8100/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"qwen3.8-27b","messages":[{"role":"user","content":"hello"}]}'
# HTTP/1.1 200 OK
# X-Pool-Backend: gpu-a
# X-Pool-Reason: affinity
```

`X-Pool-Reason` is the whole point of the project in one header: it tells you *why* that
backend got the request (`affinity`, `cost`, `long_cold`, `spill`, `handoff`, `low`, …).
Refusals carry it too, next to a `Retry-After`.

Checks:

```bash
curl -s localhost:8100/health   # 200 {"status":"ok","backends_up":[...]}; 503 = not ready (no backend up, startup still running, or a KV tier worker error)
curl -s localhost:8100/stats    # one JSON: queue, boards, setups, health, sessions, STT, embed, seats
curl -s localhost:8100/metrics  # Prometheus text
curl -s localhost:8100/slots    # per-session residency (vram|host|absent)
```

## Before you expose it

This is a lab tool for a trusted network. It speaks plain HTTP (no TLS), and its
authentication is **per route, not per prefix**:

- The client key is optional on most routes: it is only enforced when
  `settings.client_key_env` is set, and `/health` is always open.
- The `/pool/` prefix is **not** an authentication boundary. Each `/pool/` route has its own
  key in its handler (`POOL_DRAIN_KEY`, `POOL_SETUP_KEY`, the testjobs token), with
  `/pool/plan` as the one declared exception that uses the client key.
- The `/pool/media/*` routes use the client key too, and **require** it when the `media`
  block is enabled: no `client_key_env` means a `403` with an explicit JSON error; a missing
  or wrong bearer token means `401`. Startup refuses to run media without a named, non-empty
  key variable.

Bind to loopback, put an authenticating reverse proxy in front, or firewall the port. The
full route-by-route table is in [security](docs/guide/security.md).

## Documentation map

| Page | What is in it |
|---|---|
| [docs/guide/concepts.md](docs/guide/concepts.md) | The mental model: pool, slots, routing, plan, draining, vault |
| [docs/guide/install-and-configure.md](docs/guide/install-and-configure.md) | Install, the YAML shape, keys and secrets, running under systemd |
| [docs/guide/operations.md](docs/guide/operations.md) | Drain/resume, setup switches, metrics, health, failure playbook |
| [docs/guide/security.md](docs/guide/security.md) | Complete authentication table per route, threat model, hardening |
| [docs/guide/architecture-tour.md](docs/guide/architecture-tour.md) | Guided tour of the code for contributors, with `path:line` pointers |
| [docs/index.md](docs/index.md) | The existing documentation set (reference, ADRs, diagrams) |
| [docs/operations.md](docs/operations.md) | The detailed on-call reference behind the short guide page |
| [CHANGELOG.md](CHANGELOG.md) | Release history: what changed for someone using the service |
| [SECURITY.md](SECURITY.md) | How to report a problem, and what is out of scope |

## What it does not do

- No TLS and no multi-tenant authorization: the pool serves one trusted network. There are
  no per-user quotas, scopes or roles.
- No prompt or response inspection for routing: the router looks at sizes, prefixes and
  declared model names, never at conversation text in metrics or logs.
- No engine lifecycle outside the explicit actuators: the proxy can stop/start a *whole
  setup* (`units.actuator`) or an STT sidecar, but it never restarts a crashed engine on its
  own.
- No hot reload: changing the config means restarting the process.
- It is not a general-purpose gateway: two priority bands, one queue per pool, and every
  tuning knob is a config key with a documented default.
