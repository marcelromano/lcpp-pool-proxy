# pool-proxy

One OpenAI-compatible front door for a small, heterogeneous LLM bench.
The optional modular scheduler supports `shadow` (evaluate without applying) and
`active` (own setup transitions). Use the example configuration and start in shadow
when migrating. GPU window coordination holds ineligible setups and reconciles the
declared setup when a window closes.

`pool-proxy` is an asyncio HTTP service that sits between your clients (or your LiteLLM
gateway) and the boxes that actually run `llama.cpp` / `llama-server`. It picks which board
runs each request, keeps a conversation's KV cache where it already lives, and turns "a few
unequal GPUs that each hold one or two models at a time" into something that behaves like a
single pool.

- **Stack:** Python 3.11+, `aiohttp`, no database. Ledgers are SQLite, telemetry is JSONL,
  everything else is in memory.
- **Upstreams:** any OpenAI-compatible `llama-server`, either pinned to one model (an
  *engine*) or in *router mode* (one parent process, models loaded and unloaded on demand).
- **Downstream:** any OpenAI-compatible client. Requests and responses are passed through
  byte-for-byte; the proxy only adds routing headers.
- **Layout:** [`docs/`](docs/index.md) is the documentation set, [`docs/configuration.md`](docs/configuration.md)
  the reference for every key, [`CHANGELOG.md`](CHANGELOG.md) the release history (releases are
  tags) and [`SECURITY.md`](SECURITY.md) how to report a problem. This lab tool serves a trusted
  network — read the security policy before exposing it anywhere.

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

1. **Prefix cache locality.** Nearly every turn of an agentic conversation re-sends the same
   long prefix. Rotating between boards throws that prefix cache away and pays the prefill
   again. The proxy routes by *which slot already holds the prefix* (see
   [architecture](docs/architecture.md#prefix-affinity)).
2. **Unequal boards.** One board does 1000 tok/s of prefill, another 140 tok/s. Least-busy
   is the wrong answer; the proxy routes by estimated time-to-first-token and time-to-finish,
   with per-backend weights.
3. **More sessions than slots.** A board exposes `np` slots. A conversation that falls out of
   a slot does not have to lose its KV: it can be saved to a *vault* and restored later
   ([virtual slots](docs/architecture.md#virtual-slots-sessions-above-np)).
4. **One model set at a time.** A router-mode engine can serve model set A or model set B,
   never both. Deciding *when* to swap, draining first, and getting sessions back afterwards
   is scheduling work, not proxy work.

On top of that, this proxy is the single place where admission control happens: every local
model request goes through one queue, so a batch worker cannot starve an interactive turn,
and every decision is observable.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp config.example.yaml config.yaml             # set urls, np, ctx and speeds per backend

export POOL_KEY_A=...       # names must match `key_env` in config.yaml; keys are env-only
export POOL_KEY_B=...
python -m pool_proxy -c config.yaml            # listens on :8100 by default
```

```bash
curl -sD - localhost:8100/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"qwen3.8-27b","messages":[{"role":"user","content":"hello"}]}'
# HTTP/1.1 200 OK
# X-Pool-Backend: fast-board
# X-Pool-Reason: affinity
```

`X-Pool-Reason` is the whole point of the project in one header: it tells you *why* that
backend got the request (`affinity`, `cost`, `long_cold`, `spill`, `handoff`, `low`, …).
Full list in [architecture](docs/architecture.md#why-this-backend-x-pool-reason).

Checks:

```bash
curl -s localhost:8100/health   # 200 {"status":"ok","backends_up":[...]}; 503 = no backend
curl -s localhost:8100/stats    # one JSON: queue, boards, setups, health, sessions, STT
python -m pytest -q             # ~2.667 tests; 4 ledger files need POSIX (fcntl)
python -m pytest -q -m fast     # the step gate (RESTRUCTURE N2)
```

## Documentation

| Page | What is in it |
|---|---|
| [index.md](docs/index.md) | Map of the documentation set (start here if you are lost) |
| [CHANGELOG.md](CHANGELOG.md) | Release history: what changed for someone using the service |
| [SECURITY.md](SECURITY.md) | How to report a problem, and what is out of scope (it is a lab tool) |
| [architecture.md](docs/architecture.md) | C4 context / containers / components, request lifecycle, scheduler, setups, virtual slots, STT chain, health, fences |
| [concepts.md](docs/concepts.md) | Glossary: every term the code and the config use, cross-linked |
| [configuration.md](docs/configuration.md) | Reference for every config key, grouped by what it controls |
| [operations.md](docs/operations.md) | Deploy, drain, rollback, observability, and the failure playbook |
| [RESTRUCTURE.md](docs/RESTRUCTURE.md) | The refactor plan that produced this shape (waves 1-5, all landed) and the before/after numbers |
| [README-legacy.md](docs/README-legacy.md) | The original v1 README (pre-refactor paths; history only) |
| [adr/](docs/adr/) | Six short records of the decisions that shaped the design |
| [diagrams/](docs/diagrams/) | Excalidraw sources (open at excalidraw.com) of the same diagrams |

This file is written to become the repository's root `README.md` when the project is published;
at that point the links above gain a `docs/` prefix and the rest of the text is unchanged.

## Repository layout

```
pool_proxy/          the service (python package)
  app.py           composition + routes (~1 000 lines after the F-233 waves 1-3)
  cli.py           entry point and argument handling
  shutdown.py      shutdown order + the HTTP session close (one owner)
  engine.py        error contract of engine calls (the single HTTP client is still to come)
  clock.py         injectable clock (real and virtual)
  scheduler/       boards, collectors, global queue, leases, migration, setups, session vault
  routing/         request_info, pool/backends, probe, admission loop, low band, handoff chain
  http/            routes, endpoints, drain, setup, proxy (forward + SSE)
  kv/              dirty fence/epoch/backpressure
  obs/             metrics, request log, counters, fences, canary, paths
  config/          dataclass schema + strict validation (unknown key = error)
  units.py         heterogeneous bench: units, park modes, placements, admission
  virtual_slots.py residency policy for more sessions than `np`
  stt.py           speech-to-text product: GPU legs + CPU floor + hedge
  handoff.py       cold handoff: prefill on one board, decode on another
  sessions.py      low-priority session snapshots
  testjobs*.py     opt-in bench/job runner on idle boards
  kvtiers*.py      KV tiers plugin (off by default, POSIX-only tests)
config.example.yaml
deploy/            systemd unit, example configs, setups, metrics fetcher
docs/              this documentation set
tools/             `gen_config_docs.py` (generates the reference section of configuration.md),
                   `pp_alert.py` (owner-channel alerts), `predeploy_gate.py` (fast suite + guard
                   smoke) and `guard_smoke.py` (boots the vault guard against a temp vault)
bench/             fake engine + virtual clock used by the tests
tests/             121 files; `-m fast` is the step gate (see pytest.ini)
.github/           issue/PR templates
CHANGELOG.md       one section per release (tag `vX.Y.Z`)
SECURITY.md        what is in scope, what is not, how to report
```

## What it does not do

- No TLS and no multi-tenant authorization: the pool serves one trusted network. Client auth
  is a single optional bearer key (`settings.client_key_env`).
- No prompt or response inspection for routing: the router looks at sizes, prefixes and
  declared model names, never at conversation text in metrics or logs.
- No engine lifecycle outside the explicit actuators: the proxy can stop/start a *whole
  setup* (`units.actuator`) or a STT sidecar, but it never restarts a crashed engine on its own.
- It is not a general-purpose gateway: two priority bands, one queue per pool, and every
  tuning knob is a config key with a documented default.
