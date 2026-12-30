# Security

Read this before exposing the pool to anything that is not your own machine.

`pool-proxy` is a **lab tool**: one OpenAI-compatible front door for a small, trusted bench
of GPUs. It is not a hardened multi-tenant gateway. That is a design statement, not a bug
report — but it does not excuse the surprises below, which are facts about this code.

## The short version

1. **The `/pool/` prefix is not an authentication boundary.** The client-key middleware
   skips paths under `/pool/` except `/pool/plan` and leaves authentication to each handler.
   Most handlers check a key; `/pool/media/*` is a deliberate exception that uses the client
   key instead.
2. **The client key is optional on most routes.** It is only enforced when
   `settings.client_key_env` names a non-empty variable. With the default (`""`), even
   `/v1/*` is open. `/health` is always open.
3. **The `/pool/media/*` routes require the client key** when the `media` block is enabled.
   No `client_key_env` means a `403` with an explicit JSON error; a missing or wrong bearer
   token means `401`. Startup refuses an enabled media block without a named, non-empty key
   variable. Three media operations can start a backend, submit a job or cancel one.
4. **There is no TLS.** Run it on loopback, behind an authenticating reverse proxy, or on a
   firewalled private network.

## How authentication actually works

The aiohttp app installs two middlewares: request metrics and `_client_auth`.

`_client_auth`, in order:

1. If the path starts with `/pool/media/`, the client key is mandatory: `403` when
   `settings.client_key_env` is empty, otherwise the normal bearer check below.
2. If the path starts with `/pool/` **and** is not `/pool/plan`, call the handler with no
   client-key check. Each such handler authenticates itself with its own key or token.
3. Otherwise, if `settings.client_key_env` is set and the path is not `/health`, require
   `Authorization: Bearer <key>`, compared with `hmac.compare_digest` in constant time.
4. `/health` is always open.

Consequences worth stating explicitly:

- `/pool/plan` is the **only** `/pool/` path outside the media exception protected by the
  client key (it is read-only and was given the same auth as `/stats`).
- If `client_key_env` is empty, every non-`/pool/` route except media relies on whatever its
  handler does. For `/v1/*` that means nothing.
- Setting `client_key_env` is not optional for media: an enabled media block is rejected at
  startup when the setting has no name or its variable has no value.

## Every HTTP route and its key

Legend: **client\*** = the client bearer key, but only if `settings.client_key_env` is set;
**client!** = the client bearer key is mandatory (403 when no key is configured, 401 on a
missing or wrong token); **†** = the route exists only when its block is enabled (`testjobs`
runner, `media`); **none** = no authentication of any kind.

| # | Method | Path | Handler | Key required | Effect |
|---:|---|---|---|---|---|
| 1 | POST | `/v1/chat/completions` | `app.py:787` | client* | Inference: consumes GPU, touches KV/slots |
| 2 | POST | `/v1/embeddings` | `http/routes.py:16` | client* | Embedder on demand or passthrough; may use GPU |
| 3 | POST | `/v1/ocr` | `nontext.py:19` | client* | Passthrough to the declared engine |
| 4 | POST | `/v1/audio/transcriptions` | `stt.py:1527` | client* | STT; uses GPU/CPU |
| 5 | POST | `/inference` | `stt.py:1527` | client* | Legacy STT; uses GPU/CPU |
| 6 | GET | `/v1/models` | `http/endpoints.py:109` | client* | Read |
| 7 | GET | `/health` | `http/endpoints.py:101` | **none** | Read |
| 8 | GET | `/metrics` | `http/endpoints.py:247` | client* | Read (recomputes shadow clocks, no GPU) |
| 9 | GET | `/stats` | `http/endpoints.py:113` | client* | Read |
| 10 | GET | `/slots` | `http/endpoints.py:218` | client* | Read |
| 11 | POST | `/pool/drain` | `http/drain.py:86` | `POOL_DRAIN_KEY` (handler) | Changes state (drain fence) |
| 12 | POST | `/pool/resume` | `http/drain.py:86` | `POOL_DRAIN_KEY` (handler) | Changes state (returns the board) |
| 13 | POST | `/pool/vault/purge` | `http/vault.py:117`, key at `:52-56` | `POOL_DRAIN_KEY` (handler) | Deletes vault snapshots |
| 14 | GET | `/pool/setup` | `http/setup.py:81` | `POOL_SETUP_KEY` or `POOL_DRAIN_KEY` (`:34-40`, `:86-87`) | Read |
| 15 | POST | `/pool/setup` | `http/setup.py:81` | same; with `X-Pool-Operation: f864`, `POOL_F864_KEY` **and** a loopback peer (`http/setup.py:83-85`, `http/f864.py:99-113`) | Switches setup/engine; loads a model, uses GPU |
| 16 | GET | `/pool/plan` | `http/plan.py:38` | client* (the declared exception to the prefix) | Pure read |
| 17 | POST | `/pool/gpu-window` † | `testjobs_runtime.py:882` | testjobs token (`:888`) | GPU window fence |
| 18 | POST | `/pool/gpu-window/evacuate` † | `testjobs_runtime.py:862` | testjobs token (`:864`) | Evacuates the board, changes state |
| 19 | GET | `/pool/stats` † | `testjobs_runtime.py:838` | testjobs token (`:846-847`) | Read |
| 20 | GET | `/pool/testjobs` † | `testjobs_runtime.py:918` | testjobs token (`:919`) | Read |
| 21 | POST | `/pool/testjobs` † | `testjobs_runtime.py:959` | testjobs token (`:960`) | Submits a job; may use GPU |
| 22 | DELETE | `/pool/testjobs/{job_id}` † | `testjobs_runtime.py:988` | testjobs token (`:989`) | Aborts a job |
| 23 | POST | `/v1/audio/speech` † | `media/service.py:150` (registered at `:208`) | client* | TTS; uses GPU |
| 24 | POST | `/pool/media/v1/audio/transcriptions` † | `media/service.py:161` (registered at `:210`) | **client!** | Media STT; `on_demand` starts a backend and processes audio |
| 25 | POST | `/pool/media/comfy/{product}/jobs` † | `media/service.py:170` (registered at `:212`) | **client!** | Creates a job, calls `on_demand`, enqueues; starts engine/GPU |
| 26 | GET | `/pool/media/comfy/jobs/{job_id}` † | `media/service.py:194` (registered at `:213`) | **client!** | Reads a job |
| 27 | DELETE | `/pool/media/comfy/jobs/{job_id}` † | `media/service.py:194` (registered at `:214`) | **client!** | Cancels a job — changes state |
| 28 | GET | `/pool/media/stats` † | `media/service.py:203` (registered at `:215`) | **client!** | Reads products, backends, queues, leases |

That is 28 registrations over 25 paths (the GET/DELETE pair of the Comfy job shares one
path). Testjobs routes are registered only when the runner is configured; media routes only
when `settings.media.enabled` is true, and an enabled media block is rejected at startup
without a valid client key.

## Why media is different

The media package does not read `Authorization` in its handlers; the only headers it reads
are `X-Pool-Media-Model` and `Content-Type`. That is why the middleware, not the handlers,
owns this gate. It keeps the rest of `/pool/` "one key per handler" while making media use
the same client key as `/v1/*`.

- **Key required, changes things:** `POST /pool/media/v1/audio/transcriptions` (starts a
  backend and processes audio), `POST /pool/media/comfy/{product}/jobs` (creates a job and can
  start an engine/GPU), `DELETE /pool/media/comfy/jobs/{job_id}` (cancels a job).
- **Key required, read-only but revealing:** `GET /pool/media/stats` and
  `GET /pool/media/comfy/jobs/{job_id}` expose topology, backends and leases.

With no `client_key_env`, these requests answer `403` and the JSON error names the missing
setting. With a configured name but an empty variable, startup is refused. With a configured
name and value, a request without a bearer token or with the wrong one answers `401`.

## The F-864 operation

`POST /pool/setup` with `X-Pool-Operation: f864` is a different gate from the plain setup
call:

- it requires `POOL_F864_KEY` as a bearer key (not the drain or setup key), **and**
- the peer address must be loopback (`127.0.0.0/8`, `::1`),
- the body must be exactly `{"f864_cycles": 1}` or `{"f864_cycles": 5}`.

It runs a cooperative engine-switch trial. If you are reading an OpenAPI spec that offers
only `drainKey`/`setupKey` for `/pool/setup`, the spec is incomplete: following it leads you
to use the wrong key.

## The testjobs token

When the testjobs runner is configured, its routes use their own token, read from
`settings.testjobs.header` (default `x-pool-test-token`) and from `token_env`, `token_file`
or a systemd credential. They never accept the pool's client key, and the client key never
grants access to them. With no token configured, they answer `401`.

## Deploying it safely

The defaults are not a security posture:

- The bind default is `0.0.0.0:8100`. Set `host: 127.0.0.1` unless the network is trusted.
- Set `settings.client_key_env` (e.g. `POOL_CLIENT_KEY`) and export a strong value. This is
  mandatory if you enable `settings.media`.
- Set `POOL_DRAIN_KEY`, `POOL_SETUP_KEY` and (if you use F-864) `POOL_F864_KEY`.
- Keep `media` disabled unless you need it, and still put it behind a proxy when you do.
- There is no TLS in the process: terminate it at the reverse proxy.
- Keys are environment-only. Never put a key in the YAML; the config stores variable *names*.

## Out of scope (by design)

- **No TLS**: plain HTTP, meant for a reverse proxy or a private network.
- **No multi-tenant authorization**: one client bearer key; no per-user quotas or scopes.
  Anyone with the key is trusted.
- **No sandboxing of the engines**: the proxy starts/stops what the operator declared. A
  wrong actuator is an operational problem, not a vulnerability.
- **The testjobs runner executes what the operator submits** on the boards it is enabled
  for; it does not isolate jobs from each other.
- Vulnerabilities that require an already-compromised host, an attacker with the client key,
  or a malicious config file.

## Reporting a problem

Open a **private security advisory** on the GitHub repository (Security → Report a
vulnerability). Do not open a public issue for anything exploitable, and do not include real
prompts, keys or host names in the report; a minimal reproduction is enough. Include the
version (tag or CHANGELOG section), the config keys involved, expected vs. actual behaviour,
and the exact request/response headers if the issue is in the HTTP surface.

## Where this comes from

- 🟢 `pool_proxy/http/endpoints.py:22`, `:70-100` — media prefix, `_client_auth`, `/pool/plan`, `/health`, `client_key_env`.
- 🟢 `pool_proxy/http/routes.py:28-66` and `pool_proxy/poolplan.py:43` (`PLAN_PATH = "/pool/plan"`).
- 🟢 `pool_proxy/config/schema.py:2084` — `client_key_env: str = ""`.
- 🟢 `pool_proxy/cli.py` — `require_media_client_key` (startup check for media, exit 5).
- 🟢 `pool_proxy/http/drain.py:86-90`, `pool_proxy/http/vault.py:52-56`, `pool_proxy/http/setup.py:34-40`, `:86-87`.
- 🟢 `pool_proxy/http/f864.py:99-113` and `pool_proxy/http/setup.py:83-85` — F-864 key + loopback + body.
- 🟢 `pool_proxy/testjobs_runtime.py:278-289` (`auth_ok`), `:828-836` (route registration), `:838-1000` (handlers).
- 🟢 `pool_proxy/media/service.py:150-215` and `pool_proxy/media/voice.py:163-190` — media routes and the headers they read.
- 🟢 `pool_proxy/config/schema.py:202-227` — testjobs token sources and header default.
- 🟢 `SECURITY.md` — "Authentication by route".
- 🟢 `pool_proxy/config/schema.py:2127-2132` and `config.example.yaml:1-2` — bind defaults.
