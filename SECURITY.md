# Security policy

`pool-proxy` is a **lab tool**: one OpenAI-compatible front door for a small, trusted bench
of GPUs. It is not a hardened multi-tenant gateway, and it should not be exposed to an
untrusted network. Please read "Out of scope" before reporting.

## Reporting a problem

Open a **private security advisory** on the GitHub repository (Security → Report a
vulnerability). Do not open a public issue for anything that could be exploited, and do not
include real prompts, keys or host names in a report — a minimal reproduction is enough.

Include: the version (the tag, or the `## [x.y.z]` section of `CHANGELOG.md`), the config
keys involved, what you expected and what happened, and the exact request/response headers if
the problem is in the HTTP surface.

## What is in scope

- **Key handling**: the client key and the engine keys are only ever read from the
  environment (`*_key_env` config keys) and must never appear in logs, metrics, `/stats`,
  snapshots, state files or error bodies. A leak of a key into any of those is a bug.
- **Log and metric hygiene**: prompt or response content must never be written to logs,
  metrics or the request log (the request log stores sizes, hashes and classifications, not
  text). A regression that persists conversation content is a bug.
- **Snapshot privacy**: a session marked `no_kv_persist`, or a slot marked private through
  the privacy API, must not produce a snapshot on disk. The privacy predicate has one owner
  and is tested; a bypass is a bug.
- **Crash and denial of service from a malformed request**: a single request must not be
  able to wedge the queue, the event loop or the drain path.

## Authentication by route

The URL prefix `/pool/` is **not** an authentication boundary. Most `/pool/*` handlers
check a key of their own, but `/pool/plan` uses the client key and the `/pool/media/*`
routes now use the client key too (F-1139). Set `settings.client_key_env` before enabling
`settings.media.enabled`: with no client key configured every media request is refused
with `403` and an explicit JSON error, rather than opening a TTS/STT/Comfy route
that can start an engine. With `media.enabled` and no named, non-empty key variable the
process refuses to start (exit code 5). With a key configured, a missing or wrong bearer
token gets `401 unauthorized`, exactly as on `/v1/*`.

| Route | Key checked | Where |
|---|---|---|
| `GET /health` | none (intentional liveness probe) | middleware |
| `POST /v1/chat/completions`, `/v1/embeddings`, `/v1/ocr`, `/v1/audio/transcriptions`, `/inference`, `GET /v1/models`, `/metrics`, `/stats`, `/slots` | client key, **only if** `client_key_env` is set (empty default = open) | middleware |
| `POST /v1/audio/speech` (when `media.enabled`) | client key, only if `client_key_env` is set | middleware |
| `GET /pool/plan` | client key, only if `client_key_env` is set (exception to the `/pool/` exemption) | middleware |
| `POST /pool/media/v1/audio/transcriptions` (when `media.enabled`) | client key **required**; `403` if `client_key_env` is empty, `401` on missing/wrong key | middleware |
| `POST /pool/media/comfy/{product}/jobs` (when `media.enabled`) | client key **required** | middleware |
| `GET`, `DELETE /pool/media/comfy/jobs/{job_id}` (when `media.enabled`) | client key **required** | middleware |
| `GET /pool/media/stats` (when `media.enabled`) | client key **required** | middleware |
| `POST /pool/drain`, `/pool/resume`, `/pool/vault/purge` | `POOL_DRAIN_KEY` | handler |
| `GET`, `POST /pool/setup` | `POOL_SETUP_KEY` (falls back to `POOL_DRAIN_KEY`); the `X-Pool-Operation: f864` variant requires `POOL_F864_KEY` **and** a loopback peer | handler |
| `/pool/gpu-window*`, `/pool/stats`, `/pool/testjobs*` (when testjobs enabled) | configured test-job token (`token_env`) | handler |

Leaving `client_key_env` empty still leaves most non-media routes unauthenticated by
design; keep the listener on a private network or behind an authenticating reverse proxy.

## Out of scope (by design)

- **No TLS**: the service speaks plain HTTP and is meant to sit behind a reverse proxy or on
  a private network.
- **No multi-tenant authorization**: client authentication is a single bearer key. It is
  optional on most routes when `client_key_env` is empty, but **required** on
  `/pool/media/*` when media is enabled. Anyone holding the key is trusted; there are no
  per-user quotas or scopes.
- **No sandboxing of the engines**: the proxy starts/stops engines and setups that the
  operator declared, using the actuators in the deployment unit. A wrong actuator in a
  config is an operational problem, not a vulnerability.
- **The test-jobs runner executes what the operator submits** on the boards it is enabled
  for; it is off by default and does not attempt to isolate submitted jobs from each other.
- Vulnerabilities that require an already-compromised host, an attacker with the client key,
  or a malicious config file.

## Supported versions

The latest tag on `master` is the supported version; releases are tags with a `CHANGELOG.md`
section. Fixes are released as a new patch tag rather than backported to older tags.
