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

## Out of scope (by design)

- **No TLS**: the service speaks plain HTTP and is meant to sit behind a reverse proxy or on
  a private network.
- **No multi-tenant authorization**: client authentication is a single optional bearer key.
  Anyone holding the key is trusted; there are no per-user quotas or scopes.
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
