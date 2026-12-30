# Backend maintenance (t1988)

`POST /pool/drain` and `/pool/resume` require `Authorization: Bearer <POOL_DRAIN_KEY>`.
The key is a dedicated environment variable on the pool service, **not** the client key
or testjobs token. Missing key disables both verbs (401). Never log or put it in argv.
These routes are independent of `testjobs.enabled`.

JSON: `{"backend":"backend-u","ttl_s":3600,"wait_s":300}`.
Alternatively select `engine_id` using an exact configured direct/child engine ID.
If both selectors are supplied they must resolve to the same unique backend. Selecting
one child pauses the **whole router backend**, since its GPU is shared by the modes.
TTL is finite, 1–7200 seconds; `0 < wait_s < ttl_s`. Defaults: 3600 / 300.

Drain closes admissions synchronously; existing inference and post-response writers
are not cancelled. Foreground, low, nontext, handoff source/target and mode recovery
respect the pause. Other eligible backends remain available. Foreground without an
alternative waits up to `queue_timeout_s`; low/nontext retain their existing queue
budgets. Exhausted queues can still return 503: no promise of infinite capacity.
Already reserved requests are fenced again before acquiring an inference slot.

200 with `drained:true` means reservations/inflight/slot holds, deferred dirty saves,
writers and known persistent operations (including terminal-but-unACKed operations)
are clear. 409 means **do not stop the engine**; the pause stays until resume/TTL.
An unreadable ledger, ambiguous operation or dirty fence never counts as drained.
Drain does not erase private KV, reset health, clear writer fences or manufacture ACKs.
Existing reconciliation remains responsible for releasing retained operations.
Disconnected HTTP clients do not cancel drain/save work.

Resume is idempotent and only removes the maintenance pause. TTL expiry has the same
admission effect (monotonic lease, checked on every admission; no timer polling needed).
A pool restart loses the in-memory maintenance lease: maintenance callers must not
restart the pool during a GPU window. Drain is not a persistent cross-process lock,
nor an exclusion mechanism for a second administrator. Serialize GPU operators via
gpu-run as before. Keep window+restore below TTL, or renew the lease explicitly.

`GET /stats` includes `drain` by backend: paused, remaining TTL, inflight, queued and
fenced. Engine health remains distinct from an intentional maintenance pause.

## Native `gpu-run` KV evacuation (F-974)

After the mandatory `/pool/gpu-window` fence and before starting the ticket
command, `scripts/gpu-run` optionally calls `POST /pool/gpu-window/evacuate`,
using the same executor token and `{ "unit": ..., "ticket": ... }`. This
endpoint does **not** acquire a maintenance lease or grant permission to stop
an engine. Failure (including a missing route on an older pool) is ignored.

The pool skips immediately if the fence snapshot already rules out a single
live window with a healthy single-GPU peer; it force-refreshes the queues before
any save. Only idle, owned, persistable sessions covered by virtual slots are
eligible. Saves go through the existing v4 handoff and vault index, subject to
an eight-second server budget and a nine-second caller timeout. An oversized,
busy or refused save does not delay admission beyond this optional budget; a
warm restore is still subject to the ordinary product/layout checks.

## window_guard integration

The backend-e/backend-at `Board.drain_cmd` invokes
`python3 /usr/local/lib/parkpipe/parkpipe/window.py pool-drain <backend> --until-drained`;
`resume_cmd` invokes `pool-resume`. It uses root-only `/etc/example/env-02.conf` containing
`POOL_URL=http://192.0.2.1:8100` and the dedicated `POOL_DRAIN_KEY` (plain unquoted
values, no shell expansion). Provision through the secret-management procedure, never
in this repository.

`--until-drained` (t2314) makes the hook **patient**: it sends `ttl_s=7200` (long lease, so
the fence never reopens between attempts) with a short `wait_s=5` per POST and retries on
**409** until the backend reports `drained:true` or the window deadline expires
(`--timeout-s`, which the harness sets to its own drain budget minus one sample interval).
Before, a single POST with `wait_s=45` under a 60 s subprocess timeout turned every
in-flight turn into a refused window (two tickets in t2311, 2m52s and 11m06s, both without
touching production). 400/401/500/malformed JSON is still an immediate fail-closed refusal
and is **not** retried; missing credential, network failure/timeout or old server 404 keep
the degraded legacy fallback below.

After the pool barrier, the t1985 local `/slots` proof still runs (two idle samples).
Healthy restore resumes routing; a pre-stop drain refusal also resumes. Failed restore
keeps the backend paused until repair/TTL. Missing credential, network failure/timeout
or old server 404 logs a **degraded** fallback to the legacy local slots guard. This
explicit availability fallback cannot prove pool writers/ACK clear and retains the
legacy race between idle sampling and stop. Set `PARKPIPE_POOL_DRAIN_STRICT=1` in
`/etc/example/env-02.conf` (or the hook process environment, which takes precedence)
to refuse missing credentials, network/timeout and old-server 404 instead of falling
back. The default remains legacy-compatible; strict mode still requires local idle
proof after a successful pool barrier. Resume failures are also reported nonzero;
never unpause an unhealthy engine just to satisfy the hook. HTTP 400/401/409/500 is
not silently degraded in either mode.

Install the pool endpoint/key first, then window.py on backend-r/backend-bz via the deploy slices.
Ensure the installed canonical parkpipe is on PYTHONPATH for the hook subprocess too.
No extra Python package/module needs installation. Task-local window.py copies are not
updated by canonical deploy. Never test these verbs against production without an
operational window: even a CPU curl would deliberately alter routing.
