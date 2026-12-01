# Changelog

Human-readable summary of what changed for someone **using** the pool proxy. One section
per **release**, not per commit: a commit message explains a change to the person reviewing
the diff, a release section explains it to the person running the service.

Releases are tags (`vX.Y.Z`) on `master`, and the section for a version is written **before**
the tag (the version in `pool_proxy/__init__.py` and the top section here must agree — a test
enforces it). While a version is untagged, its section says `(unreleased)`.

The public surface (config keys, routes, status codes, headers, metric names, `/stats` keys,
log lines used by runbooks, state directory layout, systemd `ExecStart`) is a contract: every
change to it is listed under **Changed** or **Removed**, never snuck in under **Fixed**.

---

## [0.2.0] — 2026-11-30

The release that makes the codebase legible: the two biggest files are decomposed, the rules
that used to live in two places have one owner each, and the external surface is pinned by
tests so a refactor can no longer change a dashboard silently. No behaviour was meant to
change; the exceptions are listed below.

### Added

- **Documentation set** (`docs/`): architecture (C4 views, request lifecycle, scheduler,
  virtual slots, STT chain, health, fences, state), concepts/glossary, configuration
  reference, operations runbook (deploy, drain, rollback, failure playbook), six ADRs and
  editable diagrams.
- **Generated configuration reference**: `tools/gen_config_docs.py` extracts every dataclass
  field with its default into `docs/configuration.md`, and a test fails when a key exists in
  the schema and is not documented. The prose stays hand-written.
- **Contract tests** for the surface consumers read: route table, `X-Pool-Reason`
  vocabulary, `/stats` key tree (names, never values), `/metrics` name set, and the full set
  of config keys with defaults — including the *live* deploy config and an `/stats` mounted
  from it.
- **Fast test subset** (`pytest -m fast`): everything that does not wait on a real clock,
  with the slow files listed (and justified) in one place. The full suite is a few minutes;
  the fast subset is about a minute, so a refactor step is verifiable in a coffee break.
- **Import-boundary test**: an AST check of the layered rules (scheduler does not import the
  HTTP layer, only the engine client opens sockets to engines, the test doubles live in
  `bench/` and are never imported by runtime code).
- **Vault observability**: save results by result/reason (`/stats.scheduler.vault.saves`
  plus a persisted Prometheus series), the single tmpfs floor with the key that decided it
  (`vault.floor`), the vault index orphan grace (`vault.index.orphan_grace_s`) and a
  durable eviction history that survives a restart.
- **Slot selection** has one owner (`routing/slotselect.py`) — the rule *and* the evidence
  gathering — used by both the foreground and the low-priority path.
- **Snapshot files** have one owner (`kv/snapshot.py`): filename, sidecars, size/usage, free
  space and privacy predicate; an AST test rejects a snapshot name built anywhere else.
- **Shutdown module** (`pool_proxy/shutdown.py`): the order of the shutdown steps, each
  step isolated, and the HTTP session closed in every case.

### Changed

- `scheduler.py` (4 100 lines) is now the `scheduler/` package (boards, collectors, queue,
  leases, migration, setups, session vault, facade); no module in the package is above 900
  lines.
- `app.py` went from 2 400 to about 1 000 lines: the composition and the route table stay,
  the rest moved to `http/proxy.py` (forwarding and SSE), `kv/dirty.py` (dirty-KV fence and
  backpressure), `routing/admission.py` (foreground loop), `routing/lowband.py` (low band),
  `routing/handoff_chain.py` (the explicit contention → cold → swap order) and
  `pool_proxy/shutdown.py`.
- `obs/` and `routing/` are packages (`metrics`, `request_log`, `counters`, `fences`,
  `canary`, `paths`; `request_info`, `pool`, `probe`, `admission`, `lowband`,
  `handoff_chain`, `slotselect`), and the duplicated test doubles were consolidated into
  `bench/`.
- **`/slots` of the park floor is cached for `probe_slots_ttl_s` (default 1.5 s) per board.**
  A burst of evictions used to cost one engine round trip each; the reading now serves the
  whole batch, and it is dropped as soon as the pool writes to that slot.
- **`/stats.scheduler.vault.budget` includes the live tmpfs floor** (`min_free_bytes` and
  `min_free_source`, same number and key as `vault.floor`). The report used to omit the
  headroom the save requires, so it could claim "fits" for a budget the first large save
  refused. Config validation keeps checking the declared caps only.
- The `/stats` blocks for the vault keep a **stable shape**: the list of refusal reasons is
  the declared vocabulary, zeros included.

### Fixed

- **`ERROR asyncio Unclosed client session` at shutdown.** The shutdown was a chain of
  `await`s: a step that raised — or was cancelled mid-shutdown — skipped the following ones,
  including the HTTP session close. Each step is now isolated, the failing step is named in
  the log, and the session is closed even when a step fails or the shutdown is cancelled.
- **The park floor measured only the first slot of `/slots`.** A victim in any other slot
  fell back to the estimated token count, so small one-shot sessions kept paying the fixed
  snapshot overhead they were supposed to avoid. The measurement now finds the victim's slot
  wherever it is in the list; a slot with a task in flight still means "unknown" and falls
  back to the previous behaviour.
- **An unknown save-refusal reason could add a key to `/stats`**, rewriting the shape that
  dashboards group by. It now stays in the Prometheus series (raw label) and in a warning,
  and the `/stats` vocabulary is fixed and tested.
- A snapshot that was demoted to the cold tier no longer counts against the hot budget while
  its copy is in flight, and the orphan pruning grace is 300 s (instead of 60 s) when the
  durable index is enabled, so a slow save is not mistaken for an orphan.

### Removed

- `slot_affinity.py` (the previous owner of the slot-selection rule) — replaced by
  `routing/slotselect.py`, with no compatibility shim.
- Dead code and duplicated helpers found while moving (unused methods, `hooks.NullHandoff`,
  literals duplicated in three gates).

---

## [0.1.0] — 2026-11-21

Initial public mirror of the service: scheduler with a global queue and leases, virtual slots
above `np` (session vault with TTL/LRU), cold handoff between boards, the STT product with a
CPU floor and hedge, health bridges for remote boards, the test-jobs runner and the KV tier
plugin (off by default). Untagged snapshot; the code shape predates the decomposition above.
