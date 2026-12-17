# RESTRUCTURE — making `pool_proxy/` readable again

**Status: closed (2026-11-30).** Waves 1–3, 4 (S17, S18 **and S19**, t2512) and 5 landed; the
three rows that are *announced* changes of the external surface (S20, S21, S22 — listed at the end
of §4, each a separate change with its own kill switch) are the backlog. §1 has the measured
before/after and the table below carries the commit that delivered each wave.

| Wave | Commit | In production |
|---|---|---|
| Net N1–N3 | `b3482f1f` | yes (wave 1 deploy) |
| 1 — pure moves (S1–S4) | `b3482f1f` | yes |
| 2 — `scheduler/` (S5–S10) | `ef0d3286` | yes |
| 3 — `app.py` (S11–S16) | `1ac7a671` | yes (`f2f3646`, 2026-11-30 18:53Z) |
| 4 — duplication (S17/S18 + F-298 phase 1) | `457c7584` | yes (wave 4 deploy) |
| 4 — one engine client (S19) | the t2512 patch set (`work/t2513/`) | no (ships with the next pool deploy) |
| 5 — docs/packaging (S23–S26) | `df24dd1c` (S24) + the wave-5 commit on top of `6732ffc3` | docs only, ships with the publication |

**Goal.** Make a small change (an admission rule, a threshold, a save path) a *local* edit that
can be tested in seconds, without changing anything that clients, dashboards or the engines
observe. Before the waves the same rule often lived in two places, and the two biggest files hid
ten responsibilities each.

---

## 1. Where we are

**Before** (this tree, 2026-11-29; the numbers the plan was written against): 54 modules,
27 840 lines, 101 test files, 1 220 tests collected (4 files do not import on Windows: `fcntl`),
`scheduler.py` 4 119 lines and `app.py` 2 333 lines, the fast suite 333 s.

**Now** (2026-11-30, after waves 1–5), `containers/pool-proxy/`:

| Metric | Value |
|---|---|
| Python modules in `pool_proxy/` | 76 (6 packages: `config/`, `http/`, `kv/`, `obs/`, `routing/`, `scheduler/`) |
| Lines in `pool_proxy/` | 31 894 (t2512: +430, quase todo `engine.py`) |
| Test files | 121 |
| Tests collected | 1 781 (the same 4 files still fail to import on Windows: `fcntl`) |
| Fast suite (`-m fast`) | 1 267 passed in ~55 s on Windows; contract snapshots + import boundaries inside it |
| Test intents (S26) | `-m unit` 1 084, `-m integration` 662, `-m bench` 12 |
| Config keys in `Settings` + `BackendCfg` + nested blocks | ~250 (unchanged; `configuration.md` is the reference) |

Largest modules now — no file in `scheduler/` above 900 lines and `GlobalScheduler`
(`scheduler/__init__.py`) at 429 lines (exit criterion of wave 2 met):

| Lines | Module | What it is |
|---:|---|---|
| 1 883 | `units.py` | unit router + host probe/admission + handoff planning + adapters (next candidate) |
| 1 638 | `stt.py` | chain + legs + board gate + hedge + multipart handling |
| 1 543 | `kvtiers.py` | tier store + verifier + budget/policy + metrics (plugin, off by default) |
| 1 251 | `handoff.py` | gate + transport + quarantine + HTTP client |
| 1 135 | `testjobs_runtime.py` | auth + scheduling glue + spawn + remote executor |
| 1 109 / 991 | `config/schema.py` / `config/validate.py` | dataclasses / validation |
| 1 097 | `slotops.py` | wire protocol + SQLite ledger + reconciliation |
| 1 011 | `app.py` | composition + routes + lifecycle (was 2 333; the lifecycle and the route table are what is left of the ≤400 target) |
| 898 / 816 / 693 / 668 / 662 / 626 / 429 / 377 | `scheduler/` (`vault`, `migration`, `queue`, `boards`, `collectors`, `vaulttier`, `__init__`, `setup`) | vault, migration, queue, boards, collectors, vault tier, facade, setups |

**F-302 module-size gate:** the pre-deploy gate enforces 1,000 lines and 65,536 bytes per
`pool_proxy/**/*.py` module. The versioned `tests/module-size-ratchet.json` records the exact
current line/byte ceiling for every legacy module already above either limit; those files may
not grow, and missing/malformed ratchet data makes the gate inconclusive (fail-closed). This is
a ratchet, not an exemption for new modules: new files get the ordinary limits automatically.
Refactor legacy exceptions down to the common ceiling and remove their ratchet entry.

The previous pass (`coord/reestruturacao/DESENHO.md`, 14/11) planned 17 slices for a 1.5k-line
`app.py`. Six landed (`config/`, `http/`, `cli.py`, `paths.py`, dead-code removal, slot-selection
extraction); the F-233 waves 1–3 added the rest of the shape, waves 4–5 removed the duplications
and shipped the documentation set and the public-repo hygiene.

**What "unreadable" costs, concretely** (all measured or observed in this tree's history):

- Slot selection for a conversation exists in two implementations; the second was fixed a
  month after the first, and the defect cost ~10 700 tokens of repeated prefill per turn.
- Four snapshot writers (handoff, contention, low sessions, tiers) each implement "is the slot
  dirty", filename rules, `.ckpt` sidecars and free-space checks.
- Six HTTP clients to engines with different timeouts and header handling.
- Thresholds like `8192` are literals in three different gates.
- `App` injects behaviour into collaborators by attribute assignment
  (`manager.block_switch = lambda …`), so a unit test of a collaborator cannot know what the
  composition imposes on it.
- The suite takes 3–4 minutes because tests wait on real clocks.

---

## 2. Target shape

One rule, one owner. Dependencies point in one direction; transport never imports products, and
products never import each other.

```
pool_proxy/
  cli.py, app.py            composition only: build services, register routes, start/stop
  config/                   schema.py (dataclasses) + validate.py (strict load)   [exists]
  http/                     routes, endpoints, drain, setup, proxy (forward + SSE)
  engine.py                 ONE HTTP client for every engine call (direct + router mode)
  routing/                  request_info, admission (foreground loop), lowband, slotselect
  scheduler/                boards, queue, leases, migration, vault, setup_switch, virtual wiring
  kv/                       dirty (fence/epoch/backpressure), sessions, handoff, swap35, tiers/
  products/                 stt/ (chain, legs, gate, hedge), testjobs/
  obs/                      metrics, request_log, counters, fences, canary, paths
  bench/                    fake engine + virtual clock (test-only, never imported by runtime)
```

| Rule | Why |
|---|---|
| `scheduler/` never imports `http/` or `app.py` | the scheduler must be testable without a server |
| `routing/` takes data (RequestInfo, board states), returns decisions | decisions become pure functions, testable with a virtual clock |
| only `engine.py` opens sockets to engines | one timeout policy, one error mapping, one place to add a header |
| `kv/` owns every snapshot write | one filename rule, one dirty rule, one free-space rule |
| `obs/` may be imported by anything; nothing imports `obs/`'s internals | metrics are leaves |
| `bench/` imported only by `tests/` | enforced by a grep/AST test |

Compatibility rule for every step: **the public surface does not move.** Config keys, routes,
status codes, headers, metric names, `/stats` keys, log lines used in runbooks, state-directory
layout, systemd `ExecStart`. A step that needs to change one of those is not a refactor; it is an
announced change with a kill switch and a rollback, and it is out of scope here.

---

## 3. The safety net (build it first)

Nothing below is safe without these three things. All are CPU-only, no GPU time.

| id | Step | Cost | Risk |
|---|---|---:|---|
| N1 | **Contract snapshot tests.** Serialize and pin: the route table (method + path), the `X-Pool-Reason` vocabulary, the `/stats` key tree (recursively, names only), the `/metrics` name set, and the full set of config keys with defaults. A refactor that changes any of them fails a test instead of a dashboard. | 3 h | none |
| N2 | **Fast suite (`-m fast`).** Mark the slow files (handoff, modes, contention, postsave, low) and give the scheduler/queue tests a virtual clock. Target: the fast suite under 60 s, so every step below can be verified in a coffee break. | 6 h | none |
| N3 | **Import-boundary test.** AST check of the layered rules in §2 (`scheduler/` must not import `http/`, only `engine.py` opens `session.*`, `bench/` is test-only). Fails the build on the first violation, so the shape cannot silently rot again. | 2 h | none |

Net effect: ~11 h of work that never touches production, and every later step becomes
"move code, run `-m fast`, run the contract test, commit".

---

## 4. Steps, in order of risk

**State at 2026-11-30 (plan closed):** done — N1, N2, N3, S1–S18, S23 and S24, plus the four
F-298 phase-1 suggestions approved by the owner (saves refused by the engine in `/stats`, park floor
from the real slot tokens, larger orphan grace with the index on, one tmpfs floor) and the wave-5
packaging (S25, S26) and **S19** (t2512: one engine client, guard by AST); partial — S22 (`clock.py`
is injected in the moved slices); **open, by decision** — S20, S21 (both change the external
surface: new config keys / renamed metrics) and the rest of S22. Those three rows are listed at the
end of this section as the backlog; they are not part of the plan's completion, they are announced
changes that need their own window.

Cost is worker-hours (no GPU). Risk is the chance of changing behaviour in production; "medium"
and "high" steps land behind the existing config switches and are deployed outside traffic
windows.

### Wave 1 — pure moves, no logic (low risk) — **done (`b3482f1f`)**

| id | What moves where | Verification | Cost | Risk |
|---|---|---|---:|---|
| S1 | `metrics.py`, `request_log.py`, `counters.py`, `fences.py`, `canary.py`, `paths.py` → `obs/` (re-export shims keep old imports working) | contract test + `-m fast` | 2 h | low |
| S2 | `probe.py` → `routing/probe.py`; `router.py` split: `RequestInfo` → `routing/request_info.py`, `BackendState`/`Pool` → `routing/pool.py` | `test_pool.py`, `test_probe.py`, `-m fast` | 4 h | low |
| S3 | `bench/` isolation check + move the six ad-hoc fake engines from test files into `bench/` (one fake with capabilities, one virtual clock) | the six affected test files | 6 h | low |
| S4 | Delete the shims and the duplicated helpers found while moving (dead methods, `hooks.NullHandoff`, literals duplicated in three gates → one constant) | `grep` = 0, `-m fast` | 2 h | low |

### Wave 2 — decompose `scheduler.py` (medium → high) — **done (`ef0d3286`)**

Each step is a move plus *no logic change*, verified by the contract test (identical `/stats`
keys and metric names) and by the file's own tests. Do them one per commit; a step that needs
more than ~400 moved lines is a step that was not split enough.

| id | Extract | Source area | Verification | Cost | Risk |
|---|---|---|---:|---:|---:|
| S5 | `scheduler/boards.py` — `BoardState`, `ThermalState`, `BoardStatus`, health samples and the four collectors | scheduler.py: board/collector classes | `test_t2413_*`, `test_t2416_*`, `test_t2272_gpu_windows.py` | 4 h | medium |
| S6 | `scheduler/vault.py` — `SessionRecord`, `SessionVault`, snapshot sweep/evict/orphan pruning | scheduler.py: vault section | `test_t2311_slots_resident.py`, `test_t2405_state_layout.py`, virtual-slot tests | 4 h | medium |
| S7 | `scheduler/queue.py` — `QueuedRequest`, `Priority`, `AdmissionLease`, dispatch, backpressure, duplicate suppression | scheduler.py: queue + dispatch | `test_r0_scheduler.py`, `test_t2395_park_restored.py`, `test_t2460_pool_batch.py` | 6 h | high |
| S8 | `scheduler/migration.py` — plan/execute, v4 compatibility check, transports | scheduler.py: migration + `check_v4_compatibility` | `test_state_contract*`, `test_t2098_units.py` | 5 h | high |
| S9 | `scheduler/setup.py` — `switch_setup`, drain/park/start/restore, rollback, on-demand hook | scheduler.py: setups | `test_t2160_setups.py`, `test_t2198_on_demand.py`, `test_t2318_combined_config.py` | 5 h | high |
| S10 | `scheduler/__init__.py` — `GlobalScheduler` becomes a facade with read-only properties for the attributes tests reach into; shims removed in a later commit | — | full `-m fast` + contract test | 4 h | medium |

Exit criterion for Wave 2: no file in `scheduler/` above 900 lines, `GlobalScheduler` under 600,
and the queue/lease decisions callable from a test with a virtual clock and no HTTP server.

### Wave 3 — decompose `app.py` (high risk, highest payoff) — **done (`1ac7a671`, deployed `f2f3646`)**

| id | Extract | Verification | Cost | Risk |
|---|---|---|---:|---:|
| S11 | `http/proxy.py` — `_forward`, SSE handling, `X-Pool-*`, `cache_n` (target: the only place that writes a response) | `test_pool.py`, `test_metrics_integration.py`, `test_t2238*` if present | 3 h | medium |
| S12 | `kv/dirty.py` — mark/flush/wait/writer/epoch/release and the backpressure route | `test_t1856_repro.py`, `test_t1856_dirty_fence.py`, `test_postsave.py` | 5 h | high |
| S13 | `routing/admission.py` — the foreground loop (route → gate → acquire → forward → retry/spill) | `test_pool.py`, `test_metrics_gates.py`, `bench/` scenario | 6 h | high |
| S14 | `routing/lowband.py` — low band loop, gaps, sticky affinity, deadlines | `test_low_priority.py`, `test_t1843_foreground_slot_stickiness.py` | 5 h | high |
| S15 | `routing/handoff_chain.py` — the hardcoded `contention → cold → swap35` order becomes an explicit, ordered list of planners | `test_handoff*.py`, `test_contention.py` | 4 h | high |
| S16 | `app.py` = composition + routes (target ≤ 400 lines) | full suite | 3 h | medium |

### Wave 4 — remove the duplication that caused incidents — **S17/S18 done (t2509); S19 done (t2512); S20/S21/S22 open by decision**

| id | Change | Verification | Cost | Risk |
|---|---|---|---:|---:|
| S17 | One slot-selection owner (`routing/slotselect.py`) used by both the foreground and low paths; keep `slot_affinity.py` behaviour as the reference — **done (t2509)**: the module moved and the *evidence gathering* moved with it (`choose_for`), so neither caller can grow its own rule; `slot_affinity.py` was deleted (no shim). Contract + property test: `tests/test_t2509_slotselect.py` | `test_t1843*`, `test_t2232_session_slots.py`, new property test that both callers agree | 3 h | medium |
| S18 | One snapshot writer (`kv/snapshot.py`): filename, `.ckpt`, free space, privacy, dirty rule; handoff/sessions/tier call it — **done (t2509)**: names/family/usage/free-space/privacy live there (`kv/dirty.py` already owned the dirty rule); five writers call it and an AST test fails anyone who builds a snapshot name elsewhere. `tests/test_t2509_snapshot_owner.py` | handoff + sessions + tier tests | 8 h | high |
| S19 | One engine client (`engine.py`): `props`, `slots`, `tokenize`, `apply_template`, `chat`, `slot_op`, `capability` — **done (t2512)**: `engine.py` owns the URL/`Authorization` (`Target`/`target_of`/`auth_headers`), the per-role budgets (`Timeouts`), the failure classification (`Failure`/`EngineFail`) and the wire vocabulary (`PROPS`/`SLOTS`/`MODELS`/`TOKENIZE`/`APPLY_TEMPLATE`/`COMPLETION`/`CHAT`/`INPUT_TOKENS`/`HEALTH`, `slot_op_path`/`parse_slot_op`). Callers migrated in two phases — reads first (`routing/probe.py`, the handoff transport `_raw_req`/`tokens`, `routerctl._req`, the health loop), then writes (`slot_op_path` in `slotops`/`handoff`/`sessions`/`units`/`lowband`/`proxy`, the raw `chat` of `_forward` and the origin `/completion`). Change of shape, declared: `slot_op` is `slot_op_path`+`parse_slot_op` (the ledger is the only sender of slot operations, so a second write path would own nothing). Guard: `tests/test_import_boundaries.py::test_only_the_engine_client_talks_http_to_an_engine` (AST, both directions + declared non-engine services) and the pre-existing `SESSION_OWNERS` pin | `test_handoff.py`, `test_handoff_router.py`, `test_probe.py`, `test_mi50_modes.py`, `test_pool.py`, `test_metrics_integration.py`; new `tests/test_t2513_engine_client.py` (23) | 8 h | high |
| S20 | Thresholds and magic numbers into config (the `8192`s, image tokens, free-space floors) — **announced**: adds keys, changes no default | config contract test + `-m fast` | 2 h | medium |
| S21 | Metric naming pass (`pool_*`, `_total` on counters, one registry) — **announced**: dashboards are consumers | contract test updated deliberately, dashboards checked | 3 h | medium |
| S22 | `Clock` injected in `routing/` and `scheduler/` (the virtual clock from N2 makes this almost free once Wave 2 lands) | grep for `time.monotonic`/`asyncio.sleep` outside allowed modules | 3 h | medium |

Follow-ups that landed after S17/S18, from the wave-4 review (t2511):

- **`/slots` cached for the park floor** (`probe_slots_ttl_s`, 1.5 s, per board). A burst of
  evictions used to cost one engine round trip per victim; the cache is dropped as soon as the
  proxy writes to that slot, an unreadable `/slots` is never cached, and `probe_slots_ttl_s: 0`
  is the kill switch. Also fixed there: the floor measurement looked at the first item of
  `/slots` only, so a victim in any other slot silently fell back to the estimated tokens.
- **`vault.budget` includes the live tmpfs floor** (`min_free_bytes`/`min_free_source`, the same
  number and key as `vault.floor`). The report could claim "fits" for a budget that the first
  large save refused; config validation still checks the declared caps only.
- **Values contract for the new `/stats` blocks** (`tests/test_t2511_stats_values.py`): refusal
  reasons are the declared vocabulary, `refused_total` is their sum, the Prometheus series counts
  the same numbers, `floor.source` is one of four declared keys, `index.orphan_grace_s` is the
  resolved value, and `budget.min_free_bytes` is the floor. A reason outside the vocabulary no
  longer adds a key to `/stats`.
- **Shutdown owns the session close** (`pool_proxy/shutdown.py`, SPLIT out of `app.py`): each
  step is isolated, a failing step is named in the log, and the `ClientSession` is closed even
  when a step fails or the shutdown is cancelled — the `Unclosed client session` of some restarts
  is gone, with a test.

### Wave 5 — documentation and packaging — **done (S23–S26)**

| id | Change | Cost | Risk |
|---|---|---:|---|
| S23 | Ship `docs/` (this set) in the repository, `README` reduced to a short entry point that links to it | 1 h | none |
| S24 | Generate `docs/configuration.md` from `config/schema.py` (a script + a test that fails when a key is undocumented). Kills the "README rots" failure mode permanently — **done (t2507)**, with one deliberate change of shape: the generated part is a **seção** inside the page (`tools/gen_config_docs.py`, markers `BEGIN/END GERADO`) plus `tests/test_config_doc.py`, and the prose stays hand-written (the curated tables are organised by subject, not by dataclass; generating them would lose the "why"). The test fails when a key exists in the schema and not in the page | 3 h | none |
| S25 | Public-repo hygiene (§7): `CHANGELOG.md`, `SECURITY.md`, `.github/` templates, tag-driven releases — **done (t2511)**: `CHANGELOG.md` with one section per release, `SECURITY.md` (scope and out-of-scope), `.github/ISSUE_TEMPLATE/{bug_report,feature_request}.md` + `PULL_REQUEST_TEMPLATE.md`, `pool_proxy.__version__` and a guard (`tests/test_release_hygiene.py`) that fails when the version and the top CHANGELOG section disagree, when a section is empty or out of order, when `SECURITY.md`/the templates disappear or when a README link breaks. The export tool preserves the destination `LICENSE` (the public repo already has one) | 2 h | none |
| S26 | Split tests by intent: `tests/unit` (pure), `tests/integration` (fake engine), `tests/bench` (scenarios), with the N2 markers — **done (t2511), with a deliberate change of shape**: the files stay where they are and the intent is a **marker** (`-m unit`, `-m integration`, `-m bench`) owned by one list (`tests/conftest.py::INTEGRATION_FILES`, `bench` by path), the same pattern as `SLOW_FILES`. Moving 111 files would mean rewriting `Path(__file__).parents[N]` in 60 of them (they reach the package, `deploy/` and `bench/`) for zero behaviour gain, right before a publication. The guard (`tests/test_suite_layout.py`) is what the split is for: it fails when a listed file disappears, when an entry has no reason, and — the direction that rots — when a test that boots a server (`AppRunner`/`TCPSite`) is **not** in the integration list | 4 h | low |

---

## 5. Totals

| Wave | Cost | Risk ceiling | Blocking dependency |
|---|---:|---|---|
| Net (N1–N3) | 11 h | none | — |
| 1 — moves | 14 h | low | Net |
| 2 — scheduler | 28 h | high (2 steps) | Net, S2 |
| 3 — app | 26 h | high (4 steps) | Net, S11 before S13/S14; S12 before S13 |
| 4 — duplication | 27 h | high (3 steps) | Waves 2 and 3 (needs the seams) |
| 5 — docs/packaging | 10 h | none | none (S23 can go first) |

~116 h total of the original plan, zero GPU-hours (everything is verifiable on CPU; a couple of
steps deserve a smoke turn on real engines after deploy, which is minutes of GPU, not a campaign).
Spent through 2026-11-30: net + wave 1 + wave 2 + wave 3 + S23 ≈ 75 h, all CPU; waves 4–5 and the
wave-4 review added ≈ 22 h more (S17/S18, the F-298 phase-1 set, S24–S26 and the t2511 follow-ups),
so ≈ 105 h of the 116 h are spent (S19 ≈ 8 h more, all CPU, t2512), all CPU. What is left (S20, S21,
S22 ≈ 8 h) has no GPU component either — but each of those changes the external surface (new config
keys, renamed metrics, a clock everywhere), so each is an announced change with its own window, not
a refactor step.

Do not start Wave 2/3 while another batch is editing the same files: the moves are mechanical
but they conflict on every line.

---

## 6. Verification per step (the definition of done)

1. `git diff --stat` of the step is dominated by pure moves; logic changes, if any, are listed
   line by line in the commit message.
2. `pytest -q -m fast` green, plus the targeted test file(s) from the table.
3. The contract test (N1) green: identical routes, reasons, `/stats` keys, metric names, config
   keys and defaults.
4. `/stats` and `/metrics` from a local instance diffed against a saved snapshot from the
   previous commit (names and label sets, not values).
5. No new import violates §2 (N3 test).
6. Rollback for every step is `git revert` of one commit — which is only true if the steps stay
   small. If a step needs a config switch to be safe, it was too big.

### Smoke after deploy (only for steps touching the hot path)

One drained restart in a quiet window, then: `/health` 200, `/stats.health` all `ok`, one chat
turn with an expected `X-Pool-Reason`, one low-band turn, `/slots` showing the expected
residency, and `pool_route_decisions_total` incrementing with the same reason mix as before.

---

## 7. Public repository shape

The code is published as a sanitized mirror; the layout below is what a reader of the public repo
sees, and it is also what makes the project legible without the internal history.

```
.
├── README.md              short: what, why, quick start, diagram, links
├── CHANGELOG.md           human-readable, one section per release (not per commit)
├── SECURITY.md            how to report a problem, what is out of scope (it is a lab tool)
├── LICENSE                kept from the public repo by the export (it is not in this tree)
├── .github/               issue templates + pull request checklist
├── docs/                  this documentation set + diagrams/
├── config.example.yaml
├── deploy/                systemd unit, drop-ins, example configs, setup files
├── bench/                 fake engine, virtual clock, replays
├── tools/                 gen_config_docs.py (the generated part of configuration.md)
├── pool_proxy/            the package
└── tests/
```

The tree above **is** `containers/pool-proxy/` (what the export copies): the export root is
this directory, not the repository root. The only files the export keeps from the destination
are `LICENSE` (already in the public repo) — everything else is overwritten or removed.

Rules for publishing (already applied by the export tooling, restated because they are easy to
forget):

- The export must run a **sanitization gate** over the whole tree — hostnames, addresses, host
  identifiers and personal paths — and fail the publish, not warn.
- Docs are part of the tree, so they go through the same gate. Writing `docs/` in a way that
  needs sanitizing is a sign the text leaked operational detail; prefer `board-a`, `backend-b`,
  `<control-service-url>` over real values.
- Releases are tags (`v0.x.y`) with a CHANGELOG section, not branch pushes with a narrative
  commit message.
- The public README should never be the only description of behaviour (that is how it became a
  700-line changelog). Behaviour lives in `docs/`, the README points at it.

What the export does today (`scripts/deploy/export-pool-proxy.py`, reviewed in the wave-5 batch):

- **Exclusion list with a reason per entry** (directory, glob or file): internal planning
  (`coord/`), the live config, state/log/ledger artifacts, credentials by pattern, and the tests
  that can only pass inside the private repo because they read what lives outside the package
  (engine packaging, `scripts/`, diagnostic data). Excluding a test is a decision written in the
  tool, not a silent skip.
- **Substitutions** keep the public tree *loadable*: IPs in URLs become RFC1918 documentation
  addresses (the config validator rejects hostnames in actuator/executor URLs, so a hostname
  placeholder would publish a tree whose own tests fail), bare IPs become board names, CT/LXC ids
  become host names, personal paths become generic ones.
- **Shape check** (fails the publish): `README`, `CHANGELOG`, `SECURITY`, `docs/`, `deploy/`,
  `bench/`, `tools/`, `pkg`, `pytest.ini` and `.github/` must be there.
- **Gate** (fails the publish, never warns): internal IP, container id, personal path, internal
  host name, e-mail, private key and literal credential; the four benign fixtures that the scanner
  flags are declared with their reason, so a new hit is always a decision.
- `.public-mirror` is written at the root of the export with the exclusion list: the suite guards
  that assert *coverage* of the private tree (the `SLOW_FILES`/`INTEGRATION_FILES` lists cite
  excluded files) declare themselves off there, and only there.

What publishing does today (t2514; suggestions 1–3 of the wave-5 batch):

- **One command** (`scripts/deploy/publish-pool-proxy.sh`, tested offline by
  `scripts/coord/tests/test_publish.sh` — moved there by t2516/F-388, so the preflight of
  `scripts/deploy/` covers the publisher's LF and `bash -n`):
  clone the public repo into a tmp → export into a *separate* directory (the export still replaces
  its own destination, so the destination is never the clone; `LICENSE` is copied from the clone's
  `HEAD` blob first, and the export keeps it) → sync into the clone **without touching `.git`** →
  an **independent scan** of the result (lab RFC1918 `192.168.`, Tailscale, e-mail, internal host
  name, personal path, private key and *service token patterns*: `ghp_`, `github_pat_`, `glpat-`,
  `xox*-`, `sk-`, `AKIA`, JWT) → summary diff. Default is **dry-run**; commit/push requires
  `--push --yes` *and* a green gate (export `GATE_OK` + shape + clean scan), and `--tag vX.Y.Z`
  requires a CHANGELOG section. There is no forced push.
- **The export gate runs in the private tree** as a `-m fast` test
  (`tests/test_t2514_export_gate.py`): a commit that would leak an internal address or break the
  public shape fails before the push, not during it (measured: ~8 s, `--dry-run` ~1.5 s).
- **`EXCLUDE_FILES` is self-checked** (`tests/test_t2514_exclude_files.py`): every test that
  matches `SINAL_LE_FORA` (reads `parents[3]`, `containers/amd|nvidia`, `scripts/`, `ai_docs/`,
  `work/`) must be in the list, and every entry the signal does not explain must be declared with
  a mechanically verified motive (dependency inside an imported module, or data that the export
  sanitizes/renames). The audit already found a hole: `test_t2142_swift15_amd.py` produced a
  collection *error* in the mirror.
- **LF is mandatory before a tree goes to the CT** (t2514 item 4):
  `scripts/coord/tests/empacotar-arvore-leve.sh` normalizes CRLF in declared text files and in
  anything with a shebang, and **fails the package** if a `.sh`/`.bash`/`.service`/`.timer`/`.unit`
  or shebang file still has CRLF; `--verificar` applies the same rule to a package built by hand.
  One `grep` per file on a 1 200-file tree costs ~8 min, so the rule runs on the bytes the packer
  already has instead (see `scripts/residuos/lf-check.sh` for the file-list version).

---

## 8. Risks and open questions

| Risk | Mitigation |
|---|---|
| Moving code while a batch is in flight creates conflicts on every line | Gate Wave 2+ on the tree being quiet; Waves 1.5 and 5 can run in parallel. |
| A "pure move" silently changes behaviour (default argument, import side effect, module-level constant captured at import time) | Contract test + `-m fast` + one commit per move. Explicitly re-check module-level state (`state_path()` must stay resolved at call time). |
| Splitting the scheduler breaks the tests that reach into `GlobalScheduler` internals | Keep read-only properties during the move; delete them only when a grep of `tests/` is zero. |
| The virtual clock changes timing semantics of existing tests (order of `sleep` resolution) | Port a handful of tests first, prove they still detect the real defects (re-run the historical failing case), then convert the rest. |
| `engine.py` unifies six clients with different timeout semantics | **Landed (t2512)** in two phases (reads, then writes), one timeout table (`engine.Timeouts`, resolved from `Settings`) and the error classification in `engine.Failure`; no kill switch was needed because the wire is byte-identical (same paths, same timeouts, same messages) and the contract snapshots did not move. |
| Threshold extraction (S20) and metric renaming (S21) touch the public surface | They are annotated as *announced*: new keys with unchanged defaults, metrics renamed with the old names exported for one release. |
| Generated `configuration.md` drifts because someone edits the page | The generator writes a "generated, do not edit" banner and the test fails on drift; prose sections stay hand-written. |

**Open questions for the owner** — answers as of 2026-11-30:

1. `docs/` at the repository root: **answered by S23**, the set ships as root `docs/` (it is
   already the export root, so packaging survives).
2. A tag per release: **answered by S25** — tags are release-level (`vX.Y.Z` with a CHANGELOG
   section written for whoever runs the service), not per promoted commit; a test keeps the
   package version and the top section in sync.
3. Keeping the low band and the test-jobs product in the public set: **still open**. They are
   documented today (they are real behaviour, and hiding them would make `docs/` lie about the
   config keys). If the owner wants an internal section, it becomes `docs/internal/` plus an
   exclusion line in the export, not a rewrite.

