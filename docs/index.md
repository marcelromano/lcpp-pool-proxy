# Documentation map

This set is written for humans first: read the page you need, follow the links, stop when
your question is answered. Everything here is derived from the code (`pool_proxy/`), not the
other way around — if a page disagrees with the code, the code wins and the page is a bug.

## Reading paths

**"I have ten minutes."** [README](../README.md) → [concepts](concepts.md) → the diagrams in
[diagrams/](diagrams/).

**"I am going to change the scheduler."** [architecture](architecture.md) (request lifecycle,
scheduler, virtual slots) → [concepts](concepts.md) → `pool_proxy/scheduler/` and `tests/`.

**"I am on call."** [operations](operations.md) → `/stats` and `/metrics` sections →
[failure playbook](operations.md#failure-playbook).

**"I am writing a config."** [configuration](configuration.md) → `config.example.yaml` →
[concepts](concepts.md) for anything unfamiliar.

**"Why is it built this way?"** [architecture § design decisions](architecture.md#design-decisions)
→ the six records in [adr/](adr/).

## Catalog

### Orientation

| Page | One line |
|---|---|
| [README](../README.md) | What the proxy is, why it exists, how to start it |
| [concepts.md](concepts.md) | Glossary: pool, board, product, setup, slot, lease, fence, handoff, hedge, … |
| [index.md](index.md) | This map |
| [CHANGELOG.md](../CHANGELOG.md) | Release history: one section per tag, written for whoever runs the service |
| [SECURITY.md](../SECURITY.md) | How to report a problem, and why "no TLS" is by design |
| [RESTRUCTURE.md](RESTRUCTURE.md) | The refactor plan, its state (waves 1-5 landed) and the before/after numbers |
| [README-legacy.md](README-legacy.md) | Original v1 README — pre-refactor module paths, history only |

### Design

| Page | One line |
|---|---|
| [architecture.md](architecture.md) | C4 views, request lifecycle, scheduler, setups, virtual slots, STT chain, health, fences, state |
| [architecture.md#design-decisions](architecture.md#design-decisions) | The twelve decisions that explain most of the shape of the code |
| [adr/0001-single-gateway.md](adr/0001-single-gateway.md) | Every local model request goes through one proxy |
| [adr/0002-prefix-affinity.md](adr/0002-prefix-affinity.md) | Route by cached prefix, not by load |
| [adr/0003-demand-driven-mode-switching.md](adr/0003-demand-driven-mode-switching.md) | One model set at a time, swapped on measured demand |
| [adr/0004-vault-above-np.md](adr/0004-vault-above-np.md) | More sessions than slots, paid for by measured restore cost |
| [adr/0005-health-hysteresis.md](adr/0005-health-hysteresis.md) | Doubt holds, evidence fails closed |
| [adr/0006-stt-hedge.md](adr/0006-stt-hedge.md) | The GPU wins inside the budget; the CPU runs in parallel |
| [adr/0007-load-driven-setup-switching.md](adr/0007-load-driven-setup-switching.md) | A setup also swaps on capacity: sustained overload of the product that is present, in shadow first |
| [politica-trafego.md](politica-trafego.md) | The setup follows the traffic mix: demand per product, matrix demand → profile, swap-cost hysteresis, live sessions first (t2941; design + `units.traffic`) |

### Using it

| Page | One line |
|---|---|
| [configuration.md](configuration.md) | Every key, its default and what it changes |
| [operations.md](operations.md) | Deploy, drain, rollback, what to watch, what to do when it breaks |
| [diagrams/context.excalidraw](diagrams/context.excalidraw) | C4 context as an editable diagram |
| [diagrams/request-lifecycle.excalidraw](diagrams/request-lifecycle.excalidraw) | One request, end to end |
| [diagrams/setup-switch.excalidraw](diagrams/setup-switch.excalidraw) | What a setup switch actually does |
| [diagrams/stt-chain.excalidraw](diagrams/stt-chain.excalidraw) | STT legs, GPU gate and CPU hedge |

### Contributing and releasing

| Page | One line |
|---|---|
| [PULL_REQUEST_TEMPLATE](../.github/PULL_REQUEST_TEMPLATE.md) | The checklist a change goes through (surface, tests, one-owner rules) |
| [CHANGELOG.md](../CHANGELOG.md) | Releases are tags: the top section and `pool_proxy.__version__` must agree |
| [SECURITY.md](../SECURITY.md) | Scope of a security report (it is a lab tool) |

## Conventions used in these pages

- **Bold terms** are defined in [concepts](concepts.md).
- Code anchors look like `scheduler/__init__.py:GlobalScheduler.submit` — file, then symbol. Line
  numbers are deliberately avoided; they rot.
- Config keys are written as `settings.queue_timeout_s`, matching the YAML path.
- Numbers (defaults, measurement results) are copied from the code or from `docs/` —
  if you see a number here that the code does not have, treat the page as stale.
