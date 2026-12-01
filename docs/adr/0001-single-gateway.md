# ADR 1 — one gateway path for every local model request

- **Status:** accepted (since 2026-11-02)
- **Context**

The bench started with per-alias destinations: some model names pointed straight at an engine,
others at a gateway. Every direct path grew its own rules for queueing, retries and cache
affinity, and those rules drifted. The concrete failure modes were: a client could bypass the
queue and starve an interactive turn; two controllers could send slot operations to the same
engine; and "why is this slow" had a different answer per alias.

- **Decision**

Every local model request goes through the proxy. Public model names may still be aliases, and a
gateway (LiteLLM or similar) may sit in front, but there is **one** hop to the engines: the
proxy. Non-local traffic (cloud models, unrelated services) is explicitly out of scope.

We enforce this with a test that inspects the rendered gateway configuration: no local alias may
declare an `api_base` that bypasses the proxy, and no model name may be defined twice.

- **Consequences**

- Positive: one admission point, one set of cache-affinity rules, one place to look when
  something is slow, one place that can fence a board.
- Positive: new products (embeddings, OCR, speech, test jobs) reuse the same queue and the same
  observability instead of inventing a second path.
- Negative: the proxy is a single point of failure for all local inference; a crashed proxy
  means no local models. Mitigated by keeping the service small, restartable and stateless
  except for caches, and by not letting any feature depend on its own long-lived process state.
- Negative: every new product must be integrated *here*, which is real work, instead of being
  bolted on beside it.

- **Alternatives rejected**

- *Per-client routing tables*: keeps working until the first client that needs prefix affinity or
  a slot lease; nobody can reason about the aggregate.
- *A generic reverse proxy plus a sidecar scheduler*: two processes that must agree on state
  (slots, epochs, fences) over a network boundary — strictly more failure modes than one process
  owning the state.
