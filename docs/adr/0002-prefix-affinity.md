# ADR 2 — route by cached prefix before load

- **Status:** accepted
- **Context**

Agentic traffic re-sends a long, mostly unchanged prefix every turn. On the measured workload a
single wrong slot choice cost between ten and eleven thousand tokens of repeated prefill per
turn — several seconds each time, on the fast board too. Meanwhile the cheapest-looking heuristic
("least busy") actively destroys locality, because the idle board has none of the prefix.

- **Decision**

Routing prefers the board/slot that already holds the request's prefix, as long as the estimated
wait fits `affinity_max_wait_s`. Affinity is computed from the engine's own telemetry when it
exposes per-slot prefix hashes, and from a local mirror of message hashes otherwise. When
affinity wins and the client did not pin a slot, the proxy pins the chosen slot so the engine
actually writes into the slot that was priced.

The decision order is fixed and published in `X-Pool-Reason`, so the choice is auditable per
request and aggregatable as `pool_route_decisions_total{reason}`.

- **Consequences**

- Positive: prefix reuse becomes measurable (`estimated` at routing time vs `observed` from the
  response's cache counter) and is a first-class metric rather than an assumption.
- Positive: the cost model degrades gracefully — no probe capability means estimates, not
  failures.
- Negative: routing depends on engine telemetry, which adds a timeout to the request path. That
  is why probe results are cached (~1.5 s), the probe timeout is short, and a failed probe is
  dropped rather than retried into the request.
- Negative: stickiness can keep a conversation on a board that is slightly busier than an
  alternative; that is the intended trade, bounded by `affinity_max_wait_s`.

- **Alternatives rejected**

- *Round robin / least connections*: ignores the dominant cost.
- *Always pin by session hash*: leaves the slot empty on the first turn after any eviction, and
  cannot express "the prefix moved with the session".
- *Client-side routing*: requires every client to know the slot layout, which is exactly the
  coupling this service exists to remove.
