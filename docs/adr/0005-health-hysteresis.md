# ADR 5 — doubt holds, evidence fails closed

- **Status:** accepted
- **Context**

Health telemetry is sampled over the network: a small read-only service per board host that
publishes GPU and engine state. That service gets restarted (deploys, reboots) while the GPU and
the engine are perfectly fine. The first version treated one bad sample as "board absent": a
telemetry restart therefore evicted a healthy board, dropped its session bindings and fenced its
KV — an outage caused by a monitoring component.

The opposite mistake is worse: a board whose engine silently fell back to CPU keeps accepting
work and answers 20× slower, because "no proof" was read as "probably fine".

- **Decision**

Two states, two rules:

- **Doubt holds.** A missing or malformed sample counts toward a streak. Below the threshold, and
  while the last good sample is recent, the board stays eligible and the reason is logged. This
  makes a restarting bridge a non-event.
- **Evidence fails closed.** A *valid* sample that positively says the engine is not on the GPU
  (or a hard failure signal: upstream down, broken mode, explicit drain) evicts the board
  immediately and invalidates the last good sample. Hysteresis is for uncertainty, never for
  proof.

Both telemetry paths — the bridge collector and the direct `/health` poll — implement the same
three-state vocabulary (`ok` / `held` / `absent`) with the same reason strings, so an operator
reads one language in `/stats` and in logs.

Thresholds are config, and setting the streak threshold to `1` restores one-sample fail-closed for
installations that prefer it.

- **Consequences**

- Positive: telemetry deploys no longer cause production evictions.
- Positive: a real CPU fallback is still removed at once, which is the case that actually costs
  latency and accuracy.
- Negative: an eviction can be delayed by at most `absent_hold_s`; that window is a documented
  trade, not a bug. Keep it short (tens of seconds).
- Negative: more state per board (streak, last good timestamp, reason) that must be published and
  tested — cheap compared with the outages it prevents.

- **Alternatives rejected**

- *Boolean health*: cannot distinguish "I don't know" from "definitely not", which is the whole
  problem.
- *N consecutive failures only*: with a 10 s poll, a board that is genuinely down keeps receiving
  work for the whole streak; interpreting a positive answer immediately is both faster and safer.
