# ADR 4 — sessions above `np`, paid for by measured restore cost

- **Status:** accepted (feature off by default; enabled per bench)
- **Context**

A board exposes `np` slots (typically one to three). Real usage has more live conversations than
that. Dropping a conversation's KV costs a full cold prefill next turn — minutes for a long
agentic context — while restoring a snapshot costs seconds. Measured on the AMD pair: restore
throughput around 1 GB/s, i.e. ~0.34 s for an 8k-token state and ~3.8 s at 250k tokens, with
snapshot sizes around 188 MiB plus ~13 kB per token. Readmission from a snapshot came out 16× to
130× cheaper than a cold prefill.

So the choice is not "keep everything in VRAM" (impossible) nor "recompute" (wasteful); it is a
cache with a real cost model.

- **Decision**

Add a **virtual** layer above physical slots: a session's residency is `vram`, `host` (parked as a
snapshot) or `absent`. The policy decides admission, parking and eviction; it performs no I/O and
is deterministic. The scheduler executes saves and restores through the same slot-operations
contract used by handoff and migration.

Because the numbers matter, the policy prices decisions with *configured, measured* throughput and
sizes, and refuses a park it cannot afford to restore. A failed park is a refusal, never a silent
KV loss. The parked set is bounded by bytes and TTL, with LRU/CLOCK eviction over idle residents
only.

Two operational lessons were encoded afterwards:

- **Reconciliation must be bounded.** Reading `/slots` from a board that accepts TCP but never
  answers must not block boot: per-read and total deadlines, and a board that cannot be read is
  left *pending* and retried — never assumed clean.
- **Exposure must be measured.** A canary that is enabled but never acts is not "green"; it
  reports the seconds since it last acted.

- **Consequences**

- Positive: more conversations than slots without paying full prefill for each switch.
- Positive: the same machinery serves migration between boards, so a session can move to a better
  board instead of being recomputed.
- Negative: real complexity — a second storage tier, a ledger, reconciliation, and a policy that
  can refuse. That is why it is off by default and why the refusal reasons are first-class.
- Negative: snapshots are large; the byte cap is a hard limit, so under pressure the pool parks
  less and serves cold more. That degradation is visible in metrics rather than silent.

- **Alternatives rejected**

- *Increase `np`*: bounded by VRAM and, for hybrid attention models, by compute buffers — measured
  as not free.
- *Keep only the most recent N sessions*: exactly what the eviction policy does, but with the
  addition of saving before eviction.
- *External cache service*: adds a network hop and a second consistency problem to a decision that
  must happen in microseconds.
