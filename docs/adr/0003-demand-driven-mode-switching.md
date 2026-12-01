# ADR 3 — one model set at a time, switched on measured demand

- **Status:** accepted
- **Context**

The largest models do not fit together: a board can hold the big model *or* the small one, not
both. Two ways to live with that: pin one model set and reject everything else, or swap sets at
runtime. Swapping is measurable in single-digit-to-tens of seconds (a two-model swap on the
big-memory board measured around nine seconds; a full bench switch is tens of seconds because it
starts and stops processes).

The first attempt was operator-driven switching. It works, but every minute between "demand
arrives" and "human notices" is a client timeout, and the operator cannot watch a queue at 3 a.m.

- **Decision**

Switching is **demand-driven with hysteresis**, at two levels:

- A router-mode backend swaps its model set (`mode`) when requests for a model it does not have
  are actually waiting, they have been waiting long enough, the current set had its minimum time,
  and it is idle enough that the swap would not discard work in flight.
- A whole bench swaps its `setup` on the same principle, with the additional option of *returning*
  to the previous setup after idleness.

Both switches are drained and reversible: wait for in-flight turns, save state that can be saved,
stop what leaves, start what enters, restore, reopen. A failure rolls back and, if the rollback
also fails, the backend is marked unhealthy and retried — never silently declared fine.

Manual selection still exists (`POST /pool/setup`) and pins the setup, because an operator doing
an experiment must not be second-guessed by the scheduler.

- **Consequences**

- Positive: a request for an unloaded model waits and gets served, instead of immediately failing.
- Positive: bursts do not switch (dwell and minimum-request rules), so the bench does not thrash.
- Negative: a switch is the most dangerous operation in the system; it needs the actuator, the
  drain, and the state contract on both ends. Defaults are conservative and switching is opt-in.
- Negative: worst-case latency for the first request of a new model now includes the switch.
  That number must stay inside the client timeout, which is why `switch_timeout_s` is a documented
  budget rather than an arbitrary number.

- **Alternatives rejected**

- *Load everything always*: impossible at the model sizes involved.
- *Reject with a clear error and let the operator switch*: correct but unusable for interactive
  traffic; kept as the behaviour when on-demand switching is disabled.
- *Switch on a schedule*: predictable, and wrong at every moment the schedule and demand disagree.
