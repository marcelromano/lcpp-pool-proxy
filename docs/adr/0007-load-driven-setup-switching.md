# ADR 7 — a second switch axis: capacity on measured load

- **Status:** accepted (delivered in shadow; activation is a config key)
- **Context**

ADR 3 switches a setup on **demand for a product the active setup does not have**: a request
for `flashnext` arrives, the bench swaps to `S-FN`, serves it, and comes back. That trigger
is availability.

There is a second, independent reason to swap that the demand trigger cannot see: the product
is present and the bench is out of **capacity** for it. Concretely (F-416, the owner's idea on
2026-12-01): the 27B fills the queue, both of its slots stay busy, and the unified KV starts
evicting neighbours' prefixes — while the 35B, which holds two whole AMD boards, sits idle.
Two boards are serving one model and the model is still saturated.

Every generic answer is wrong here:

- *Reject and let the operator switch*: the operator is asleep at 3 a.m., and the demand
  trigger stays silent because nothing is missing.
- *Swap on a fixed schedule*: predictable, and wrong at every moment the schedule and the load
  disagree — the same reason ADR 3 rejected it for demand.
- *Add slots/ctx*: the boards are already full; more context is a different (and forbidden)
  decision, not a policy tweak.

- **Decision**

A **load-driven switch** is its own policy object (`units.load_switch`, module
`loadswitch.py`), with its own pair of setups and its own trigger, and it is *opt-in*:

- **Signal over a window, not an instant.** `window_s` of samples (`sample_s` apart) keeps
  the mean slot occupancy of the product, the oldest queue wait and the LRU evictions of the
  product's KV on its board. Any of the three over threshold is "overload".
- **Sustained, then hysteresis.** Overload must hold for `confirm_s` without interruption
  with at least `min_samples` samples in the window; the return needs `min_dwell_s`, a calm
  window of `return_calm_s` and `return_queue_idle_s` of empty queue.
- **The other side must be idle.** A product the target setup *drops* cannot have a turn in
  flight, a request in the queue, or recent use (`lost_idle_s`). Dropping a live session is
  how a policy wins an argument with the owner.
- **Never cut what is running.** Requests for products the target setup cannot serve (the
  `on_demand` hold queue, a flashnext waiting for its switch) postpone the load switch.
- **Cooldown, and a ceiling.** `cooldown_s` is charged from the end of every switch in either
  direction — the cost of a switch is the thing a flapping policy wastes. `max_hold_s` caps
  how long the dropped product can be out of the bench, even under sustained overload.
- **Drain, actuator and windows are the existing ones.** The switch *is*
  `GlobalScheduler.switch_setup`: drain, save, stop, start, restore, rollback. A `gpu-run`
  window over a board of the target setup refuses the switch, and a manual `/pool/setup`
  (pinned) silences the policy.
- **Shadow by default.** `mode: shadow` decides, logs and counts; `mode: active` executes.
  A policy that spends the most dangerous operation in the system earns its trust in
  production with zero authority first.
- **Floor guard for the product that leaves.** `floor_ctx`/`floor_np` refuse a pair where the
  dropped product's placement sits below the floor the owner authorised. The 2026-12-01
  decision (np 2 / ctx 380k) is authorised **only** for the 35B fallback on the backend-e alone;
  until that variant is measured (F-417) the floor is written as `0`, and writing 380k today
  refuses every switch against the current `S-MIX` (262 144 tokens/slot) — the guard doing
  its job, visibly (`floor_ctx:35b:backend-b:262144`).

- **Consequences**

- Positive: capacity pressure now has an answer that does not need a human, and the answer is
  the same drained/reversible protocol as every other switch.
- Positive: the load signal is published (`pool_load_switch_*`, `X-Pool-Reason` unchanged,
  `/stats.scheduler.load_switch`), so the policy can be audited against real traffic before it
  is allowed to act.
- Negative: while the overload setup is active the dropped product is **unavailable** — its
  requests get `503 + Retry-After` (`setup_unavailable`). That is why the entry requires the
  dropped product to be idle and why the return listens to those 503s
  (`return_demand_hits`/`return_demand_s`).
- Negative: two automatic policies (demand and load) can want different setups. They are kept
  from fighting by construction: the config refuses both to own the same target setup, the
  load switch postpones itself while a foreign product waits, and the demand policy only
  acts inside its own pair.
- Negative: a slow overload (one that builds up over minutes) is served by the switch only
  after `confirm_s`; a burst shorter than that is handled by the queue, by design.

- **Alternatives rejected**

- *Reuse `units.on_demand` with a "no products swapped" profile*: its trigger is the symmetric
  difference of products, which is empty in this pair — the profile would never decide.
- *Trigger on instantaneous queue depth*: one retry storm would swap the bench.
- *Trigger on queue depth only, without evictions*: the interesting failure — evicting the
  neighbours' KV to fit a turn — happens with an almost-empty queue.
- *Let the load switch act before it is trusted*: the whole point of shipping `shadow` first.
