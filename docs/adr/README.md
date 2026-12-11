# Decision records

Short records of the decisions that still shape the code. They are written *after the fact*,
from the code and the change history, for the reader who wants to know why before changing
something.

| # | Decision | In one line |
|---|---|---|
| [1](0001-single-gateway.md) | One gateway path | Every local model request goes through the proxy; a second path is a second set of rules. |
| [2](0002-prefix-affinity.md) | Route by cached prefix | A busy board holding the prefix beats an idle board without it. |
| [3](0003-demand-driven-mode-switching.md) | Demand-driven switching | One model set at a time, swapped on measured demand, drained and reversible. |
| [4](0004-vault-above-np.md) | Sessions above `np` | Parking and restoring KV is worth it because restore was measured, not assumed. |
| [5](0005-health-hysteresis.md) | Doubt holds, evidence fails closed | A restarting telemetry service must not evict a board; a CPU fallback must. |
| [6](0006-stt-hedge.md) | The GPU wins inside the budget | Accuracy first, latency bounded, CPU as the floor. |
| [7](0007-load-driven-setup-switching.md) | Capacity-driven switching | When the model that is present is out of slots, swap in its second board — measured, sustained, and in shadow first. |

Not every decision deserves a record. The rest are stated as bullets in
[architecture § design decisions](../architecture.md#design-decisions).
