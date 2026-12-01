# ADR 6 — the GPU wins inside the speech budget

- **Status:** accepted
- **Context**

The speech-to-text product has two very different backends: a GPU model and a small CPU model.
They are not interchangeable: the CPU model measured roughly five times the word error rate of
the GPU model, and 20–40× the latency. The GPU is often busy — with an inference window, or with a
turn in flight — and those are *temporary* conditions (seconds to a few minutes), unlike a
disabled or broken sidecar.

The naive policy (fall back to CPU on the first refusal) answers quickly and answers wrong. The
next policy (wait for the GPU, then fall back) fixed accuracy but *added* the CPU time to the
budget, so a window that did not open in time cost the wait **plus** a full CPU transcription.

- **Decision**

Treat speech as a **chain** of legs with a CPU floor, and make the GPU win inside a budget:

1. Primary GPU leg; if it accepts, answer from it.
2. If it refuses for a *transient* reason (window, busy), start the CPU leg **in parallel** and
   keep waiting for the GPU until the budget expires. If the GPU frees up inside the budget, its
   answer is delivered even if the CPU already finished — accuracy wins.
3. If the GPU does not open in time, deliver the CPU answer at the moment the budget expires (not
   budget + CPU time).
4. Refusals that are *not* transient (disabled, failed, not started) skip the wait and move to the
   next GPU leg; when every GPU leg refuses, the CPU floor answers.

The budget is per refusal reason: a single turn in flight is worth waiting for, an arbitrary
window length is not. Work discarded by the hedge is measured in CPU-seconds so the policy's cost
is visible.

The product also enforces **one whisper engine at a time** across boards: the leg that starts
stops the others, and refuses if another leg has a request in flight. Two engines is a
measurement mode, not a production mode.

- **Consequences**

- Positive: the common case (GPU frees within seconds) returns the accurate answer.
- Positive: the worst case is bounded by the budget, not by budget + CPU.
- Negative: the CPU leg runs and is sometimes thrown away; that is real energy and real CPU time,
  now counted and reported.
- Negative: the CPU backend keeps the request until it finishes even if discarded (there is no
  cancellation on that side), so a busy CPU slot is held longer than the answer needed.

- **Alternatives rejected**

- *First answer wins*: cheaper, and wrong — it lets a ~5× worse transcript win a race.
- *Always wait for the GPU*: unbounded latency for requests during a long window.
- *Never wait*: the original behaviour, which is what the accuracy measurement condemned.
