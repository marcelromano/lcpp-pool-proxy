---
name: Feature request / design question
about: A change of behaviour, a new config key, a new route or a metric
title: ''
labels: enhancement
assignees: ''
---

Most changes here are **local edits** once the seam exists: one rule, one owner. Please say
where the rule lives today, so a reviewer can tell a local change from a smeared one.

### The problem

What is expensive today (seconds, tokens, an on-call minute)? Numbers beat adjectives: the
project's own design notes are full of "this cost 10 700 tokens of repeated prefill" or
"188.5 MiB of fixed snapshot overhead per session".

### The change you propose

- which module or config block would own it
- whether it touches the external surface (config keys, routes, headers, `/stats` keys,
  metric names, state directory layout, systemd `ExecStart`) — if it does, it is not a
  refactor: it needs a `CHANGELOG.md` entry, and ideally a kill switch and a rollback
- whether it can be verified without a GPU (the test suite is CPU-only; a hot-path change
  deserves a smoke turn, which is minutes, not a campaign)

### Alternatives considered

Including "do nothing" and what it costs.

> Sanitize everything you paste: no host names, addresses, keys, prompts or responses.

### Anything else

Links to the ADRs (`docs/adr/`) that this contradicts or extends.
