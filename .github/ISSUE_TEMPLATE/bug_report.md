---
name: Bug report
about: Something in the pool proxy behaves differently from the documentation
title: ''
labels: bug
assignees: ''
---

**Before you write code** — the external surface is a contract (config keys, routes, status
codes, headers, `/stats` keys, metric names, log lines used by runbooks). If the fix changes
any of them, say so in the issue first; it needs a `CHANGELOG.md` entry and a kill switch.

### What happened

A clear description of the behaviour. If a request is involved: the model, the routing
headers returned (`X-Pool-Backend`, `X-Pool-Reason`, `Retry-After`) and the status code.

### What you expected

Quote the page that disagrees with the code (`docs/architecture.md`,
`docs/operations.md`, `docs/configuration.md`) or the config key and its documented default.
If the code wins, the page is the bug.

### How to reproduce

1. minimal `config.yaml` (sanitized: no hostnames, addresses or keys)
2. commands / requests
3. what you saw

### Environment

- version or tag (`CHANGELOG.md` section)
- Python version, `aiohttp` version
- platform (Linux distro / Windows) and whether the test suite runs there
- engines: `llama.cpp` build and how the boards are reached (direct, or router mode)

### Evidence

Log lines (sanitized), `/stats` excerpt, `/metrics` names — **not** prompts or responses.
