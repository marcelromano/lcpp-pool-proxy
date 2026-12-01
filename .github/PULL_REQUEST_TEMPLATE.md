## What this changes

One paragraph. If it is a refactor, say what moved and what the diff proves (moves dominate
the diff; logic changes are listed line by line below).

## Surface

- [ ] The external surface did **not** change (routes, status codes, headers, `X-Pool-Reason`
      vocabulary, `/stats` keys, metric names, config keys and defaults, state directory
      layout, systemd `ExecStart`).
- [ ] It did change — and `CHANGELOG.md` lists it under **Changed** or **Removed**, the
      contract snapshots were regenerated in the same commit, and the entry says what a
      dashboard/runbook sees.

## Tests

- [ ] `pytest -q -m fast` (about a minute)
- [ ] the targeted test file(s) for what changed
- [ ] contract snapshots: `POOL_CONTRACT_RECORD=1 pytest -q tests/test_contract_surface.py`
      **only** if the surface changed on purpose; the diff of the JSON is in this PR
- [ ] full suite if the change touches the hot path or a subsystem startup (`pytest -q`)

> Sanitize everything you paste: no host names, addresses, keys, prompts or responses —
> a config snippet or a log line with sizes and reason codes is enough.

## Review checklist

- [ ] One rule, one owner: the rule lives in exactly one module, and the test that fails
      when a second copy appears still holds.
- [ ] No new import breaks the layering (`tests/test_import_boundaries.py`).
- [ ] Logs and metrics still carry no prompt/response content and no keys.
- [ ] Config changes are additive or declared: a default that preserves the running config
      byte for byte, and a documented kill switch.
- [ ] If this changes a documented behaviour, the page in `docs/` changed with it (the code
      wins over the page, so a stale page is a bug).
