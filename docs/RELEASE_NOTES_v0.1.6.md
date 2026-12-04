# GreekKV v0.1.6 — test coverage, Makefile polish, doc fixes

> **TL;DR.** Five new mocked tests for the HF config loader's URL and
> repo-id paths. `make check` now gates on vitest too. `make release`
> gives a clear error when greekkv isn't importable. `docs/capacity.md`
> gains `--model-config` examples; stale dates and test counts corrected.
> No new measurements; no planner UI changes.

## What's new vs v0.1.5

### Mocked URL / HF-repo-id tests for `hf_config_loader` (T58)

`tests/test_hf_config_loader.py` gains 5 new cases via
`unittest.mock.patch("urllib.request.urlopen")`:

- `test_loads_from_https_url` — 200 response deserialised correctly.
- `test_https_url_raises_on_non_200` — `HFConfigError("404")` on 404.
- `test_https_url_raises_on_network_error` — `URLError` → `HFConfigError("could not fetch")`.
- `test_hf_repo_id_resolves_to_hf_url` — bare `org/model` token maps to `HF_RESOLVE_TEMPLATE`.
- `test_hf_repo_id_config_fields_populated` — fields round-trip through the HF path.

No live network calls; these run offline in CI alongside every other unit test.

### `make check` runs vitest (T59)

A new `planner-check` Makefile target runs `cd planner && npm test`.
`check` now depends on `lint`, `test`, and `planner-check`, so a
TypeScript regression breaks the same gate as a Python one. The target
skips gracefully when npm is absent (e.g. a minimal CI runner that only
has Python).

### `make release` importability guard (T61)

The release target now checks `python -c "import greekkv"` before the
version-sync logic. If the venv isn't activated, the error is:

```
✗ greekkv not importable by python3 — run 'make install' or activate the venv first
```

Previously the same state produced an opaque Python traceback from
inside `grep -E '^version = '`.

### `docs/capacity.md` — `--model-config` examples + stale fixes

- Adds concrete `--model-config` examples (local path and HF repo id)
  to the **Known models** section.
- Removes the stale `as of 2026-11` timestamp.
- Updates the test count in the **Where this lives** section: 32 → 43.

### `docs/recommend.md` — breakpoint analyzer documented (T60)

The Recommend tab's breakpoint analyzer section now appears in the
official doc with a description of the step plot, breakpoint table,
and the design rationale (pure web UI; CLI does not have an equivalent
flag yet).

### `docs/DECISIONS.md` — CI matrix reference

ADR-0001 context updated: `Python 3.10/3.11 matrix` →
`Python 3.10/3.11/3.12 matrix`.

## Test counts

- Python: **375 passed**, 1 skipped (up from 369 in v0.1.5; +6 net).
- TypeScript: **140 passed** (unchanged).
- C++ (minillm-cpp, unchanged): 132/132.

## Measured numbers (unchanged from v0.1.0)

Same cache-scheme findings as every prior release. See `docs/report.pdf`
for the full write-up.
