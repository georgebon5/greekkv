# GreekKV v0.1.5 — CLI polish + test coverage expansion

> **TL;DR.** Both CLIs grow a `--version` flag. The `greekkv-recommend` CLI
> layer gets its own test suite (14 cases). The `--model-config` path is now
> integration-tested on both CLIs. CI covers Python 3.12 alongside 3.10/3.11.
> No new measurements; no planner UI changes.

## What's new vs v0.1.4

### `--version` flag on both CLIs

```
$ greekkv-capacity --version
greekkv-capacity 0.1.5

$ greekkv-recommend --version
greekkv-recommend 0.1.5
```

Previously, running either CLI with `--version` returned a confusing
"required arguments" error. `greekkv.__version__` is now populated from
`importlib.metadata` at import time, with an `"unknown"` fallback when the
package is not installed in the active interpreter.

### `greekkv-recommend` CLI tests (14 new cases)

`tests/test_recommend_cli.py` pins the CLI layer that was previously
untested — the core `recommend()` function had coverage in
`test_recommend.py`, but nothing exercised the wrapper:

- Argument parsing: missing `--users` / `--n-ctx` → SystemExit.
- Table output: header row, summary line, `--top N`, `--show-rejected` with
  reason column.
- JSON output: valid JSON shape, `requirements` round-trip, all expected row
  keys present.
- Filter flags: `--schemes` restricts output; unknown GPU warns on stderr;
  unknown scheme raises (capacity validates internally).

### `--model-config` integration tests (4 cases per CLI, 8 total)

Both `greekkv-capacity` and `greekkv-recommend` now have end-to-end tests
that drive `main()` with a temporary `config.json`:

- **capacity**: table output with custom label, label in header, missing-file
  exit, JSON rows count (6 schemes).
- **recommend**: return code 0, registry isolation (custom model only — no
  built-in bleed), multiple `--model-config` entries, missing-file exit.

### CI Python 3.12 + PyPI classifiers

The `test` job matrix is now `["3.10", "3.11", "3.12"]`. The project already
runs clean on 3.13 locally; 3.12 closes the formal CI gap. PyPI classifiers
updated to match (3.12 + 3.13 added).

## Test counts

- Python: **369 passed**, 2 skipped (up from 347 in v0.1.4; +22 new tests).
- TypeScript: **140 passed** (unchanged).
- C++ (minillm-cpp, unchanged): 132/132.

## Measured numbers (unchanged from v0.1.0)

Same cache-scheme findings as every prior release. See `docs/report.pdf`
for the full write-up.
