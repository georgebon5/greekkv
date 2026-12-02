# GreekKV v0.1.4 — breakpoint analyzer + TS CI gate + custom-model loader

> **TL;DR.** Three independent improvements land together: a **breakpoint
> analyzer** in the Recommend tab that flags where the top recommendation
> flips as you sweep one axis; a **TypeScript CI job** that gates the planner
> build on every PR; and a `--model-config` flag on both CLIs so any HF
> transformer model can be evaluated without editing the hand-reviewed
> registry.

## What's new vs v0.1.3

### Breakpoint analyzer (planner → Recommend tab)

The Recommend tab now has a panel below the Accepted / Rejected lists.
Choose one of four sweep axes — context length, min users, max PPL, max
decode ms — and the component sweeps it across a sensible default range,
recomputes the top recommendation at each point, and renders:

- a **step plot** where each plateau is one winning `(model, scheme, GPU)`
  combination,
- a **breakpoint table** that lists every flip point with the reason it
  flipped (`feasibility` / `model` / `scheme` / `gpu`).

This makes it easy to answer questions like "at exactly what context length
does int8-kivi stop beating fp16?" or "how many users do I need before
the A100-80G becomes cheaper than the L4?"

13 vitest cases pin the extraction logic and the sweep smoke-paths.
See [`docs/breakpoints.md`](docs/breakpoints.md).

### TypeScript CI gate (`.github/workflows/ci.yml`)

A new `planner` job runs alongside the Python `test` job on every push and
pull-request to `main`:

```
npm ci → tsc --noEmit → npm test (vitest) → npm run build
```

The built `planner/dist/` is uploaded as a 7-day artefact so reviewers can
download and open the planner without deploying. Previously, a PR that
silently broke the TypeScript build or failed a vitest case would have
merged undetected.

The job is still subject to the account-level Actions billing lock
(ADR-0001) — it passes locally today via `act` and becomes the live gate
the moment the lock lifts.

### Custom-model loader (`--model-config`)

Both `greekkv-capacity` and `greekkv-recommend` now accept one or more
`--model-config LABEL PATH_OR_URL` pairs:

```bash
# Local config.json
greekkv-capacity --model Mistral-7B \
    --model-config mistralai/Mistral-7B-v0.1 \
    --gpu lambda.a100_40 --n-ctx 1024 --all

# greekkv-recommend with a custom model
greekkv-recommend \
    --users 500 --n-ctx 1024 --max-ppl 6 \
    --model-config MyModel /path/to/config.json
```

`PATH_OR_URL` can be a local filesystem path, a `https://…` URL, or a
HuggingFace repo id (the standard `config.json` will be fetched from the
HF hub). The loader fills in `num_parameters` automatically when the field
is absent, using the same `estimate_num_parameters` heuristic as the
hand-reviewed registry.

When `--model-config` entries are present, `greekkv-recommend` restricts
its search space to those models only — a reader asking "where does my
fine-tune rank?" gets an answer about that model, not a mix with the
registry.

9 new Python tests cover local loading, missing required fields, malformed
JSON, `num_parameters` fill-in, and both CLI integration paths.
See [`docs/custom_models.md`](docs/custom_models.md).

### Test environment fix

`test_console_script_entry_point_runs` now skips gracefully (instead of
failing) when greekkv is not installed in `sys.executable` — the common
case when pytest is invoked through the system Python rather than the
project venv. The same test passes when run through the venv, as intended.

## Test counts

- Python: **345 passed**, 2 skipped (up from 337 in v0.1.3; +9 for
  custom-model loader, +1 skip guard).
- TypeScript: **140 passed** (up from 127 in v0.1.3; +13 breakpoint
  analyzer cases).
- C++ (minillm-cpp, unchanged): 132/132.

## Measured numbers (unchanged from v0.1.0)

Same cache-scheme findings as every prior release. See `docs/report.pdf`
for the full write-up with confidence intervals.
