# Recommend tab — prescriptive planner

The Planner and Compare tabs are **descriptive**: pick a config, see what it costs. The Recommend tab is **prescriptive**: state what you need, see which config meets it most cheaply.

Both the web tab and the `greekkv-recommend` CLI share one Python/TypeScript codepath split across the planner and the package. Every recommendation is a cell the Planner tab could show on its own — there is no "optimisation" happening. We just enumerate the full `(model × scheme × GPU)` grid, apply the user's gates, and sort by $/user/month.

## What you give it

| Constraint | Type | Behaviour |
|---|---|---|
| `min concurrent users` | hard | Rows below this count are rejected with `not_enough_users`. |
| `n_ctx` | hard | Context length per request. Picks the capacity cell at this length. |
| `max perplexity` | soft | Rejects rows whose *measured* PPL exceeds this. Unmeasured rows pass. |
| `max decode ms/token` | soft | Rejects rows whose *measured* decode ms exceeds this. Unmeasured rows pass. |
| `candidate models` | filter | Narrow the search to this subset. |
| `candidate schemes` | filter | Narrow the search to this subset. |
| `candidate GPUs` | filter | Narrow the search to this subset. |

Soft constraints never reject a row that has no measurement for the exact `(model, scheme, n_ctx)` triple. If you ask for `max_ppl ≤ 6` and the only Krikri-8B measurements we have are at `n_ctx = 256`, the Krikri rows at `n_ctx = 1024` keep passing — but the result marks them `unmeasured` so you can treat them with the right suspicion.

## Quality gate tag

Every row in the result carries a `quality_gate` tag:

- `measurement-backed` — every soft constraint you set had a matching measurement for this row. The row survived a real test.
- `unmeasured` — one or more soft constraints had no measurement for this row. The arithmetic behind the user count is still exact; the quality claim is not.
- `—` / `null` — no soft constraints were set, so there is nothing to tag.

Pay particular attention to the top pick's tag. If it is `unmeasured`, your top recommendation is a prediction, not a measurement.

## What you get back

Two lists:

- **accepted**, sorted by `$/user/month` ascending. The first row is the cheapest feasible configuration.
- **rejected**, sorted by reason tier (hardware first, quality last) and then by `$/user/month`. The idea is: *the rejected rows closest to passing are the ones you should look at if your constraints are too tight*.

## CLI

```bash
# Simplest usage — hardware-only recommendation
greekkv-recommend --users 500 --n-ctx 1024

# With quality floor
greekkv-recommend --users 500 --n-ctx 1024 --max-ppl 6 --max-decode-ms 20

# Restrict to a known GPU set
greekkv-recommend --users 500 --n-ctx 1024 --gpus aws.g6.xlarge runpod.rtx_4090

# Show the rejected list too (debugging aid)
greekkv-recommend --users 500 --n-ctx 1024 --max-ppl 6 --show-rejected

# JSON for downstream aggregation / cost calculators
greekkv-recommend --users 500 --n-ctx 1024 --json
```

The CLI prints the top 5 accepted rows by default; override with `--top N`.

Sample output (committed Qwen2.5-0.5B measurements, mixed with unmeasured larger models):

```
users≥500  n_ctx=1024  util=0.70  overhead=650 MiB
  quality floor: max_ppl ≤ 6.0
  quality floor: max_decode_ms ≤ 20.0

Top 5 accepted (sorted by $/user/mo):
#  model              scheme         gpu              users   $/user/mo  gate
1  Qwen/Qwen2.5-7B    eviction-sink  runpod.a100_80   33,901  $0.028     unmeasured
2  Qwen/Qwen2.5-7B    eviction-sink  lambda.h100      33,901  $0.037     unmeasured
...
5  Qwen/Qwen2.5-0.5B  int8-fakequant runpod.rtx_4090   3,714  $0.060     measurement-backed
```

The top four rows are cheaper on paper but all carry `unmeasured`. The `measurement-backed` row at #5 is the first recommendation backed by a committed PPL + decode-ms cell — in a review you would move it above the unmeasured eviction-sink rows unless you believe the extrapolation.

## Web UI

The Recommend tab in the planner shows the same output:

- A **WinnerCard** at the top with the model/scheme/GPU triple, the $/user/mo, the concurrent-user count, and the quality-gate tag.
- **Accepted** table (top 12 rows) with the Gate column visible per row.
- **Rejected** table (top 12 rows) with the Reason column, so a reader sees *why* their preferred config did not make the cut.
- Candidate filters at the top: toggle individual models and schemes to narrow the search.

## Design choices

- **No magic ranking.** We sort by $/user/mo. Nothing is dropped for "diversity" or "we think this is better". If two rows cost the same, ties follow the enumeration order.
- **No optimiser.** 4 models × 10 GPUs × 6 schemes = 240 cells. A full scan takes a few milliseconds. Any smarter algorithm would just add another place for bugs to hide.
- **Soft constraints default to lenient.** If you did not measure the cell, we do not reject it. The alternative — drop every unmeasured cell on quality — would make Krikri and Meltemi disappear from the Recommend output completely, which defeats the point of the tool.
- **Result is deterministic.** Same inputs → same output. CI pins this with regression tests in both languages.

## Breakpoint analyzer

Scroll below the Accepted / Rejected tables in the web UI to find the **breakpoint analyzer**. It answers: *at exactly what value of one axis does the top recommendation change?*

Pick a sweep axis — context length, min users, max PPL, or max decode ms — and the component sweeps it across a sensible default range, recomputes the top recommendation at each point, and renders:

- a **step plot** where each plateau is one winning `(model, scheme, GPU)` combination,
- a **breakpoint table** that lists every flip point with the reason it flipped (`feasibility` / `model` / `scheme` / `gpu`).

This is purely a web UI feature — the CLI does not have an equivalent flag yet.

See [`docs/breakpoints.md`](breakpoints.md) for the full specification.

## Related

- [`docs/capacity.md`](capacity.md) — the capacity formula the recommender calls
- [`docs/pricing.md`](pricing.md) — the GPU price registry
- [`docs/compare.md`](compare.md) — descriptive side-by-side view (model comparison)
- [`docs/breakpoints.md`](breakpoints.md) — breakpoint analyzer specification
