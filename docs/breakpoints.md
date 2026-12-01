# Breakpoint analyzer (T45)

Lives inside the Recommend tab, under the accepted/rejected lists. Answers one question: **at which value of X does my top recommendation flip identity?** A breakpoint is a point where the sweep's winner changes model, scheme, GPU, or feasibility — the moment where a reader's decision would actually move.

## What it does

Pick an axis (context length / min concurrent users / max perplexity / max decode ms) and the component:

1. Sweeps that axis across a **default range** (power-of-two-ish for context length; geometric for users; aligned to measured PPL/decode ranges for the quality axes).
2. Runs the full `recommend()` scan once per sweep value, holding all other requirements constant from the Recommend form above.
3. Records the winning candidate (or `null` when infeasible) at each point.
4. Post-processes consecutive pairs to extract **breakpoints** — transitions where the winner's identity changes.

## Reading the plot

The step plot has one row per unique `(model, scheme)` identity across the sweep. Dots live on their identity's row; connecting lines show the trajectory. A `✗` at the bottom marks an infeasible sweep value.

If the top recommendation is stable across the whole range, the plot shows a single horizontal line and the breakpoint table reports *"No breakpoints"*. That's useful too — it tells you the recommendation does not depend on that axis in the measured range.

## Transition reasons

The analyzer classifies each breakpoint into one of four reasons, in upstream-first order:

- **`feasibility`** — one side has no feasible config. Usually at the extremes of the sweep (max_ppl too tight, min_users too high).
- **`model`** — the winning model swapped (e.g. Qwen-0.5B → Krikri-8B). The most structural change a breakpoint can carry.
- **`scheme`** — same model, different cache scheme. The "quality floor just loosened, int8-kivi took over" kind of moment.
- **`gpu`** — same model + same scheme, different GPU. The weakest form of breakpoint — usually cost-ordering shuffles between similar-priced instances.

Only the strongest reason is reported per transition. A simultaneous model + scheme + gpu change counts as `model`.

## Example readings

With the committed Qwen-0.5B measurements, picking a tight requirements set (`min_users = 100`, `max_ppl = 100`, `max_decode_ms = 20`, GPU filter = aws.g6.xlarge) and sweeping:

- **`max_ppl` axis**: at `max_ppl ≈ 4.5` only `fp16` can clear the bar; relaxing to `6` lets `int8-kivi` take over (scheme breakpoint). Relaxing further opens the door to `eviction-sink` on cost (another scheme breakpoint).
- **`n_ctx` axis**: many deployments see no breakpoint — the same `(model, scheme, gpu)` wins across the range. That's the "stable winner" signal.
- **`min_users` axis**: at very high user counts the planner eventually drops to only the cheapest-per-user scheme — a `scheme` breakpoint near the top, and infeasibility beyond the budget's capacity.

## When not to trust a breakpoint

- **Unmeasured cells silently pass the quality gate.** If your sweep's winner at some point is a Krikri cell (no measured PPL), the row is "measurement-backed? no" and the PPL floor didn't really gate it. The Recommend table's `Gate` column tells you which rows carry pedigree.
- **The sweep range is fixed.** If your decision point lies outside the default range (e.g. `n_ctx = 24000`), add a value to `defaultSweepRange` in `planner/src/breakpoints.ts` and rebuild.
- **Ties get the sort order, not a breakpoint.** If two candidates are within 0.001 `$/user/month` of each other, the recommender picks the one `recommend()` saw first — a change in this ordering is not surfaced. The result is still deterministic but a visual "flicker" between visits is possible only if the underlying data changes.

## Related

- [`docs/recommend.md`](recommend.md) — the recommender this analyzer wraps
- [`docs/capacity.md`](capacity.md) — the byte formulas behind every candidate
- `planner/src/breakpoints.ts` — the whole analyzer in 150 lines of TypeScript
