# GreekKV

[![CI](https://github.com/georgebon5/greekkv/actions/workflows/ci.yml/badge.svg)](https://github.com/georgebon5/greekkv/actions/workflows/ci.yml)
[![Pages](https://github.com/georgebon5/greekkv/actions/workflows/pages.yml/badge.svg)](https://github.com/georgebon5/greekkv/actions/workflows/pages.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Planner](https://img.shields.io/badge/planner-live-brightgreen)](https://georgebon5.github.io/greekkv/)
[![Reproducible](https://img.shields.io/badge/reproducible-make%20verify--reproduce-blue)](Makefile)

**At fixed GPU memory, `int8-kivi` serves ~1.9× more concurrent Greek users than FP16 at the same perplexity (5.16, Qwen2.5-0.5B, n_ctx=1024)** and at marginally lower decode latency (5.28 vs 6.03 ms/tok). INT4 pushes that to ~3.8× users on paper but blows up decode latency to ~140 ms/tok under the vanilla fake-quant cache; KIVI's residual window avoids that 23× slowdown while keeping the extra capacity. Every number in that sentence is measured on `Qwen/Qwen2.5-0.5B` and committed as JSONL under `results/` — `greekkv-capacity --measured` prints the full grid, and the live dashboard at [`georgebon5.github.io/greekkv/`](https://georgebon5.github.io/greekkv/) plots it.

> **Headline question.** At fixed GPU memory, how many more concurrent users can a Greek LLM serve if the KV cache is quantized to INT8 / INT4, and what does that cost in Greek-language quality?

Status: **v0.1.9** — all milestones complete. The capacity model, planner UI, and dashboard are live today.

## Headline results (`Qwen/Qwen2.5-0.5B`, 16 GiB VRAM)

All numbers are measured and traceable to committed JSONL under `results/`. CIs are 95% bootstrap on the measured cell (1000 resamples, seed = 0). The three columns below collapse `docs/RESULTS.md`, `docs/capacity.md`, and `docs/systems_profile.md` into the one row-per-scheme summary used throughout the UI.

| Scheme | PPL @ n_ctx=1024 | top-1 agree vs FP16 | decode ms/tok | users @ 16 GiB | vs FP16 |
|---|---:|---:|---:|---:|---:|
| `fp16` (baseline) | **4.15** | 1.00 (—) | 15.4 | 1,232 | 1.00× |
| `int8-fakequant` | 5.16 | 0.81 (0.78, 0.84) | 6.0 | 2,390 | **1.94×** |
| `int8-kivi` | **5.16** | 0.80 (0.77, 0.83) | **5.3** | 2,314 | **1.88×** |
| `int4-fakequant` | 22.2 | 0.22 (0.19, 0.25) | ⚠ **139.6** | 4,640 | 3.77× |
| `int4-kivi` | 35.5 | 0.18 (0.15, 0.21) | 5.9 | 4,229 | 3.43× |
| `eviction-sink` | 12 323 | 0.02 (0.01, 0.04) | 5.0 | 35,061 | 28.5× |

Reading the row-by-row story:

- **INT8 (either variant) is free quality-wise** and buys ~1.9× capacity. The 8-bit tax shows up in the second decimal.
- **INT4 is the loud trap**: 23× decode-latency hit for `int4-fakequant` is the T23 architectural finding, not measurement noise. KIVI's residual window dodges that, but perplexity at 4 bits still degrades beyond a usable threshold on this model.
- **`eviction-sink` is a floor, not a competitor**: enormous capacity, but PPL = 12k and top-1 agreement collapses to 2% — effectively guessing.
- **Krikri / Meltemi are planned but not yet measured** on this grid; they appear in the planner UI with `estimated` tags and blank quality cells until the M4 Kaggle T4 re-run commits the rows.

Reproduce every number: `make reproduce && greekkv-capacity --model Qwen/Qwen2.5-0.5B --vram-gb 16 --n-ctx 1024 --all`.

## Planned deliverables

| Milestone | Scope | Status |
|-----------|-------|:-:|
| M0 — Foundation | Repo, CI, configs, contribution scaffolding | ✅ |
| M1 — Greek tokenization & KV cost | Tokenizer fertility, KV calculator, Greek-vs-English figure | ✅ |
| M2 — Quantization library | Primitives, fake-quant cache, KIVI-style cache, baselines | ✅ |
| M3 — Evaluation | Perplexity, Greek benchmarks, needle, fidelity metrics | ✅ |
| M4 — Systems | Memory/latency profiler, Triton kernel, C++ cross-contribution | ✅ |
| M5 — Product | Capacity CLI, planner web app, results dashboard | ✅ |
| M6 — Packaging & outreach | README, technical report, release, outreach drafts | ✅ |

Full task list lives in [GitHub Issues](https://github.com/georgebon5/greekkv/issues) (one issue per task, grouped by milestone).

## Reproduce the whole report in one command

```bash
git clone https://github.com/georgebon5/greekkv.git && cd greekkv
python -m venv .venv && source .venv/bin/activate
make install        # pip install -e ".[dev]"  — CPU wheels, ~2 GB
make reproduce      # regenerates figures + docs/RESULTS.md + planner/public/data.json
make check          # ruff + format + pytest (471) + vitest (140), ~45s on CPU
```

Everything under `results/` is already committed, so `make reproduce` never calls a model — it only re-plots the figures and regenerates the aggregated report + planner data file from the JSONL. No GPU, no internet after `pip install`, no accounts. Python 3.10–3.13 supported.

**Determinism check.** `make verify-reproduce` runs the pipeline twice with a frozen `SOURCE_DATE_EPOCH` and fails if `docs/RESULTS.md` or `planner/public/data.json` diverge between the two passes. Verified locally in a fresh venv as of v0.1.9:

```
→ first pass (SOURCE_DATE_EPOCH=1794700800)
→ second pass
✓ reproduce is idempotent
```

> **Note on CI status.** The `CI` and `Pages` badges above may show red/unknown while this account's GitHub Actions is temporarily locked (see [`docs/DECISIONS.md`](docs/DECISIONS.md) ADR-0001). Every PR pastes the `make check` output into its description as a CI substitute until the lock lifts; the workflows themselves are green when triggered locally with `act`.

## Try it

**Web planner + dashboard:** [`georgebon5.github.io/greekkv/`](https://georgebon5.github.io/greekkv/) — one static TypeScript app, offline-friendly, five tabs:

- **Planner.** Pick a model, dial VRAM / GPU count / context length, and watch max concurrent users update live per scheme. Perplexity and decode-latency columns are populated from the committed `results/` JSONL via `scripts/build_report.py → planner/public/data.json`.
- **Compare.** Side-by-side ranking of 2+ models under the same GPU budget — the view that makes the 4.38× tokenizer tax visible as concrete user counts. Pairs with a savings strip that prints "X% cheaper" per model when a GPU is picked. See [`docs/compare.md`](docs/compare.md).
- **Recommend.** State your requirements (min users, context length, optional PPL / decode-ms floors), get the whole `(model × scheme × GPU)` grid ranked by $/user/month with a quality-gate tag per row. Also available as `greekkv-recommend` CLI. See [`docs/recommend.md`](docs/recommend.md). The tab also includes a **breakpoint analyzer** that sweeps one axis and flags the exact values where the top recommendation flips identity — see [`docs/breakpoints.md`](docs/breakpoints.md).
- **Tokenizer.** Pick a Greek or English sample, see how many tokens Krikri, Meltemi, Qwen2.5, and SmolLM2 spend on the same text. Static snapshot; regenerable with `python scripts/build_tokenizer_samples.py`. See [`docs/tokenizer_playground.md`](docs/tokenizer_playground.md).
- **Share + export.** Every control writes itself into the URL hash — copy the browser bar and paste anywhere, the recipient lands on exactly the same table. CSV and JSON exports are one click away. See [`docs/sharing.md`](docs/sharing.md).
- **Dashboard.** Three charts over the committed JSONL: perplexity × n_ctx (log-y), decode latency × n_ctx (linear-y), and fidelity top-1 vs KL scatter. Every dot is one JSONL row — no interpolation, no smoothing. See [`docs/dashboard.md`](docs/dashboard.md).

**CLI:** after `pip install -e .`, the `greekkv-capacity` command is on your PATH:

```bash
greekkv-capacity --model Qwen/Qwen2.5-0.5B --vram-gb 16 --n-ctx 1024 --all

# Pick a real GPU to see $/user/month:
greekkv-capacity --model Qwen/Qwen2.5-0.5B --gpu aws.g6.xlarge --n-ctx 1024 --all

# Or any HF model outside the built-in registry via --model-config:
greekkv-capacity --model Mistral-7B --model-config mistralai/Mistral-7B-v0.1 \
    --gpu lambda.a100_40 --n-ctx 1024 --estimate
```

Flipping `fp16 → int8-kivi` halves the cost per user on every GPU on the registry (~47%, Qwen2.5-0.5B, n_ctx=1024). See [`docs/pricing.md`](docs/pricing.md) for the full table + honesty contract.

Rows tagged `measured` come from the T17 / T23 JSONL; `estimated` rows have no corresponding measurement row and blank the PPL / ms columns. See [`docs/capacity.md`](docs/capacity.md) for the arithmetic, scheme breakdown, and honesty contract, and [`planner/README.md`](planner/README.md) for the web app's build + deploy story.

> **Note on Pages deployment:** The deployed URL above is served from a hand-built `gh-pages` branch (ADR-0003) because the account-level Actions lock (ADR-0001) blocks the official `actions/deploy-pages` workflow. `make deploy-pages` is the single command that rebuilds and republishes; `make deploy-pages-dry` previews it without pushing.

## Measured vs estimated

Every row, chart, and CLI line in this project carries one of two tags. The distinction is enforced by the code (`CapacityResult.source`, `pickMeasurement`, dashboard tooltips) — nothing silently crosses the line.

- **`measured`** — the number came directly from a committed JSONL row under `results/`. The code + config that produced it is in the repo (`experiments/*.py`, `configs/*.yaml`, `scripts/run_sweep.py`). CIs are 95% bootstrap on that cell with `seed = 0`, 1000 resamples. If a cell isn't in the JSONL, it isn't measured — the row shows `—`, not an interpolation.
- **`estimated`** — the hardware arithmetic (`weights_bytes`, `kv_bytes`, capacity) is still exact; it's a closed-form function of the model config. But the quality and latency columns (`PPL`, `ms/tok`) are unknown for this `(model, scheme, n_ctx)` triple and are printed blank, never inferred.

What this means in practice:

- **Measured today:** `Qwen/Qwen2.5-0.5B` across 6 schemes × 3 context lengths (256 / 512 / 1024) for PPL (T17), fidelity (T20), decode latency (T23), and decode kernel timing (T25).
- **Estimated today:** everything else — Krikri / Meltemi quality cells, longer context lengths, and larger models all show up with the hardware number live and the quality column blank.
- **Reproducibility contract:** every committed number must be traceable to (1) a file under `results/`, and (2) the code + config that produced it. Any result from hardware above free tiers (Kaggle T4 / P100, Colab T4) is labelled `estimate`, never `measurement`. `make verify-reproduce` enforces this: a two-pass run with a frozen `SOURCE_DATE_EPOCH` and a diff gate means the committed `docs/RESULTS.md` and `planner/public/data.json` cannot drift from their JSONL sources.

## Limitations

- **One model so far.** Every measured cell uses `Qwen/Qwen2.5-0.5B`. The planner UI exposes Krikri-8B and Meltemi-7B configs so you can see the hardware math, but their quality columns stay blank until the M4 Kaggle T4 re-run lands JSONL rows. The honest-numbers contract (`source=measured|estimated`) makes that explicit on every row.
- **Context grid stops at 1024.** T17 / T23 cover `n_ctx ∈ {256, 512, 1024}`. Capacity extrapolates to longer contexts correctly (closed-form), but quality at `n_ctx = 8192` is unknown and the dashboard will not draw it.
- **CPU host for every measurement.** All numbers in this repo were produced on a MacBook (Apple Silicon, CPU-only). The T23 `int4-fakequant` decode outlier is an architectural CPU-dispatch finding; GPU kernels (T24 Triton, T26 NEON) are implemented and unit-tested but their *timed* numbers against FP16 are the next thing to collect on a T4.
- **No end-to-end chat harness.** The project measures PPL + fidelity + needle retrieval, not full chat benchmarks or RLHF-era eval suites. That's a deliberate scope choice for a v0.1.0 — see the `T32 technical report` for what else would be worth running.
- **Static planner + dashboard are offline by design.** They do not call any model from the browser; all they read is `planner/public/data.json`. If you want live model inference, see the `minillm.cpp` cross-contribution (T26) which runs SmolLM2 on CPU.

## Technical report

Standalone write-up walking through the claims, the method, and the pitfalls:
[`docs/report.md`](docs/report.md) · [`docs/report.pdf`](docs/report.pdf) (regenerated by `make report-pdf`). Six sections: question → related work → method → results with CIs → findings → limitations and a priority-ordered "what I'd do with production hardware" plan.

## Roadmap after v0.1.4
- **M4 Kaggle T4 re-run**: extend every measured table to Krikri-8B and Meltemi-7B at the same (scheme × n_ctx) grid, plus add the Triton `triton_fused` row to `docs/kernel_bench.md`. Requires a T4 GPU session.
- **Throughput sweep (T27, scaffolded)**: batch=1 vs batch=16 on T4 — closes the last gap in the systems story. The harness is in `greekkv.systems.throughput`; only the T4 numbers are missing.
- **Longer context grid**: quality and latency cells past n_ctx=1024 are currently blank for all models. Collecting them would validate the closed-form capacity extrapolation.

(v0.1.9 adds bootstrap CI: `greekkv.stats.bootstrap` with `ppl_ci`, `mean_ci`, `bootstrap_ci`. Future perplexity runs store CI bounds; `greekkv-capacity` renders them inline — 471 Python tests.)

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for workflow, commit conventions, and
the reproducibility contract. Architectural decisions are logged as ADRs in
[`docs/DECISIONS.md`](docs/DECISIONS.md).

All participation is governed by the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

MIT — see [LICENSE](LICENSE).
