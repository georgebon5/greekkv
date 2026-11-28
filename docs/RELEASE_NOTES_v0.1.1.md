# GreekKV v0.1.1 — cost estimation + report + throughput scaffolding

> **TL;DR.** Flipping `fp16 → int8-kivi` on `Qwen/Qwen2.5-0.5B` saves **47% on $/user/month on every GPU** in the committed price registry (10 entries across AWS, Lambda, Runpod). That number came from v0.1.0's capacity formula; this release wires it into the CLI (`greekkv-capacity --gpu aws.g6.xlarge`) and the planner UI, and ships the standalone technical report + throughput harness that were in flight at v0.1.0.

## What's new vs v0.1.0

### Cost estimation layer (new in 0.1.1)

- `greekkv.economics` module: `GPUPrice` dataclass + static 10-entry registry (AWS g5/g6/p4d/p5, Lambda A10/A100/H100, Runpod 4090/A100). Every entry carries vendor, VRAM, sticker rate, and an `as_of` date so stale lines are visible at a glance.
- `cost_per_user(cfg, scheme, gpu, n_ctx, utilisation)` → `CostResult`. Thin wrapper over `capacity()`, never duplicates the byte arithmetic.
- `greekkv-capacity --gpu <id>` flag: grows a `$/user/mo` column, prints the GPU's `as_of` in the header. Unknown GPU id → clean `SystemExit`.
- TypeScript port in the planner is parity-tested against the Python reference (7 hard-coded fixtures).
- 14 Python + 17 TypeScript tests. `docs/pricing.md` has the full table + honesty contract.

### Headline numbers (Qwen2.5-0.5B, n_ctx = 1024, util = 0.70)

| GPU | fp16 | int8-kivi | int4-kivi | Δ (fp16 → int8-kivi) |
|---|---:|---:|---:|---:|
| AWS g6.xlarge (L4 24 GiB) | $0.212 | $0.113 | $0.062 | **−47%** |
| AWS g5.xlarge (A10G 24 GiB) | $0.265 | $0.141 | $0.077 | **−47%** |
| Runpod RTX 4090 | $0.116 | $0.062 | $0.034 | **−47%** |
| Lambda A100 40 GiB | $0.198 | $0.106 | $0.058 | **−47%** |
| Lambda H100 80 GiB | $0.188 | $0.100 | $0.055 | **−47%** |

The 47% saving is not GPU-specific — it falls out of the KV cache being half the size at the same perplexity (5.16 on this task). int4-kivi saves another 45% on top of that but you pay it in quality (top-1 agreement vs FP16 drops to 0.18 — see `docs/report.md` §4.3).

### Technical report (shipped at 0.1.1, in flight at 0.1.0)

Six-section standalone PDF + markdown write-up:

- §1 Question · §2 Related work in one page · §3 Method (data, model, schemes, metrics, honesty gates) · §4 Results with 95% bootstrap CIs · §5 Four named findings · §6 Limitations + priority-ordered "what I'd do with $200 of T4 time" plan.
- Rendered by `make report-pdf` via the pure-Python `markdown-pdf` package (zero system deps).
- Attached as both `report.md` and `report.pdf` on this release.

### Outreach drafts (shipped at 0.1.1)

`docs/outreach/` with a 6-line cold email (two variants), LinkedIn long-form, Show HN draft, 5-tweet X thread, and a ~1500-word blog post. Every file points at the same canonical URLs so a cross-poster does not rewrite links per platform. Explicit no-auto-send statement + per-recipient tailoring checklist.

### Throughput harness (scaffolded at 0.1.1)

`greekkv.systems.throughput` with `MockBackend` (driven by T23 JSONL + a one-parameter contention curve, `source="estimated"`) and `VLLMBackend` (scaffolded, raises on CPU, `source="measured"` once wired on T4). CLI at `experiments/throughput_sweep.py`; 13 unit tests; 12-row committed mock dataset. See `docs/throughput.md`.

## Determinism

`make verify-reproduce` is unchanged — still runs the full pipeline twice with a frozen `SOURCE_DATE_EPOCH` and fails if `docs/RESULTS.md` or `planner/public/data.json` diverge between the two passes.

## Test count

- Python: **325 passed**, 1 skipped (up from 293 in 0.1.0).
- TypeScript: **62 passed** (up from 45 in 0.1.0). All added tests include byte-identical TS↔Python parity for cost arithmetic.
- C++ (minillm-cpp, unchanged): 132/132.

## Known limitations (unchanged from 0.1.0)

- One measured model (`Qwen/Qwen2.5-0.5B`). Krikri-8B / Meltemi-7B rows still `estimated`.
- Context grid stops at `n_ctx = 1024`.
- All measurements on CPU host. The T24 Triton kernel and T26 NEON path remain unit-tested but not timed vs FP16 on a T4.
- Prices are **snapshots**, not live quotes. No spot, no reserved, no egress. See `docs/pricing.md` honesty contract.

## How to install

```bash
pip install greekkv==0.1.1
# or from the wheel attached to this release:
pip install greekkv-0.1.1-py3-none-any.whl
```

And to reproduce the headline numbers:

```bash
greekkv-capacity --model Qwen/Qwen2.5-0.5B --gpu aws.g6.xlarge --n-ctx 1024 --all
```

## Assets

- `greekkv-0.1.1-py3-none-any.whl` + `greekkv-0.1.1.tar.gz`
- `docs/RESULTS.md` · `docs/capacity.md` · `docs/pricing.md` · `docs/systems_profile.md` · `docs/kernel_bench.md` · `docs/dashboard.md` · `docs/throughput.md`
- `docs/report.md` + `docs/report.pdf`

## What's next

Roadmap unchanged from 0.1.0 — the M4 Kaggle T4 re-run (Krikri / Meltemi quality rows + Triton kernel timings) is the next load-bearing item.
