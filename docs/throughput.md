# Throughput sweep (T27, OPTIONAL)

The issue (#27) is tagged **OPTIONAL** because the measurement needs a GPU-serving stack (vLLM on a CUDA host) and the v0.1.0 cycle ran entirely on a free-tier CPU. Rather than skip the deliverable entirely, v0.1.0 ships the harness, the CLI, the schema, and the mock-driven estimates; the real `source="measured"` numbers land with the M4 Kaggle T4 re-run.

## What the harness measures

For each `(scheme, concurrency)` cell it reports:

- `avg_ttft_ms` — mean prefill wall-time per request.
- `avg_decode_ms_per_token` — mean per-token decode cost under that batch size. On real vLLM this is the number that tells you where the scheduler falls off a cliff.
- `throughput_tokens_per_s` — Little's law: `concurrency × decode_tokens × 1000 / avg_total_ms`.
- `wall_time_s` — the real wall time the cell took. Useful as a sanity floor against the Little-law number.
- `source` — `measured` or `estimated`, enforced at the backend level.

Schema is defined in `src/greekkv/systems/throughput.py` (`SweepCell` dataclass) and committed per-row to `results/throughput/<model>_<backend>.jsonl`.

## Backends

| Name | Hardware | Source tag | Status |
|---|---|---|---|
| `mock` | Any | `estimated` | **Ready** — driven by the committed T23 profile JSONL + a configurable contention curve (`alpha` default 0.08). |
| `vllm` | CUDA | `measured` | **Scaffolded** — fails fast on CPU hosts with a clear install message. End-to-end wiring lands with the M4 T4 re-run. |

### Why the mock matters

Serving infrastructure teams do not usually have a free T4 sitting around when they want to answer "would int8-kivi help my serving costs?" The mock backend converts the T23 single-request measurements into a batch-of-`N` estimate using a one-parameter contention curve. That estimate is explicitly `source="estimated"` so no reader confuses it for a serving measurement, but it answers the ordering question — *which scheme is likely to have the best throughput at batch=16* — without renting hardware.

The committed mock dataset (`results/throughput/qwen2_5_0_5b_mock.jsonl`) orders the schemes exactly the way the M5 capacity model orders them: int8-kivi > int4-kivi > fp16 at every concurrency, int4-fakequant is still the loud trap.

## Reproduce

```bash
# Mock backend, runs anywhere:
python experiments/throughput_sweep.py \
    --model Qwen/Qwen2.5-0.5B \
    --schemes fp16 int8-kivi int4-kivi \
    --n-ctx 256 \
    --concurrencies 1 4 16 64 \
    --requests-per-cell 8 \
    --out results/throughput/qwen2_5_0_5b_mock.jsonl

# vLLM backend, CUDA host, to be filled in during the T4 re-run:
python experiments/throughput_sweep.py \
    --backend vllm \
    --model Qwen/Qwen2.5-0.5B \
    --schemes fp16 int8-kivi \
    --n-ctx 1024 \
    --concurrencies 1 4 16 64 256 \
    --out results/throughput/qwen2_5_0_5b_t4.jsonl
```

## Mock-backend numbers (v0.1.0)

`Qwen/Qwen2.5-0.5B`, n_ctx=256, decode_tokens=64, requests_per_cell=8, alpha=0.08. **All rows `source="estimated"`.**

| Scheme | conc=1 | conc=4 | conc=16 | conc=64 |
|---|---:|---:|---:|---:|
| `fp16` | 106 tok/s | 358 | 881 | 1,387 |
| `int8-kivi` | 160 tok/s | 520 | 1,194 | 1,765 |
| `int4-kivi` | 151 tok/s | 498 | 1,175 | 1,780 |

Read: the estimated throughput ordering matches the measured decode-latency ordering from T23. The real T4 run will either confirm this (vLLM scheduler overheads cancel or compound exactly as modelled) or fit a different `alpha` and the committed `contention_alpha` default should change with it.

## Honesty contract

- `mock` rows never write `source="measured"`. The backend is structurally incapable of that — the field is a class constant.
- `vllm` rows (when they exist) never write `source="estimated"`. Same mechanism inverted.
- The 13-case unit-test suite in `tests/test_throughput.py` pins both invariants.
- If a sweep sees a `(scheme, n_ctx)` the backend cannot serve, the CLI prints `SKIP scheme=…` and continues; no row with missing metrics is ever written.

## Why this file exists even if the vLLM path is empty

The issue acceptance criterion says: *"If skipped: a short note in `docs/RESULTS.md` explaining why; capacity numbers in M5 come from the memory model + measured latency, not fabricated throughput."* The note is in [`docs/RESULTS.md`](RESULTS.md) at the bottom; this file documents the full harness so a reader looking at `results/throughput/` understands what the mock numbers are and are not.
