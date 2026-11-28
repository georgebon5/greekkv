# Pricing and economics

The capacity model answers "how many concurrent users fit?"; the pricing layer answers "how much do they cost per month?". The whole file is ~230 lines of Python (`src/greekkv/economics.py`) + a TypeScript mirror (`planner/src/economics.ts`) with byte-identical parity tests. Nothing about the numbers below is a model or a benchmark — they are closed-form arithmetic on top of the T28 capacity formula.

## What the layer does

For a given `(model, scheme, GPU)` triple:

```
monthly_cost    = gpu.usd_per_hour × 24 × 30 × utilisation
users           = capacity(model, scheme, gpu.vram_gib, n_ctx).max_concurrent_users
usd_per_user    = monthly_cost / users          (∞ when users == 0)
```

Three knobs land it in a specific real-world deployment:

- **GPU entry** — a committed `GPUPrice` with vendor, VRAM, sticker price, date. The registry below is static; edit the file to add or update an entry.
- **Utilisation** — share of month the instance is actually serving. Default **0.70**, which is the mid-point of the "steady production load" range in public serving writeups. Pass your own observed value if you have one.
- **Overhead** — framework + activations. Default 650 MiB (the T23 median post-load allocator state). Overridable per call.

## Committed price registry (as of 2026-11-28)

Prices are **US on-demand, no reservations, no spot**. If you negotiate a different rate, update the entry and the number flows through every table and chart. The TypeScript and Python registries are checked for exact parity by `planner/src/economics.test.ts` so they cannot diverge silently.

| id | GPU | VRAM | $/hour | Source |
|---|---|---:|---:|---|
| `aws.g5.xlarge` | A10G | 24 GiB | $1.006 | [aws.amazon.com/ec2/instance-types/g5](https://aws.amazon.com/ec2/instance-types/g5/) |
| `aws.g5.2xlarge` | A10G | 24 GiB | $1.212 | [aws.amazon.com/ec2/instance-types/g5](https://aws.amazon.com/ec2/instance-types/g5/) |
| `aws.g6.xlarge` | L4 | 24 GiB | $0.805 | [aws.amazon.com/ec2/instance-types/g6](https://aws.amazon.com/ec2/instance-types/g6/) |
| `aws.p4d.24xlarge.one_gpu` | A100 40 GiB | 40 GiB | $4.096 | [aws.amazon.com/ec2/instance-types/p4](https://aws.amazon.com/ec2/instance-types/p4/) |
| `aws.p5.48xlarge.one_gpu` | H100 80 GiB | 80 GiB | $12.288 | [aws.amazon.com/ec2/instance-types/p5](https://aws.amazon.com/ec2/instance-types/p5/) |
| `lambda.a10` | A10 | 24 GiB | $0.75 | [lambdalabs.com/service/gpu-cloud](https://lambdalabs.com/service/gpu-cloud) |
| `lambda.a100_40` | A100 40 GiB | 40 GiB | $1.29 | [lambdalabs.com/service/gpu-cloud](https://lambdalabs.com/service/gpu-cloud) |
| `lambda.h100` | H100 80 GiB | 80 GiB | $2.49 | [lambdalabs.com/service/gpu-cloud](https://lambdalabs.com/service/gpu-cloud) |
| `runpod.rtx_4090` | RTX 4090 | 24 GiB | $0.44 | [runpod.io/pricing](https://www.runpod.io/pricing) |
| `runpod.a100_80` | A100 80 GiB | 80 GiB | $1.89 | [runpod.io/pricing](https://www.runpod.io/pricing) |

Each entry carries an `as_of` field so stale lines are visible at a glance.

## Headline numbers (Qwen2.5-0.5B, n_ctx = 1024, util = 0.70)

| GPU | fp16 | int8-kivi | int4-kivi | Savings vs fp16 (int8-kivi) |
|---|---:|---:|---:|---:|
| AWS g6.xlarge (L4) | $0.212 | **$0.113** | $0.062 | **−47%** |
| AWS g5.xlarge (A10G) | $0.265 | **$0.141** | $0.077 | **−47%** |
| Runpod RTX 4090 | $0.116 | **$0.062** | $0.034 | **−47%** |
| Lambda A100 40 GiB | $0.198 | **$0.106** | $0.058 | **−47%** |
| Lambda H100 80 GiB | $0.188 | **$0.100** | $0.055 | **−47%** |

Readings:

- **Flipping fp16 → int8-kivi halves the cost per user on every GPU** on this grid. The 47% saving is not GPU-specific — it falls out of the KV cache being half the size at the same perplexity.
- Runpod's RTX 4090 is the cheapest per user if you accept consumer-grade hosting; AWS L4 is the cheapest hyperscaler tier.
- int4-kivi saves another ~45% on top of int8-kivi but **you pay it in quality** — top-1 agreement with FP16 drops to 0.18 (see `docs/report.md` §4.3). The right call depends on your downstream tolerance.

## CLI

```bash
greekkv-capacity \
    --model Qwen/Qwen2.5-0.5B \
    --gpu aws.g6.xlarge \
    --n-ctx 1024 \
    --all

# tweak utilisation:
greekkv-capacity --model Qwen/Qwen2.5-0.5B --gpu lambda.h100 --n-ctx 1024 \
    --utilisation 0.5 --all

# JSON for downstream aggregation:
greekkv-capacity --model Qwen/Qwen2.5-0.5B --gpu aws.p5.48xlarge.one_gpu \
    --n-ctx 1024 --estimate --json
```

When `--gpu` is set, the VRAM budget comes from the entry — you do not need `--vram-gb`. The JSON output adds a top-level `gpu` object and a `usd_per_user_per_month` field on every row.

## In the web planner

The Planner tab has a **GPU (optional)** dropdown. Pick one and the table grows a `$/user/mo` column; the VRAM slider locks to the GPU's VRAM to keep the two numbers consistent. The Utilisation knob only becomes active when a GPU is selected — it is meaningless without a price.

## Honesty contract

- **Not live quotes.** Every rate was captured by hand on `as_of`. Vendor pricing changes without warning; treat the number as "±20% of today" unless you re-check the source URL. The CLI and the planner both display the `as_of` date so a reader can calibrate.
- **US on-demand, no spot.** Europe and spot pricing are user-side knobs — multiply the hourly rate yourself. I do not bake continent multipliers into the registry because they are commitments the user needs to see, not hide.
- **No egress, no storage, no idle.** The $/user/month number is GPU-only. Real AWS invoices add EBS, egress, instance idle during warmups, and NAT gateways. Those are deployment-specific and belong in a cost allocation tool, not a capacity planner.
- **No tax, no reserved-instance discounts.** A 1-year RI on AWS drops the g6.xlarge price to about $0.54/h; a 3-year drops it further. Replacing a rate with your contract rate is one line in the registry.

Everything else — the division, the per-user math, the GPU choice — is mechanical arithmetic and lives in 100 lines of code the reader can audit in five minutes.
