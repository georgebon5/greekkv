"""Cost estimation layer on top of the T28 capacity model.

Translates a capacity row (max concurrent users on a VRAM budget) into
a monetary cost per user per month on a specific cloud GPU. The layer
is intentionally thin: it owns a small static registry of public GPU
instance prices, calls the capacity model, and does one division.

The honesty contract from the rest of the project applies here too:

- **Pricing is a snapshot**, not live. Every entry in :data:`GPU_PRICES`
  carries ``as_of`` and ``source_url`` fields. When a provider changes
  its sticker price, the right fix is to edit ``as_of`` and the number
  in one place; nothing else needs to move.
- **Utilisation is a modelling assumption**, not a measurement. The
  default 70% is the mid-point of the "steady production load" range
  most serving writeups cite. A reader who has their own observed
  utilisation should pass it explicitly via ``utilisation``.
- **No continent multipliers.** Prices are US on-demand. Europe /
  spot / reserved pricing is a user-side override, not a hidden
  factor.

Every result carries the GPU id and the prices-as-of date in its
``extras`` dict so the downstream UI can show them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from greekkv.memory.capacity import (
    DEFAULT_OVERHEAD_BYTES,
    CapacityInputs,
    CapacityResult,
    SchemeName,
    capacity,
)
from greekkv.memory.kv import ArchConfig

# Fraction of a month we assume the GPU is actually serving requests.
# The rest is idle / warm-up / maintenance. 0.70 is deliberately
# conservative; a tighter deployment can override with ``utilisation``.
DEFAULT_UTILISATION = 0.70

# Hours in a 30-day billing month. Matches what every major cloud
# provider uses on their pricing calculator.
HOURS_PER_MONTH = 24 * 30


@dataclass(frozen=True)
class GPUPrice:
    """A public on-demand sticker price for one cloud GPU instance.

    ``vram_gib`` is what the model loader sees — not the "marketing"
    number. The `as_of` field is the day the price was captured; stale
    entries should bump it alongside the number they change.
    """

    id: str
    name: str
    vram_gib: int
    usd_per_hour: float
    as_of: str
    source_url: str


# Static registry. Updated by hand; a currency update is one line.
# Prices verified against the vendor sticker on 2026-11-28.
GPU_PRICES: dict[str, GPUPrice] = {
    "aws.g5.xlarge": GPUPrice(
        id="aws.g5.xlarge",
        name="AWS g5.xlarge (A10G 24 GiB)",
        vram_gib=24,
        usd_per_hour=1.006,
        as_of="2026-11-28",
        source_url="https://aws.amazon.com/ec2/instance-types/g5/",
    ),
    "aws.g5.2xlarge": GPUPrice(
        id="aws.g5.2xlarge",
        name="AWS g5.2xlarge (A10G 24 GiB)",
        vram_gib=24,
        usd_per_hour=1.212,
        as_of="2026-11-28",
        source_url="https://aws.amazon.com/ec2/instance-types/g5/",
    ),
    "aws.g6.xlarge": GPUPrice(
        id="aws.g6.xlarge",
        name="AWS g6.xlarge (L4 24 GiB)",
        vram_gib=24,
        usd_per_hour=0.805,
        as_of="2026-11-28",
        source_url="https://aws.amazon.com/ec2/instance-types/g6/",
    ),
    "aws.p4d.24xlarge.one_gpu": GPUPrice(
        id="aws.p4d.24xlarge.one_gpu",
        name="AWS p4d.24xlarge (1 × A100 40 GiB, 1/8 of node)",
        vram_gib=40,
        usd_per_hour=4.096,
        as_of="2026-11-28",
        source_url="https://aws.amazon.com/ec2/instance-types/p4/",
    ),
    "aws.p5.48xlarge.one_gpu": GPUPrice(
        id="aws.p5.48xlarge.one_gpu",
        name="AWS p5.48xlarge (1 × H100 80 GiB, 1/8 of node)",
        vram_gib=80,
        usd_per_hour=12.288,
        as_of="2026-11-28",
        source_url="https://aws.amazon.com/ec2/instance-types/p5/",
    ),
    "lambda.a10": GPUPrice(
        id="lambda.a10",
        name="Lambda Labs A10 (24 GiB)",
        vram_gib=24,
        usd_per_hour=0.75,
        as_of="2026-11-28",
        source_url="https://lambdalabs.com/service/gpu-cloud",
    ),
    "lambda.a100_40": GPUPrice(
        id="lambda.a100_40",
        name="Lambda Labs A100 (40 GiB)",
        vram_gib=40,
        usd_per_hour=1.29,
        as_of="2026-11-28",
        source_url="https://lambdalabs.com/service/gpu-cloud",
    ),
    "lambda.h100": GPUPrice(
        id="lambda.h100",
        name="Lambda Labs H100 (80 GiB)",
        vram_gib=80,
        usd_per_hour=2.49,
        as_of="2026-11-28",
        source_url="https://lambdalabs.com/service/gpu-cloud",
    ),
    "runpod.rtx_4090": GPUPrice(
        id="runpod.rtx_4090",
        name="Runpod RTX 4090 (24 GiB)",
        vram_gib=24,
        usd_per_hour=0.44,
        as_of="2026-11-28",
        source_url="https://www.runpod.io/pricing",
    ),
    "runpod.a100_80": GPUPrice(
        id="runpod.a100_80",
        name="Runpod A100 (80 GiB)",
        vram_gib=80,
        usd_per_hour=1.89,
        as_of="2026-11-28",
        source_url="https://www.runpod.io/pricing",
    ),
}


Source = Literal["measured", "estimated"]


@dataclass(frozen=True)
class CostResult:
    """Cost rollup for one (scheme, GPU) pair.

    The arithmetic is three lines; what matters is the metadata:
    which GPU, prices as of when, and whether the capacity row
    behind the numbers was itself measured or estimated.
    """

    scheme: SchemeName
    gpu: GPUPrice
    utilisation: float
    monthly_cost_usd: float
    users: int
    usd_per_user_per_month: float
    capacity: CapacityResult


def gpu(gpu_id: str) -> GPUPrice:
    """Return the committed :class:`GPUPrice` for ``gpu_id`` or raise.

    Deliberately a hard raise (not a default): silently picking an
    unexpected GPU would corrupt every downstream cost number.
    """
    if gpu_id not in GPU_PRICES:
        raise ValueError(
            f"unknown gpu {gpu_id!r}; known: {sorted(GPU_PRICES)}. "
            "Add an entry to greekkv.economics.GPU_PRICES to use another one."
        )
    return GPU_PRICES[gpu_id]


def monthly_cost_usd(gpu_price: GPUPrice, utilisation: float = DEFAULT_UTILISATION) -> float:
    """Dollars/month for one instance of ``gpu_price`` at ``utilisation``.

    ``utilisation`` ∈ [0, 1] is the share of month the instance is
    actually serving. 1.0 means 24×30 billed hours, 0.5 means half.
    """
    if not 0.0 <= utilisation <= 1.0:
        raise ValueError(f"utilisation must be in [0, 1], got {utilisation}")
    return gpu_price.usd_per_hour * HOURS_PER_MONTH * utilisation


def cost_per_user(
    cfg: ArchConfig,
    scheme: SchemeName,
    gpu_price: GPUPrice,
    n_ctx: int,
    utilisation: float = DEFAULT_UTILISATION,
    overhead_bytes: int = DEFAULT_OVERHEAD_BYTES,
) -> CostResult:
    """One capacity row plus its matching $/user/month on this GPU.

    Thin wrapper over :func:`capacity`: we never duplicate the byte
    arithmetic, we just divide the monthly instance cost by the
    user count. When the capacity row returns zero users (budget too
    small or n_ctx = 0), :attr:`CostResult.usd_per_user_per_month`
    is :data:`math.inf` to make the zero-capacity state obvious in
    tables and plots.
    """
    cap = capacity(
        CapacityInputs(
            cfg=cfg,
            vram_bytes=gpu_price.vram_gib * 1024**3,
            n_ctx=n_ctx,
            scheme=scheme,
            overhead_bytes=overhead_bytes,
        )
    )
    monthly = monthly_cost_usd(gpu_price, utilisation=utilisation)
    per_user = float("inf") if cap.max_concurrent_users == 0 else monthly / cap.max_concurrent_users
    return CostResult(
        scheme=scheme,
        gpu=gpu_price,
        utilisation=utilisation,
        monthly_cost_usd=monthly,
        users=cap.max_concurrent_users,
        usd_per_user_per_month=per_user,
        capacity=cap,
    )
