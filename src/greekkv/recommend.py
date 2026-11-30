"""Prescriptive planner (T40).

Enumerates the Cartesian product of (model × scheme × GPU) for a
set of candidate choices, applies the user's hard (users, VRAM) and
soft (perplexity, decode latency) constraints, and returns the
candidates sorted by ``$/user/month``.

Mirrors ``planner/src/recommend.ts`` field for field so the CLI
output and the web UI never diverge. Parity is not asserted here —
the TS-side test suite carries the regression fixtures — but any
meaningful change to one side must land in the other in the same
commit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from greekkv.economics import (
    DEFAULT_UTILISATION,
    GPU_PRICES,
    GPUPrice,
    monthly_cost_usd,
)
from greekkv.memory.capacity import (
    ALL_SCHEMES,
    DEFAULT_OVERHEAD_BYTES,
    CapacityInputs,
    SchemeName,
    capacity,
)
from greekkv.memory.measured import Measurement

RejectReason = Literal[
    "not_enough_vram",
    "not_enough_users",
    "ppl_exceeded",
    "decode_exceeded",
]
QualityGate = Literal["measurement-backed", "unmeasured"]


@dataclass(frozen=True)
class Requirements:
    """Inputs for :func:`recommend`.

    Hard constraints (``min_concurrent_users`` and ``n_ctx``) always
    apply. Soft constraints (``max_perplexity``,
    ``max_decode_ms_per_token``) apply **only** to cells that have a
    measurement — unmeasured cells pass the quality gate and are
    tagged accordingly in the result.
    """

    min_concurrent_users: int
    n_ctx: int
    model_candidates: tuple[str, ...] | None = None
    gpu_candidates: tuple[str, ...] | None = None
    scheme_candidates: tuple[SchemeName, ...] | None = None
    max_perplexity: float | None = None
    max_decode_ms_per_token: float | None = None
    gpu_count: int = 1
    utilisation: float = DEFAULT_UTILISATION
    overhead_bytes: int = DEFAULT_OVERHEAD_BYTES


@dataclass(frozen=True)
class Candidate:
    """One row in the enumerated result grid."""

    model_id: str
    scheme: SchemeName
    gpu: GPUPrice
    users: int
    monthly_cost_usd: float
    usd_per_user_per_month: float
    measurement: Measurement | None
    accepted: bool
    rejected_by: RejectReason | None
    quality_gate: QualityGate | None


@dataclass(frozen=True)
class RecommendationResult:
    """Output of :func:`recommend`."""

    requirements: Requirements
    accepted: list[Candidate] = field(default_factory=list)
    rejected: list[Candidate] = field(default_factory=list)


# Ordering for the rejected list. Matches the TS implementation.
_REJECT_ORDER = {
    "not_enough_vram": 0,
    "not_enough_users": 1,
    "ppl_exceeded": 2,
    "decode_exceeded": 3,
}


def recommend(
    req: Requirements,
    measurements: list[Measurement] | None = None,
    model_registry: dict | None = None,
) -> RecommendationResult:
    """Return accepted + rejected candidates for ``req``.

    ``model_registry`` is a mapping ``model_id -> ArchConfig``. The CLI
    passes its own hard-coded registry so this function stays library-
    clean (no circular import with the CLI module). When ``None`` is
    passed, the function still works but returns an empty result —
    there is nothing to score.
    """
    if req.min_concurrent_users < 0:
        raise ValueError(
            f"min_concurrent_users must be non-negative, got {req.min_concurrent_users}"
        )
    if req.n_ctx <= 0:
        raise ValueError(f"n_ctx must be positive, got {req.n_ctx}")

    measurements = measurements or []
    model_registry = model_registry or {}

    model_ids = tuple(req.model_candidates or model_registry.keys())
    gpu_ids = tuple(req.gpu_candidates or GPU_PRICES.keys())
    schemes = tuple(req.scheme_candidates or ALL_SCHEMES)

    meas_index: dict[tuple[str, str, int], Measurement] = {}
    for m in measurements:
        meas_index[(m.model, m.scheme, m.n_ctx)] = m

    accepted: list[Candidate] = []
    rejected: list[Candidate] = []

    for model_id in model_ids:
        cfg = model_registry.get(model_id)
        if cfg is None:
            continue
        for gpu_id in gpu_ids:
            gpu = GPU_PRICES.get(gpu_id)
            if gpu is None:
                continue
            vram_bytes = gpu.vram_gib * 1024**3 * req.gpu_count
            monthly = monthly_cost_usd(gpu, req.utilisation) * req.gpu_count
            for scheme in schemes:
                cap = capacity(
                    CapacityInputs(
                        cfg=cfg,
                        vram_bytes=vram_bytes,
                        n_ctx=req.n_ctx,
                        scheme=scheme,
                        overhead_bytes=req.overhead_bytes,
                    )
                )
                measurement = meas_index.get((model_id, scheme, req.n_ctx))
                per_user = (
                    float("inf")
                    if cap.max_concurrent_users == 0
                    else monthly / cap.max_concurrent_users
                )
                quality_gate = _quality_gate_for(req, measurement)
                base = dict(
                    model_id=model_id,
                    scheme=scheme,
                    gpu=gpu,
                    users=cap.max_concurrent_users,
                    monthly_cost_usd=monthly,
                    usd_per_user_per_month=per_user,
                    measurement=measurement,
                    quality_gate=quality_gate,
                )

                if cap.max_concurrent_users == 0:
                    rejected.append(
                        Candidate(**base, accepted=False, rejected_by="not_enough_vram")
                    )
                    continue
                if cap.max_concurrent_users < req.min_concurrent_users:
                    rejected.append(
                        Candidate(**base, accepted=False, rejected_by="not_enough_users")
                    )
                    continue
                if (
                    req.max_perplexity is not None
                    and measurement is not None
                    and measurement.perplexity is not None
                    and measurement.perplexity > req.max_perplexity
                ):
                    rejected.append(Candidate(**base, accepted=False, rejected_by="ppl_exceeded"))
                    continue
                if (
                    req.max_decode_ms_per_token is not None
                    and measurement is not None
                    and measurement.decode_ms_per_token is not None
                    and measurement.decode_ms_per_token > req.max_decode_ms_per_token
                ):
                    rejected.append(
                        Candidate(**base, accepted=False, rejected_by="decode_exceeded")
                    )
                    continue

                accepted.append(Candidate(**base, accepted=True, rejected_by=None))

    accepted.sort(key=lambda c: c.usd_per_user_per_month)
    rejected.sort(
        key=lambda c: (
            _REJECT_ORDER[c.rejected_by],  # type: ignore[index]
            c.usd_per_user_per_month,
        )
    )
    return RecommendationResult(requirements=req, accepted=accepted, rejected=rejected)


def _quality_gate_for(req: Requirements, m: Measurement | None) -> QualityGate | None:
    wants_quality = req.max_perplexity is not None or req.max_decode_ms_per_token is not None
    if not wants_quality:
        return None
    if m is None:
        return "unmeasured"
    ppl_ok = req.max_perplexity is None or m.perplexity is not None
    decode_ok = req.max_decode_ms_per_token is None or m.decode_ms_per_token is not None
    return "measurement-backed" if (ppl_ok and decode_ok) else "unmeasured"
