"""Tests for the T40 recommender (Python side)."""

from __future__ import annotations

import pytest

from greekkv.cli.capacity_cli import _KNOWN_MODELS, _resolve_cfg
from greekkv.memory.measured import Measurement
from greekkv.recommend import Requirements, recommend

QWEN = "Qwen/Qwen2.5-0.5B"


def _registry() -> dict:
    return {model_id: _resolve_cfg(model_id) for model_id in _KNOWN_MODELS}


# ---------------------------------------------------------------------------
# Output shape + sort
# ---------------------------------------------------------------------------


def test_accepted_sorted_by_cost_ascending():
    r = recommend(Requirements(min_concurrent_users=100, n_ctx=1024), model_registry=_registry())
    costs = [c.usd_per_user_per_month for c in r.accepted]
    assert costs == sorted(costs)
    assert all(c.users >= 100 for c in r.accepted)


def test_candidate_fields_populated():
    r = recommend(Requirements(min_concurrent_users=100, n_ctx=1024), model_registry=_registry())
    first = r.accepted[0]
    assert first.model_id
    assert first.gpu.id
    assert first.monthly_cost_usd > 0
    assert first.accepted is True
    assert first.rejected_by is None


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def test_negative_users_raises():
    with pytest.raises(ValueError, match="non-negative"):
        recommend(
            Requirements(min_concurrent_users=-1, n_ctx=1024),
            model_registry=_registry(),
        )


def test_zero_n_ctx_raises():
    with pytest.raises(ValueError, match="n_ctx"):
        recommend(
            Requirements(min_concurrent_users=100, n_ctx=0),
            model_registry=_registry(),
        )


# ---------------------------------------------------------------------------
# Hardware + quality gates
# ---------------------------------------------------------------------------


MEASUREMENTS = [
    Measurement(model=QWEN, scheme="fp16", n_ctx=1024, perplexity=4.15, decode_ms_per_token=15.4),
    Measurement(
        model=QWEN, scheme="int8-fakequant", n_ctx=1024, perplexity=5.16, decode_ms_per_token=6.0
    ),
    Measurement(
        model=QWEN, scheme="int8-kivi", n_ctx=1024, perplexity=5.16, decode_ms_per_token=5.28
    ),
    Measurement(
        model=QWEN, scheme="int4-fakequant", n_ctx=1024, perplexity=22.2, decode_ms_per_token=139.6
    ),
    Measurement(
        model=QWEN, scheme="int4-kivi", n_ctx=1024, perplexity=35.5, decode_ms_per_token=5.9
    ),
    Measurement(
        model=QWEN, scheme="eviction-sink", n_ctx=1024, perplexity=12323, decode_ms_per_token=5.0
    ),
]


def test_max_ppl_filters_bad_schemes():
    r = recommend(
        Requirements(
            min_concurrent_users=50,
            n_ctx=1024,
            model_candidates=(QWEN,),
            max_perplexity=10,
        ),
        measurements=MEASUREMENTS,
        model_registry=_registry(),
    )
    accepted_schemes = {c.scheme for c in r.accepted}
    assert "int4-kivi" not in accepted_schemes
    assert "eviction-sink" not in accepted_schemes
    assert "int4-fakequant" not in accepted_schemes


def test_max_decode_filters_int4_fakequant_trap():
    r = recommend(
        Requirements(
            min_concurrent_users=50,
            n_ctx=1024,
            model_candidates=(QWEN,),
            max_decode_ms_per_token=20,
        ),
        measurements=MEASUREMENTS,
        model_registry=_registry(),
    )
    assert "int4-fakequant" not in {c.scheme for c in r.accepted}
    # The trap row is in rejected with the right reason.
    rejected_reasons = {c.rejected_by for c in r.rejected if c.scheme == "int4-fakequant"}
    assert "decode_exceeded" in rejected_reasons


def test_unmeasured_cells_are_not_filtered_by_quality():
    r = recommend(
        Requirements(
            min_concurrent_users=10,
            n_ctx=1024,
            model_candidates=("ilsp/Llama-Krikri-8B-Instruct",),
            max_perplexity=5.0,
        ),
        measurements=[],  # Krikri has no measurements → quality gate must not reject
        model_registry=_registry(),
    )
    # Hardware may reject Krikri 8B on some small GPUs; quality must not.
    for c in r.rejected:
        assert c.rejected_by != "ppl_exceeded"
        assert c.rejected_by != "decode_exceeded"


def test_quality_gate_tag_reflects_measurement_backing():
    r = recommend(
        Requirements(
            min_concurrent_users=100,
            n_ctx=1024,
            model_candidates=(QWEN,),
            max_perplexity=100,
        ),
        measurements=MEASUREMENTS,
        model_registry=_registry(),
    )
    for c in r.accepted:
        # Every surviving row has a measurement here, so the tag should be measurement-backed.
        assert c.quality_gate == "measurement-backed"


def test_quality_gate_null_when_no_constraint():
    r = recommend(
        Requirements(min_concurrent_users=100, n_ctx=1024, model_candidates=(QWEN,)),
        measurements=MEASUREMENTS,
        model_registry=_registry(),
    )
    for c in r.accepted + r.rejected:
        assert c.quality_gate is None


def test_candidate_filter_narrows_space():
    r = recommend(
        Requirements(
            min_concurrent_users=100,
            n_ctx=1024,
            model_candidates=(QWEN,),
            gpu_candidates=("aws.g6.xlarge",),
            scheme_candidates=("int8-kivi",),
        ),
        model_registry=_registry(),
    )
    for c in r.accepted + r.rejected:
        assert c.model_id == QWEN
        assert c.gpu.id == "aws.g6.xlarge"
        assert c.scheme == "int8-kivi"


# ---------------------------------------------------------------------------
# Sanity: real budget matches a known Planner cell
# ---------------------------------------------------------------------------


def test_eviction_sink_wins_without_quality_constraint():
    r = recommend(
        Requirements(
            min_concurrent_users=50,
            n_ctx=1024,
            model_candidates=(QWEN,),
            gpu_candidates=("aws.g6.xlarge",),
        ),
        model_registry=_registry(),
    )
    assert r.accepted[0].scheme == "eviction-sink"


def test_int8_family_wins_with_sensible_quality_floor():
    r = recommend(
        Requirements(
            min_concurrent_users=100,
            n_ctx=1024,
            model_candidates=(QWEN,),
            gpu_candidates=("aws.g6.xlarge",),
            max_perplexity=6,
            max_decode_ms_per_token=20,
        ),
        measurements=MEASUREMENTS,
        model_registry=_registry(),
    )
    assert r.accepted
    assert r.accepted[0].scheme in ("int8-kivi", "int8-fakequant")


def test_unknown_model_id_is_silently_skipped():
    reg = _registry()
    reg["unknown/model-99b"] = None  # type: ignore[assignment]
    r = recommend(
        Requirements(
            min_concurrent_users=100,
            n_ctx=1024,
            model_candidates=(QWEN, "unknown/model-99b"),
            gpu_candidates=("aws.g6.xlarge",),
        ),
        model_registry=reg,
    )
    # unknown model is skipped — only QWEN rows appear
    assert all(c.model_id == QWEN for c in r.accepted)


def test_not_enough_vram_produces_rejection():
    # n_ctx=131072 on a 24-GiB GPU forces fp16 Krikri-8B to 0 users (weights
    # + KV budget exhausted), so rejected_by="not_enough_vram" must appear.
    r = recommend(
        Requirements(
            min_concurrent_users=1,
            n_ctx=131072,
            model_candidates=("ilsp/Llama-Krikri-8B-Instruct",),
            gpu_candidates=("aws.g6.xlarge",),
        ),
        model_registry=_registry(),
    )
    assert any(c.rejected_by == "not_enough_vram" for c in r.rejected)
