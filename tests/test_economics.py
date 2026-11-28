"""Tests for the T35 cost estimation layer.

Three contracts under test:

1. The static ``GPU_PRICES`` registry is self-consistent (every entry
   has a date, every id is a dict key, every price positive).
2. Byte arithmetic (capacity) is not duplicated — ``cost_per_user``
   strictly delegates to :func:`capacity` and only divides.
3. Error paths fail loud (unknown GPU id, bad utilisation), zero
   capacity surfaces as ``inf`` rather than crashing.
"""

from __future__ import annotations

import math

import pytest

from greekkv.economics import (
    DEFAULT_UTILISATION,
    GPU_PRICES,
    HOURS_PER_MONTH,
    GPUPrice,
    cost_per_user,
    gpu,
    monthly_cost_usd,
)
from greekkv.memory import ArchConfig, CapacityInputs, capacity


def _qwen25_0_5b() -> ArchConfig:
    return ArchConfig(
        num_hidden_layers=24,
        num_attention_heads=14,
        num_key_value_heads=2,
        hidden_size=896,
        head_dim=64,
        num_parameters=494_000_000,
        vocab_size=151_936,
        intermediate_size=4864,
    )


# ---------------------------------------------------------------------------
# Registry invariants
# ---------------------------------------------------------------------------


def test_registry_keys_match_entry_ids():
    for key, entry in GPU_PRICES.items():
        assert key == entry.id, f"registry key {key} != entry id {entry.id}"


def test_registry_entries_have_positive_price_and_vram():
    for entry in GPU_PRICES.values():
        assert entry.usd_per_hour > 0.0
        assert entry.vram_gib > 0


def test_registry_entries_carry_asof_and_source():
    for entry in GPU_PRICES.values():
        # as_of is ISO-like YYYY-MM-DD
        assert len(entry.as_of) == 10 and entry.as_of.count("-") == 2
        assert entry.source_url.startswith("https://")


def test_gpu_lookup_resolves_known_id():
    g = gpu("aws.g5.xlarge")
    assert isinstance(g, GPUPrice)
    assert g.vram_gib == 24


def test_gpu_lookup_raises_on_unknown_id():
    with pytest.raises(ValueError, match="unknown gpu"):
        gpu("imaginary.k9000")


# ---------------------------------------------------------------------------
# monthly_cost_usd
# ---------------------------------------------------------------------------


def test_monthly_cost_at_full_util_matches_hour_rate_times_hours():
    g = gpu("aws.g6.xlarge")
    cost = monthly_cost_usd(g, utilisation=1.0)
    assert cost == pytest.approx(g.usd_per_hour * HOURS_PER_MONTH)


def test_monthly_cost_scales_linearly_with_utilisation():
    g = gpu("aws.g6.xlarge")
    full = monthly_cost_usd(g, utilisation=1.0)
    half = monthly_cost_usd(g, utilisation=0.5)
    assert half == pytest.approx(full / 2)


def test_monthly_cost_rejects_bad_utilisation():
    g = gpu("aws.g6.xlarge")
    with pytest.raises(ValueError, match="utilisation"):
        monthly_cost_usd(g, utilisation=1.5)
    with pytest.raises(ValueError, match="utilisation"):
        monthly_cost_usd(g, utilisation=-0.1)


# ---------------------------------------------------------------------------
# cost_per_user — does not duplicate capacity arithmetic
# ---------------------------------------------------------------------------


def test_cost_per_user_capacity_matches_standalone_capacity_call():
    cfg = _qwen25_0_5b()
    g = gpu("aws.g6.xlarge")
    r = cost_per_user(cfg, "int8-kivi", g, n_ctx=1024)

    # Hand-run the same capacity call — must match byte for byte.
    expected = capacity(
        CapacityInputs(
            cfg=cfg,
            vram_bytes=g.vram_gib * 1024**3,
            n_ctx=1024,
            scheme="int8-kivi",
        )
    )
    assert r.users == expected.max_concurrent_users
    assert r.capacity == expected


def test_cost_per_user_division_matches_monthly_divided_by_users():
    cfg = _qwen25_0_5b()
    g = gpu("lambda.a100_40")
    r = cost_per_user(cfg, "int8-kivi", g, n_ctx=1024, utilisation=0.7)
    expected = monthly_cost_usd(g, utilisation=0.7) / r.users
    assert r.usd_per_user_per_month == pytest.approx(expected)


def test_cost_per_user_zero_users_yields_infinite_cost():
    cfg = _qwen25_0_5b()
    # Tiny VRAM — weights do not even fit.
    tiny = GPUPrice(
        id="tiny.test",
        name="tiny",
        vram_gib=1,
        usd_per_hour=1.0,
        as_of="2026-11-28",
        source_url="https://example.invalid",
    )
    r = cost_per_user(cfg, "fp16", tiny, n_ctx=4096)
    assert r.users == 0
    assert math.isinf(r.usd_per_user_per_month)


def test_cost_per_user_int8_strictly_cheaper_than_fp16_on_same_gpu():
    cfg = _qwen25_0_5b()
    g = gpu("aws.g6.xlarge")
    fp = cost_per_user(cfg, "fp16", g, n_ctx=1024)
    kv = cost_per_user(cfg, "int8-kivi", g, n_ctx=1024)
    # More users at the same monthly price ⇒ strictly lower $/user.
    assert kv.users > fp.users
    assert kv.usd_per_user_per_month < fp.usd_per_user_per_month


def test_cost_per_user_default_utilisation_is_070():
    cfg = _qwen25_0_5b()
    r = cost_per_user(cfg, "fp16", gpu("aws.g6.xlarge"), n_ctx=1024)
    assert r.utilisation == pytest.approx(DEFAULT_UTILISATION)
    assert DEFAULT_UTILISATION == 0.70


def test_cost_result_carries_gpu_metadata_for_ui():
    cfg = _qwen25_0_5b()
    r = cost_per_user(cfg, "fp16", gpu("aws.g5.xlarge"), n_ctx=1024)
    assert r.gpu.id == "aws.g5.xlarge"
    assert r.gpu.as_of.startswith("2026-")
    assert r.gpu.source_url.startswith("https://")
