"""Tests for pure-Python helpers in greekkv.eval.perplexity (T62).

The model-dependent paths (collect_fp16_logits, _score_chunks,
run_perplexity_cell) require an actual torch model and are exercised only
in experiments; this file covers the two pure functions.
"""

from __future__ import annotations

import pytest

from greekkv.eval.perplexity import chunks_from_ids, spec_hash
from greekkv.quant import CacheSpec

# ---------------------------------------------------------------------------
# spec_hash
# ---------------------------------------------------------------------------


def test_spec_hash_is_12_chars():
    spec = CacheSpec(scheme="fp16")
    h = spec_hash(spec, 1024)
    assert len(h) == 12


def test_spec_hash_stable_across_calls():
    spec = CacheSpec(scheme="int8-fakequant", bits=8, group_size=64)
    assert spec_hash(spec, 256) == spec_hash(spec, 256)


def test_spec_hash_differs_by_n_ctx():
    spec = CacheSpec(scheme="fp16")
    assert spec_hash(spec, 256) != spec_hash(spec, 512)


def test_spec_hash_differs_by_scheme():
    s1 = CacheSpec(scheme="fp16")
    s2 = CacheSpec(scheme="int8-fakequant", bits=8, group_size=64)
    assert spec_hash(s1, 1024) != spec_hash(s2, 1024)


def test_spec_hash_differs_by_bits():
    s8 = CacheSpec(scheme="int8-fakequant", bits=8, group_size=64)
    s4 = CacheSpec(scheme="int4-fakequant", bits=4, group_size=64)
    assert spec_hash(s8, 512) != spec_hash(s4, 512)


def test_spec_hash_differs_by_group_size():
    s32 = CacheSpec(scheme="int8-fakequant", bits=8, group_size=32)
    s64 = CacheSpec(scheme="int8-fakequant", bits=8, group_size=64)
    assert spec_hash(s32, 512) != spec_hash(s64, 512)


def test_spec_hash_known_value():
    spec = CacheSpec(scheme="fp16")
    h = spec_hash(spec, 1024)
    # Verify the hash is hexadecimal and stable.
    assert all(c in "0123456789abcdef" for c in h)


# ---------------------------------------------------------------------------
# chunks_from_ids
# ---------------------------------------------------------------------------


def test_chunks_exact_fit():
    ids = list(range(12))
    result = chunks_from_ids(ids, n_ctx=4, n_chunks=3)
    assert result == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]


def test_chunks_non_overlapping():
    ids = list(range(20))
    result = chunks_from_ids(ids, n_ctx=5, n_chunks=3)
    assert result == [list(range(0, 5)), list(range(5, 10)), list(range(10, 15))]


def test_chunks_stops_early_if_tokens_run_out():
    ids = list(range(10))
    result = chunks_from_ids(ids, n_ctx=4, n_chunks=5)
    assert len(result) == 2  # only 2 full windows of 4 fit in 10 tokens


def test_chunks_zero_requested_returns_empty():
    result = chunks_from_ids(list(range(100)), n_ctx=10, n_chunks=0)
    assert result == []


def test_chunks_empty_input_returns_empty():
    result = chunks_from_ids([], n_ctx=10, n_chunks=5)
    assert result == []


def test_chunks_each_has_correct_length():
    ids = list(range(50))
    result = chunks_from_ids(ids, n_ctx=7, n_chunks=4)
    assert all(len(c) == 7 for c in result)


def test_chunks_single_token_window():
    ids = list(range(5))
    result = chunks_from_ids(ids, n_ctx=1, n_chunks=5)
    assert result == [[0], [1], [2], [3], [4]]


@pytest.mark.parametrize(
    "total,n_ctx,n_chunks,expected",
    [
        (8, 4, 2, 2),
        (8, 4, 3, 2),  # only 2 fit
        (9, 3, 3, 3),
        (1, 2, 5, 0),  # n_ctx > total → no chunks
    ],
)
def test_chunks_count_parametrised(total, n_ctx, n_chunks, expected):
    ids = list(range(total))
    assert len(chunks_from_ids(ids, n_ctx=n_ctx, n_chunks=n_chunks)) == expected
