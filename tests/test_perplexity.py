"""Tests for model-dependent helpers in greekkv.eval.perplexity.

Three functions under test:
- collect_fp16_logits  — scores chunks with vanilla DynamicCache, keeps logits
- _score_chunks        — scores chunks with any CacheSpec, optionally computes fidelity
- run_perplexity_cell  — full cell: scores, builds record, writes JSONL, returns summary
"""

from __future__ import annotations

import pytest
import torch

from greekkv.eval.perplexity import (
    _score_chunks,
    collect_fp16_logits,
    run_perplexity_cell,
)
from greekkv.quant import CacheSpec

TINY_MISTRAL = "hf-internal-testing/tiny-random-MistralForCausalLM"

_N_CTX = 16
_CTX_LEN = 8
_CHUNKS = [[i % 100 for i in range(_N_CTX)]]


def _try_load_mistral():
    try:
        from transformers import AutoModelForCausalLM  # noqa: PLC0415
    except Exception as e:
        pytest.skip(f"transformers not importable: {e}")
    try:
        model = AutoModelForCausalLM.from_pretrained(TINY_MISTRAL, dtype=torch.float16)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"cannot load {TINY_MISTRAL}: {e}")
    model.eval()
    return model


# ---------------------------------------------------------------------------
# collect_fp16_logits
# ---------------------------------------------------------------------------


def test_collect_fp16_logits_returns_logits_per_chunk():
    model = _try_load_mistral()
    logits = collect_fp16_logits(model, _CHUNKS, _CTX_LEN)
    assert 0 in logits
    assert isinstance(logits[0], torch.Tensor)
    assert logits[0].shape[0] == _N_CTX - _CTX_LEN


def test_collect_fp16_logits_multiple_chunks():
    model = _try_load_mistral()
    chunks = [_CHUNKS[0], [(i + 50) % 100 for i in range(_N_CTX)]]
    logits = collect_fp16_logits(model, chunks, _CTX_LEN)
    assert len(logits) == 2
    assert 1 in logits


# ---------------------------------------------------------------------------
# _score_chunks
# ---------------------------------------------------------------------------


def test_score_chunks_fp16_no_fidelity():
    model = _try_load_mistral()
    all_nll, wall, fidelities = _score_chunks(
        model, _CHUNKS, _CTX_LEN, CacheSpec(scheme="fp16"), None
    )
    assert len(all_nll) == _N_CTX - _CTX_LEN
    assert all(x >= 0 for x in all_nll)
    assert wall > 0
    assert fidelities is None


def test_score_chunks_with_fp16_logits_produces_fidelity():
    model = _try_load_mistral()
    fp16_logits = collect_fp16_logits(model, _CHUNKS, _CTX_LEN)
    _, _, fidelities = _score_chunks(
        model, _CHUNKS, _CTX_LEN, CacheSpec(scheme="fp16"), fp16_logits
    )
    assert fidelities is not None and len(fidelities) == 1
    assert "kl_mean" in fidelities[0]
    assert "top1_agree" in fidelities[0]


# ---------------------------------------------------------------------------
# run_perplexity_cell
# ---------------------------------------------------------------------------


def test_run_perplexity_cell_fp16_writes_jsonl_and_returns_summary(tmp_path):
    model = _try_load_mistral()
    out = tmp_path / "results.jsonl"
    summary = run_perplexity_cell(
        model, _CHUNKS, CacheSpec(scheme="fp16"), _N_CTX, 0.5, "test-model", out
    )
    assert "ppl" in summary and summary["ppl"] > 0
    assert "top1" in summary and "kl_mean" in summary
    assert out.exists()


def test_run_perplexity_cell_with_fidelity_averages_across_chunks(tmp_path):
    model = _try_load_mistral()
    fp16_logits = collect_fp16_logits(model, _CHUNKS, _CTX_LEN)
    out = tmp_path / "results.jsonl"
    summary = run_perplexity_cell(
        model,
        _CHUNKS,
        CacheSpec(scheme="fp16"),
        _N_CTX,
        0.5,
        "test-model",
        out,
        fp16_logits_by_chunk=fp16_logits,
    )
    assert "ppl" in summary
    assert "top1" in summary


def test_run_perplexity_cell_empty_chunks_raises(tmp_path):
    model = _try_load_mistral()
    out = tmp_path / "results.jsonl"
    with pytest.raises(RuntimeError, match="no scored tokens"):
        run_perplexity_cell(model, [], CacheSpec(scheme="fp16"), _N_CTX, 0.5, "test-model", out)
