"""Tests for the T27 throughput harness.

Behaviour under test:

- ``run_sweep`` produces one :class:`SweepCell` per concurrency.
- Little's-law arithmetic is correct against a minimal fake backend
  that returns constant timings.
- ``MockBackend`` reads the committed T23 JSONL; missing cells raise
  :class:`KeyError` instead of silently guessing.
- Contention slope scales decode cost by ``1 + alpha * (c - 1)``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from greekkv.systems.throughput import (
    BackendResult,
    Request,
    Source,
    SweepCell,
    run_sweep,
)
from greekkv.systems.throughput_backends import MockBackend, VLLMBackend


class _FixedBackend:
    """Backend that returns the same timings for every call."""

    name = "fixed"

    def __init__(self, ttft_ms: float, decode_ms: float, source: Source = "estimated"):
        self.ttft_ms = ttft_ms
        self.decode_ms = decode_ms
        self.source = source
        self.calls = 0

    def serve(self, request: Request, scheme: str, concurrency: int) -> BackendResult:
        del request, scheme, concurrency
        self.calls += 1
        return BackendResult(
            ttft_ms=self.ttft_ms,
            decode_ms_per_token=self.decode_ms,
            total_ms=self.ttft_ms + self.decode_ms * 64,
            source=self.source,
        )


# ---------------------------------------------------------------------------
# run_sweep shape + arithmetic
# ---------------------------------------------------------------------------


def test_run_sweep_returns_one_cell_per_concurrency():
    backend = _FixedBackend(ttft_ms=10.0, decode_ms=5.0)
    rows = run_sweep(backend, scheme="fp16", n_ctx=256, concurrencies=[1, 4, 16])
    assert len(rows) == 3
    assert [r.concurrency for r in rows] == [1, 4, 16]
    assert all(isinstance(r, SweepCell) for r in rows)


def test_run_sweep_little_law_throughput():
    # avg_total_ms = 10 + 5 * 64 = 330 ms per request
    # at concurrency = 16, throughput = 16 * 64 * 1000 / 330 ≈ 3,103 tok/s
    backend = _FixedBackend(ttft_ms=10.0, decode_ms=5.0)
    rows = run_sweep(backend, scheme="fp16", n_ctx=256, concurrencies=[16], requests_per_cell=1)
    assert rows[0].throughput_tokens_per_s == pytest.approx(16 * 64 * 1000 / 330, rel=1e-3)


def test_run_sweep_calls_backend_requests_per_cell_times():
    backend = _FixedBackend(ttft_ms=1.0, decode_ms=1.0)
    rows = run_sweep(
        backend,
        scheme="fp16",
        n_ctx=256,
        concurrencies=[2, 4],
        requests_per_cell=5,
    )
    assert backend.calls == 2 * 5  # 2 concurrencies × 5 reqs each
    assert all(r.requests == 5 for r in rows)


def test_run_sweep_propagates_source_tag():
    backend = _FixedBackend(ttft_ms=1.0, decode_ms=1.0, source="measured")
    rows = run_sweep(backend, scheme="fp16", n_ctx=256, concurrencies=[1])
    assert rows[0].source == "measured"


def test_run_sweep_extras_carry_backend_name_and_decode_tokens():
    backend = _FixedBackend(ttft_ms=1.0, decode_ms=1.0)
    rows = run_sweep(backend, scheme="fp16", n_ctx=256, concurrencies=[1], decode_tokens=128)
    assert rows[0].extras == {"decode_tokens": 128, "backend": "fixed"}


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def test_run_sweep_rejects_empty_concurrencies():
    backend = _FixedBackend(1.0, 1.0)
    with pytest.raises(ValueError, match="non-empty"):
        run_sweep(backend, scheme="fp16", n_ctx=256, concurrencies=[])


def test_run_sweep_rejects_nonpositive_concurrency():
    backend = _FixedBackend(1.0, 1.0)
    with pytest.raises(ValueError, match="positive"):
        run_sweep(backend, scheme="fp16", n_ctx=256, concurrencies=[0, 4])


def test_run_sweep_rejects_nonpositive_requests_per_cell():
    backend = _FixedBackend(1.0, 1.0)
    with pytest.raises(ValueError, match="requests_per_cell"):
        run_sweep(backend, scheme="fp16", n_ctx=256, concurrencies=[1], requests_per_cell=0)


# ---------------------------------------------------------------------------
# MockBackend — reads committed T23 JSONL, no interpolation
# ---------------------------------------------------------------------------


def _write_tmp_profile(tmp_path: Path) -> Path:
    p = tmp_path / "prof.jsonl"
    rows = [
        {
            "model": "Qwen/x",
            "scheme": "fp16",
            "metrics": {"n_ctx": 256, "decode_ms_per_token": 10.0, "prefill_wall_s": 0.02},
        },
        {
            "model": "Qwen/x",
            "scheme": "int8-kivi",
            "metrics": {"n_ctx": 256, "decode_ms_per_token": 5.0, "prefill_wall_s": 0.02},
        },
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return p


def test_mock_backend_contention_slope(tmp_path):
    prof = _write_tmp_profile(tmp_path)
    mb = MockBackend(model="Qwen/x", profile_jsonl=prof, contention_alpha=0.1)

    # concurrency = 1: no slowdown
    r1 = mb.serve(Request(prompt_tokens=256, decode_tokens=64, request_id=0), "fp16", 1)
    assert r1.decode_ms_per_token == pytest.approx(10.0)

    # concurrency = 11: 1 + 0.1 * 10 = 2.0× slowdown
    r11 = mb.serve(Request(prompt_tokens=256, decode_tokens=64, request_id=0), "fp16", 11)
    assert r11.decode_ms_per_token == pytest.approx(20.0)


def test_mock_backend_missing_cell_raises(tmp_path):
    prof = _write_tmp_profile(tmp_path)
    mb = MockBackend(model="Qwen/x", profile_jsonl=prof)
    with pytest.raises(KeyError, match="no measured cell"):
        mb.serve(Request(prompt_tokens=1024, decode_tokens=64, request_id=0), "fp16", 1)


def test_mock_backend_wrong_model_raises(tmp_path):
    prof = _write_tmp_profile(tmp_path)
    mb = MockBackend(model="Other", profile_jsonl=prof)
    # The index is empty because no rows match; any lookup raises.
    with pytest.raises(KeyError):
        mb.serve(Request(prompt_tokens=256, decode_tokens=64, request_id=0), "fp16", 1)


def test_mock_backend_source_tag_is_estimated(tmp_path):
    prof = _write_tmp_profile(tmp_path)
    mb = MockBackend(model="Qwen/x", profile_jsonl=prof)
    r = mb.serve(Request(prompt_tokens=256, decode_tokens=64, request_id=0), "fp16", 1)
    assert r.source == "estimated"


def test_mock_backend_missing_jsonl_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError, match="MockBackend"):
        MockBackend(model="Qwen/x", profile_jsonl=tmp_path / "nonexistent.jsonl")


def test_mock_backend_tag_returns_estimated(tmp_path):
    prof = _write_tmp_profile(tmp_path)
    mb = MockBackend(model="Qwen/x", profile_jsonl=prof)
    assert mb.tag() == "estimated"


def test_vllm_backend_raises_without_vllm():
    try:
        import vllm  # noqa: F401

        pytest.skip("vllm is installed — cannot test missing-dep path")
    except ImportError:
        with pytest.raises((ModuleNotFoundError, NotImplementedError)):
            VLLMBackend(model="some/model")


# ---------------------------------------------------------------------------
# Committed artefact must stay honest
# ---------------------------------------------------------------------------


def test_committed_mock_dataset_has_canonical_shape():
    out = Path("results/throughput/qwen2_5_0_5b_mock.jsonl")
    assert out.exists(), "committed mock sweep should exist"
    rows = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
    assert len(rows) >= 6
    for row in rows:
        assert row["model"] == "Qwen/Qwen2.5-0.5B"
        # Every row must carry a source tag — the honesty gate for downstream aggregation.
        assert row["source"] == "estimated"
        assert "throughput_tokens_per_s" in row
        assert row["concurrency"] >= 1
