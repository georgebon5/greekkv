"""Tests for the ``greekkv-recommend`` CLI (T51).

Exercises the CLI layer directly — argument parsing, table rendering,
JSON output, filter flags, and warning paths.  The core ``recommend()``
function is covered separately in ``test_recommend.py``.
"""

from __future__ import annotations

import json

import pytest

from greekkv.cli import recommend_cli

# Minimal valid argv — small users + n_ctx keeps the run fast.
_BASE = ["--users", "10", "--n-ctx", "256"]


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def test_requires_users_and_n_ctx(capsys):
    with pytest.raises(SystemExit):
        recommend_cli.main(["--users", "10"])  # missing --n-ctx


def test_missing_both_required_args(capsys):
    with pytest.raises(SystemExit):
        recommend_cli.main([])


# ---------------------------------------------------------------------------
# Table output (default)
# ---------------------------------------------------------------------------


def test_basic_run_returns_zero(capsys):
    rc = recommend_cli.main(_BASE)
    assert rc == 0


def test_table_header_printed(capsys):
    recommend_cli.main(_BASE)
    out = capsys.readouterr().out
    assert "model" in out
    assert "scheme" in out
    assert "$/user/mo" in out


def test_summary_line_contains_constraints(capsys):
    recommend_cli.main(_BASE)
    out = capsys.readouterr().out
    assert "users≥10" in out
    assert "n_ctx=256" in out


def test_quality_floor_shown_when_set(capsys):
    recommend_cli.main([*_BASE, "--max-ppl", "6.0"])
    out = capsys.readouterr().out
    assert "max_ppl" in out
    assert "6.0" in out


def test_top_limits_accepted_rows(capsys):
    recommend_cli.main([*_BASE, "--top", "2"])
    out = capsys.readouterr().out
    # "Top 2 accepted" should appear; row #3 must not.
    assert "Top 2 accepted" in out
    assert "\n3 " not in out  # no third row


def test_show_rejected_adds_reason_column(capsys):
    # max_ppl=4.5 rejects all int8/int4 measured schemes (PPL ~5.16+) so the
    # rejected list is non-empty and the "reason" column must appear.
    recommend_cli.main([*_BASE, "--max-ppl", "4.5", "--show-rejected"])
    out = capsys.readouterr().out
    assert "Rejected" in out
    assert "reason" in out


# ---------------------------------------------------------------------------
# JSON output
# ---------------------------------------------------------------------------


def test_json_flag_produces_valid_json(capsys):
    rc = recommend_cli.main([*_BASE, "--json"])
    assert rc == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert "requirements" in payload
    assert "accepted" in payload
    assert "rejected" in payload


def test_json_requirements_round_trip(capsys):
    recommend_cli.main([*_BASE, "--max-ppl", "7.5", "--json"])
    out = capsys.readouterr().out
    payload = json.loads(out)
    req = payload["requirements"]
    assert req["min_concurrent_users"] == 10
    assert req["n_ctx"] == 256
    assert req["max_perplexity"] == pytest.approx(7.5)


def test_json_accepted_rows_have_expected_keys(capsys):
    recommend_cli.main([*_BASE, "--json"])
    out = capsys.readouterr().out
    payload = json.loads(out)
    if payload["accepted"]:
        row = payload["accepted"][0]
        for key in ("model_id", "scheme", "gpu_id", "users", "usd_per_user_per_month"):
            assert key in row, f"missing key: {key}"


# ---------------------------------------------------------------------------
# Filter flags + warnings
# ---------------------------------------------------------------------------


def test_schemes_filter_restricts_output(capsys):
    recommend_cli.main([*_BASE, "--schemes", "fp16", "int8-kivi", "--json"])
    out = capsys.readouterr().out
    payload = json.loads(out)
    all_rows = payload["accepted"] + payload["rejected"]
    schemes_seen = {r["scheme"] for r in all_rows}
    assert schemes_seen <= {"fp16", "int8-kivi"}


def test_unknown_gpu_warns_on_stderr(capsys):
    recommend_cli.main([*_BASE, "--gpus", "aws.g6.xlarge", "bogus.gpu99"])
    err = capsys.readouterr().err
    assert "bogus.gpu99" in err
    assert "warning" in err.lower()


def test_unknown_scheme_raises(capsys):
    # recommend() validates scheme names via capacity(); unknown schemes raise
    # a ValueError that the CLI converts to SystemExit.
    with pytest.raises(SystemExit) as exc:
        recommend_cli.main([*_BASE, "--schemes", "fp16", "not-a-scheme"])
    assert "not-a-scheme" in str(exc.value)
