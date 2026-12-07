"""Tests for the T28.4 ``greekkv-capacity`` CLI.

We exercise ``capacity_cli.main()`` directly (in-process) rather than
spawning subprocesses — faster to run, easier to pin, and covers the
same code path. Subprocess invocation is sanity-checked in one
smoke test so we also know the console-script entry point is wired.
"""

from __future__ import annotations

import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from greekkv.cli import capacity_cli, recommend_cli

# ---------------------------------------------------------------------------
# --version flag
# ---------------------------------------------------------------------------


def test_capacity_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        capacity_cli.main(["--version"])
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert "greekkv-capacity" in captured.out
    # version is "X.Y.Z" when installed in a venv, "unknown" when running
    # under a Python that doesn't have the package metadata.
    assert captured.out.strip().startswith("greekkv-capacity ")


def test_recommend_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        recommend_cli.main(["--version"])
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert "greekkv-recommend" in captured.out
    assert captured.out.strip().startswith("greekkv-recommend ")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def test_requires_model_vram_nctx(capsys):
    with pytest.raises(SystemExit):
        capacity_cli.main(["--vram-gb", "16", "--n-ctx", "1024"])


def test_mode_flags_are_mutually_exclusive(capsys):
    with pytest.raises(SystemExit):
        capacity_cli.main(
            [
                "--model",
                "Qwen/Qwen2.5-0.5B",
                "--vram-gb",
                "16",
                "--n-ctx",
                "1024",
                "--measured",
                "--estimate",
            ]
        )


def test_unknown_model_fails_fast(capsys):
    with pytest.raises(SystemExit) as exc:
        capacity_cli.main(
            [
                "--model",
                "Fake/Nothing-13B",
                "--vram-gb",
                "16",
                "--n-ctx",
                "1024",
                "--estimate",
            ]
        )
    assert "unknown model" in str(exc.value)


# ---------------------------------------------------------------------------
# Table output
# ---------------------------------------------------------------------------


def test_default_mode_is_measured(capsys):
    rc = capacity_cli.main(["--model", "Qwen/Qwen2.5-0.5B", "--vram-gb", "16", "--n-ctx", "1024"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "mode=measured" in out
    # Every scheme should show up as a row.
    for scheme in (
        "fp16",
        "int8-fakequant",
        "int8-kivi",
        "int4-fakequant",
        "int4-kivi",
        "eviction-sink",
    ):
        assert scheme in out


def test_estimate_mode_leaves_ppl_and_latency_blank(capsys):
    rc = capacity_cli.main(
        [
            "--model",
            "Qwen/Qwen2.5-0.5B",
            "--vram-gb",
            "16",
            "--n-ctx",
            "1024",
            "--estimate",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "mode=estimate" in out
    # The ppl column uses "—" when no measured row is loaded.
    assert "—" in out


def test_measured_mode_populates_known_cell(capsys):
    # Qwen2.5-0.5B, fp16, n_ctx=256 has perplexity 3.89 in the committed JSONL.
    rc = capacity_cli.main(
        [
            "--model",
            "Qwen/Qwen2.5-0.5B",
            "--vram-gb",
            "16",
            "--n-ctx",
            "256",
            "--measured",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "mode=measured" in out
    assert "3.89" in out  # fp16 PPL at n_ctx=256
    assert "measured" in out


def test_all_mode_mixes_measured_and_estimated(capsys, tmp_path):
    # Point at an empty profile file so decode-ms stays None, but perplexity
    # from the committed file still populates — exercises the mixed row case.
    empty_prof = tmp_path / "empty.jsonl"
    empty_prof.write_text("")
    rc = capacity_cli.main(
        [
            "--model",
            "Qwen/Qwen2.5-0.5B",
            "--vram-gb",
            "16",
            "--n-ctx",
            "256",
            "--all",
            "--profile-jsonl",
            str(empty_prof),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    # Perplexity still rendered from committed T17 artefact
    assert "3.89" in out
    # Decode ms blanked because custom profile was empty
    assert "—" in out


# ---------------------------------------------------------------------------
# JSON output
# ---------------------------------------------------------------------------


def test_json_output_is_valid_and_has_six_rows(capsys):
    rc = capacity_cli.main(
        [
            "--model",
            "Qwen/Qwen2.5-0.5B",
            "--vram-gb",
            "16",
            "--n-ctx",
            "1024",
            "--estimate",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["model"] == "Qwen/Qwen2.5-0.5B"
    assert payload["mode"] == "estimate"
    assert len(payload["rows"]) == 6
    row_schemes = [r["scheme"] for r in payload["rows"]]
    assert row_schemes == [
        "fp16",
        "int8-fakequant",
        "int8-kivi",
        "int4-fakequant",
        "int4-kivi",
        "eviction-sink",
    ]
    # Every row has the required source tag.
    for row in payload["rows"]:
        assert row["source"] in ("measured", "estimated")


# ---------------------------------------------------------------------------
# End-to-end: console-script entry point
# ---------------------------------------------------------------------------


def test_gpu_flag_adds_cost_column_and_header(capsys):
    rc = capacity_cli.main(
        [
            "--model",
            "Qwen/Qwen2.5-0.5B",
            "--gpu",
            "aws.g6.xlarge",
            "--n-ctx",
            "1024",
            "--estimate",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    # Header carries the gpu id, utilisation default, and as_of date.
    assert "gpu=aws.g6.xlarge" in out
    assert "util=0.70" in out
    assert "prices as of 2026-" in out
    # Cost column header + at least one $ cell.
    assert "$/user/mo" in out
    assert "$0." in out


def test_gpu_flag_resolves_vram_from_registry(capsys):
    # g6.xlarge is a 24 GiB L4. The header must echo that even with no
    # --vram-gb on the command line.
    rc = capacity_cli.main(
        [
            "--model",
            "Qwen/Qwen2.5-0.5B",
            "--gpu",
            "aws.g6.xlarge",
            "--n-ctx",
            "1024",
            "--estimate",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "vram=24.0 GiB" in out


def test_gpu_flag_json_output_includes_pricing_fields(capsys):
    rc = capacity_cli.main(
        [
            "--model",
            "Qwen/Qwen2.5-0.5B",
            "--gpu",
            "runpod.rtx_4090",
            "--n-ctx",
            "1024",
            "--estimate",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["gpu"]["id"] == "runpod.rtx_4090"
    assert payload["utilisation"] == pytest.approx(0.70)
    # Every row carries a $/user/month number (positive float for non-zero capacity).
    for row in payload["rows"]:
        assert "usd_per_user_per_month" in row
        if row["max_concurrent_users"] > 0:
            assert row["usd_per_user_per_month"] > 0


def test_missing_vram_without_gpu_fails_fast(capsys):
    with pytest.raises(SystemExit, match="vram-gb or --gpu"):
        capacity_cli.main(["--model", "Qwen/Qwen2.5-0.5B", "--n-ctx", "1024", "--estimate"])


def test_unknown_gpu_fails_fast(capsys):
    with pytest.raises(SystemExit) as exc:
        capacity_cli.main(
            [
                "--model",
                "Qwen/Qwen2.5-0.5B",
                "--gpu",
                "imaginary.k9000",
                "--n-ctx",
                "1024",
                "--estimate",
            ]
        )
    # ValueError from economics.gpu() bubbles up as SystemExit via argparse pipeline.
    # ValueError is itself a SystemExit here because pytest catches both.
    assert "imaginary" in str(exc.value) or "unknown" in str(exc.value).lower()


def _greekkv_importable_by_current_interpreter() -> bool:
    """Return True when sys.executable can import greekkv (i.e. it is installed)."""
    r = subprocess.run(
        [sys.executable, "-c", "import greekkv"],
        capture_output=True,
    )
    return r.returncode == 0


@pytest.mark.skipif(
    not _greekkv_importable_by_current_interpreter(),
    reason="greekkv not installed in sys.executable — run from the project venv",
)
def test_console_script_entry_point_runs():
    # Smoke-test the installed console script so we catch pyproject regressions.
    repo = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "greekkv.cli.capacity_cli",
            "--model",
            "Qwen/Qwen2.5-0.5B",
            "--vram-gb",
            "16",
            "--n-ctx",
            "256",
            "--estimate",
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "scheme" in proc.stdout
    assert "fp16" in proc.stdout


# ---------------------------------------------------------------------------
# --model-config integration (T54)
# ---------------------------------------------------------------------------


def _write_llama3_config(tmp_path: Path) -> Path:
    """Write a minimal Llama-3-8B-ish config.json to a temp file."""
    cfg = {
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "hidden_size": 4096,
        "head_dim": 128,
        "vocab_size": 128256,
        "intermediate_size": 14336,
        "tie_word_embeddings": False,
    }
    p = tmp_path / "config.json"
    p.write_text(json.dumps(cfg))
    return p


def test_model_config_runs_estimate(capsys, tmp_path):
    cfg_path = _write_llama3_config(tmp_path)
    rc = capacity_cli.main(
        [
            "--model",
            "MyLlama3",
            "--model-config",
            str(cfg_path),
            "--vram-gb",
            "40",
            "--n-ctx",
            "1024",
            "--estimate",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "fp16" in out
    assert "int8-kivi" in out


def test_model_config_label_appears_in_output(capsys, tmp_path):
    cfg_path = _write_llama3_config(tmp_path)
    capacity_cli.main(
        [
            "--model",
            "CustomModel-8B",
            "--model-config",
            str(cfg_path),
            "--vram-gb",
            "40",
            "--n-ctx",
            "1024",
            "--estimate",
        ]
    )
    out = capsys.readouterr().out
    assert "CustomModel-8B" in out


def test_model_config_missing_file_exits(capsys, tmp_path):
    with pytest.raises(SystemExit) as exc:
        capacity_cli.main(
            [
                "--model",
                "Ghost",
                "--model-config",
                str(tmp_path / "does-not-exist.json"),
                "--vram-gb",
                "40",
                "--n-ctx",
                "1024",
                "--estimate",
            ]
        )
    assert "Ghost" in str(exc.value) or "no such file" in str(exc.value).lower()


def test_model_config_json_output_has_rows(capsys, tmp_path):
    cfg_path = _write_llama3_config(tmp_path)
    rc = capacity_cli.main(
        [
            "--model",
            "LlamaTest",
            "--model-config",
            str(cfg_path),
            "--vram-gb",
            "80",
            "--n-ctx",
            "1024",
            "--estimate",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["rows"]) == 6  # one row per scheme


# ---------------------------------------------------------------------------
# _fmt_cost helper
# ---------------------------------------------------------------------------


def test_format_cost_infinity_renders_as_symbol():
    from greekkv.cli.capacity_cli import _format_cost  # noqa: PLC0415

    assert _format_cost(float("inf")) == "∞"


def test_capacity_cli_main_guard_executes(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "greekkv-capacity",
            "--model",
            "Qwen/Qwen2.5-0.5B",
            "--vram-gb",
            "16",
            "--n-ctx",
            "1024",
            "--estimate",
        ],
    )
    with pytest.raises(SystemExit) as exc_info:
        runpy.run_path(
            str(Path(__file__).parent.parent / "src/greekkv/cli/capacity_cli.py"),
            run_name="__main__",
        )
    assert exc_info.value.code == 0
