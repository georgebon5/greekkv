"""Tests for the T47 HF config loader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from greekkv.hf_config_loader import HFConfigError, flatten_to_dict, load_hf_config

# ---------------------------------------------------------------------------
# Local file path resolution
# ---------------------------------------------------------------------------


def _llama3_like_config() -> dict:
    """Shape of a real HF config.json (Llama-3-8B-ish)."""
    return {
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "hidden_size": 4096,
        "head_dim": 128,
        "vocab_size": 128256,
        "intermediate_size": 14336,
        "tie_word_embeddings": False,
    }


def test_loads_from_local_file(tmp_path: Path) -> None:
    p = tmp_path / "config.json"
    p.write_text(json.dumps(_llama3_like_config()))
    cfg = load_hf_config(p)
    assert cfg.num_hidden_layers == 32
    assert cfg.num_attention_heads == 32
    assert cfg.num_key_value_heads == 8
    assert cfg.hidden_size == 4096
    assert cfg.head_dim == 128
    assert cfg.vocab_size == 128256


def test_fills_num_parameters_when_missing(tmp_path: Path) -> None:
    p = tmp_path / "config.json"
    p.write_text(json.dumps(_llama3_like_config()))
    cfg = load_hf_config(p)
    # Estimator should give something in the right ballpark for an 8B model.
    assert cfg.num_parameters is not None
    assert 6e9 < cfg.num_parameters < 10e9


def test_leaves_num_parameters_alone_when_present(tmp_path: Path) -> None:
    body = _llama3_like_config()
    body["num_parameters"] = 7_777_777_777
    p = tmp_path / "config.json"
    p.write_text(json.dumps(body))
    cfg = load_hf_config(p)
    assert cfg.num_parameters == 7_777_777_777


def test_pre_gqa_missing_num_kv_heads_defaults_to_attn(tmp_path: Path) -> None:
    body = _llama3_like_config()
    del body["num_key_value_heads"]
    p = tmp_path / "config.json"
    p.write_text(json.dumps(body))
    cfg = load_hf_config(p)
    assert cfg.num_key_value_heads == cfg.num_attention_heads


# ---------------------------------------------------------------------------
# Error paths
# ---------------------------------------------------------------------------


def test_raises_on_missing_required_field(tmp_path: Path) -> None:
    body = _llama3_like_config()
    del body["hidden_size"]
    p = tmp_path / "config.json"
    p.write_text(json.dumps(body))
    with pytest.raises(HFConfigError, match="hidden_size"):
        load_hf_config(p)


def test_raises_on_missing_file(tmp_path: Path) -> None:
    with pytest.raises(HFConfigError, match="no such file"):
        load_hf_config(tmp_path / "does-not-exist.json")


def test_raises_on_malformed_json(tmp_path: Path) -> None:
    p = tmp_path / "config.json"
    p.write_text("{this is not: json")
    with pytest.raises(HFConfigError, match="parse"):
        load_hf_config(p)


def test_raises_when_root_is_not_object(tmp_path: Path) -> None:
    p = tmp_path / "config.json"
    p.write_text(json.dumps([1, 2, 3]))
    with pytest.raises(HFConfigError, match="object"):
        load_hf_config(p)


# ---------------------------------------------------------------------------
# flatten_to_dict
# ---------------------------------------------------------------------------


def test_flatten_to_dict_round_trips_through_loader(tmp_path: Path) -> None:
    p = tmp_path / "config.json"
    p.write_text(json.dumps(_llama3_like_config()))
    cfg = load_hf_config(p)
    d = flatten_to_dict(cfg)
    for k in (
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "hidden_size",
        "head_dim",
        "num_parameters",
        "vocab_size",
        "intermediate_size",
        "tie_word_embeddings",
    ):
        assert k in d
