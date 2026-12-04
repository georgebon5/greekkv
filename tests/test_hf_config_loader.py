"""Tests for the T47 HF config loader."""

from __future__ import annotations

import json
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from greekkv.hf_config_loader import (
    HF_RESOLVE_TEMPLATE,
    HFConfigError,
    flatten_to_dict,
    load_hf_config,
)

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
# URL / HF repo-id path (mocked — no network calls in tests)
# ---------------------------------------------------------------------------


def _mock_urlopen(body: dict):
    """Return a context-manager mock for urllib.request.urlopen."""
    payload = json.dumps(body).encode()
    resp = MagicMock()
    resp.status = 200
    resp.read.return_value = payload
    resp.__enter__ = lambda s: s
    resp.__exit__ = MagicMock(return_value=False)
    return resp


def test_loads_from_https_url() -> None:
    with patch("urllib.request.urlopen", return_value=_mock_urlopen(_llama3_like_config())):
        cfg = load_hf_config("https://example.com/config.json")
    assert cfg.num_hidden_layers == 32
    assert cfg.hidden_size == 4096


def test_https_url_raises_on_non_200() -> None:
    resp = _mock_urlopen(_llama3_like_config())
    resp.status = 404
    with (
        patch("urllib.request.urlopen", return_value=resp),
        pytest.raises(HFConfigError, match="404"),
    ):
        load_hf_config("https://example.com/missing.json")


def test_https_url_raises_on_network_error() -> None:
    with (
        patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError("connection refused"),
        ),
        pytest.raises(HFConfigError, match="could not fetch"),
    ):
        load_hf_config("https://example.com/config.json")


def test_hf_repo_id_resolves_to_hf_url() -> None:
    repo = "meta-llama/Meta-Llama-3-8B"
    expected_url = HF_RESOLVE_TEMPLATE.format(repo=repo)
    captured_urls: list[str] = []

    def _fake_urlopen(url, timeout=10):
        captured_urls.append(url)
        return _mock_urlopen(_llama3_like_config())

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        load_hf_config(repo)

    assert len(captured_urls) == 1
    assert captured_urls[0] == expected_url


def test_hf_repo_id_config_fields_populated() -> None:
    with patch("urllib.request.urlopen", return_value=_mock_urlopen(_llama3_like_config())):
        cfg = load_hf_config("mistralai/Mistral-7B-v0.1")
    assert cfg.num_hidden_layers == 32
    assert cfg.num_parameters is not None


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
