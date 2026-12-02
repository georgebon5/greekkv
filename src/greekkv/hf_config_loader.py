"""Load an ArchConfig from an arbitrary HuggingFace ``config.json`` (T47).

The CLIs ship with a 4-model hard-coded registry (``_KNOWN_MODELS`` in
``cli/capacity_cli.py``). That registry is deliberately small —
every entry is reviewed by hand against the model card. But anyone
wanting to plan capacity for a model outside the registry (Mistral,
Llama 3, Gemma, a fine-tune of their own) had to edit the source.

This module closes that gap with one function: hand it a path or URL
pointing at a HuggingFace ``config.json`` and it returns an
:class:`ArchConfig` ready for :func:`capacity`. Missing
``num_parameters`` is filled in by the existing
:func:`estimate_num_parameters` heuristic — same code path the
``_KNOWN_MODELS`` registry uses when its hand-reviewed count is not
available.

No new dependency: ``json`` + ``urllib`` + the existing ``kv`` helpers.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from greekkv.memory.kv import ArchConfig, arch_from_hf, estimate_num_parameters

# HF model repos serve their config at this canonical path.
HF_RESOLVE_TEMPLATE = "https://huggingface.co/{repo}/resolve/main/config.json"


class HFConfigError(Exception):
    """Raised when the config.json cannot be loaded or parsed into ArchConfig."""


def load_hf_config(source: str | Path) -> ArchConfig:
    """Resolve ``source`` to an :class:`ArchConfig`.

    ``source`` may be:
      - a local file path (``./path/config.json``),
      - an ``http(s)://`` URL,
      - a bare HuggingFace repo id (``meta-llama/Meta-Llama-3-8B``) —
        rewritten to ``https://huggingface.co/<repo>/resolve/main/config.json``.

    Missing ``num_parameters`` is filled by the existing estimator
    when ``vocab_size`` and ``intermediate_size`` are known; otherwise
    the field stays ``None`` and downstream callers must either pass
    ``--num-parameters`` or supply their own estimate.
    """
    raw = _fetch(source)
    try:
        cfg_json = json.loads(raw)
    except json.JSONDecodeError as e:
        raise HFConfigError(f"could not parse config.json from {source!r}: {e}") from e

    if not isinstance(cfg_json, dict):
        raise HFConfigError(f"config.json root must be an object, got {type(cfg_json).__name__}")

    required = ("num_hidden_layers", "num_attention_heads", "hidden_size")
    missing = [k for k in required if cfg_json.get(k) is None]
    if missing:
        raise HFConfigError(
            f"config.json at {source!r} is missing required fields: {missing}. "
            "Is this really a HF transformer config?"
        )

    cfg = arch_from_hf(cfg_json)

    # Fill in num_parameters if the config did not carry it and we have
    # enough to estimate. The estimator is already used elsewhere, so
    # this path stays honest — same number as the registry would get.
    if (
        cfg.num_parameters is None
        and cfg.vocab_size is not None
        and cfg.intermediate_size is not None
    ):
        est = estimate_num_parameters(cfg)
        cfg = ArchConfig(
            num_hidden_layers=cfg.num_hidden_layers,
            num_attention_heads=cfg.num_attention_heads,
            num_key_value_heads=cfg.num_key_value_heads,
            hidden_size=cfg.hidden_size,
            head_dim=cfg.head_dim,
            num_parameters=est,
            vocab_size=cfg.vocab_size,
            intermediate_size=cfg.intermediate_size,
            tie_word_embeddings=cfg.tie_word_embeddings,
        )
    return cfg


def _fetch(source: str | Path) -> str:
    s = str(source)
    if s.startswith("http://") or s.startswith("https://"):
        return _fetch_url(s)
    # Bare HF repo id shortcut: no scheme, contains a slash, no filesystem hit.
    if "/" in s and not s.startswith(".") and not s.startswith("/"):
        p = Path(s)
        if not p.exists():
            return _fetch_url(HF_RESOLVE_TEMPLATE.format(repo=s))
    # Local path (relative or absolute).
    p = Path(s)
    if not p.exists():
        raise HFConfigError(f"no such file: {source}")
    return p.read_text(encoding="utf-8")


def _fetch_url(url: str) -> str:
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:  # noqa: S310
            if resp.status != 200:
                raise HFConfigError(f"HTTP {resp.status} fetching {url}")
            return resp.read().decode("utf-8")
    except urllib.error.URLError as e:
        raise HFConfigError(f"could not fetch {url}: {e}") from e


def flatten_to_dict(cfg: ArchConfig) -> dict[str, Any]:
    """Serialize an ArchConfig to a plain dict — handy for the CLI's JSON output."""
    return {
        "num_hidden_layers": cfg.num_hidden_layers,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "hidden_size": cfg.hidden_size,
        "head_dim": cfg.head_dim,
        "num_parameters": cfg.num_parameters,
        "vocab_size": cfg.vocab_size,
        "intermediate_size": cfg.intermediate_size,
        "tie_word_embeddings": cfg.tie_word_embeddings,
    }
