"""Tests for greekkv.quant.adapters.

Three layers:
- CacheSpec validation (string + range).
- build_cache dispatch for each native scheme (fp16, fakequant, kivi).
- Optional-backend behaviour: quanto/HQQ raise clean install hints when their
  packages are not present; vllm-fp8 raises NotImplementedError. Protocol
  isinstance check for every reachable cache.
"""

from __future__ import annotations

import importlib
import sys
from unittest.mock import MagicMock, patch

import pytest
import torch
from transformers.cache_utils import DynamicCache

from greekkv.quant import (
    CacheSpec,
    FakeQuantCache,
    KiviCache,
    KVCacheBackend,
    build_cache,
)
from greekkv.quant.adapters.base import SUPPORTED_SCHEMES


def _is_installed(name: str) -> bool:
    try:
        importlib.import_module(name)
    except ImportError:
        return False
    return True


TINY_MISTRAL = "hf-internal-testing/tiny-random-MistralForCausalLM"


# ---------------------------------------------------------------------------
# CacheSpec
# ---------------------------------------------------------------------------


def test_cachespec_rejects_unknown_scheme():
    with pytest.raises(ValueError, match="unknown cache scheme"):
        CacheSpec(scheme="not-a-scheme")


@pytest.mark.parametrize("scheme", SUPPORTED_SCHEMES)
def test_cachespec_accepts_every_supported_scheme(scheme):
    spec = CacheSpec(scheme=scheme)
    assert spec.scheme == scheme


def test_cachespec_rejects_invalid_numbers():
    with pytest.raises(ValueError, match="bits"):
        CacheSpec(scheme="fp16", bits=0)
    with pytest.raises(ValueError, match="group_size"):
        CacheSpec(scheme="fp16", group_size=0)
    with pytest.raises(ValueError, match="residual"):
        CacheSpec(scheme="fp16", residual=-1)


def test_cachespec_is_frozen():
    spec = CacheSpec(scheme="fp16")
    with pytest.raises((AttributeError, TypeError)):
        spec.bits = 4  # type: ignore[misc]


# ---------------------------------------------------------------------------
# build_cache dispatch — native schemes
# ---------------------------------------------------------------------------


def test_build_fp16_returns_dynamic_cache():
    cache = build_cache(CacheSpec(scheme="fp16"))
    assert isinstance(cache, DynamicCache)
    # FakeQuantCache / KiviCache are DynamicCache subclasses, so disambiguate:
    assert type(cache) is DynamicCache


@pytest.mark.parametrize("scheme, bits", [("int4-fakequant", 4), ("int8-fakequant", 8)])
def test_build_fakequant_forwards_bits(scheme, bits):
    cache = build_cache(CacheSpec(scheme=scheme, bits=bits, group_size=32))
    assert isinstance(cache, FakeQuantCache)
    assert cache.bits == bits
    assert cache.group_size == 32


@pytest.mark.parametrize("scheme, bits", [("int4-kivi", 4), ("int8-kivi", 8)])
def test_build_kivi_forwards_config(scheme, bits):
    cache = build_cache(CacheSpec(scheme=scheme, bits=bits, group_size=64, residual=16))
    assert isinstance(cache, KiviCache)
    assert cache.cfg.bits == bits
    assert cache.cfg.group_size == 64
    assert cache.cfg.residual == 16


# ---------------------------------------------------------------------------
# build_cache dispatch — optional backends
# ---------------------------------------------------------------------------


def test_build_vllm_fp8_raises_optional_notice():
    with pytest.raises(NotImplementedError, match="OPTIONAL"):
        build_cache(CacheSpec(scheme="vllm-fp8"))


def test_build_quanto_or_hqq_requires_model_config():
    for s in ("quanto", "hqq"):
        with pytest.raises(ValueError, match="model_config"):
            build_cache(CacheSpec(scheme=s, bits=4, group_size=64))


@pytest.mark.skipif(
    _is_installed("optimum.quanto"),
    reason="optimum-quanto is installed; this test checks the missing-dep path",
)
def test_build_quanto_without_dep_raises_install_hint():
    # Need a dummy model_config to reach the optional-import check.
    class _DummyCfg:
        pass

    with pytest.raises(ModuleNotFoundError, match="optimum-quanto"):
        build_cache(CacheSpec(scheme="quanto", bits=4, group_size=64), model_config=_DummyCfg())


@pytest.mark.skipif(
    _is_installed("hqq"),
    reason="hqq is installed; this test checks the missing-dep path",
)
def test_build_hqq_without_dep_raises_install_hint():
    class _DummyCfg:
        pass

    with pytest.raises(ModuleNotFoundError, match="hqq"):
        build_cache(CacheSpec(scheme="hqq", bits=4, group_size=64), model_config=_DummyCfg())


# ---------------------------------------------------------------------------
# Protocol satisfaction — runtime isinstance for every reachable cache
# ---------------------------------------------------------------------------


def test_native_caches_satisfy_protocol():
    assert isinstance(build_cache(CacheSpec(scheme="fp16")), KVCacheBackend)
    assert isinstance(build_cache(CacheSpec(scheme="int4-fakequant", bits=4)), KVCacheBackend)
    assert isinstance(
        build_cache(CacheSpec(scheme="int4-kivi", bits=4, residual=4)), KVCacheBackend
    )


# ---------------------------------------------------------------------------
# End-to-end: dispatch wired into a real forward pass
# ---------------------------------------------------------------------------


def _try_load_mistral():
    try:
        from transformers import AutoModelForCausalLM
    except Exception as e:  # pragma: no cover
        pytest.skip(f"transformers not importable: {e}")
    try:
        return AutoModelForCausalLM.from_pretrained(TINY_MISTRAL, dtype=torch.float16)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"cannot load {TINY_MISTRAL}: {e}")


def test_fp16_dispatch_is_bit_identical_in_forward():
    model = _try_load_mistral()
    model.eval()
    tokens = torch.randint(0, 100, (1, 12))
    with torch.no_grad():
        out_vanilla = model(tokens, past_key_values=DynamicCache(), use_cache=True)
        out_disp = model(
            tokens, past_key_values=build_cache(CacheSpec(scheme="fp16")), use_cache=True
        )
    assert torch.equal(out_vanilla.logits, out_disp.logits)


def test_int4_kivi_dispatch_runs_and_changes_logits():
    model = _try_load_mistral()
    model.eval()
    tokens = torch.randint(0, 100, (1, 12))
    spec = CacheSpec(scheme="int4-kivi", bits=4, group_size=4, residual=2)
    with torch.no_grad():
        out_vanilla = model(tokens, past_key_values=DynamicCache(), use_cache=True)
        out_kivi = model(tokens, past_key_values=build_cache(spec), use_cache=True)
    assert out_kivi.logits.shape == out_vanilla.logits.shape
    assert not torch.equal(out_kivi.logits, out_vanilla.logits)


# ---------------------------------------------------------------------------
# build_hf_quantized — unknown backend + optional-dep happy paths
# ---------------------------------------------------------------------------


def test_build_hf_quantized_unknown_backend_raises_value_error():
    from greekkv.quant.adapters.hf_quantized import build_hf_quantized  # noqa: PLC0415

    spec = MagicMock(residual=2, bits=8, group_size=64)
    with pytest.raises(ValueError, match="unknown HF QuantizedCache backend"):
        build_hf_quantized("unknown_backend", MagicMock(), spec)


def test_build_hf_quantized_quanto_happy_path():
    from greekkv.quant.adapters.hf_quantized import build_hf_quantized  # noqa: PLC0415

    mock_qcache = MagicMock()
    spec = MagicMock(residual=4, bits=8, group_size=64)

    with (
        patch.dict(sys.modules, {"optimum": MagicMock(), "optimum.quanto": MagicMock()}),
        patch("transformers.cache_utils.QuantizedCache", mock_qcache),
    ):
        build_hf_quantized("quanto", MagicMock(), spec)

    mock_qcache.assert_called_once()
    assert mock_qcache.call_args[1]["backend"] == "quanto"


def test_build_hf_quantized_hqq_zero_residual_maps_to_none():
    from greekkv.quant.adapters.hf_quantized import build_hf_quantized  # noqa: PLC0415

    mock_qcache = MagicMock()
    spec = MagicMock(residual=0, bits=4, group_size=32)

    with (
        patch.dict(sys.modules, {"hqq": MagicMock()}),
        patch("transformers.cache_utils.QuantizedCache", mock_qcache),
    ):
        build_hf_quantized("hqq", MagicMock(), spec)

    assert mock_qcache.call_args[1]["backend"] == "HQQ"
    assert mock_qcache.call_args[1]["residual_length"] is None


def test_build_cache_defence_in_depth_raises_on_bypassed_scheme():
    # CacheSpec.__post_init__ blocks invalid schemes, but build_cache has an
    # explicit fallback guard. Test it by passing a mock spec directly.
    from greekkv.quant.adapters.base import build_cache  # noqa: PLC0415

    spec = MagicMock()
    spec.scheme = "__no_such_scheme__"
    with pytest.raises(ValueError, match="unknown cache scheme"):
        build_cache(spec)


def test_vllm_backend_raises_not_implemented_when_vllm_importable():
    # Simulate vllm being installed so the ImportError branch is not taken and
    # we reach the NotImplementedError scaffold (line 124).
    from greekkv.systems.throughput_backends import VLLMBackend  # noqa: PLC0415

    with patch.dict(sys.modules, {"vllm": MagicMock()}), pytest.raises(NotImplementedError):
        VLLMBackend(model="some/model")
