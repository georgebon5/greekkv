# GreekKV v0.1.7 — Release Notes

**Released:** 2026-12-04

## Summary

Coverage push: 88% → 91%. Fifty new targeted tests across T62–T67 bring
the Python suite to **436 tests** (1 skipped for CUDA hardware). No new
measurements, no behaviour changes.

## Test counts

| Suite      | v0.1.6 | v0.1.7 |
|------------|-------:|-------:|
| Python     |    375 | **436** |
| TypeScript |    140 |    140 |

## Modules now at 100% branch coverage

`eval/fidelity.py`, `eval/multiple_choice.py`, `hf_config_loader.py`,
`memory/capacity.py`, `memory/kv.py`, `quant/kivi_cache.py`,
`quant/primitives.py`, `recommend.py`, `systems/throughput_backends.py`,
`tokenization/fertility.py`, `utils/config.py`, `utils/results.py`

## Task breakdown

### T62 — perplexity helpers + seeding (21 new tests)
- 18 tests for `spec_hash` and `chunks_from_ids` in `greekkv.eval.perplexity`
- 3 tests for numpy/torch determinism in `utils/seeding.py`

### T63 — asymmetric quant paths (8 new tests)
- `_fake_quant_per_channel` and `_fake_quant_per_token` with `symmetric=False`
- `quant/kivi_cache.py` reaches 100%

### T64 — loader coverage 87% → 96% (9 new tests)
- CUDA/MPS `resolve_device("auto")` via monkeypatch
- `_build_from_pretrained_kwargs` kwarg paths
- `_ensure_num_parameters` pass-through and missing-vocab error

### T65 — gap coverage across 8 files (29 new tests)
- `ScoreResult(n_tokens=0).nll_mean` returns NaN
- git-sha returns `"unknown"` on FileNotFoundError and CalledProcessError
- model-registry `None` skip; `not_enough_vram` rejection path
- `weights_bytes` zero-bits guard; `QuantizedTensor.bits`; `unpack_int4` dtype guard
- `_format_cost(inf)` → `"∞"`; `--max-decode-ms` summary line; no-feasible-config message

### T66 — single-line gap closures (8 new tests)
- `_score_against_cache(return_logits=True)` returns `(ScoreResult, Tensor)`
- `_tokenize_pair` zero-token-context error
- `Measurement.has_any()` True/False
- `MockBackend` missing-JSONL `FileNotFoundError`; `.tag()` → `"estimated"`
- `VLLMBackend` import guard on missing vllm

### T67 — `__init__` fallback + corpora helper (4 new tests)
- `greekkv.__version__` falls back to `"unknown"` via `importlib.reload`
- `_column` happy path and `KeyError` path in `tokenization/corpora.py`

## Upgrade

```bash
pip install --upgrade greekkv==0.1.7
```

No API or config changes; this release is test-only.
