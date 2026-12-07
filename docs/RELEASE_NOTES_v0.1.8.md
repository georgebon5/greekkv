# GreekKV v0.1.8 — Release Notes

**Released:** 2026-12-07

## Summary

Coverage ceiling reached: **96%** (hardware-locked floor). 18 new targeted
tests (T68) bring the Python suite to **454 tests**. 34 source files are now
at 100% branch coverage. No new measurements, no behaviour changes.

## Test counts

| Suite      | v0.1.7 | v0.1.8 |
|------------|-------:|-------:|
| Python     |    436 | **454** |
| TypeScript |    140 |    140 |

## Coverage summary

| Module | Before | After |
|--------|-------:|------:|
| `eval/perplexity.py` | 38% | **100%** |
| `quant/adapters/hf_quantized.py` | 76% | **100%** |
| `tokenization/corpora.py` | 65% | **100%** |
| `quant/adapters/base.py` | 98% | **100%** |
| `systems/throughput_backends.py` | 98% | **100%** |
| `cli/recommend_cli.py` | 99% | **100%** |
| `cli/capacity_cli.py` | 99% | **100%** |
| `utils/seeding.py` | 70% | 74% (CUDA line now covered) |
| **Overall** | **92%** | **96%** |

## Hardware-locked residual (72 statements, 4 files)

These cannot be covered without real hardware and are excluded from targets:

| File | Miss | Reason |
|------|-----:|--------|
| `systems/attention.py` | 56 | CUDA / Triton kernel paths |
| `systems/profiler.py` | 6 | CUDA sync and memory stats |
| `eval/loader.py` | 4 | `bitsandbytes` int8/int4 load paths |
| `utils/seeding.py` | 6 | ImportError fallbacks (libs already installed) |

## T68 test breakdown

- **corpora.py hub paths** (4 tests): mock `datasets.load_dataset` for
  `_load_flores_from_hub`, misalignment RuntimeError, `_load_el_wikipedia_from_hub`,
  and the early-exit `break` when pool exceeds `n_pool`.
- **hf_quantized.py** (3 tests): `quanto` happy path, `hqq` with `residual=0 → None`,
  unknown-backend `ValueError`.
- **eval/perplexity.py** (7 tests): `collect_fp16_logits` (single/multi-chunk),
  `_score_chunks` (fp16 no fidelity, with fidelity), `run_perplexity_cell`
  (JSONL write, fidelity averaging, empty-chunks RuntimeError).
- **CLIs** (2 tests): `if __name__ == "__main__"` guard for both CLIs via `runpy.run_path`.
- **quant/adapters/base.py** (1 test): `build_cache` defence-in-depth ValueError via mock spec.
- **throughput_backends.py** (1 test): `VLLMBackend` `NotImplementedError` with mock vllm.
- **utils/seeding.py** (1 test): CUDA `manual_seed_all` branch via `monkeypatch`.

## Upgrade

```bash
pip install --upgrade greekkv==0.1.8
```

No API or config changes; this release is test-only.
