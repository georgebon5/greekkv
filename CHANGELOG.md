# Changelog

All notable changes to GreekKV live here. Format follows
[Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/) and the
project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Each entry carries a GitHub issue reference (`#NN`) so the full code +
discussion path stays one click away.

## [Unreleased]

Tracking M4 Kaggle T4 re-run (Krikri / Meltemi quality cells),
`triton_fused` kernel timings, and the follow-ups listed in
[`README.md`](README.md) **Roadmap after v0.1.4**.

## [0.1.9] — 2026-12-09

### Added
- **`greekkv.stats.bootstrap`** (T69): non-parametric bootstrap CI module.
  - `bootstrap_ci(values, statistic)` — generic percentile CI for any
    scalar statistic.
  - `ppl_ci(nll_tokens)` — 95% CI for perplexity using a vectorised
    NumPy path (1–2 ms for 6k tokens, 1000 resamples) with pure-Python
    fallback.
  - `mean_ci(values)` — CI for the arithmetic mean (e.g. per-chunk
    top-1 agreement).
  - All functions return a frozen `BootstrapCI` dataclass with
    `half_width` property and `__str__` with the CI level labelled.
  - 17 tests pinning correctness, seed stability, edge cases, and
    statistical validity.
- **`run_perplexity_cell`** now computes and stores bootstrap CI bounds
  (`ppl_ci_lower`, `ppl_ci_upper`, `top1_ci_lower`, `top1_ci_upper`)
  in every JSONL row. Existing committed rows are unaffected; future
  measurements will carry CI automatically.
- **`Measurement`** loads CI fields when present; `ppl_str()` and
  `top1_str()` return formatted strings with CI range.
- **`greekkv-capacity`** CLI renders perplexity as `3.89 [3.75, 4.03]`
  when CI bounds are available in the measurement JSONL.

## [0.1.8] — 2026-12-07

### Added
- **Coverage ceiling reached: 96%** (T68): 18 new targeted tests across
  six test files, bringing total Python test count to **454**. Coverage
  ceiling is now hardware-locked — remaining 72 misses require CUDA /
  Triton / bitsandbytes or mock-unsafe ImportError fallbacks.
  **34 source files are now at 100% branch coverage**.
- Mock-based hub loading tests for `tokenization/corpora.py`
  (`_load_flores_from_hub`, misalignment RuntimeError, `_load_el_wikipedia_from_hub`
  early-exit `break`) — no network required.
- `hf_quantized.py` happy-path tests via `sys.modules` patching: `quanto`
  and `hqq` happy paths (lines 41, 47, 51–54), `residual=0 → None` mapping,
  unknown-backend ValueError.
- `eval/perplexity.py` end-to-end tests using tiny-random-MistralForCausalLM:
  `collect_fp16_logits`, `_score_chunks` (with/without fidelity), and
  `run_perplexity_cell` (JSONL write, fidelity averaging, empty-chunks error).
- `if __name__ == "__main__"` guards for both CLIs via `runpy.run_path`.
- `build_cache` defence-in-depth ValueError via mock spec bypass.
- `VLLMBackend` `NotImplementedError` path when vllm is mock-importable.
- CUDA `manual_seed_all` branch in `utils/seeding.py` via `monkeypatch`.

## [0.1.7] — 2026-12-04

### Added
- **Coverage push 88% → 91%** (T62–T67): 50 new targeted tests across
  six sessions, bringing total Python test count to **436** (1 skipped
  for CUDA hardware). Modules now at 100%: `eval/fidelity.py`,
  `eval/multiple_choice.py`, `hf_config_loader.py`, `memory/capacity.py`,
  `memory/kv.py`, `quant/kivi_cache.py`, `quant/primitives.py`,
  `recommend.py`, `systems/throughput_backends.py`,
  `tokenization/fertility.py`, `utils/config.py`, `utils/results.py`.
- **T62** — 18 tests for `spec_hash` / `chunks_from_ids` in
  `greekkv.eval.perplexity`; 3 tests for numpy / torch determinism in
  `utils/seeding.py`.
- **T63** — 8 asymmetric-quantization tests (symmetric=False) for
  `_fake_quant_per_channel` and `_fake_quant_per_token`; `kivi_cache.py`
  reaches 100%.
- **T64** — 9 loader tests: CUDA/MPS `resolve_device("auto")` via
  monkeypatch, `_build_from_pretrained_kwargs` kwarg paths,
  `_ensure_num_parameters` pass-through and missing-vocab error;
  `loader.py` goes 87% → 96%.
- **T65** — 29 gap-closing tests across 8 files:
  `ScoreResult(n_tokens=0).nll_mean` returns NaN; git-sha unknown on
  FileNotFoundError / CalledProcessError; model-registry `None` skip;
  `not_enough_vram` rejection; `weights_bytes` zero-bits guard;
  `QuantizedTensor.bits` property; `unpack_int4` dtype guard;
  `_format_cost(inf)`; `--max-decode-ms` summary line;
  no-feasible-config message.
- **T66** — 8 single-line gap closures: `_score_against_cache` with
  `return_logits=True`; `_tokenize_pair` zero-token-context error;
  `Measurement.has_any()` True/False; `MockBackend` missing-JSONL and
  `.tag()` path; `VLLMBackend` import guard.
- **T67** — 4 tests: `greekkv.__init__` version-fallback to `"unknown"`
  via `importlib.reload`; `_column` happy path and KeyError path in
  `tokenization/corpora.py`.

## [0.1.6] — 2026-12-03

### Added
- **5 mocked tests for `hf_config_loader`** (T58): URL and HF repo-id
  load paths are now integration-tested without network calls via
  `unittest.mock.patch("urllib.request.urlopen")`. Covers 200/non-200
  responses, `URLError`, and repo-id → URL resolution.

### Changed
- **`make check` runs vitest** (T59): a new `planner-check` target wires
  `cd planner && npm test` into the `check` gate; skips gracefully when
  npm is absent. The 140 TypeScript tests are now part of every local
  CI run.
- **`docs/recommend.md`** (T60): documents the breakpoint analyzer
  section — step plot, breakpoint table, and design rationale.
- **`make release` importability guard** (T61): the release target now
  errors early with a clear message when `greekkv` is not importable
  (e.g. venv not activated), rather than producing a confusing traceback.
- **`docs/capacity.md`**: adds `--model-config` CLI examples to the
  Known models section, removes stale `as of 2026-11` timestamp, and
  corrects test count to 43.
- **`docs/DECISIONS.md`**: CI matrix reference updated to include 3.12.

## [0.1.5] — 2026-12-03

### Added
- **`--version` flag** on both `greekkv-capacity` and `greekkv-recommend`.
  Running either CLI with `--version` now prints `greekkv-X Y.Z` and exits
  cleanly. `greekkv.__version__` is populated from package metadata via
  `importlib.metadata` with `"unknown"` fallback when the package is not
  installed.
- **`greekkv-recommend` CLI tests** (14 cases): argument parsing,
  table rendering, `--json` output, `--top`, `--show-rejected`, scheme
  filter, GPU warning, and unknown-scheme error path.
- **`--model-config` CLI integration tests** for both CLIs (4 cases each):
  runs with a tmp `config.json`, registry isolation (custom-only, no
  built-in bleed), multiple `--model-config` entries, and missing-file
  error path.

### Changed
- **CI Python matrix** extended from `["3.10", "3.11"]` to
  `["3.10", "3.11", "3.12"]`. The project already runs clean on 3.13
  locally; 3.12 closes the gap in formal CI coverage.
- **PyPI classifiers** now list Python 3.12 and 3.13 alongside 3.10/3.11.
- **`test_console_script_entry_point_runs`** skips gracefully (instead of
  failing) when greekkv is not installed in `sys.executable`.
- **README** synced: v0.1.4 status, M6 ✅, 5 tabs, Python 3.10–3.13,
  test count, roadmap updated to reflect completed tasks.

## [0.1.4] — 2026-12-02

### Added
- **Breakpoint analyzer** in the Recommend tab. Pick one of four
  axes (context length, min users, max PPL, max decode ms); the
  component sweeps it across a default range, recomputes the top
  recommendation per point, and renders a step plot plus a table of
  breakpoints — points where the winner changes identity. Reasons are
  classified in upstream order: `feasibility` / `model` / `scheme` /
  `gpu`. 13 vitest cases pin the extraction logic and the sweep
  smoke-paths. See [`docs/breakpoints.md`](docs/breakpoints.md).
- **Custom-model loader** (`--model-config`): both `greekkv-capacity`
  and `greekkv-recommend` accept a local path, URL, or HF repo id
  pointing at a transformer `config.json`. Any HF model — Mistral,
  Llama 3, Gemma, a fine-tune of your own — is now usable without
  editing the hand-reviewed registry. Reuses the existing
  `arch_from_hf` + `estimate_num_parameters` helpers so numbers line
  up with the registry's own estimates. 9 new tests cover local
  loading, missing fields, malformed JSON, and the `num_parameters`
  fill-in heuristic. See
  [`docs/custom_models.md`](docs/custom_models.md).

### Changed
- **CI now runs the TypeScript side too.** A new `planner` job in
  `.github/workflows/ci.yml` installs the planner's node modules,
  runs `tsc --noEmit`, `npm test` (vitest), `npm run build`, and
  uploads `planner/dist/` as a 7-day artefact. Previously only the
  Python side was gated by CI; a PR that broke the planner build
  would have slipped through. Still subject to the account-level
  Actions lock (ADR-0001) — green locally today via `act` and in
  every future unlock.
- `test_console_script_entry_point_runs` now skips gracefully when
  greekkv is not installed in `sys.executable` (system Python outside
  the project venv) instead of failing with a misleading error.

## [0.1.3] — 2026-12-01

### Added
- **Tokenizer playground** tab + committed static dataset. Pick one
  of 12 curated Greek / English samples, see how many tokens each of
  4 tokenizers (Krikri, Meltemi, Qwen2.5, SmolLM2) spends on it. The
  aggregate `EL / EN` column reproduces the headline tokenizer-tax
  finding: Meltemi 0.99×, Krikri 1.05×, Qwen2.5 3.77×, SmolLM2 3.67×.
  13 vitest cases pin the arithmetic and the committed dataset's
  headline invariants. Regenerable via
  `python scripts/build_tokenizer_samples.py`. See
  [`docs/tokenizer_playground.md`](docs/tokenizer_playground.md).
- **Recommend preset buttons**: 5 one-click requirement profiles
  (Startup / Production / Cost-first / Quality-first / Greek-only)
  at the top of the Recommend view. Each preset patches only the
  fields it owns; touching any control clears the active highlight.
  9 vitest cases pin the registry semantics (quality-first drops
  aggressive schemes, cost-first drops safe ones, greek-focus drops
  Qwen, cross-reference integrity).
- **`.claude/settings.json`** with 40 permission-allow patterns for
  the GreekKV workflow (git/gh/make/npm/cmake/npx) — committed so
  future sessions and contributors skip ~70% of permission prompts.

## [0.1.2] — 2026-11-30

### Added
- **Compare tab** in the planner: pick 2+ models, see them side by
  side under the same GPU/n_ctx/utilisation. Multi-model `compareCapacity`
  core + `int8KiviSavings` helper (TS); default selection picks the
  three 7–8B Greek-relevant models (Qwen2.5-7B, Krikri-8B, Meltemi-7B).
  Headline "fp16 → int8-kivi savings per model" strip renders a per-row
  percentage (lands at 45–48% across every GPU in the registry).
  12 vitest cases pin the shape and the arithmetic. See
  [`docs/compare.md`](docs/compare.md).
- **Manual gh-pages deploy** (`make deploy-pages`): side-steps the
  Actions billing lock by building the planner locally, pushing
  `planner/dist/` to a dedicated `gh-pages` branch, and letting
  GitHub Pages serve the branch directly. The deployed URL
  (`georgebon5.github.io/greekkv/`) in the README is now live. See
  ADR-0003 and `scripts/deploy_pages.sh`.
- **Share links + CSV/JSON export**: every control on the Planner
  and Compare tabs writes itself into the URL hash via
  `useHashSync`. A `ShareBar` toolbar renders above each view with
  one "Copy share link" button (clipboard API + prompt fallback)
  and per-view CSV / JSON download buttons. Hash format is a plain
  `key=value&key=value` string — readable, editable, and decoded
  defensively (malformed field → fallback, unknown key → ignored).
  16 vitest cases pin the round-trip and the defensive decoder. See
  [`docs/sharing.md`](docs/sharing.md).
- **Prescriptive planner (Recommend tab + `greekkv-recommend` CLI)**:
  state requirements (min users, n_ctx, optional PPL / decode-ms
  floors), get the whole `(model × scheme × GPU)` grid ranked by
  $/user/month. Hard constraints always apply; soft quality
  constraints apply *only* to cells that have a committed
  measurement, so unmeasured rows (e.g. Krikri-8B) pass the gate
  and carry an `unmeasured` tag for the reader. 15 TS + 12 Python
  parity tests pin the ranking and the rejection taxonomy. See
  [`docs/recommend.md`](docs/recommend.md).

### Headline deltas vs v0.1.1

- The deployed planner URL is live for the first time (previously 404
  because of the Actions billing lock).
- The planner grew from 2 tabs (Planner + Dashboard) to 4 tabs
  (Planner + Compare + Recommend + Dashboard).
- The TypeScript suite grew from 62 to 105 tests (+43). The Python
  suite grew from 325 to 337 (+12).

## [0.1.1] — 2026-11-28

### Added
- **Technical report** (#32): standalone 6-section write-up at
  `docs/report.md` with a committed `docs/report.pdf` (rendered via
  the pure-Python `markdown-pdf` package). `make report-pdf`
  regenerates it; `.github/workflows/release.yml` attaches both files
  when they exist.
- **Outreach drafts** (#34): `docs/outreach/` with a 6-line email
  template (two variants), a LinkedIn long-form post, a Show HN
  draft, a 5-tweet X thread, and a ~1500-word blog post. Explicit
  no-auto-send statement + per-recipient tailoring checklist.
- **Throughput harness** (#27, scaffolded): `greekkv.systems.throughput`
  with `Request` / `BackendResult` / `SweepCell` dataclasses +
  `run_sweep()` using Little's law. Two backends: `MockBackend`
  (driven by committed T23 JSONL, `source="estimated"`) and
  `VLLMBackend` (scaffolded, raises on CPU, `source="measured"` when
  wired up on T4). CLI at `experiments/throughput_sweep.py`; 13 unit
  tests; 12-row mock dataset at
  `results/throughput/qwen2_5_0_5b_mock.jsonl`.
- **Cost estimation layer**: `greekkv.economics` with a static
  10-entry GPU price registry (AWS g5/g6/p4d/p5, Lambda A10/A100/H100,
  Runpod 4090/A100), `monthly_cost_usd`, and `cost_per_user`
  helpers. `greekkv-capacity --gpu <id>` grows a `$/user/mo` column
  and prints the as-of date alongside the row. 14 Python + 17
  TypeScript tests, including 7 hard-coded TS↔Python parity
  fixtures so the planner UI cannot drift from the CLI. See
  [`docs/pricing.md`](docs/pricing.md).
- **Planner UI**: GPU dropdown + utilisation knob + $/user/mo
  column. Picking a GPU locks the VRAM slider to the entry's
  `vram_gib` so cost and capacity read from the same number.

### Headline deltas (Qwen2.5-0.5B, n_ctx = 1024, util = 0.70)

| GPU | fp16 $/user/mo | int8-kivi $/user/mo | Δ |
|---|---:|---:|---:|
| AWS g6.xlarge (L4) | $0.212 | $0.113 | **−47%** |
| Runpod RTX 4090 | $0.116 | $0.062 | **−47%** |
| Lambda H100 80 GiB | $0.188 | $0.100 | **−47%** |

## [0.1.0] — 2026-11-28

First tagged release. Measures what KV-cache quantization costs in
Greek-language quality and gains in serving capacity on
`Qwen/Qwen2.5-0.5B`, with a static planner + dashboard, a Python +
TypeScript capacity model, a hand-written INT8 + NEON KV-cache
reference in `minillm.cpp`, and a reproducibility contract that `make
verify-reproduce` enforces mechanically.

### Added

- **M1 — Greek tokenization & KV cost** (#5 – #8)
  - Parallel corpus loader, tokenizer-fertility sweep across Krikri /
    Meltemi / Qwen, KV-byte calculator, Greek-vs-English figure.
- **M2 — Quantization library** (#9 – #14)
  - Scalar primitives (symmetric per-row INT8 / INT4), fake-quant
    cache, KIVI-style cache with residual window, eviction baseline,
    HF + vLLM-FP8 cache adapters.
- **M3 — Evaluation** (#15 – #20)
  - Model loader with VRAM guard, context-then-continuation scorer,
    perplexity sweep on Greek Wikipedia, Greek multiple-choice
    benchmark runner (arc_el / hellaswag_el / mmlu_el), needle-in-a-
    haystack retrieval, fidelity metrics (top-1 / top-5 / KL) vs FP16.
- **M4 — Systems** (#21 – #26)
  - Resumable sweep runner (`scripts/run_sweep.py`), statistical
    report generator (`scripts/build_report.py` → `docs/RESULTS.md`),
    memory + latency profiler, fused dequant-attention Triton kernel,
    kernel benchmark (fp16 baseline vs unfused PyTorch vs Triton
    fused), **cross-contribution** INT8 KV-cache + NEON dequant path
    in `minillm.cpp` (see
    [`github.com/georgebon5/minillm-cpp`](https://github.com/georgebon5/minillm-cpp#int8-kv-cache-opt-in-utility)).
- **M5 — Product** (#28 – #30)
  - `greekkv-capacity` CLI with `--measured | --estimate | --all`
    modes and JSON output; static Vite + React + TypeScript planner
    app with live controls, memory-breakdown stacked bar, and three
    dashboard charts (perplexity × n_ctx, decode latency × n_ctx,
    fidelity top-1 vs KL scatter); 25 TypeScript parity tests pin the
    TS capacity port byte-for-byte to the Python reference.
- **M6 — Packaging** (#31, #33)
  - README headline + measured-vs-estimated section + limitations +
    roadmap; `make verify-reproduce` honours `SOURCE_DATE_EPOCH` and
    diffs two consecutive runs; this CHANGELOG.

### Measured — headline numbers at `Qwen/Qwen2.5-0.5B`, 16 GiB VRAM, n_ctx = 1024

- `fp16`: PPL **4.15**, top-1 agree 1.00, decode **15.4 ms/tok**, 1,232 users.
- `int8-kivi`: PPL **5.16**, top-1 agree 0.80 (0.77, 0.83), decode **5.3 ms/tok**, **2,314 users (1.88× vs FP16)**.
- `int4-fakequant`: PPL 22.2, top-1 agree 0.22 (0.19, 0.25), decode **139.6 ms/tok** (⚠ 23× hit — see `docs/systems_profile.md`), 4,640 users.
- `eviction-sink` is a floor, not a competitor: 35,061 users at PPL = 12,323.

### Known limitations in v0.1.0

- One measured model (`Qwen/Qwen2.5-0.5B`). Krikri-8B and Meltemi-7B
  configs are usable in the planner UI with `estimated` tags; quality
  columns stay blank until the M4 Kaggle T4 re-run commits rows.
- Context grid stops at `n_ctx = 1024`; capacity extrapolates
  closed-form, but quality past that is unknown.
- All measurements on CPU host (Apple Silicon). The T24 Triton kernel
  and T26 NEON path are unit-tested but not timed vs FP16 on a T4 yet.
- Technical report (#32) ships in 0.1.1 — this release attaches
  `docs/RESULTS.md` and `docs/kernel_bench.md` as asset references.

### Determinism

`make verify-reproduce` runs the full report pipeline twice with a
frozen `SOURCE_DATE_EPOCH` and fails if `docs/RESULTS.md` or
`planner/public/data.json` diverge. Verified green in a fresh venv as
of this tag.

[Unreleased]: https://github.com/georgebon5/greekkv/compare/v0.1.9...HEAD
[0.1.9]: https://github.com/georgebon5/greekkv/compare/v0.1.8...v0.1.9
[0.1.8]: https://github.com/georgebon5/greekkv/compare/v0.1.7...v0.1.8
[0.1.7]: https://github.com/georgebon5/greekkv/compare/v0.1.6...v0.1.7
[0.1.6]: https://github.com/georgebon5/greekkv/compare/v0.1.5...v0.1.6
[0.1.5]: https://github.com/georgebon5/greekkv/compare/v0.1.4...v0.1.5
[0.1.4]: https://github.com/georgebon5/greekkv/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/georgebon5/greekkv/releases/tag/v0.1.3
[0.1.2]: https://github.com/georgebon5/greekkv/releases/tag/v0.1.2
[0.1.1]: https://github.com/georgebon5/greekkv/releases/tag/v0.1.1
[0.1.0]: https://github.com/georgebon5/greekkv/releases/tag/v0.1.0
