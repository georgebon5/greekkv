# GreekKV v0.1.3 — tokenizer playground + preset buttons

> **TL;DR.** The planner grows to **5 tabs** with a new **Tokenizer playground** that makes the 4.38× tokenizer-tax finding readable in 3 seconds — pick a Greek sample, see how many tokens Krikri / Meltemi / Qwen / SmolLM spend on it side by side. The Recommend tab grows **5 preset buttons** (Startup / Production / Cost-first / Quality-first / Greek-only) that fill out requirements with one click.

## What's new vs v0.1.2

### Tokenizer tab

The one tab in the planner that isn't about GPU budgets. The committed `planner/public/tokenizer_samples.json` carries 12 curated samples × 4 tokenizers = 48 token counts; the tab reads the JSON and renders:

- A sample picker (7 Greek + 5 English texts spanning news / everyday / idiom / technical / literary / Wikipedia / numbers).
- A per-sample table with **tokens**, **tokens/word**, and **vs cheapest** columns. The cheapest row gets a green highlight.
- An aggregate panel with the EL/EN fertility ratio per tokenizer.

Aggregate reading (committed numbers):

| Tokenizer | EL tok/word | EN tok/word | EL / EN |
|---|---:|---:|---:|
| Krikri | 1.35 | 1.29 | **1.05×** |
| Meltemi | 1.25 | 1.27 | **0.99×** (Meltemi *better* in Greek than English!) |
| Qwen2.5 | 5.10 | 1.35 | **3.77×** 🔴 |
| SmolLM2 | 5.02 | 1.37 | **3.67×** 🔴 |

Regenerable with `python scripts/build_tokenizer_samples.py` — the script reads cached HF tokenizers and writes the JSON. The static site never downloads a real tokenizer.

### Recommend preset buttons

Five one-click profiles above the requirements form:

- **Startup** — 100 users, 1024 ctx, no quality floor.
- **Production** — 500 users, PPL ≤ 6, decode ≤ 20 ms (rejects int4-fakequant trap + eviction-sink floor).
- **Cost-first** — only aggressive schemes, higher utilisation.
- **Quality-first** — only fp16 and int8 variants, tighter decode floor.
- **Greek-only** — narrows candidates to Krikri + Meltemi (skips Qwen's tokenizer tax).

Active preset gets an emerald highlight; touching any control clears it so the badge never lies.

### `.claude/settings.json`

A 40-pattern permission allowlist for the project's regular workflow. The target is ~70% fewer "Yes/No" prompts in future Claude Code sessions. No destructive patterns, no arbitrary-code-execution wildcards; everything narrow enough to review in one page.

## Measured numbers (unchanged from v0.1.0)

Same cache-scheme findings as every prior release — this release adds tooling, not measurements. If you have not read `docs/report.pdf` yet, that's where the headline numbers (int8-kivi 1.88× users @ identical PPL, int4-fakequant 23× decode trap, 4.38× tokenizer tax) are laid out with CIs.

## Test count

- Python: **337 passed**, 1 skipped (unchanged — this release is TS + data only).
- TypeScript: **127 passed** (+22 since v0.1.2: 13 tokenizer + 9 presets).
- C++ (minillm-cpp, unchanged): 132/132.

## How to install

```bash
pip install greekkv==0.1.3
# or from the wheel attached to this release
pip install greekkv-0.1.3-py3-none-any.whl
```

And to try the headline numbers in one place:

```bash
# Prescriptive
greekkv-recommend --users 500 --n-ctx 1024 --max-ppl 6 --max-decode-ms 20

# Or open the live planner
open https://georgebon5.github.io/greekkv/
```

## What's next

Still on the roadmap: M4 Kaggle T4 re-run (Krikri / Meltemi quality rows + Triton kernel timings). Everything else is incremental polish on top of a now-5-tab planner.
