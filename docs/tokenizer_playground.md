# Tokenizer playground (T42)

The one tab in the planner that is not about GPU budgets. Pick a committed Greek or English sample, see how many tokens each tokenizer spends on the same text. The headline the whole GreekKV project leans on — *Qwen2.5's tokenizer spends ~4× more tokens per Greek word than Krikri's or Meltemi's* — reads here as a row-by-row ratio you can scroll past with your eyes.

## Why static samples (not live)

Real tokenizer files are big. Krikri's weighs about 30 MB on disk, Qwen2.5's about 10 MB. Loading four of them in the browser on every page open — plus WASM runtime, plus the UI wrapping — would push the planner from its current ~60 KB gzip to several tens of megabytes. For a tool whose point is quick capacity reads, that's unacceptable.

The static alternative: run the real tokenizers **once** on the author's laptop (where they are already cached from T06), write a tiny JSON snapshot, commit it. The tab reads the snapshot at page load. This gives up the ability to tokenise arbitrary text and trades it for a fast, deterministic, copy-pastable set of numbers.

If you want arbitrary-text tokenisation, run the script yourself:

```bash
python scripts/build_tokenizer_samples.py
```

Edit the `SAMPLES` list in that file to add your own text, re-run, and `make deploy-pages` picks it up.

## What's committed

- **4 tokenizers**: Krikri-8B, Meltemi-7B, Qwen2.5-7B-Instruct, SmolLM2-1.7B-Instruct. The first two are Greek-aware; the latter two are English-centric.
- **12 samples**: 7 Greek + 5 English. Each Greek sample has an English counterpart on the same register (news, everyday speech, technical, Wikipedia-style, numbers + names). Greek adds idiom and literary passages that have no clean English equivalent.
- `planner/public/tokenizer_samples.json` carries the full JSON (12 samples × 4 tokenizers = 48 token counts).

## The numbers you will see

Aggregate across every committed sample:

| Tokenizer | EL tok/word | EN tok/word | **EL / EN** |
|---|---:|---:|---:|
| Krikri | 1.35 | 1.29 | **1.05×** |
| Meltemi | 1.25 | 1.27 | **0.99×** |
| Qwen2.5 | 5.10 | 1.35 | **3.77×** |
| SmolLM2 | 5.02 | 1.37 | **3.67×** |

Read: **Meltemi actually tokenises Greek more efficiently than English** on this sample set (`EL/EN < 1`). Qwen and SmolLM2 pay a **3.7×** tax. This is **before** any quantisation enters the picture; a Greek deployment that picks its tokenizer badly has already lost 70% of its KV-cache budget to byte-level BPE fallbacks.

## How to read the per-sample view

For each picked sample the table has four columns:

- **Tokens** — how many tokens this tokenizer spends on the raw text.
- **Tokens / word** — fertility. The number your fine-grained reader cares about.
- **vs cheapest** — ratio against the cheapest tokenizer *on this specific text*. Highlights which tokenizer is paying the tax.

The cheapest row for each sample is highlighted with a pale green background. The Greek news and literary samples typically crown Krikri or Meltemi; the English samples typically tie across all four.

## Honesty notes

- **The samples are curated.** 12 is not a statistical sample; the fertility numbers from T06 ran on 500 sentences per language from FLORES-200 and should be your reference for anything research-grade. The playground samples span registers to make the ratio *visible*, not to claim coverage.
- **Ratios are conservative here.** T06 reported 4.38× for Qwen and 1.21× for Krikri on FLORES; this playground reports 3.77× and 1.05×. The direction is identical; the magnitude shifts with the text genre.
- **BOS/EOS tokens excluded.** `add_special_tokens=False` on every tokenise call so the comparison stays about the content, not about chat-template overhead.
- **Python ≠ byte-level fidelity.** `len(tok.encode(...))` is what the real serving loop will push through the KV cache. Numbers are directly comparable to the T08 `kv_cost` table.

## Related

- [`docs/fertility.md`](fertility.md) — T06 full statistical sweep (500 sentences, bootstrap CIs)
- [`docs/kv_cost.md`](kv_cost.md) — T08 KV-byte cost per Greek document
- `scripts/build_tokenizer_samples.py` — the script that produces the committed JSON
