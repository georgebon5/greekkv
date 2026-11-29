# Sharing and exporting results

The planner and compare tabs expose two small affordances that turn the tool from a playground into a collaboration layer:

1. **Copy share link** — serialises the current controls into the URL hash so you can paste the browser bar anywhere (Slack, email, Twitter, issue comments) and the recipient lands on exactly the same table.
2. **Export CSV / JSON** — downloads the current table so researchers can paste it into a paper, a notebook, or a spreadsheet without hand-typing.

Both affordances live in a slim toolbar rendered above each view.

## URL hash format

The format is deliberately a plain `key=value&key=value` string (not base64), so a human can read, edit, and curl it without a decoder. Example:

```
https://georgebon5.github.io/greekkv/#tab=planner&model=Qwen%2FQwen2.5-0.5B&vram=16&gpuc=1&nctx=1024&overhead=650&gpu=aws.g6.xlarge&util=0.7
```

| key | meaning | which tab | notes |
|---|---|---|---|
| `tab` | `planner` / `compare` / `dashboard` | all | unknown value → `planner` |
| `model` | HF model id (URL-encoded) | planner | single model |
| `models` | comma-separated model ids | compare | two or more |
| `vram` | VRAM per GPU in GiB | planner + compare | ignored when `gpu` is set |
| `gpuc` | number of GPUs in the budget | planner + compare | positive integer |
| `nctx` | context length in tokens | planner + compare | one of the standard choices |
| `overhead` | runtime overhead in MiB | planner + compare | default 650 |
| `gpu` | GPU id from the price registry | planner + compare | locks `vram` to the entry |
| `util` | utilisation 0..1 | planner + compare | ignored when no `gpu` |

A malformed field is dropped, not thrown. If someone pastes `nctx=NaN`, the planner falls back to its default — the alternative (a crashed link) is worse than a slightly stale one.

**Forward compatibility.** Unknown keys are ignored. Adding a new field in a future release does not break old links.

## Clipboard

The *Copy share link* button uses the standard Clipboard API, which requires a secure context. On `https://georgebon5.github.io/greekkv/` it just works. On a local `http://localhost:5173` dev server it may fall back to a `window.prompt("Copy this link:", url)` that the user hand-dismisses.

The button flips to `✓ Copied` for 1.8 seconds on success so you know it fired.

## Exports

### CSV

One row per `(scheme, ...)` tuple. Columns match the UI table order. Numbers are written as numbers (no `$`, no `×`) so spreadsheet software aggregates them correctly. Missing cells are empty strings, never `N/A` — easier to filter in Pandas (`df.dropna()`).

Planner CSV columns:

```
model, scheme, n_ctx, max_concurrent_users, kv_bytes_per_user,
weight_bytes, measured_perplexity, measured_decode_ms_per_token,
gpu_id, utilisation, usd_per_user_per_month, source
```

Compare CSV columns:

```
scheme, model, n_ctx, max_concurrent_users, kv_bytes_per_user,
weight_bytes, gpu_id, utilisation, usd_per_user_per_month
```

### JSON

Same payload, structured. Easier for programmatic ingestion; one nested object per row, top-level metadata (vram, overhead, gpu) carried once.

### Filenames

Downloaded files have deterministic, URL-safe stems so you can save many without overwriting:

- `greekkv-planner-qwen_qwen2.5-0.5b-nctx1024-aws.g6.xlarge.csv`
- `greekkv-compare-3models-nctx1024-aws.g6.xlarge.json`

## What's *not* shared via the URL

- **Dataset payload.** `data.json` is fetched from the deploy on every page load. Share links do not embed it.
- **Dashboard tab state.** The Dashboard tab reads only the committed JSONL — there is nothing to share, and no controls to serialise.
- **Clipboard history or session cookies.** The planner stores *nothing* locally beyond what React's in-memory state holds; refreshing the page drops everything except what the URL hash preserved.

## Honesty note

The hash is a snapshot of your *inputs*, not of the *numbers the planner shows*. If `data.json` is regenerated (new T17 / T23 measurements committed), the numbers at your share link will change accordingly. That is the intended behaviour: you're sharing a *question configuration*, not frozen results. If you need frozen numbers, export CSV or JSON — those files embed the computed values at download time.
