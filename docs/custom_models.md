# Loading custom models (T47)

The two CLIs ship with a 4-model hand-reviewed registry: Qwen2.5-0.5B, Qwen2.5-7B, Krikri-8B, Meltemi-7B. For anything else — Mistral, Llama 3, Gemma, a fine-tune of your own — pass `--model-config` with a path, URL, or HF repo id pointing at a standard HuggingFace `config.json`.

## How it works

`load_hf_config(source)` resolves the source three ways:

- `./path/to/config.json` — local file.
- `https://...` — fetched via stdlib `urllib` with a 10 s timeout.
- `meta-llama/Meta-Llama-3-8B` — rewritten to `https://huggingface.co/<repo>/resolve/main/config.json`.

Required fields: `num_hidden_layers`, `num_attention_heads`, `hidden_size`. Everything else is optional; missing `num_key_value_heads` falls back to `num_attention_heads` (pre-GQA models). Missing `num_parameters` is filled by the same estimator the hand-reviewed registry uses when its count is unavailable.

## `greekkv-capacity` — single model

```bash
greekkv-capacity \
    --model "Mistral-7B-v0.1" \
    --model-config mistralai/Mistral-7B-v0.1 \
    --gpu lambda.a100_40 --n-ctx 1024 --estimate
```

The `--model` string becomes the row label in the output; the arithmetic comes from the config.

## `greekkv-recommend` — multiple custom models

Repeat `--model-config LABEL PATH_OR_URL` to add each custom entry to the search space. When set, the hand-reviewed registry is **not** mixed in — the reader asking "how does my model rank?" wants an answer about their model, not a mixed ranking.

```bash
greekkv-recommend --users 500 --n-ctx 1024 \
    --model-config "Mistral-7B" ./mistral/config.json \
    --model-config "Phi-3-mini" microsoft/Phi-3-mini-4k-instruct \
    --gpus lambda.a100_40 runpod.a100_80
```

## Honesty notes

- **Quality columns stay unmeasured.** The CLI only knows hardware arithmetic for a custom config — it has no measurements of PPL or decode latency for a model nobody ran through T17 / T23. `--measured` and `--all` happily accept custom configs; the PPL / ms columns just print `—`.
- **No `num_parameters` sanity check beyond the estimator.** If your model has a weird tied / untied embedding configuration, the estimate may drift from the real count by a few percent. For hand-reviewed accuracy, add the model to `_KNOWN_MODELS` in `src/greekkv/cli/capacity_cli.py`.
- **URL fetching is optional.** The default 10 s timeout keeps the CLI responsive on flaky networks, but it does mean a very slow HF mirror will fall back to a `HFConfigError` rather than silently hang.
