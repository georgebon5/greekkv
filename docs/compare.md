# Compare tab — side-by-side models

The Planner tab answers *"for this model, how much capacity do I get?"*. The Compare tab answers *"with the same GPU budget, which model ranks best?"*. The two share the capacity math — the Compare tab is a thin layout wrapper, not a separate calculator.

## Where to find it

- Deployed: [`georgebon5.github.io/greekkv/`](https://georgebon5.github.io/greekkv/) → **Compare** tab
- Local: `cd planner && npm ci && npm run build && npm run preview`

## What it shows

1. **Model picker (fieldset of checkboxes).** Pick 2 or more models from the committed registry. Default is the three 7–8B Greek-relevant models (Qwen2.5-7B, Krikri-8B, Meltemi-7B).
2. **The same GPU / VRAM / context / overhead / utilisation knobs** as the Planner tab — so a reader can switch tabs and the numbers match for the single-model slice.
3. **Savings strip.** When a GPU is picked, a one-line summary per model: *"X% cheaper (fp16 $A/user/mo → int8-kivi $B/user/mo)"*. The "X%" lands between 45% and 48% for every model on every GPU in the registry — the saving is not GPU-specific, it falls out of the KV cache being half the size at the same perplexity.
4. **Side-by-side table.** Row = cache scheme (canonical order). Columns = models (user-specified order). When a GPU is picked each model column widens to show `users` + `$/user/mo` together.

## The one reading the Compare view exists for

Open the Compare tab on `AWS g6.xlarge` at `n_ctx = 1024`, pick Qwen2.5-7B, Krikri-8B, and Meltemi-7B. The `fp16` row of the table is the clearest way to see the tokenizer tax in a concrete number:

- Krikri-8B and Meltemi-7B serve roughly the same user count at fp16 — their tokenizers are both Greek-aware and their architectures are close.
- Qwen2.5-7B does not get a direct Greek-text comparison on this grid because its tokenizer fertility is 4.38× English rate; the capacity number alone does not capture that extra tax. *This is the main reason Qwen falls out of a Greek deployment conversation even before quantization.*

The int8-kivi row then shows that the saving is proportional across models — picking int8-kivi is a *tokenizer-independent* win.

## Honesty notes

- The model registry is **static**. Entries live in `src/greekkv/cli/capacity_cli.py` and `planner/src/models.ts` and are checked against each other in the test suite. Numbers of parameters are the published counts from the respective model cards; cross-checking against `transformers.AutoConfig` is a one-liner in a fresh Python session if you want to verify.
- **No quality columns** on this view. PPL and decode-latency are only measured for Qwen2.5-0.5B (T17 / T23); showing them next to Krikri-8B rows would be misleading. The Planner tab already carries them with the `measured`/`estimated` tag when you pick Qwen2.5-0.5B.
- **Cost math is identical** to the Planner tab's — same TS code path, parity-tested against the Python reference (`planner/src/economics.test.ts`, 7 hard fixtures).

## Related

- [`docs/capacity.md`](capacity.md) — formula + scheme bytes
- [`docs/pricing.md`](pricing.md) — GPU price registry + cost arithmetic
- [`docs/dashboard.md`](dashboard.md) — the third tab, for plotting raw JSONL
