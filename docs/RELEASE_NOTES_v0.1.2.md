# GreekKV v0.1.2 — compare, recommend, deploy, share

> **TL;DR.** The planner is now **live**: the deployed URL that was broken for two weeks works again (via a hand-built `gh-pages` branch — ADR-0003). On top of that, three new tabs and tools land in this release: side-by-side model comparison (**Compare**), prescriptive "tell me what to deploy" (**Recommend** + `greekkv-recommend` CLI), and shareable URL hashes + CSV/JSON export on every view.

## What's new vs v0.1.1

### The planner is deployed for the first time

v0.1.0 and v0.1.1 advertised `georgebon5.github.io/greekkv/` in the README, but GitHub Pages refused to build it because the official `actions/deploy-pages@v4` workflow requires Actions, and this account's Actions is locked (ADR-0001). We now side-step the whole workflow:

1. `scripts/deploy_pages.sh` builds the planner locally with `GREEKKV_BASE=/greekkv/`.
2. The output goes through a `git worktree` into a dedicated `gh-pages` branch.
3. GitHub Pages serves the branch directly, no Actions needed.
4. `make deploy-pages` is the whole publish command; `make deploy-pages-dry` previews it.

ADR-0003 covers the context and the alternatives considered.

### Compare tab

Pick 2+ models, see them side by side under the same GPU / n_ctx / utilisation budget. The default selection is the three 7–8B Greek-relevant models (`Qwen2.5-7B`, `Krikri-8B`, `Meltemi-7B`) — this is the view where the **4.38× tokenizer tax** turns into a concrete user-count delta. When a GPU is selected, a headline strip prints the fp16 → int8-kivi $/user/mo saving per model (consistently 45–48%).

### Recommend tab + `greekkv-recommend` CLI

State requirements (min users, context length, optional PPL and decode-ms floors), get the whole `(model × scheme × GPU)` grid ranked by $/user/month. The critical semantic: **soft quality constraints apply only to cells that have a committed measurement**. Unmeasured rows (e.g. Krikri-8B) pass the gate and carry an `unmeasured` tag so the reader knows exactly which rows are predictions and which are measurements.

The tag choice is the whole point: no silent rejection of unmeasured models, no silent acceptance either. Two parity test suites (15 TypeScript + 12 Python) pin the ranking.

Sample CLI run with the committed Qwen-0.5B measurements:

```
$ greekkv-recommend --users 500 --n-ctx 1024 --max-ppl 6 --max-decode-ms 20

Top 5 accepted (sorted by $/user/mo):
#  model              scheme         gpu              users   $/user/mo  gate
1  Qwen/Qwen2.5-7B    eviction-sink  runpod.a100_80   33,901  $0.028     unmeasured
...
5  Qwen/Qwen2.5-0.5B  int8-fakequant runpod.rtx_4090   3,714  $0.060     measurement-backed
```

The first four rows are cheaper on paper but `unmeasured`; row #5 is the first `measurement-backed` pick. In a review you move that one up unless you trust the extrapolation.

### Share links + CSV / JSON export

Every control on Planner, Compare, and Recommend writes itself into the URL hash — paste the browser bar into Slack and the recipient lands on exactly the same table. Export the current table as CSV or JSON in one click. Hash format is plain `key=value&key=value` (readable, editable) with defensive decoding (malformed field → fallback, unknown key → ignored).

Example share URL:

```
https://georgebon5.github.io/greekkv/#tab=compare&models=Qwen%2FQwen2.5-7B,ilsp%2FLlama-Krikri-8B-Instruct&gpu=aws.g6.xlarge&nctx=2048&util=0.7
```

## Measured numbers (unchanged from v0.1.0 — same JSONL)

The cache-scheme findings behind every number in v0.1.2 are still the ones from the v0.1.0 technical report:

- `int8-kivi` serves **1.88× more concurrent users than FP16** at identical perplexity (5.16, Qwen2.5-0.5B, n_ctx=1024) and lower decode latency (5.3 vs 15.4 ms/tok).
- `int4-fakequant` is the **23× decode latency trap** on CPU — architectural root cause documented in `docs/systems_profile.md`.
- Qwen's English-centric tokenizer spends **4.38× more tokens per Greek word** than Krikri's.

What this release adds is the *tooling* to act on these numbers.

## Test count

- Python: **337 passed**, 1 skipped (+12 since v0.1.1, +46 since v0.1.0).
- TypeScript: **105 passed** (+43 since v0.1.1, +76 since v0.1.0). Includes 7 hard-coded TS↔Python parity fixtures for cost arithmetic.
- C++ (minillm-cpp, unchanged): 132/132.

## Determinism

`make verify-reproduce` is unchanged — still green.

## How to install

```bash
pip install greekkv==0.1.2
# or from the wheel attached to this release
pip install greekkv-0.1.2-py3-none-any.whl
```

And to reproduce the headline numbers:

```bash
greekkv-recommend --users 500 --n-ctx 1024 --max-ppl 6 --max-decode-ms 20
greekkv-capacity --model Qwen/Qwen2.5-0.5B --gpu aws.g6.xlarge --n-ctx 1024 --all
```

Or just open [`georgebon5.github.io/greekkv/`](https://georgebon5.github.io/greekkv/) and click through the tabs.

## What's next

Still on the roadmap: M4 Kaggle T4 re-run (Krikri / Meltemi quality rows + Triton kernel timings). Everything else is incremental polish on top of a now-deployed planner.
