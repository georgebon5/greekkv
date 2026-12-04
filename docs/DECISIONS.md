# Architecture Decision Records (ADR)

Short, dated, decision-focused notes. Each entry: context → decision → consequences.

---

## ADR-0001 — Merge T02 (CI) without a green CI run

**Date:** 2026-11-15
**Status:** Accepted (bootstrap exception)

### Context
The T02 PR introduces `.github/workflows/ci.yml` with a Python 3.10/3.11/3.12 matrix,
ruff lint, ruff format check, and pytest. The workflow file is correct and all
checks pass locally.

GitHub Actions on this account is blocked with:
> "The job was not started because your account is locked due to a billing issue."

The repository is **public** (Actions is free for public repos) and the billing
dashboard shows `$0` metered usage with `$18.00` of included compute available.
The blocker is an **account-level** lock, not a repo-level or usage-level issue.
Removing the expired MasterCard that was on file did not auto-unlock the account.

### Decision
Merge PR #36 (T02) without a green CI run, under the same bootstrap exception
already used for T00 and T01 (which merged before CI existed). From T03 onward,
`make check` is treated as the authoritative substitute for CI and every PR
description must include its output until Actions is unblocked.

### Consequences
- Every subsequent PR must paste `make check` output into the PR body.
- The CI badge in the README will remain red/unknown until the account is
  unlocked; the README explicitly says so to avoid misleading readers.
- `workflow_dispatch` is added to the workflow so CI can be triggered manually
  with a single `gh workflow run` call the moment the account unlocks, without
  needing a dummy commit.
- If the account is unlocked and the workflow still has issues, that is treated
  as a real CI bug and fixed in its own PR (not folded into T02).

---

## ADR-0002 — `src/` layout + hatchling + ruff + pytest

**Date:** 2026-11-15
**Status:** Accepted

### Context
First tooling choice of the project. Options considered:
- Flat layout vs `src/` layout
- `setuptools` vs `hatchling` vs `poetry` vs `uv` as build backend
- `ruff` vs `black + isort + flake8` for lint/format
- `pytest` vs `unittest`

### Decision
- **`src/` layout.** Forces imports to go through the installed package. If the
  package isn't installed, tests fail — which is the signal we want in CI. A
  flat layout lets stale local imports sneak in and silently pass.
- **`hatchling`** as build backend. PEP 517, zero legacy baggage, cleanest
  config for `src/` layout, no `setup.py` / `MANIFEST.in` required.
- **`ruff` (+ `ruff-format`).** One tool for linting, formatting, and import
  order. Faster than `black + isort + flake8` combined and configured in a
  single section of `pyproject.toml`. Enabled rule sets: E, F, I, B, UP, N, SIM.
- **`pytest`.** Industry standard; `pythonpath = ["src"]` wired in
  `pyproject.toml`.
- **100-char line length.** Compromise between legacy 80 and pragmatic 120 for
  evaluation code with many kwargs. `ruff-format` handles wrapping.

### Consequences
- Contributors must `pip install -e ".[dev]"` once before tests pass.
- All configuration lives in `pyproject.toml`; no separate `setup.cfg`,
  `.ruff.toml`, `.flake8`, `tox.ini`.
- Future tool additions (mypy, coverage, hypothesis) extend `pyproject.toml`
  and the `dev` optional-dependency group — no new config files.
- `make check` is the single local entry point that mirrors CI.

---

## ADR-0003 — Deploy GitHub Pages via a hand-built `gh-pages` branch

**Date:** 2026-11-29
**Status:** Accepted (workaround for ADR-0001)

### Context
The `pages.yml` workflow (added in T29.6) builds `planner/dist/` and publishes it via the official `actions/deploy-pages@v4` action. That action requires GitHub Actions to execute, which this account cannot do under the Pre-Alpha billing lock documented in ADR-0001. For two weeks the README advertised a Pages URL that returned 404, which is worse than no URL at all — it looked like a broken project to anyone who clicked through from the release page or the LinkedIn post draft.

Three deployment paths were considered:

1. **Cloudflare Pages.** Requires a Cloudflare account + a `wrangler` login + repo connection. Works, but adds an external hard dependency.
2. **surge.sh / Vercel.** Similar: external account + CLI credential + no in-repo artefact of the deployment.
3. **Push `planner/dist/` to a `gh-pages` branch by hand.** GitHub Pages serves a branch directly without invoking Actions. No external account, no new credential, one one-time toggle in the repo settings.

### Decision
Use path (3). `scripts/deploy_pages.sh` builds the planner with `GREEKKV_BASE=/greekkv/`, checks out `gh-pages` through `git worktree`, replaces its contents with the fresh build, adds `.nojekyll`, commits, and pushes. `make deploy-pages` is the local entry point; `make deploy-pages-dry` prints what would be committed without pushing. The script refuses to run against a dirty working tree, so a stray edit cannot sneak into a deploy.

### Consequences
- Deploys happen on the author's laptop, not in CI. The commit hash of the `main` source is embedded in the `gh-pages` commit message so the two branches stay traceable.
- The existing `pages.yml` workflow stays in the repo — it costs nothing when it does not run, and becomes the preferred path the day the Actions lock lifts. Deleting it now would just mean rewriting it later.
- Anyone forking the repo gets the same deploy recipe out of the box. The one-time settings toggle (Settings → Pages → Deploy from a branch → `gh-pages` → `/ (root)`) is documented in `scripts/deploy_pages.sh`.
- The `.gh-pages-worktree/` directory is a `git worktree`; it is gitignored and cleaned up by the script's trap, but `rm -rf` recovers if something interrupts a run.
