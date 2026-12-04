.PHONY: help install check lint fmt test planner-check clean reproduce verify-reproduce release report-pdf deploy-pages deploy-pages-dry

PY ?= python3
# Frozen epoch used by verify-reproduce. Any valid Unix timestamp works;
# it only has to be stable between two consecutive runs. Default:
# 2026-11-15T00:00:00Z — the day the project was bootstrapped.
SOURCE_DATE_EPOCH ?= 1794700800

help:
	@echo "greekkv dev targets:"
	@echo "  install            install package + dev deps in current env"
	@echo "  check              run everything CI runs (lint + format + pytest + vitest)"
	@echo "  lint               ruff check"
	@echo "  fmt                ruff format (writes files)"
	@echo "  test               pytest"
	@echo "  planner-check      vitest run (skips gracefully if npm not found)"
	@echo "  reproduce          regenerate figures + docs/RESULTS.md from committed results"
	@echo "  verify-reproduce   run reproduce twice and fail if output drifts"
	@echo "  release            pre-flight: pyproject/CHANGELOG/notes in sync + idempotent"
	@echo "  report-pdf         render docs/report.md → docs/report.pdf (markdown-pdf)"
	@echo "  deploy-pages       build planner/ and push dist/ to gh-pages branch"
	@echo "  deploy-pages-dry   same as deploy-pages but without the git push"
	@echo "  clean              remove caches and build artifacts"

install:
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[dev]"

check: lint test planner-check
	ruff format --check .

lint:
	ruff check .

fmt:
	ruff format .
	ruff check --fix .

test:
	pytest

planner-check:
	@command -v npm >/dev/null 2>&1 || { echo "npm not found — skipping planner tests"; exit 0; }
	cd planner && npm test

reproduce:
	$(PY) experiments/plot_kv_cost.py
	$(PY) experiments/plot_perplexity.py
	$(PY) experiments/plot_benchmarks.py
	$(PY) scripts/build_report.py

# Idempotency check: run reproduce twice with a fixed SOURCE_DATE_EPOCH
# so generated_at does not drift, then diff the output files tracked by
# git. A clean exit means `make reproduce` is deterministic and the
# committed RESULTS.md / data.json agree with the JSONL sources.
verify-reproduce:
	@echo "→ first pass (SOURCE_DATE_EPOCH=$(SOURCE_DATE_EPOCH))"
	@SOURCE_DATE_EPOCH=$(SOURCE_DATE_EPOCH) $(MAKE) --no-print-directory reproduce >/dev/null
	@cp docs/RESULTS.md /tmp/greekkv-results.md.first
	@cp planner/public/data.json /tmp/greekkv-data.json.first
	@echo "→ second pass"
	@SOURCE_DATE_EPOCH=$(SOURCE_DATE_EPOCH) $(MAKE) --no-print-directory reproduce >/dev/null
	@diff -u /tmp/greekkv-results.md.first docs/RESULTS.md \
		|| (echo "✗ docs/RESULTS.md drifted between runs"; exit 1)
	@diff -u /tmp/greekkv-data.json.first planner/public/data.json \
		|| (echo "✗ planner/public/data.json drifted between runs"; exit 1)
	@rm -f /tmp/greekkv-results.md.first /tmp/greekkv-data.json.first
	@echo "✓ reproduce is idempotent"

# Pre-flight gate for a tagged release. Verifies that pyproject.toml,
# planner/package.json, CHANGELOG.md, and docs/RELEASE_NOTES_<ver>.md
# all point at the same version. The release.yml workflow is what
# actually creates the GitHub release once the tag is pushed.
release:
	@$(PY) -c "import greekkv" 2>/dev/null \
		|| { echo "✗ greekkv not importable by $(PY) — run 'make install' or activate the venv first"; exit 1; }
	@VER=$$(grep -E '^version = ' pyproject.toml | head -1 | sed -E 's/.*"([^"]+)".*/\1/'); \
	echo "detected version: $$VER"; \
	grep -q "\"version\": \"$$VER\"" planner/package.json \
		|| (echo "✗ planner/package.json version mismatch"; exit 1); \
	grep -q "^## \[$$VER\]" CHANGELOG.md \
		|| (echo "✗ CHANGELOG.md missing entry for $$VER"; exit 1); \
	test -f "docs/RELEASE_NOTES_v$$VER.md" \
		|| (echo "✗ missing docs/RELEASE_NOTES_v$$VER.md"; exit 1); \
	echo "✓ pyproject, planner, CHANGELOG, release notes all point at $$VER"
	@$(MAKE) --no-print-directory verify-reproduce
	@echo "✓ release pre-flight passed — safe to 'git tag v$$(grep -E '^version = ' pyproject.toml | head -1 | sed -E 's/.*\"([^\"]+)\".*/\1/') && git push --tags'"

report-pdf:
	$(PY) scripts/build_report_pdf.py

# GitHub Pages deploy that does not rely on Actions. See ADR-0003 and
# scripts/deploy_pages.sh for the full story.
deploy-pages:
	@bash scripts/deploy_pages.sh

deploy-pages-dry:
	@bash scripts/deploy_pages.sh --dry-run

clean:
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache .mypy_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
