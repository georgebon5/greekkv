#!/usr/bin/env bash
# Manual GitHub Pages deploy.
#
# Usage: ./scripts/deploy_pages.sh [--dry-run]
#
# Builds planner/ with GREEKKV_BASE=/greekkv/, copies planner/dist/ to
# a dedicated `gh-pages` branch, commits, and pushes. GitHub Pages
# serves the branch directly — no Actions workflow involved, so the
# account-level Actions billing lock (ADR-0001) does not block the
# deployment.
#
# Repo-side setup (one-time, via the GitHub web UI):
#   Settings → Pages → Build and deployment → Source: "Deploy from a
#   branch" → Branch: `gh-pages`, folder: `/ (root)`. Save.
#
# After that, this script is all that runs on each deploy.
#
# The script uses `git worktree` so it never touches the working tree
# — your in-progress edits on another branch stay untouched.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PLANNER_DIR="$REPO_ROOT/planner"
WORKTREE_DIR="$REPO_ROOT/.gh-pages-worktree"
BASE_PATH="/greekkv/"
BRANCH="gh-pages"
DRY_RUN="${1:-}"

cleanup() {
    if [ -d "$WORKTREE_DIR" ]; then
        git worktree remove --force "$WORKTREE_DIR" >/dev/null 2>&1 || rm -rf "$WORKTREE_DIR"
    fi
}
trap cleanup EXIT

echo "→ Checking git state"
if [ -n "$(git -C "$REPO_ROOT" status --porcelain)" ]; then
    echo "  working tree not clean. Commit or stash first." >&2
    exit 1
fi

echo "→ Building planner (GREEKKV_BASE=$BASE_PATH)"
(cd "$PLANNER_DIR" && GREEKKV_BASE="$BASE_PATH" npm run build >/dev/null)

if [ ! -d "$PLANNER_DIR/dist" ]; then
    echo "  planner/dist/ not found after build. Abort." >&2
    exit 1
fi

echo "→ Preparing $BRANCH worktree at $WORKTREE_DIR"
# If the branch exists on origin, check it out; otherwise create an
# orphan branch with no history.
if git -C "$REPO_ROOT" ls-remote --exit-code --heads origin "$BRANCH" >/dev/null 2>&1; then
    git -C "$REPO_ROOT" fetch origin "$BRANCH":"$BRANCH" 2>/dev/null || true
    git -C "$REPO_ROOT" worktree add "$WORKTREE_DIR" "$BRANCH"
else
    git -C "$REPO_ROOT" worktree add --detach "$WORKTREE_DIR"
    (cd "$WORKTREE_DIR" && git checkout --orphan "$BRANCH" && git rm -rf . >/dev/null 2>&1 || true)
fi

echo "→ Copying planner/dist → worktree"
# Clear everything but .git before copying so stale files from previous
# deploys do not linger (old JS chunks with content hashes etc.).
find "$WORKTREE_DIR" -mindepth 1 -maxdepth 1 \! -name '.git' -exec rm -rf {} +
cp -R "$PLANNER_DIR/dist/"* "$WORKTREE_DIR/"
# GitHub Pages treats a .nojekyll marker as "serve as-is, do not run
# Jekyll" — necessary because Vite output contains _<hash> files that
# Jekyll would otherwise skip.
touch "$WORKTREE_DIR/.nojekyll"

cd "$WORKTREE_DIR"
git add -A
if git diff --cached --quiet; then
    echo "  no changes to deploy."
    exit 0
fi

COMMIT_MSG="deploy: planner build @ $(git -C "$REPO_ROOT" rev-parse --short HEAD)"
if [ "$DRY_RUN" = "--dry-run" ]; then
    echo "→ Dry run — would commit as: $COMMIT_MSG"
    echo "→ Dry run — would push $BRANCH to origin"
    git status --short
    exit 0
fi

git commit -m "$COMMIT_MSG" >/dev/null
echo "→ Pushing $BRANCH"
git push origin "$BRANCH"

echo "✓ Deployed. Pages URL: https://georgebon5.github.io/greekkv/"
echo "  (If this is your first deploy, enable Pages in repo Settings → Pages,"
echo "   source branch '$BRANCH', folder '/ (root)'.)"
