#!/usr/bin/env bash
# Deploy the Ticker server code from GitHub and restart user services.
#
# Runs safely from a systemd timer: it fetches origin/<branch>, resets the
# worktree when the commit changed, keeps runtime data files, then restarts
# ticker-api, ticker-live-sync and ticker-watchdog once per new commit.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
cd "$REPO_DIR"

BRANCH="${DEPLOY_BRANCH:-master}"
SERVICES=(ticker-api.service ticker-live-sync.service ticker-watchdog.service)
MARKER="${DEPLOY_MARKER:-$HOME/.ticker-deployed}"

# Runtime data stored in the worktree that must survive a code update.
PROTECTED=(
  dashboard/public/history.json
  benchmarks/benchmark.jsonl
  benchmarks/domain_scores.csv
  benchmarks/evaluation_summary.json
  benchmarks/evaluation_report.md
  benchmarks/results.jsonl
)

git fetch --prune origin "$BRANCH"
target="$(git rev-parse "origin/$BRANCH")"
head="$(git rev-parse HEAD)"
marker="$(cat "$MARKER" 2>/dev/null || true)"

if [ "$head" != "$target" ]; then
  echo "deploy: updating ${head:0:7} -> ${target:0:7}"
  backup="$(mktemp -d)"
  trap 'rm -rf "$backup"' EXIT
  for f in "${PROTECTED[@]}"; do
    if [ -f "$f" ]; then
      mkdir -p "$backup/$(dirname "$f")"
      cp -p "$f" "$backup/$f"
    fi
  done

  git reset --hard "$target"

  for f in "${PROTECTED[@]}"; do
    if [ -f "$backup/$f" ]; then
      cp -p "$backup/$f" "$f"
    fi
  done
elif [ "$marker" = "$target" ]; then
  exit 0
fi

for svc in "${SERVICES[@]}"; do
  systemctl --user restart "$svc"
done

printf '%s\n' "$target" > "$MARKER"
echo "deploy: running ${target:0:7}"
