#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../dashboard"

# Metrics upstream URL is kept server-side and proxied through /api/metrics.
API_URL="${METRICS_API_URL:-${1:-}}"

if [ -n "$API_URL" ]; then
  vercel env rm METRICS_API_URL production --yes >/dev/null 2>&1 || true
  printf '%s' "$API_URL" | vercel env add METRICS_API_URL production >/dev/null
fi

npm run build
URL=$(vercel deploy --prod --yes 2>&1 | grep -oE 'https://[A-Za-z0-9.-]+\.vercel\.app' | tail -1)
if [ -z "$URL" ]; then
  echo "Could not find deployment URL" >&2
  exit 1
fi
echo "Deployed: $URL"
vercel alias set "$URL" ticker-dashboard-app.vercel.app
echo "Aliased to https://ticker-dashboard-app.vercel.app"
