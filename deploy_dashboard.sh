#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/dashboard"

# Optional metrics endpoint baked into the build (and public in the browser).
API_URL="${NEXT_PUBLIC_API_URL:-${1:-}}"

npm run build
if [ -n "$API_URL" ]; then
  URL=$(vercel deploy --prod --yes -b NEXT_PUBLIC_API_URL="$API_URL" 2>&1 | grep -oE 'https://[A-Za-z0-9-]+\.vercel\.app' | tail -1)
else
  URL=$(vercel deploy --prod --yes 2>&1 | grep -oE 'https://[A-Za-z0-9-]+\.vercel\.app' | tail -1)
fi
if [ -z "$URL" ]; then
  echo "Could not find deployment URL" >&2
  exit 1
fi
echo "Deployed: $URL"
vercel alias set "$URL" ticker-dashboard-app.vercel.app
echo "Aliased to https://ticker-dashboard-app.vercel.app"
