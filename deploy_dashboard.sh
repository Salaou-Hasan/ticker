#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/dashboard"
npm run build
URL=$(vercel deploy --prod --yes 2>&1 | grep -oE 'https://[A-Za-z0-9-]+\.vercel\.app' | tail -1)
if [ -z "$URL" ]; then
  echo "Could not find deployment URL" >&2
  exit 1
fi
echo "Deployed: $URL"
vercel alias set "$URL" ticker-dashboard-app.vercel.app
echo "Aliased to https://ticker-dashboard-app.vercel.app"
