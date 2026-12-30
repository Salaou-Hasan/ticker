#!/usr/bin/env bash
# Update user systemd units after the 2026-12-30 source reorganization.
# The repository moved serve_api.py, live_sync.py, and watchdog.py into serving/.
# This edits unit files and reloads systemd but does not restart services; the
# normal deploy timer/restart step picks up the new paths after git pull.
set -euo pipefail

UNIT_DIR="${SYSTEMD_USER_DIR:-$HOME/.config/systemd/user}"
UNITS=(ticker-api.service ticker-live-sync.service ticker-watchdog.service)

for unit in "${UNITS[@]}"; do
  file="$UNIT_DIR/$unit"
  if [[ ! -f "$file" ]]; then
    echo "skip missing $file"
    continue
  fi
  sed -i \
    -e 's#/home/ticker/ticker/serve_api\.py#/home/ticker/ticker/serving/serve_api.py#g' \
    -e 's#/home/ticker/ticker/live_sync\.py#/home/ticker/ticker/serving/live_sync.py#g' \
    -e 's#/home/ticker/ticker/watchdog\.py#/home/ticker/ticker/serving/watchdog.py#g' \
    "$file"
  echo "updated $file"
done

systemctl --user daemon-reload
echo "--- ExecStart after migration ---"
systemctl --user cat "${UNITS[@]}" 2>/dev/null | grep -E 'ExecStart|WorkingDirectory' || true
