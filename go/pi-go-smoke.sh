#!/usr/bin/env bash
# One-episode smoke of the Pi recipe through the Go sandbox path.
set -euo pipefail
cd "/mnt/d/acode/harness rl"
export PYTHONPATH=src
LOG=/tmp/pi-go-smoke.log
rm -rf "runs/pi-go-smoke-1"
if /root/trailrig-venv/bin/python -m trailrig go-distributed \
    --config configs/pi_go_calibrate.json \
    --workers 2 \
    --task-id pi-exact-token \
    --group-size 1 \
    --max-tasks 1 \
    --no-train \
    --timeout-seconds 600 \
    --run-name pi-go-smoke-1 >"$LOG" 2>&1; then
  echo "smoke=ok"
  tail -n 80 "$LOG"
else
  code=$?
  echo "smoke=failed exit=$code"
  tail -n 120 "$LOG"
  exit "$code"
fi