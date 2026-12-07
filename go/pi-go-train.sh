#!/usr/bin/env bash
# Full Pi calibration rollout + one PyTRIO LoRA update on the Go sandbox path.
set -u
cd "/mnt/d/acode/harness rl"
export PYTHONPATH=src
RUN_NAME="${1:-pi-go-base-2}"
LOG="/tmp/${RUN_NAME}.log"
STATUS="/tmp/${RUN_NAME}.status"
rm -rf "runs/${RUN_NAME}" "$STATUS"
echo "running" > "$STATUS"
/root/trailrig-venv/bin/python -m trailrig go-distributed \
  --config configs/pi_go_calibrate.json \
  --workers 2 \
  --timeout-seconds 1800 \
  --run-name "$RUN_NAME" >"$LOG" 2>&1
code=$?
echo "exit=$code" > "$STATUS"
tail -n 140 "$LOG"
exit "$code"