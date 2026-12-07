#!/usr/bin/env bash
# Evaluate the checkpoint saved by pi-go-train.sh on the same calibration set.
set -u
cd "/mnt/d/acode/harness rl"
export PYTHONPATH=src
LOG=/tmp/pi-go-adapter.log
STATUS=/tmp/pi-go-adapter.status
rm -rf "runs/pi-go-adapter-1" "$STATUS"
MODEL_PATH=$(/root/trailrig-venv/bin/python - <<'PY'
import json
from pathlib import Path

summary = json.loads(Path("runs/pi-go-base-2/go-distributed/summary.json").read_text())
print(summary.get("checkpoint_path") or "")
PY
)
if [ -z "$MODEL_PATH" ]; then
  echo "adapter=no-checkpoint"
  exit 1
fi
echo "adapter-model=${MODEL_PATH}" > "$STATUS"
/root/trailrig-venv/bin/python -m trailrig go-distributed \
  --config configs/pi_go_calibrate.json \
  --workers 2 \
  --timeout-seconds 1800 \
  --no-train \
  --model-path "$MODEL_PATH" \
  --run-name pi-go-adapter-1 >"$LOG" 2>&1
code=$?
echo "exit=$code" >> "$STATUS"
tail -n 140 "$LOG"
exit "$code"