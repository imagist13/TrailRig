#!/usr/bin/env bash
# Verify network isolation + HumanEval grading in the Linux sandbox.
# Build the binary first on the host: GOOS=linux go -C go build -o bin ./cmd/trailrig-sandbox
set -euo pipefail
cd "/mnt/d/acode/harness rl"
test -x go/bin/trailrig-sandbox || {
  echo "missing go/bin/trailrig-sandbox (GOOS=linux go -C go build -o bin ./cmd/trailrig-sandbox)"
  exit 1
}
exec /root/trailrig-venv/bin/python go/wsl-sandbox-check.py
