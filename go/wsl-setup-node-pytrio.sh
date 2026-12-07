#!/usr/bin/env bash
# Prepare the trailrig-test WSL distro for the Pi go-distributed comparison.
set -euo pipefail

NODE_VERSION="v22.19.0"
NODE_ARCH="linux-x64"

if [ -x /usr/local/bin/node ]; then
  current=$(/usr/local/bin/node --version)
else
  current="none"
fi
echo "node-before=$current"

if [ "$current" != "$NODE_VERSION" ]; then
  if ! curl -fsSL --retry 3 -o /tmp/node.tar.xz \
      "https://nodejs.org/dist/${NODE_VERSION}/node-${NODE_VERSION}-${NODE_ARCH}.tar.xz"; then
    echo "node-download=failed" >&2
    exit 1
  fi
  dest="/usr/local/lib/nodejs/node-${NODE_VERSION}-${NODE_ARCH}"
  mkdir -p "/usr/local/lib/nodejs"
  rm -rf "$dest"
  tar -xJf /tmp/node.tar.xz -C /usr/local/lib/nodejs
  rm -f /tmp/node.tar.xz
  for tool in node npm npx corepack; do
    if [ -e "$dest/bin/$tool" ]; then
      ln -sfn "$dest/bin/$tool" "/usr/local/bin/$tool"
    fi
  done
fi
echo "node=$(/usr/local/bin/node --version)"
echo "npm=$(/usr/local/bin/npm --version 2>/dev/null || echo missing)"

PY=/root/trailrig-venv/bin/python
if ! "$PY" -c 'import pytrio' >/dev/null 2>&1; then
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$PY" --quiet 'pytrio>=0.2.10,<0.3'
  else
    "$PY" -m ensurepip --upgrade >/dev/null 2>&1 || true
    "$PY" -m pip install --quiet 'pytrio>=0.2.10,<0.3'
  fi
fi
"$PY" - <<'PY'
import pytrio
print("pytrio", getattr(pytrio, "__version__", "unknown"))
PY

# Credentials stay outside the repo: copy the Windows-side config (never print
# it) into the distro with owner-only permissions.
WIN_HOME="${WIN_HOME:?set WIN_HOME to the Windows profile path, e.g. /mnt/c/Users/you}"
if [ -f "$WIN_HOME/.pytrio/config.toml" ]; then
  mkdir -p /root/.pytrio
  install -m 600 "$WIN_HOME/.pytrio/config.toml" /root/.pytrio/config.toml
  echo "pytrio-config=copied"
else
  echo "pytrio-config=missing-on-windows" >&2
  exit 1
fi
