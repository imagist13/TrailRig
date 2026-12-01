$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$installRoot = Join-Path $projectRoot ".tools\pi"
New-Item -ItemType Directory -Force -Path $installRoot | Out-Null

npm install `
  --prefix $installRoot `
  --ignore-scripts `
  --no-audit `
  --no-fund `
  "@earendil-works/pi-coding-agent@1.5.2"

$cli = Join-Path $installRoot "node_modules\.bin\pi.cmd"
& $cli --version

