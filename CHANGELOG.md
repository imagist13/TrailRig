# Changelog

## 0.5.2

- Add project-local Python Reward and sampling ModelBackend plugins.
- Resolve Go runtime source and binaries from YAML, environment variables, source checkouts, or `PATH`.
- Add PEP 639 package metadata, project links, release tooling, and a Trusted Publishing workflow.

## 0.5.1

- Route `trailrig run` and YAML-backed `eval` through the existing Go static-shard sandbox.
- Route YAML-backed `trailrig train` through the existing Go sandbox and PyTRIO/GRPO path.
- Add `runtime` YAML settings, a `run_sandbox` Python API, and explicit local/sandbox diagnostics.

## 0.5.0 - Developer Preview

- Add the stable `trailrig.api` facade for tasks, rewards, backends, runs, and inspection.
- Add YAML project configuration through `trailrig.yaml`.
- Add packaged developer templates and the `trailrig init` project generator.
- Add `trailrig doctor`, `trailrig dev`, `trailrig inspect`, and `trailrig version`.
- Add a local mock-model path that requires neither PyTRIO, Go, nor the Linux sandbox.
- Ship developer templates in wheels and add an installed-wheel CI journey.

## 0.4.4

- Store canonical harness trajectories with compact prompt-token deltas.
- Replace duplicated per-run JSON artifacts with a lightweight run index.
- Clean episode temporary directories after Go worker completion.
- Run Python workers at their configured capacity.
- Record prompt-prefix fallback reasons and fix terminal SSE ping ordering.
