---
name: trailrig-training-loop
description: Plan, execute, monitor, and report a reproducible TrailRig model-training experiment. Use for base/adapter comparisons, PyTRIO runs, Go worker orchestration, held-out evaluation, SwanLab tracking, and experiment failure diagnosis.
---

# Run a TrailRig training experiment

This skill is development and operations knowledge. It is not injected into the
model agent being evaluated.

## Freeze the comparison

Create or inspect a protocol before spending model budget. Record the exact
train and held-out task IDs, seeds, group size, steps, evaluation attempts,
success thresholds, config/task hashes, and expected episode count. Do not
change the config or task file after the protocol is sealed; begin a new
protocol version if the experiment changes.

The script must default to dry-run. Real execution requires explicit budget
approval and an `--execute`-equivalent action.

## Verify infrastructure first

- Use the Linux Go runtime and PyTRIO backend consistently; do not mix legacy
  host execution into the comparison.
- All workers sharing one bridge must share the same runtime state directory.
  Keep only workspace and log output per shard.
- Run a zero-model scripted smoke when orchestration changed.
- Verify PyTRIO connectivity before base evaluation.
- For SwanLab Cloud, require login, use `mode=online`, and fail closed when the
  user requires cloud charts. Send only numeric or boolean scalar metrics;
  strings belong in config and JSONL.

## Execute in auditable stages

Run the stages in this order and persist a resumable manifest:

1. base held-out evaluation;
2. each training seed;
3. each adapter on the unchanged held-out set.

Monitor worker logs for `sandbox execution failed`, bridge/veth errors,
`harness_exit_*`, and turn-limit exhaustion. Separate infrastructure failures
from model failures. Do not continue a full experiment on a known concurrency
or tracking defect; stop, preserve the failed artifacts, fix the invariant, and
restart from the last valid stage.

For iterative terminal tasks, prefer concurrent capacity on the active shard
over adding idle workers that do not own the task.

## Analyze conservatively

Report raw base and adapter success rates, paired per-task differences, task
counts improved/regressed/unchanged, worst regression, infrastructure rate, and
a task-cluster bootstrap interval. Compare the point estimate and the
pre-registered decision separately: a visible improvement is not automatically
a significant improvement.

Preserve the exact command, run directory, checkpoint path, cloud run URLs, and
partial-run limitations. Stop further seeds immediately when the user accepts
the observed evidence or budget ends.

## Completion checks

- cloud scalar series are queryable through the SwanLab API;
- all expected evaluation tasks have the declared attempt count;
- adapter and base use the same held-out tasks;
- infrastructure failures are within the declared limit;
- analysis JSON and a human-readable report are written;
- no TrailRig worker, sidecar, or training process remains running.
