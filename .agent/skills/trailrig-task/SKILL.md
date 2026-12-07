---
name: trailrig-task
description: Complete one TrailRig sandbox episode by reading the injected task and writing the required result file. Use whenever TRAILRIG_TASK_JSON is set or /workspace/trailrig_task.json exists.
---

# Complete a TrailRig episode

You are running one RL episode inside a TrailRig sandbox. TrailRig records
your model exchanges, then verifies the result file after the process exits.
Only the result file is scored; printing an answer to stdout is not enough.

## 1. Read the task

The task is injected in three equivalent forms:

- `$TRAILRIG_TASK_INSTRUCTION` — the instruction as plain text.
- `$TRAILRIG_TASK_JSON` — the full task as JSON.
- `/workspace/trailrig_task.json` — the same JSON on disk.

Read at least the instruction and the JSON `payload` before acting. The
payload may carry fixtures, expected file names, or parameters; paths in it
are relative to `/workspace` unless they are absolute.

## 2. Work inside `/workspace`

- `/workspace` is the only persistent writable location. `/tmp` is private
  scratch space that disappears with the episode.
- The host toolchain is mounted read-only and network access may be limited
  or absent. Do not try to install packages; use what is already installed.
- Model requests go through the gateway already configured for you. Do not
  reconfigure API keys or endpoints.
- If the task asks for files, create them under `/workspace` at the requested
  paths. Verify your work with the tools you have (tests, scripts, reading
  files back) instead of asserting success.

## 3. Write the result file

The worker reads `$TRAILRIG_RESULT_FILE` (normally
`/workspace/trailrig_result.json`) after you exit. Write valid JSON there:

```bash
printf '%s\n' '{"answer": 42}' > "$TRAILRIG_RESULT_FILE"
```

The required schema depends on the task and its reward. When the instruction
or payload names fields, use exactly those names and types. Do not wrap the
JSON in Markdown fences. Confirm the file exists and parses before finishing:

```bash
python -m json.tool "$TRAILRIG_RESULT_FILE" >/dev/null
```

If the task cannot be completed, still write the result file with the best
partial answer and make the failure explicit rather than inventing a value.
