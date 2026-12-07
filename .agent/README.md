# .agent

Framework-level Agent Skills for TrailRig harness sessions.

```text
.agent/
└── skills/
    └── <skill-name>/
        ├── SKILL.md      # required: name + description frontmatter
        └── ...           # optional references, scripts, assets
```

Skills follow the [Agent Skills specification](https://agentskills.io/specification).
`trailrig.agent.skills.load_skills` reads this directory, and the harness
recipes inject the files into the discovery path of each CLI:

| Harness | Container path |
|---|---|
| Pi | `/workspace/.agents/skills/` |
| Claude Code | `/workspace/.trailrig/claude/skills/` |
| Codex | `/workspace/.trailrig/codex-home/.agents/skills/` |

Injection happens only when `harness.recipe` is set. The files are written into
the host workspace before the bind mount, so no runtime change is required.
A malformed skill (missing `SKILL.md`, missing frontmatter, name/directory
mismatch) fails the session instead of running the harness without context.

Add a skill by creating `.agent/skills/<name>/SKILL.md`; keep the frontmatter
`name` equal to the directory name and describe both what the skill does and
when to use it. Do not put secrets or machine-specific paths here — the files
are copied into every sandbox.

Built-in harness skills:

| Skill | Use |
|---|---|
| `trailrig-task` | Understand the episode contract and write the required result file |

Development skills are stored under `.agent/development-skills/` and are
deliberately **not** injected into model Harness sessions:

| Skill | Use |
|---|---|
| `trailrig-training-loop` | Pre-register, run, monitor, analyze, and report TrailRig training experiments |
