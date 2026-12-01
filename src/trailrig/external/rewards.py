"""Rewards for the external Counter harness smoke."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from trailrig.contracts import RewardResult, Task
from trailrig.external.contracts import HarnessRun


class ExternalCounterReward:
    """Verify the harness result independently from the model response."""

    def score(self, task: Task, run: HarnessRun) -> RewardResult:
        if not run.eligible_for_training:
            return RewardResult(
                total=-1.0,
                components={"infrastructure": -1.0},
                success=False,
                metadata={"error": run.error, "timed_out": run.timed_out},
            )
        start = task.payload.get("start")
        delta = task.payload.get("delta")
        answer = run.result.get("answer")
        if not isinstance(start, int) or not isinstance(delta, int):
            return RewardResult(total=0.0, success=False, metadata={"error": "invalid_task"})
        correct = isinstance(answer, int) and answer == start + delta
        invalid_actions = run.result.get("invalid_tool_calls", 0)
        invalid_count = invalid_actions if isinstance(invalid_actions, int) else 0
        components = {
            "correctness": 1.0 if correct else 0.0,
            "invalid_tool_calls": -0.05 * invalid_count,
        }
        return RewardResult(
            total=sum(components.values()),
            components=components,
            success=correct,
            metadata={"answer": answer, "expected": start + delta},
        )


class PiArtifactReward:
    """Verify files produced by Pi in its isolated workspace."""

    def score(self, task: Task, run: HarnessRun) -> RewardResult:
        if not run.eligible_for_training:
            return RewardResult(
                total=-1.0,
                components={"infrastructure": -1.0},
                success=False,
                metadata={"error": run.error, "timed_out": run.timed_out},
            )
        expected_files = task.payload.get("expected_files", {})
        if not isinstance(expected_files, dict):
            return RewardResult(
                total=0.0,
                components={"invalid_task": 0.0},
                success=False,
                metadata={"error": "expected_files must be an object"},
            )

        workspace = Path(run.workspace)
        missing: list[str] = []
        mismatched: dict[str, dict[str, str]] = {}
        for relative_path, expected_content in expected_files.items():
            path = workspace / str(relative_path)
            if not path.is_file():
                missing.append(str(relative_path))
                continue
            actual = path.read_text(encoding="utf-8", errors="replace").strip()
            expected = str(expected_content).strip()
            if actual != expected:
                mismatched[str(relative_path)] = {
                    "expected": expected,
                    "actual": actual,
                }
        correct = not missing and not mismatched
        return RewardResult(
            total=1.0 if correct else 0.0,
            components={"correctness": 1.0 if correct else 0.0},
            success=correct,
            metadata={
                "missing_files": missing,
                "mismatched_files": mismatched,
            },
        )


class HumanEvalReward:
    """Run hidden HumanEval tests in an isolated no-network container."""

    def __init__(self, image: str, *, timeout_seconds: int = 15) -> None:
        self.image = image
        self.timeout_seconds = timeout_seconds

    def score(self, task: Task, run: HarnessRun) -> RewardResult:
        if not run.eligible_for_training:
            return RewardResult(
                total=-1.0,
                components={"infrastructure": -1.0},
                success=False,
                metadata={"error": run.error, "timed_out": run.timed_out},
            )
        verification = task.payload.get("verification", task.payload)
        if not isinstance(verification, dict):
            return RewardResult(total=0.0, success=False, metadata={"error": "invalid_task"})
        entry_point = verification.get("entry_point")
        test_code = verification.get("test")
        solution_path = Path(run.workspace) / "solution.py"
        if not isinstance(entry_point, str) or not isinstance(test_code, str):
            return RewardResult(
                total=0.0,
                success=False,
                metadata={"error": "invalid_humaneval_task"},
            )
        if not solution_path.is_file():
            return RewardResult(
                total=0.0,
                components={"correctness": 0.0},
                success=False,
                metadata={"error": "missing_solution"},
            )

        grader_path = Path(run.workspace) / ".trailrig_grade.py"
        grader_path.write_text(
            "\n".join(
                (
                    "from pathlib import Path",
                    f"source = Path({str(solution_path)!r}).read_text(encoding='utf-8')",
                    "if source.lstrip().startswith('```'):",
                    "    lines = source.splitlines()",
                    "    if lines and lines[0].lstrip().startswith('```'):",
                    "        lines = lines[1:]",
                    "    if lines and lines[-1].strip() == '```':",
                    "        lines = lines[:-1]",
                    "    source = '\\n'.join(lines)",
                    "namespace = {}",
                    "exec(compile(source, 'solution.py', 'exec'), namespace)",
                    test_code,
                    f"check(namespace[{entry_point!r}])",
                    "",
                )
            ),
            encoding="utf-8",
        )
        command = (
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--user",
            "10001:10001",
            "--mount",
            f"type=bind,source={Path(run.workspace).resolve()},target=/workspace,readonly",
            "--workdir",
            "/workspace",
            self.image,
            "python3",
            "/workspace/.trailrig_grade.py",
        )
        try:
            process = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return RewardResult(
                total=0.0,
                components={"correctness": 0.0},
                success=False,
                metadata={"error": "test_timeout"},
            )
        except OSError as exc:
            run.error = f"grader_infrastructure: {exc}"
            return RewardResult(
                total=-1.0,
                components={"infrastructure": -1.0},
                success=False,
                metadata={"error": str(exc)},
            )
        if process.returncode in (125, 126, 127):
            run.error = f"grader_infrastructure_exit_{process.returncode}"
        correct = process.returncode == 0
        return RewardResult(
            total=1.0 if correct else 0.0,
            components={"correctness": 1.0 if correct else 0.0},
            success=correct,
            metadata={
                "exit_code": process.returncode,
                "stdout": process.stdout[-4000:],
                "stderr": process.stderr[-4000:],
            },
        )


class HostHumanEvalReward:
    """Grade HumanEval in an isolated Python subprocess without Docker."""

    ALLOWED_IMPORTS = {
        "bisect",
        "collections",
        "collections.abc",
        "decimal",
        "fractions",
        "functools",
        "heapq",
        "itertools",
        "math",
        "numpy",
        "operator",
        "re",
        "statistics",
        "string",
        "typing",
    }

    def __init__(self, *, timeout_seconds: int = 15) -> None:
        self.timeout_seconds = timeout_seconds

    def score(self, task: Task, run: HarnessRun) -> RewardResult:
        if not run.eligible_for_training:
            return RewardResult(
                total=-1.0,
                components={"infrastructure": -1.0},
                success=False,
                metadata={"error": run.error, "timed_out": run.timed_out},
            )
        verification = task.payload.get("verification", task.payload)
        if not isinstance(verification, dict):
            return RewardResult(total=0.0, success=False, metadata={"error": "invalid_task"})
        entry_point = verification.get("entry_point")
        test_code = verification.get("test")
        workspace = Path(run.workspace)
        solution_path = workspace / "solution.py"
        if not isinstance(entry_point, str) or not isinstance(test_code, str):
            return RewardResult(
                total=0.0,
                success=False,
                metadata={"error": "invalid_humaneval_task"},
            )
        if not solution_path.is_file():
            return RewardResult(
                total=0.0,
                components={"correctness": 0.0},
                success=False,
                metadata={"error": "missing_solution"},
            )

        grader_path = workspace / ".trailrig_grade.py"
        allowed_imports = repr(sorted(self.ALLOWED_IMPORTS))
        grader_path.write_text(
            "\n".join(
                (
                    "import ast",
                    "from pathlib import Path",
                    f"source = Path({str(solution_path)!r}).read_text(encoding='utf-8')",
                    "if source.lstrip().startswith('```'):",
                    "    lines = source.splitlines()",
                    "    if lines and lines[0].lstrip().startswith('```'):",
                    "        lines = lines[1:]",
                    "    if lines and lines[-1].strip() == '```':",
                    "        lines = lines[:-1]",
                    "    source = '\\n'.join(lines)",
                    "tree = ast.parse(source, filename='solution.py')",
                    f"allowed_imports = set({allowed_imports})",
                    "for node in ast.walk(tree):",
                    "    if isinstance(node, ast.Import):",
                    "        for alias in node.names:",
                    "            if alias.name.split('.')[0] not in allowed_imports:",
                    "                raise PermissionError(f'import not allowed: {alias.name}')",
                    "    if isinstance(node, ast.ImportFrom) and node.module:",
                    "        if node.module.split('.')[0] not in allowed_imports:",
                    "            raise PermissionError(f'import not allowed: {node.module}')",
                    "    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):",
                    "        if node.func.id in {'open', 'eval', 'exec', 'compile', '__import__'}:",
                    "            raise PermissionError(f'call not allowed: {node.func.id}')",
                    "import builtins",
                    "safe_names = [",
                    "    'abs','all','any','ascii','bin','bool','bytearray','bytes','callable',",
                    "    'chr','complex','dict','divmod','enumerate','filter','float','format',",
                    "    'frozenset','getattr','hasattr','hash','hex','int','isinstance',",
                    "    'issubclass','iter','len','list','map','max','min','next','object',",
                    "    'oct','ord','pow','print','property','range','repr','reversed','round',",
                    "    'set','setattr','slice','sorted','str','sum','super',",
                    "    'tuple','type','zip',",
                    "    '__build_class__',",
                    "]",
                    "safe_builtins = {name: getattr(builtins, name) for name in safe_names}",
                    "def safe_import(name, globals=None, locals=None, fromlist=(), level=0):",
                    "    if name.split('.')[0] not in allowed_imports or level != 0:",
                    "        raise PermissionError(f'import not allowed: {name}')",
                    "    return builtins.__import__(name, globals, locals, fromlist, level)",
                    "safe_builtins['__import__'] = safe_import",
                    "namespace = {'__builtins__': safe_builtins}",
                    "exec(compile(tree, 'solution.py', 'exec'), namespace)",
                    test_code,
                    f"check(namespace[{entry_point!r}])",
                    "",
                )
            ),
            encoding="utf-8",
        )
        temp_dir = workspace / ".trailrig_tmp"
        temp_dir.mkdir(exist_ok=True)
        env = {
            key: value
            for key, value in {
                "PATH": temp_dir.parent.as_posix(),
                "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
                "WINDIR": os.environ.get("WINDIR", ""),
                "TEMP": str(temp_dir),
                "TMP": str(temp_dir),
            }.items()
            if value
        }
        try:
            process = subprocess.run(
                (sys.executable, "-I", str(grader_path)),
                cwd=workspace,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return RewardResult(
                total=0.0,
                components={"correctness": 0.0},
                success=False,
                metadata={"error": "test_timeout"},
            )
        except OSError as exc:
            run.error = f"grader_infrastructure: {exc}"
            return RewardResult(
                total=-1.0,
                components={"infrastructure": -1.0},
                success=False,
                metadata={"error": str(exc)},
            )
        correct = process.returncode == 0
        return RewardResult(
            total=1.0 if correct else 0.0,
            components={"correctness": 1.0 if correct else 0.0},
            success=correct,
            metadata={
                "exit_code": process.returncode,
                "stdout": process.stdout[-4000:],
                "stderr": process.stderr[-4000:],
            },
        )
