"""Rewards for the external Counter harness smoke."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path, PurePath, PurePosixPath

from trailrig.contracts import RewardResult, Task
from trailrig.external.contracts import HarnessRun


def _infrastructure_result(run: HarnessRun) -> RewardResult:
    return RewardResult(
        total=-1.0,
        components={"infrastructure": -1.0},
        success=False,
        metadata={"error": run.error, "timed_out": run.timed_out},
    )


def _fence_prelude(solution_path: PurePath) -> tuple[str, ...]:
    """Grader lines that load a solution and strip Markdown code fences."""
    return (
        "from pathlib import Path",
        f"source = Path({solution_path.as_posix()!r}).read_text(encoding='utf-8')",
        "if source.lstrip().startswith('```'):",
        "    lines = source.splitlines()",
        "    if lines and lines[0].lstrip().startswith('```'):",
        "        lines = lines[1:]",
        "    if lines and lines[-1].strip() == '```':",
        "        lines = lines[:-1]",
        "    source = '\\n'.join(lines)",
    )


class ExternalCounterReward:
    """Verify the harness result independently from the model response."""

    def score(self, task: Task, run: HarnessRun) -> RewardResult:
        if not run.eligible_for_training:
            return _infrastructure_result(run)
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
            return _infrastructure_result(run)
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


class _HumanEvalReward:
    """Shared HumanEval validation, grading, and result handling."""

    # Grader exit codes that mean the grader itself could not run.
    infrastructure_exit_codes: tuple[int, ...] = ()

    def __init__(self, *, timeout_seconds: int = 15) -> None:
        self.timeout_seconds = timeout_seconds

    def score(self, task: Task, run: HarnessRun) -> RewardResult:
        if not run.eligible_for_training:
            return _infrastructure_result(run)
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
        grader_path.write_text(
            self._grader_source(solution_path, entry_point, test_code),
            encoding="utf-8",
        )
        try:
            process = self._run_grader(grader_path, workspace)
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
        if process.returncode in self.infrastructure_exit_codes:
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

    def _grader_source(self, solution_path: PurePath, entry_point: str, test_code: str) -> str:
        return "\n".join(
            (
                *_fence_prelude(solution_path),
                "namespace = {}",
                "exec(compile(source, 'solution.py', 'exec'), namespace)",
                test_code,
                f"check(namespace[{entry_point!r}])",
                "",
            )
        )

    def _run_grader(
        self,
        grader_path: Path,
        workspace: Path,
    ) -> subprocess.CompletedProcess[str]:
        raise NotImplementedError


class HumanEvalReward(_HumanEvalReward):
    """Run hidden HumanEval tests in an isolated no-network container."""

    infrastructure_exit_codes = (125, 126, 127)

    def __init__(self, image: str, *, timeout_seconds: int = 15) -> None:
        super().__init__(timeout_seconds=timeout_seconds)
        self.image = image

    def _grader_source(
        self,
        solution_path: PurePath,
        entry_point: str,
        test_code: str,
    ) -> str:
        # The workspace is bind-mounted at /workspace in the container, so
        # the host path would not resolve inside it.
        container_path = PurePosixPath("/workspace") / solution_path.name
        return super()._grader_source(container_path, entry_point, test_code)

    def _run_grader(
        self,
        grader_path: Path,
        workspace: Path,
    ) -> subprocess.CompletedProcess[str]:
        command = (
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--user",
            "10001:10001",
            "--mount",
            f"type=bind,source={workspace.resolve()},target=/workspace,readonly",
            "--workdir",
            "/workspace",
            self.image,
            "python3",
            "/workspace/.trailrig_grade.py",
        )
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=self.timeout_seconds,
            check=False,
        )


class HostHumanEvalReward(_HumanEvalReward):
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

    def _grader_source(self, solution_path: PurePath, entry_point: str, test_code: str) -> str:
        allowed_imports = repr(sorted(self.ALLOWED_IMPORTS))
        return "\n".join(
            (
                "import ast",
                *_fence_prelude(solution_path),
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
        )

    def _run_grader(
        self,
        grader_path: Path,
        workspace: Path,
    ) -> subprocess.CompletedProcess[str]:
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
        return subprocess.run(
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


class SandboxHumanEvalReward(_HumanEvalReward):
    """Grade HumanEval inside the Go sandbox runtime without Docker.

    The workspace is mounted read-only, the network namespace is empty and a
    memory cap applies, so model-written code cannot reach the host network or
    exhaust the machine while it is being scored.
    """

    def __init__(
        self,
        sandbox_binary: str,
        *,
        timeout_seconds: int = 15,
        memory_bytes: int = 512 << 20,
    ) -> None:
        super().__init__(timeout_seconds=timeout_seconds)
        self.sandbox_binary = sandbox_binary
        self.memory_bytes = memory_bytes

    def _grader_source(
        self,
        solution_path: PurePath,
        entry_point: str,
        test_code: str,
    ) -> str:
        # The workspace is bind-mounted at /workspace inside the sandbox, so
        # the grader must open the container path rather than the host path.
        container_path = PurePosixPath("/workspace") / solution_path.name
        return super()._grader_source(container_path, entry_point, test_code)

    def _run_grader(
        self,
        grader_path: Path,
        workspace: Path,
    ) -> subprocess.CompletedProcess[str]:
        from trailrig.external.sandbox_eval import run_eval_in_sandbox

        return run_eval_in_sandbox(
            sandbox_binary=self.sandbox_binary,
            workspace=workspace,
            grader_path=grader_path,
            timeout_seconds=self.timeout_seconds,
            memory_bytes=self.memory_bytes,
        )


class SandboxPytestReward:
    """Run hidden pytest code against a workspace inside the Go sandbox."""

    def __init__(
        self,
        sandbox_binary: str,
        *,
        timeout_seconds: int = 30,
        memory_bytes: int = 512 << 20,
        pids: int = 128,
        cpu_quota: int = 100000,
        cpu_period: int = 100000,
        partial: bool = False,
    ) -> None:
        self.sandbox_binary = sandbox_binary
        self.timeout_seconds = timeout_seconds
        self.memory_bytes = memory_bytes
        self.pids = pids
        self.cpu_quota = cpu_quota
        self.cpu_period = cpu_period
        self.partial = partial

    def score(self, task: Task, run: HarnessRun) -> RewardResult:
        if not run.eligible_for_training:
            return _infrastructure_result(run)
        verification = task.payload.get("verification")
        if not isinstance(verification, dict):
            return RewardResult(
                total=0.0,
                success=False,
                metadata={"error": "verification must be an object"},
            )
        test_code = verification.get("test")
        if not isinstance(test_code, str) or not test_code.strip():
            return RewardResult(
                total=0.0,
                success=False,
                metadata={"error": "verification.test must be non-empty"},
            )
        support_files = verification.get("files", {})
        if not isinstance(support_files, dict):
            return RewardResult(
                total=0.0,
                success=False,
                metadata={"error": "verification.files must be an object"},
            )

        workspace = Path(run.workspace)
        grader_path = workspace / ".trailrig_pytest_grade.py"
        try:
            grader_path.write_text(
                self._grader_source(test_code, support_files),
                encoding="utf-8",
            )
            from trailrig.external.sandbox_eval import run_eval_in_sandbox

            completed = run_eval_in_sandbox(
                sandbox_binary=self.sandbox_binary,
                workspace=workspace,
                grader_path=grader_path,
                timeout_seconds=self.timeout_seconds,
                memory_bytes=self.memory_bytes,
                pids=self.pids,
                cpu_quota=self.cpu_quota,
                cpu_period=self.cpu_period,
                readonly_workspace=False,
            )
        except subprocess.TimeoutExpired:
            return RewardResult(
                total=-1.0,
                components={"infrastructure": -1.0},
                success=False,
                metadata={"error": "grader_timeout"},
            )
        except OSError as exc:
            return RewardResult(
                total=-1.0,
                components={"infrastructure": -1.0},
                success=False,
                metadata={"error": f"grader_infrastructure: {exc}"},
            )
        finally:
            grader_path.unlink(missing_ok=True)

        success = completed.returncode == 0
        partial_score = _pytest_pass_fraction(completed.stdout + completed.stderr)
        total = 1.0 if success else (partial_score if self.partial else 0.0)
        return RewardResult(
            total=total,
            components={
                "tests": 1.0 if success else 0.0,
                "partial_tests": partial_score,
            },
            success=success,
            metadata={
                "test_exit_code": completed.returncode,
                "partial_score": partial_score,
                "stdout": completed.stdout[-4000:],
                "stderr": completed.stderr[-4000:],
            },
        )

    def _grader_source(self, test_code: str, support_files: dict[object, object]) -> str:
        lines = [
            "import os",
            "import sys",
            "from pathlib import Path",
            "hidden = Path('/tmp/trailrig-hidden')",
            "hidden.mkdir(parents=True, exist_ok=True)",
            "test_path = hidden / 'test_hidden.py'",
            f"test_path.write_text({test_code!r}, encoding='utf-8')",
        ]
        for raw_name, raw_content in support_files.items():
            relative = PurePosixPath(str(raw_name))
            if (
                relative.is_absolute()
                or not relative.parts
                or any(part in ("", ".", "..") for part in relative.parts)
            ):
                raise OSError(f"unsafe hidden test file path: {raw_name}")
            target = "/tmp/trailrig-hidden/" + relative.as_posix()
            lines.extend(
                [
                    f"target = Path({target!r})",
                    "target.parent.mkdir(parents=True, exist_ok=True)",
                    f"target.write_text({str(raw_content)!r}, encoding='utf-8')",
                ]
            )
        lines.extend(
            [
                "sys.path.insert(0, '/workspace')",
                "os.chdir('/workspace')",
                "import pytest",
                "raise SystemExit(pytest.main(['-q', '-p', 'no:cacheprovider', str(test_path)]))",
            ]
        )
        return "\n".join(lines) + "\n"


def _pytest_pass_fraction(output: str) -> float:
    counts: dict[str, int] = {}
    for label in ("passed", "failed", "errors", "skipped", "xfailed", "xpassed"):
        match = re.search(rf"(\d+)\s+{label}\b", output)
        if match:
            counts[label] = int(match.group(1))
    passed = counts.get("passed", 0)
    total = sum(counts.values())
    return passed / total if total else 0.0
