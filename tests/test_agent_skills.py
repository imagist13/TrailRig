"""Tests for loading .agent Agent Skills and injecting them into recipes."""

from __future__ import annotations

from pathlib import Path

import pytest

from trailrig.agent.recipes import apply_recipe
from trailrig.agent.skills import load_skills

MANIFEST = """\
---
name: demo-skill
description: Demo skill used by unit tests.
---

# Demo
"""


def _write_skill(root: Path, name: str = "demo-skill", manifest: str = MANIFEST) -> Path:
    skill = root / name
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(manifest, encoding="utf-8")
    return skill


def test_load_skills_returns_manifest_and_supporting_files(tmp_path: Path) -> None:
    skill = _write_skill(tmp_path)
    references = skill / "references"
    references.mkdir()
    (references / "notes.md").write_text("notes", encoding="utf-8")
    (skill / ".hidden").write_text("ignored", encoding="utf-8")

    files = load_skills(tmp_path)

    assert files == {
        "demo-skill/SKILL.md": MANIFEST,
        "demo-skill/references/notes.md": "notes",
    }


def test_missing_skills_root_is_empty(tmp_path: Path) -> None:
    assert load_skills(tmp_path / "absent") == {}


def test_skill_without_manifest_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "demo-skill").mkdir()
    with pytest.raises(ValueError, match="has no SKILL.md"):
        load_skills(tmp_path)


def test_skill_without_frontmatter_is_rejected(tmp_path: Path) -> None:
    _write_skill(tmp_path, manifest="# no frontmatter\n")
    with pytest.raises(ValueError, match="must start with --- frontmatter"):
        load_skills(tmp_path)


def test_skill_name_must_match_its_directory(tmp_path: Path) -> None:
    _write_skill(tmp_path, name="other-name")
    with pytest.raises(ValueError, match="must match"):
        load_skills(tmp_path)


def test_skill_requires_a_description(tmp_path: Path) -> None:
    _write_skill(
        tmp_path,
        manifest="---\nname: demo-skill\ndescription:\n---\n\n# Demo\n",
    )
    with pytest.raises(ValueError, match="empty description"):
        load_skills(tmp_path)


def test_pi_recipe_places_skills_in_the_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    node = tmp_path / "node"
    node.write_text("", encoding="utf-8")
    monkeypatch.setattr(
        "trailrig.agent.recipes.locate_pi_cli",
        lambda: (str(node), str(tmp_path / "cli.js")),
    )
    recipe = apply_recipe("pi", image_mode=False, skill_files={"demo-skill/SKILL.md": MANIFEST})
    assert recipe["files"] == {"/workspace/.agents/skills/demo-skill/SKILL.md": MANIFEST}


def test_claude_recipe_places_skills_in_its_config_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli = tmp_path / "bin" / "claude"
    cli.parent.mkdir()
    cli.write_text("", encoding="utf-8")
    monkeypatch.setattr("trailrig.agent.recipes._locate_cli", lambda recipe, name: str(cli))
    recipe = apply_recipe(
        "claude_code", image_mode=False, skill_files={"demo-skill/SKILL.md": MANIFEST}
    )
    assert recipe["files"]["/workspace/.trailrig/claude/skills/demo-skill/SKILL.md"] == MANIFEST


def test_codex_recipe_places_skills_under_its_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli = tmp_path / "bin" / "codex"
    cli.parent.mkdir()
    cli.write_text("", encoding="utf-8")
    monkeypatch.setattr("trailrig.agent.recipes._locate_cli", lambda recipe, name: str(cli))
    recipe = apply_recipe(
        "codex",
        image_mode=False,
        gateway_url="http://127.0.0.1:8080/v1",
        skill_files={"demo-skill/SKILL.md": MANIFEST},
    )
    assert recipe["env"]["HOME"] == "/workspace/.trailrig/codex-home"
    assert (
        recipe["files"]["/workspace/.trailrig/codex-home/.agents/skills/demo-skill/SKILL.md"]
        == MANIFEST
    )
