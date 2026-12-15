"""Validate the complete plugin skill catalog against the tool registry."""
from pathlib import Path
import pytest
import re
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import gen_skills


def test_full_skill_catalog_metadata():
    skills = list((ROOT / "skills").rglob("SKILL.md"))
    names = set()
    for path in skills:
        text = path.read_text(encoding="utf-8")
        match = re.match(r"\A---\r?\n(.*?)\r?\n---\r?\n", text, re.S)
        assert match, path
        metadata = yaml.safe_load(match.group(1))
        assert metadata["name"] == path.parent.name
        assert isinstance(metadata["description"], str) and metadata["description"]
        assert metadata["name"] not in names
        names.add(metadata["name"])
    assert {"find-something-in-a-clip", "reframe-9x16"} <= names


def test_generated_catalog_matches_registry(tmp_path, monkeypatch):
    import agent_core

    monkeypatch.setattr(gen_skills, "GENERATED_DIR", str(tmp_path))
    gen_skills.main()
    expected = {gen_skills._slug(entry["function"]["name"]) for entry in agent_core.TOOLS}
    actual = ROOT / "skills"
    generated = {p.parent.name for p in actual.glob("*/SKILL.md")
                 if "generated_from:" in p.read_text(encoding="utf-8")}
    assert generated == expected
    assert not (actual / "_generated").exists()
    assert set(agent_core.DISPATCH) == {entry["function"]["name"] for entry in agent_core.TOOLS}
    for entry in agent_core.TOOLS:
        fn = entry["function"]
        name = gen_skills._slug(fn["name"])
        text = (actual / name / "SKILL.md").read_text(encoding="utf-8")
        assert text == (tmp_path / name / "SKILL.md").read_text(encoding="utf-8")
        metadata = yaml.safe_load(text.split("---", 2)[1])
        assert metadata["description"] == fn.get("description", "").strip()
        assert metadata["when_to_use"] == fn.get("description", "").strip()


def test_generation_preserves_authored_skill_on_name_collision(tmp_path, monkeypatch):
    import agent_core

    name = gen_skills._slug(agent_core.TOOLS[0]["function"]["name"])
    skill = tmp_path / name / "SKILL.md"
    skill.parent.mkdir()
    skill.write_text("Hand-authored recipe", encoding="utf-8")
    monkeypatch.setattr(gen_skills, "GENERATED_DIR", str(tmp_path))
    with pytest.raises(RuntimeError, match="refusing to overwrite"):
        gen_skills.main()
    assert skill.read_text(encoding="utf-8") == "Hand-authored recipe"


def test_generation_succeeds_when_temp_directory_is_on_another_drive(tmp_path, monkeypatch):
    def cross_drive(*args):
        raise ValueError('path is on another drive')
    monkeypatch.setattr(gen_skills, 'GENERATED_DIR', str(tmp_path))
    monkeypatch.setattr(gen_skills.os.path, 'relpath', cross_drive)
    written = gen_skills.main()
    assert len(written) == len(list(tmp_path.glob('*/SKILL.md')))
