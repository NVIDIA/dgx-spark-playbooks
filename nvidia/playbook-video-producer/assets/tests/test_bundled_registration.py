"""Registration must preserve a different existing checkout, including paths with spaces."""
from pathlib import Path
import shutil
import subprocess
import pytest
ROOT = Path(__file__).resolve().parents[1]
PS = shutil.which("powershell") or shutil.which("pwsh")
pytestmark = pytest.mark.skipif(not PS, reason="PowerShell required")

def test_registration_preserves_other_checkout(tmp_path):
    bundle = tmp_path / "playbooks with spaces" / "assets"
    shutil.copytree(ROOT / "deploy", bundle / "deploy")
    home = tmp_path / "hermes home"
    skill = home / "skills/video-producer-setup"
    skill.mkdir(parents=True)
    (skill / "project-root.txt").write_text(str(tmp_path / "original demo"))
    (skill / "SKILL.md").write_text("customized skill")
    result = subprocess.run([PS, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(bundle / "deploy/add-to-hermes.ps1"), "-HermesHome", str(home)], capture_output=True, text=True)
    assert result.returncode != 0
    assert (skill / "SKILL.md").read_text() == "customized skill"
    assert not (home / "skills/video-producer-remove").exists()

def test_registration_uses_nested_root(tmp_path):
    bundle = tmp_path / "playbooks with spaces" / "assets"
    shutil.copytree(ROOT / "deploy", bundle / "deploy")
    home = tmp_path / "hermes home"
    result = subprocess.run([PS, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(bundle / "deploy/add-to-hermes.ps1"), "-HermesHome", str(home)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    for name in ("video-producer-setup", "video-producer-remove"):
        assert Path((home / "skills" / name / "project-root.txt").read_text()) == bundle


def test_removal_refuses_other_registered_checkout(tmp_path):
    home = tmp_path / "hermes home"
    skill = home / "skills/video-producer-setup"
    skill.mkdir(parents=True)
    marker = skill / "project-root.txt"
    old = str(tmp_path / "original demo")
    marker.write_text(old)
    result = subprocess.run([PS, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(ROOT / "review-tools/Remove-VideoProducer.ps1"), "-Repo", str(ROOT), "-HermesHome", str(home), "-Scope", "Unregister", "-Keep", "shortcuts", "-SkipProcessCheck", "-NoNotify"], capture_output=True, text=True)
    assert result.returncode != 0
    assert "another checkout" in result.stderr
    assert marker.read_text() == old
