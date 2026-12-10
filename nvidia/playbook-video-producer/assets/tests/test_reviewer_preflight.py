"""Reviewer setup must reject the wrong architecture/version before changing a machine."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_reviewer", ROOT / "deploy/check_reviewer.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize('default_exists', [True, False])
def test_preflight_uses_default_ollama_then_path(monkeypatch, tmp_path, default_exists):
    local = tmp_path / 'Local AppData'
    default = local / 'Programs/Ollama/ollama.exe'
    alternate = tmp_path / 'existing Ollama/ollama.exe'
    alternate.parent.mkdir()
    alternate.touch()
    if default_exists:
        default.parent.mkdir(parents=True)
        default.touch()
    monkeypatch.setenv('LOCALAPPDATA', str(local))
    monkeypatch.setattr(module.shutil, 'which', lambda name: str(alternate) if name == 'ollama.exe' else 'git.exe')
    monkeypatch.setattr(module, 'inspect_pe', lambda path: {'path': str(path), 'native': True})
    calls = []
    def version(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout='ollama version is 0.34.3', stderr='')
    monkeypatch.setattr(module.subprocess, 'run', version)
    report = module.check(tmp_path)
    expected = default if default_exists else alternate
    assert [str(expected), '--version'] in calls
    assert next(row for row in report['checks'] if row['component'] == 'Ollama')['image']['path'] == str(expected)


def test_preflight_reports_native_toolchain_and_hybrid_resolve(monkeypatch, tmp_path):
    def inspect(path):
        hybrid = Path(path).name == "Resolve.exe"
        return {"path": str(path), "native": not hybrid,
                "architecture": "ARM64EC/ARM64X" if hybrid else "ARM64"}
    monkeypatch.setattr(module, "inspect_pe", inspect)
    monkeypatch.setattr(module.sys, "version_info", (3, 14))
    monkeypatch.setattr(module.shutil, "which", lambda name: "git.exe")
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=0, stdout="ollama version is 0.34.3", stderr=""))
    report = module.check(tmp_path)
    assert report["passed"]
    assert not report["resolve_editor"]["native"]
    assert list(tmp_path.iterdir()) == []  # Check-only does not create config, downloads, or environments.

    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=0, stdout="ollama version is 0.34.2", stderr="Warning: client version is 0.34.3"))
    report = module.check(tmp_path)
    assert not report["passed"]
    assert next(c for c in report["checks"] if c["component"] == "Ollama version")["version"] == "0.34.2"

    monkeypatch.setattr(module, "inspect_pe", lambda p: {"path": str(p), "native": False, "architecture": "AMD64"})
    assert not module.check(tmp_path)["passed"]


def test_missing_ollama_is_actionable(monkeypatch, tmp_path):
    monkeypatch.setattr(module, "inspect_pe", lambda p: {"path": str(p), "native": False, "error": "missing"})
    def missing(*args, **kwargs):
        raise FileNotFoundError("ollama missing")
    monkeypatch.setattr(module.subprocess, "run", missing)
    report = module.check(tmp_path)
    assert not report["passed"]
    row = next(c for c in report["checks"] if c["component"] == "Ollama version")
    assert "Install and start" in row["action"]
    assert "https://ollama.com/download/windows" in row["action"]
    architecture = next(c for c in report["checks"] if c["component"] == "Ollama")
    assert "https://ollama.com/download/windows" in architecture["action"]


@pytest.mark.parametrize(('output', 'exit_code', 'passed'), [
    ('ollama version is 0.34.2', 0, False),
    ('ollama version is 0.34.3', 0, True),
    ('ollama version is 0.34.4', 0, True),
    ('ollama version is 0.100.0', 0, True),
    ('ollama version is 0.34.1\nWarning: client version is 0.34.3', 0, False),
    ('Warning: could not connect to a running Ollama instance\nWarning: client version is 0.34.3', 0, False),
    ('ollama version is 0.34.3', 1, False),
    ('ollama version is 0.34.3-rc1', 0, False),
])
def test_ollama_requires_running_stable_minimum_version(monkeypatch, tmp_path, output, exit_code, passed):
    monkeypatch.setattr(module, 'inspect_pe', lambda p: {'native': True})
    monkeypatch.setattr(module.subprocess, 'run', lambda *a, **k: SimpleNamespace(
        returncode=exit_code, stdout=output, stderr=''))
    row = next(c for c in module.check(tmp_path)['checks'] if c['component'] == 'Ollama version')
    assert row['passed'] is passed
    assert row['minimum'] == '0.34.3'


def test_existing_old_environment_is_blocked_before_setup(monkeypatch, tmp_path):
    python = tmp_path / ".venv/Scripts/python.exe"
    python.parent.mkdir(parents=True)
    python.touch()
    monkeypatch.setattr(module, "inspect_pe", lambda p: {"native": True})
    monkeypatch.setattr(module.subprocess, "run", lambda args, **k: SimpleNamespace(
        returncode=0, stdout="Python 3.12.9" if args[0] == str(python) else "ollama version is 0.34.3", stderr=""))
    report = module.check(tmp_path)
    row = next(c for c in report["checks"] if c["component"] == "Project Python version")
    assert not row["passed"]
    assert "Recreate the environment" in row["action"]


def test_installed_check_requires_missing_whisper_libraries(monkeypatch, tmp_path):
    monkeypatch.setattr(module, "inspect_pe", lambda p: {"native": Path(p).suffix != ".dll"})
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=0, stdout="Python 3.14.7", stderr=""))
    report = module.check(tmp_path, installed=True)
    for name in ("whisper.dll", "ggml-cuda.dll", "cublas64_13.dll"):
        row = next(c for c in report["checks"] if c["component"] == f"Whisper DLL {name}")
        assert not row["passed"]


def test_installed_check_rejects_crashing_native_ffmpeg(monkeypatch, tmp_path):
    monkeypatch.setattr(module, 'inspect_pe', lambda p: {'native': True})
    monkeypatch.setattr(module.subprocess, 'run', lambda *a, **k: SimpleNamespace(
        returncode=0, stdout='ollama version is 0.34.3', stderr=''))
    monkeypatch.setattr(module, 'probe_version', lambda p: {
        'passed': False, 'exit_code': 3221225477, 'error': 'startup crash'})
    report = module.check(tmp_path, installed=True)
    for name in ('FFmpeg', 'ffprobe'):
        assert next(c for c in report['checks'] if c['component'] == name)['passed']
        assert not next(c for c in report['checks'] if c['component'] == name + ' startup')['passed']
    assert not report['passed']
