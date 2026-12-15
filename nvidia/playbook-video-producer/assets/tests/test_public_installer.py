"""Exercise installer delegation and failure handling without installing anything."""
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
POWERSHELL = shutil.which("powershell") or shutil.which("pwsh")
pytestmark = pytest.mark.skipif(not POWERSHELL, reason="PowerShell required")


def run_script(path, *args):
    return subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
         "-File", str(path), *map(str, args)],
        capture_output=True, text=True, timeout=30,
    )


def test_missing_explicit_python_does_not_install_system_python():
    result = run_script(ROOT / 'deploy/install.ps1', '-Python', 'nonexistent-python.exe')
    assert result.returncode != 0
    assert 'native ARM64 Python 3.14' in result.stderr


@pytest.mark.parametrize(('launcher_path', 'profile'), [
    ('hermes-agent/.hermes/bin/hermes.cmd', ''),
    ('bin/hermes.cmd', ''),
    ('bin/hermes.cmd', 'profiles/existing-profile'),
])
def test_public_python_discovery_does_not_copy_or_install(tmp_path, launcher_path, profile):
    home = tmp_path / 'public home'
    launcher = home / launcher_path
    launcher.parent.mkdir(parents=True)
    python = tmp_path / 'runtime/python.exe'
    python.parent.mkdir()
    python.touch()
    import json
    launcher.write_text(
        '@echo off\n'
        'if not "%~1"=="--print-runtime-command" exit /b 8\n'
        'if not "%~2"=="--module" exit /b 8\n'
        'if not "%~3"=="hermes_cli.main" exit /b 8\n'
        'echo ' + json.dumps([str(python), '-I', '-c', 'public runtime bootstrap']) + '\n')
    selected = home / profile
    selected.mkdir(parents=True, exist_ok=True)
    result = run_script(ROOT / 'deploy/hermes-python.ps1', '-CheckOnly', '-HermesHome', selected)
    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.strip()) == python
    assert not (home / 'vendor').exists()


@pytest.mark.parametrize('failure', ['exit', 'missing-python'])
def test_broken_public_launcher_does_not_select_stale_python(tmp_path, failure):
    launcher = tmp_path / 'bin/hermes.cmd'
    launcher.parent.mkdir()
    stale_python = tmp_path / 'hermes-agent/venv/Scripts/python.exe'
    stale_python.parent.mkdir(parents=True)
    stale_python.touch()
    response = 'exit /b 7' if failure == 'exit' else 'echo ["missing-python.exe", "-I"]'
    launcher.write_text('@echo off\n' + response + '\n')
    result = run_script(ROOT / 'deploy/hermes-python.ps1', '-CheckOnly', '-HermesHome', tmp_path)
    assert result.returncode != 0
    assert 'native ARM64 Python 3.14' in result.stderr
    assert str(stale_python) not in result.stdout


def test_missing_public_runtime_fails_without_using_internal_package(tmp_path):
    result = run_script(ROOT / 'deploy/hermes-python.ps1', '-CheckOnly', '-HermesHome', tmp_path)
    assert result.returncode != 0
    assert 'Public Hermes runtime not found' in result.stderr


@pytest.mark.parametrize('entry', ['install.ps1', 'setup-hermes.ps1'])
def test_python_checks_clear_host_package_paths(tmp_path, monkeypatch, entry):
    python = tmp_path / 'check-python.ps1'
    python.write_text(
        "if ($env:PYTHONPATH -or $env:PYTHONHOME -or $env:PYTHONNOUSERSITE -ne '1') { throw 'Host Python paths leaked' }\n"
        "Write-Output 'isolated Python check'\n$global:LASTEXITCODE = 0\n",
        encoding='utf-8')
    monkeypatch.setenv('PYTHONPATH', 'foreign-hermes-site-packages')
    monkeypatch.setenv('PYTHONHOME', 'foreign-python314')
    result = run_script(ROOT / 'deploy' / entry, '-Python', python, '-CheckOnly')
    assert result.returncode == 0, result.stderr
    assert 'isolated Python check' in result.stdout


@pytest.mark.parametrize('existing_hermes', ['project', 'other'])
def test_desktop_and_start_shortcuts_use_project_launcher(tmp_path, existing_hermes):
    root = tmp_path / 'checkout with spaces'
    deploy = root / 'deploy'
    deploy.mkdir(parents=True)
    shutil.copyfile(ROOT / 'deploy/create-hermes-shortcut.ps1', deploy / 'create-hermes-shortcut.ps1')
    (deploy / 'run-hermes.ps1').touch()
    desktop = root / 'vendor/hermes-agent/apps/desktop/release/win-arm64-unpacked/Hermes.exe'
    desktop.parent.mkdir(parents=True)
    desktop.touch()
    check = deploy / 'check.ps1'
    check.write_text('''param([string]$Kind)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$programs = Join-Path $root 'Start Menu'
$desktopDirectory = Join-Path $root 'Redirected Desktop'
$null = New-Item -ItemType Directory -Path $programs
$shell = New-Object -ComObject WScript.Shell
$legacyPath = Join-Path $programs 'Hermes.lnk'
$legacy = $shell.CreateShortcut($legacyPath)
$original = Join-Path $root 'other Hermes.exe'
if ($Kind -eq 'project') { $original = Join-Path $root 'vendor/hermes-agent/apps/desktop/release/win-arm64-unpacked/Hermes.exe' }
$legacy.TargetPath = $original
$legacy.Save()
& (Join-Path $PSScriptRoot 'create-hermes-shortcut.ps1') -ProgramsDirectory $programs -DesktopDirectory $desktopDirectory
& (Join-Path $PSScriptRoot 'create-hermes-shortcut.ps1') -ProgramsDirectory $programs -DesktopDirectory $desktopDirectory
$link = $shell.CreateShortcut((Join-Path $programs 'Video Producer - Hermes.lnk'))
$expected = '-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "' + (Join-Path $PSScriptRoot 'run-hermes.ps1') + '" -Desktop'
if ($link.Arguments -ne $expected -or $link.WorkingDirectory -ne $root) { throw 'Wrong launcher arguments or working directory' }
if ($link.TargetPath -notlike '*WindowsPowerShell*v1.0*powershell.exe') { throw 'Wrong shortcut target' }
$desktopLink = $shell.CreateShortcut((Join-Path $desktopDirectory 'Video Producer - Hermes.lnk'))
if ($desktopLink.Arguments -ne $expected -or $desktopLink.TargetPath -ne $link.TargetPath -or $desktopLink.WorkingDirectory -ne $root) { throw 'Desktop shortcut is not configured' }
$legacy = $shell.CreateShortcut($legacyPath)
if ($Kind -eq 'project' -and $legacy.Arguments -ne $expected) { throw 'Project shortcut not repaired' }
if ($Kind -eq 'other' -and $legacy.TargetPath -ne $original) { throw 'Unrelated shortcut changed' }
''', encoding='utf-8')
    result = run_script(check, existing_hermes)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("fail", [False, True])
def test_model_pulls_stop_on_failure(tmp_path, fail):
    log = tmp_path / "calls.txt"
    fake = tmp_path / "ollama.ps1"
    fake.write_text(
        "Add-Content -LiteralPath (Join-Path $PSScriptRoot 'calls.txt') -Value ($args -join ' ')\n"
        f"$global:LASTEXITCODE = {7 if fail else 0}\n",
        encoding="utf-8",
    )
    result = run_script(ROOT / "deploy/pull-models.ps1", "-Ollama", fake)
    calls = log.read_text().splitlines()
    if fail:
        assert result.returncode != 0
        assert calls == ["pull devstral-small-2"]
        assert "Ollama failed" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        assert calls[:2] == ["pull devstral-small-2", "pull gemma4:12b"]
        assert len(calls) == 4
        assert calls[2].startswith("create devstral-small-2:hermes -f ")
        assert calls[3].startswith("create devstral-small-2:hermes-static -f ")


@pytest.mark.parametrize("entry", ["install.ps1", "install-hermes.ps1"])
def test_check_only_delegates_without_installing(tmp_path, entry):
    shutil.copyfile(ROOT / "deploy" / entry, tmp_path / entry)
    (tmp_path / "setup-hermes.ps1").write_text(
        "param([string]$Python, [string]$HermesHome, [switch]$CheckOnly, [switch]$SkipModels, [switch]$SkipDesktop, [switch]$Bootstrap, [switch]$EditingOnly)\n"
        "if (-not $CheckOnly -or $Python -ne 'missing-python') { throw 'wrong delegation' }\n"
        "Write-Output 'checked without installation'\n",
        encoding="utf-8",
    )
    result = run_script(tmp_path / entry, "-CheckOnly", "-Python", "missing-python")
    assert result.returncode == 0, result.stderr
    assert "checked without installation" in result.stdout


def test_bootstrap_registers_skill_without_installing_runtime(tmp_path):
    shutil.copyfile(ROOT / 'deploy/bootstrap-hermes.ps1', tmp_path / 'bootstrap-hermes.ps1')
    (tmp_path / 'add-to-hermes.ps1').write_text(
        "param([string]$HermesHome)\n"
        "if ($HermesHome -ne 'selected-home') { throw 'wrong profile' }\n"
        "Write-Output 'bootstrap delegated'\n", encoding='utf-8')
    result = run_script(tmp_path / 'bootstrap-hermes.ps1', '-HermesHome', 'selected-home')
    assert result.returncode == 0, result.stderr
    assert 'bootstrap delegated' in result.stdout


def test_register_setup_skill_in_existing_profile(tmp_path):
    home = tmp_path / 'existing profile'
    home.mkdir()
    config = home / 'config.yaml'
    config.write_text('model: keep-my-model\n', encoding='utf-8')
    for _ in range(2):
        result = run_script(ROOT / 'deploy/add-to-hermes.ps1', '-HermesHome', home)
        assert result.returncode == 0, result.stderr
    assert config.read_text() == 'model: keep-my-model\n'
    skill = home / 'skills/video-producer-setup'
    assert (skill / 'SKILL.md').is_file()
    assert Path((skill / 'project-root.txt').read_text()) == ROOT


@pytest.mark.parametrize('override', ['default', 'environment', 'explicit'])
def test_registration_uses_public_home(tmp_path, override):
    harness = tmp_path / 'register.ps1'
    script = str(ROOT / 'deploy/add-to-hermes.ps1').replace("'", "''")
    environment = str(tmp_path / 'environment-home').replace("'", "''") if override in ('environment', 'explicit') else ''
    argument = " -HermesHome (Join-Path $PSScriptRoot 'explicit-home')" if override == 'explicit' else ''
    harness.write_text(f'''$ErrorActionPreference = 'Stop'
$env:HERMES_HOME = '{environment}'
$env:HERMES_DATA_DIR_SUFFIX = '-internal-test'
$env:LOCALAPPDATA = $PSScriptRoot
function Get-AppxPackage {{ throw 'Public setup must not inspect internal packages' }}
& '{script}'{argument}
''', encoding='utf-8')
    result = run_script(harness)
    assert result.returncode == 0, result.stderr
    expected = {'default': 'hermes', 'environment': 'environment-home', 'explicit': 'explicit-home'}[override]
    assert (tmp_path / expected / 'skills/video-producer-setup/SKILL.md').is_file()
    assert not (tmp_path / 'hermes-internal-test').exists()


def test_bootstrap_model_pull_excludes_vision(tmp_path):
    fake = tmp_path / 'ollama.ps1'
    fake.write_text(
        "Add-Content -LiteralPath (Join-Path $PSScriptRoot 'calls.txt') -Value ($args -join ' ')\n"
        "$global:LASTEXITCODE = 0\n", encoding='utf-8')
    result = run_script(ROOT / 'deploy/pull-models.ps1', '-Ollama', fake, '-DriverOnly')
    assert result.returncode == 0, result.stderr
    calls = (tmp_path / 'calls.txt').read_text().splitlines()
    assert len(calls) == 3
    assert calls[0] == 'pull devstral-small-2'
    assert all('gemma' not in call for call in calls)
    assert calls[-1].startswith('create devstral-small-2:hermes-static ')
