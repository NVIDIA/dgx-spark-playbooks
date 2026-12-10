"""Conflicting installation routes must fail before entering any installation phase."""
import json
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
PS = shutil.which('powershell')
pytestmark = pytest.mark.skipif(not PS, reason='Windows PowerShell required')


@pytest.mark.parametrize('entry', ['setup-hermes.ps1', 'install.ps1'])
@pytest.mark.parametrize('selection', ['explicit', 'environment', 'default'])
def test_symlink_install_conflict_precedes_runtime_environment_and_configuration(tmp_path, entry, selection):
    deploy = tmp_path / 'deploy'
    deploy.mkdir()
    for name in ['setup-hermes.ps1', 'install.ps1', 'hermes-home.ps1']:
        shutil.copyfile(ROOT / 'deploy' / name, deploy / name)
    home = tmp_path / 'hermes'
    profile = home / 'profiles/video-producer/config.yaml'
    profile.parent.mkdir(parents=True)
    profile.write_text('model: preserve-profile\n')
    config = home / 'config.yaml'
    config.write_text('model: preserve-main\n')
    settings = tmp_path / '.env'
    settings.write_text('LLM_MODEL=preserve-project\n')
    python = tmp_path / 'stub-python.ps1'
    python.write_text('''Add-Content -LiteralPath (Join-Path $PSScriptRoot 'python-calls.txt') -Value ($args -join ' ')
$global:LASTEXITCODE = 0
''')
    harness = tmp_path / 'check.ps1'
    harness.write_text('''param($Entry, $PythonPath, $SelectedHome, $Selection)
$ErrorActionPreference = 'Stop'
$env:LOCALAPPDATA = $PSScriptRoot
$env:HERMES_HOME = if ($Selection -eq 'environment') { $SelectedHome } else { '' }
$env:PYTHONPATH = 'preserve-host-path'
$env:PYTHONHOME = 'preserve-host-home'
$env:PYTHONNOUSERSITE = 'preserve-host-isolation'
$options = @{ Python=$PythonPath; SymlinkRoute=$true }
if ($Selection -eq 'explicit') {
  $env:HERMES_HOME = Join-Path $PSScriptRoot 'different-home'
  $options.HermesHome = $SelectedHome
}
$failure = $null
try { & $Entry @options | Out-Null } catch { $failure = $_.Exception.Message }
@{ Failure=$failure; PythonPath=$env:PYTHONPATH; PythonHome=$env:PYTHONHOME; Isolation=$env:PYTHONNOUSERSITE } | ConvertTo-Json -Compress
''')
    result = subprocess.run([PS, '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass',
                             '-File', str(harness), str(deploy / entry), str(python), str(home), selection],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    snapshot = json.loads(result.stdout.splitlines()[-1])
    assert not (tmp_path / 'python-calls.txt').exists(), snapshot
    assert snapshot['Failure'] and 'Choose one setup route' in snapshot['Failure'], snapshot
    assert snapshot['PythonPath'] == 'preserve-host-path'
    assert snapshot['PythonHome'] == 'preserve-host-home'
    assert snapshot['Isolation'] == 'preserve-host-isolation'
    assert profile.read_text() == 'model: preserve-profile\n'
    assert config.read_text() == 'model: preserve-main\n'
    assert settings.read_text() == 'LLM_MODEL=preserve-project\n'
    assert not (tmp_path / '.venv').exists()
    assert not (tmp_path / 'data').exists()
