"""A failed prerequisite check must not create a Video Producer profile."""
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
POWERSHELL = shutil.which('powershell') or shutil.which('pwsh')


@pytest.mark.skipif(not POWERSHELL, reason='PowerShell required')
@pytest.mark.parametrize('entry', ['setup-hermes.ps1', 'install.ps1'])
def test_failed_prerequisites_stop_before_environment_and_profile_creation(tmp_path, entry):
    deploy = tmp_path / 'deploy'
    deploy.mkdir()
    for name in ('setup-hermes.ps1', 'hermes-home.ps1', 'install.ps1'):
        shutil.copyfile(ROOT / 'deploy' / name, deploy / name)
    python = tmp_path / 'python.ps1'
    python.write_text('''Add-Content -LiteralPath (Join-Path $PSScriptRoot 'calls.txt') -Value ($args -join ' ')
$global:LASTEXITCODE = 0
if ($args[0] -eq 'deploy/check_reviewer.py') {
    Write-Output 'Ollama prerequisite missing: https://ollama.com/download/windows'
    $global:LASTEXITCODE = 9
}
''', encoding='utf-8')
    home = tmp_path / 'hermes'
    harness = deploy / 'check.ps1'
    harness.write_text('''param([string]$Entry, [string]$Python, [string]$HermesHome)
$ErrorActionPreference = 'Stop'
function Test-Path {
    param([string]$Path, [string]$LiteralPath)
    if ($Path -like '*DaVinci Resolve*ResolveMCP.exe') { return $true }
    if ($LiteralPath) { return Microsoft.PowerShell.Management\\Test-Path -LiteralPath $LiteralPath }
    return Microsoft.PowerShell.Management\\Test-Path $Path
}
function Start-Process { throw 'Unexpected service start' }
function Stop-Process { throw 'Unexpected service stop' }
function Invoke-WebRequest { throw 'Unexpected prerequisite download' }
& (Join-Path $PSScriptRoot $Entry) -Python $Python -HermesHome $HermesHome
''', encoding='utf-8')
    result = subprocess.run(
        [POWERSHELL, '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass',
         '-File', str(harness), '-Entry', entry, '-Python', str(python),
         '-HermesHome', str(home)], capture_output=True, text=True, timeout=30,
    )
    assert result.returncode != 0
    assert 'Ollama prerequisite missing: https://ollama.com/download/windows' in result.stdout
    calls = (tmp_path / 'calls.txt').read_text().splitlines()
    assert len(calls) == (3 if entry == 'install.ps1' else 2)
    assert calls[-1].startswith('deploy/check_reviewer.py --skip-project-python')
    assert not (tmp_path / '.venv').exists()
    assert not (home / 'profiles/video-producer').exists()
