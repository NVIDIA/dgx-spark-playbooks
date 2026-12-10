"""Run the shutdown entry point with fake processes; never close real apps."""
import shutil
import subprocess
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SHELL = shutil.which('powershell') or shutil.which('pwsh')


@pytest.mark.skipif(not SHELL, reason='PowerShell required')
@pytest.mark.parametrize('scenario', ['cancel', 'check', 'unload', 'remaining',
                                     'library', 'settings_only', 'vision_only', 'env_models'])
def test_shutdown(tmp_path, scenario):
    deploy = tmp_path / 'deploy'
    deploy.mkdir()
    # Use the existing interpreter for this otherwise isolated fake checkout.
    script = (ROOT / 'deploy/stop.ps1').read_text(encoding='utf-8')
    script = script.replace("$Python = Join-Path $Root '.venv\\Scripts\\python.exe'",
                            "$Python = '" + sys.executable.replace("'", "''") + "'")
    (deploy / 'stop.ps1').write_text(script, encoding='utf-8')
    (tmp_path / 'tools').mkdir()
    shutil.copyfile(ROOT / 'tools/model_config.py', tmp_path / 'tools/model_config.py')
    (tmp_path / 'data').mkdir()
    config = {'orchestrator': 'devstral-small-2:hermes-static', 'vision': 'gemma4:12b'}
    if scenario in ('settings_only', 'env_models'):
        config = {'num_ctx': 4096}
    elif scenario == 'vision_only':
        config = {'vision': 'test-vision:latest'}
    (tmp_path / 'data/model_config.json').write_text(json.dumps(config), encoding='utf-8')
    (tmp_path / '.env').write_text('LLM_MODEL=devstral-small-2:hermes-static\nVLM_MODEL=gemma4:12b\n')
    harness = tmp_path / 'test.ps1'
    harness.write_text(r'''
param($Scenario)
$ErrorActionPreference = 'Stop'
$global:DemoTestUnloaded = @()
function Get-CimInstance {
    if ($Scenario -in @('cancel', 'check')) {
        [pscustomobject]@{ Name='Resolve.exe'; ProcessId=123; ExecutablePath='C:\Resolve.exe' }
    }
    if ($Scenario -eq 'library' -and -not (Test-Path "$PSScriptRoot/data/index/library_stop.flag")) {
        [pscustomobject]@{ Name='python.exe'; ProcessId=456; ExecutablePath="$PSScriptRoot\.venv\Scripts\python.exe" }
    }
}
function Read-Host { if ($Scenario -eq 'library') { 'SAVED' } else { 'NO' } }
function Get-Process {
    if ($Scenario -eq 'library') { return [pscustomobject]@{MainWindowHandle=0} }
    throw 'Must not close a process before confirmation'
}
$script:Tick = 0
function Get-Date { $script:Tick += 31; ([datetime]'2026-09-28').AddSeconds($script:Tick) }
function Start-Sleep {}
function Get-NetTCPConnection { [pscustomobject]@{ LocalPort=11434 } }
function Invoke-RestMethod {
    param($Uri, $Method, $Body, $ContentType, $TimeoutSec)
    if ($Scenario -in @('cancel', 'check')) { throw 'Unexpected model request' }
    if ($Method -eq 'Post') {
        $request = $Body | ConvertFrom-Json
        if ($request.model -notin $ExpectedModels -or $request.keep_alive -ne 0) { throw 'Wrong unload' }
        $global:DemoTestUnloaded += $request.model
        return
    }
    $models = @([pscustomobject]@{name='unrelated-model'})
    foreach ($Name in $ExpectedModels) {
        if ($Name -notin $global:DemoTestUnloaded -or $Scenario -eq 'remaining') {
            $models += [pscustomobject]@{name=$Name}
        }
    }
    @{models=$models}
}
$ExpectedModels = @('devstral-small-2:hermes-static', 'gemma4:12b')
if ($Scenario -eq 'vision_only') { $ExpectedModels[1] = 'test-vision:latest' }
if ($Scenario -eq 'env_models') { $ExpectedModels = @('env-orch:latest', 'env-vision:latest') }
try {
    & "$PSScriptRoot/deploy/stop.ps1" -CheckOnly:($Scenario -eq 'check')
    if ($Scenario -in @('cancel', 'remaining')) { throw 'Expected failure' }
} catch {
    if ($Scenario -eq 'cancel' -and $_ -like '*Shutdown cancelled*') {
        if (Test-Path "$PSScriptRoot/data/index/library_stop.flag") { throw 'Cancelled shutdown wrote a stop signal' }
        exit 0
    }
    if ($Scenario -eq 'remaining' -and $_ -like '*remain loaded*') { exit 0 }
    throw
}
if ($Scenario -ne 'check' -and @(Compare-Object $ExpectedModels $global:DemoTestUnloaded).Count) {
    throw 'Configured models were not all unloaded'
}
if ($Scenario -in @('cancel', 'check') -and (Test-Path "$PSScriptRoot/data/index/library_stop.flag")) {
    throw 'Read-only or cancelled shutdown wrote a stop signal'
}
''', encoding='utf-8')
    env = os.environ.copy()
    for name in ('LLM_MODEL', 'VLM_MODEL'):
        env.pop(name, None)
    if scenario == 'env_models':
        env.update(LLM_MODEL='env-orch:latest', VLM_MODEL='env-vision:latest')
    result = subprocess.run([SHELL, '-NoProfile', '-NonInteractive', '-ExecutionPolicy',
                             'Bypass', '-File', str(harness), scenario],
                            capture_output=True, text=True, timeout=15, env=env)
    assert result.returncode == 0, result.stdout + result.stderr
