"""Safety regressions use fake Resolve objects and isolated PowerShell processes only."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from resolve_bridge.reset_tutorial_resolve import RESET_BODY

ROOT = Path(__file__).resolve().parents[1]
PS = shutil.which('powershell')
windows = pytest.mark.skipif(not PS, reason='Windows PowerShell required')


class Project:
    def __init__(self, name):
        self.name = name
        self.calls = []

    def GetName(self):
        return self.name

    def GetMediaPool(self):
        self.calls.append('media-pool')
        return self

    def GetRootFolder(self):
        return self

    def GetSubFolderList(self):
        return []

    def GetTimelineCount(self):
        return 1

    def GetTimelineByIndex(self, index):
        return SimpleNamespace(GetName=lambda: 'Robots')

    def DeleteTimelines(self, timelines):
        self.calls.append('delete-timelines')
        return True

    def SetCurrentFolder(self, folder):
        self.calls.append('set-folder')


def reset(project, load, names=()):
    pm = SimpleNamespace(LoadProject=load, GetProjectListInCurrentFolder=lambda: names)
    ns = dict(resolve=SimpleNamespace(GetProjectManager=lambda: pm), project=project,
              args=dict(project='Tutorial', delete_timeline_markers=['Robots']))
    exec(RESET_BODY, ns)
    return ns['result']


@pytest.mark.parametrize('failure', ['missing', 'wrong-project', 'unnamed-project'])
def test_reset_never_mutates_when_target_cannot_be_verified(failure):
    original = Project('My Edit')
    loaded = {'missing': None, 'wrong-project': Project('Other'), 'unnamed-project': Project(None)}[failure]
    try:
        result = reset(original, lambda name: loaded, ['tutorial'])
    except Exception as exc:
        result = {'error': str(exc)}
    assert original.calls == []
    assert loaded is None or loaded.calls == []
    assert result.get('error'), result


def test_reset_preserves_case_insensitive_load_and_successful_cleanup():
    original, tutorial = Project('My Edit'), Project('tutorial')
    loads = []

    def load(name):
        loads.append(name)
        return tutorial if name == 'tutorial' else None

    result = reset(original, load, ['Different', 'tutorial'])
    assert loads == ['Tutorial', 'tutorial']
    assert result['project'] == 'tutorial'
    assert result['deleted_timelines'] == ['Robots']
    assert original.calls == []
    assert tutorial.calls == ['media-pool', 'delete-timelines', 'set-folder']


def ps(tmp_path, source, *args):
    harness = tmp_path / 'harness.ps1'
    harness.write_text(source, encoding='utf-8')
    return subprocess.run([PS, '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass',
                           '-File', str(harness), *map(str, args)], capture_output=True, text=True, timeout=30)


@windows
def test_invalid_explicit_repo_never_falls_back_to_registered_checkout(tmp_path):
    home, repo = tmp_path / 'home', tmp_path / 'registered'
    marker = home / 'skills/video-producer-setup/project-root.txt'
    marker.parent.mkdir(parents=True)
    (repo / 'deploy').mkdir(parents=True)
    (repo / 'deploy/install.ps1').touch()
    marker.write_text(str(repo))
    result = ps(tmp_path, '''param($Common, $HomePath, $BadRepo)
$ErrorActionPreference = 'Stop'
. $Common
Find-Repo $BadRepo $HomePath
''', ROOT / 'review-tools/VpCommon.ps1', home, tmp_path / 'typo')
    assert result.returncode != 0, result.stdout
    assert 'Repo' in result.stderr
    assert (repo / 'deploy/install.ps1').exists()


@windows
@pytest.mark.parametrize(('scope', 'remove', 'keep'), [
    ('Full', '', 'derived-models'), ('', 'devstral', 'DERIVED-MODELS'),
    ('', 'ollama-data', 'derived-models'), ('', 'ollama-data', 'devstral'),
    ('', 'ollama-data', 'gemma'), ('', 'data', 'project-settings'),
])
def test_removal_rejects_broader_component_that_would_remove_kept_component(tmp_path, scope, remove, keep):
    result = ps(tmp_path, '''param($Components, $ScopeName, $RemoveList, $KeepList)
$ErrorActionPreference = 'Stop'
. $Components
Resolve-VpSelection $ScopeName $RemoveList $KeepList $false $false
''', ROOT / 'review-tools/VpComponents.ps1', scope, remove, keep)
    assert result.returncode != 0, result.stdout
    assert 'Keep' in result.stderr


@windows
def test_setup_run_wrapper_delivers_complete_array_to_real_python(tmp_path):
    receipt = tmp_path / 'python receipt.py'
    receipt.write_text('import json,sys; print(json.dumps(sys.argv[1:]))')
    result = ps(tmp_path, '''param($Setup, $PythonPath, $Receipt)
$ErrorActionPreference = 'Stop'
$tokens = $null; $errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile($Setup, [ref]$tokens, [ref]$errors)
$run = $ast.Find({ param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Run' }, $true)
Invoke-Expression $run.Extent.Text
Run $PythonPath @($Receipt, '-m', 'pip', 'install', '--no-compile', '--only-binary=:all:', '-r', 'requirements with spaces.txt')
''', ROOT / 'deploy/setup-hermes.ps1', sys.executable, receipt)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == ['-m', 'pip', 'install', '--no-compile', '--only-binary=:all:', '-r', 'requirements with spaces.txt']


@windows
@pytest.mark.parametrize('check', [False, True])
def test_symlink_route_conflict_stops_before_project_or_config_writes(tmp_path, check):
    deploy = tmp_path / 'deploy'
    deploy.mkdir()
    shutil.copy(ROOT / 'deploy/setup-symlink-route.ps1', deploy)
    (deploy / 'hermes-home.ps1').write_text('param($HermesHome)\n$HermesHome')
    (deploy / 'run_mcp.py').touch()
    (deploy / 'configure_hermes.py').write_text('raise RuntimeError("unexpected project mutation")')
    python = tmp_path / '.venv/Scripts/python.exe'
    python.parent.mkdir(parents=True)
    python.touch()
    home = tmp_path / 'home'
    (home / 'profiles/video-producer').mkdir(parents=True)
    config = home / 'config.yaml'
    config.write_text('model: unchanged\n')
    result = ps(tmp_path, '''param($Entry, $HermesPath, $CheckFlag, $PythonPath)
# Trap all Python entry points: this is a route-conflict preflight, never an installation.
Set-Item -LiteralPath "Function:$PythonPath" -Value {
  Add-Content -LiteralPath (Join-Path $PSScriptRoot 'python-calls.txt') -Value ($args -join ' ')
  $global:LASTEXITCODE = 0
}
& $Entry -HermesHome $HermesPath -Check:($CheckFlag -eq '1')
''', deploy / 'setup-symlink-route.ps1', home, '1' if check else '0', python)
    assert result.returncode == (0 if check else 1), result.stdout + result.stderr
    assert 'profile' in result.stdout + result.stderr
    if not check:
        assert not (tmp_path / 'python-calls.txt').exists()
        assert 'Choose one setup route' in result.stderr
    assert config.read_text() == 'model: unchanged\n'
    assert not (tmp_path / '.env').exists()
    assert not (tmp_path / 'data').exists()
    assert not (tmp_path / '.agents').exists()


@windows
@pytest.mark.parametrize('failure', ['none', 'activation', 'read-timeout'])
def test_show_resolve_restores_foreground_lock_and_thread_attachment(tmp_path, failure):
    result = ps(tmp_path, '''param($Entry, $Failure)
Add-Type @'
using System;
using System.Collections.Generic;
public class VpWin {
  public static List<string> Events = new List<string>();
  public static bool ReadOk = true;
  public static bool GetForegroundLockTimeout(uint a, uint b, ref uint c, uint d) { Events.Add("get"); c = 200000; return ReadOk; }
  public static bool SystemParametersInfo(uint a, uint b, IntPtr c, uint d) { Events.Add("set:" + c.ToInt64()); return true; }
  public static bool SetForegroundWindow(IntPtr h) { return true; }
  public static IntPtr SetActiveWindow(IntPtr h) { return h; }
  public static bool ShowWindow(IntPtr h, int n) { return true; }
  public static bool IsIconic(IntPtr h) { return false; }
  public static bool BringWindowToTop(IntPtr h) { return true; }
  public static IntPtr GetForegroundWindow() { return (IntPtr)2; }
  public static uint GetWindowThreadProcessId(IntPtr h, IntPtr p) { return (uint)h.ToInt32(); }
  public static bool AttachThreadInput(uint a, uint b, bool attach) { Events.Add("attach:" + attach.ToString().ToLower()); return true; }
}
'@
[VpWin]::ReadOk = $Failure -ne 'read-timeout'
function Add-Type { }
function Get-Process { [pscustomobject]@{ ProcessName='Resolve'; MainWindowHandle=[IntPtr]1; MainWindowTitle='Test'; Id=1 } }
function New-Object {
  if ($Failure -eq 'activation') { throw 'activation failed' }
  $shell = [pscustomobject]@{}
  $shell | Add-Member -MemberType ScriptMethod -Name AppActivate -Value { param($id) $true }
  $shell
}
try { . $Entry | Out-Null } catch { }
ConvertTo-Json -InputObject @([VpWin]::Events) -Compress
''', ROOT / 'deploy/show_resolve.ps1', failure)
    assert result.returncode == 0, result.stderr
    events = json.loads(result.stdout)
    if failure == 'read-timeout':
        assert 'set:0' not in events
        assert not any(event.startswith('set:') for event in events)
    else:
        assert events[0:2] == ['get', 'set:0']
        assert events[-2:] == ['attach:false', 'set:200000']
