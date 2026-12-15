"""An explicitly empty checkout must not select another registered installation."""
import json
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
PS = shutil.which('powershell')
pytestmark = pytest.mark.skipif(not PS, reason='Windows PowerShell required')


def test_omitted_repo_still_discovers_registered_checkout(tmp_path):
    repo = tmp_path / 'registered'
    (repo / 'deploy').mkdir(parents=True)
    (repo / 'deploy/install.ps1').touch()
    home = tmp_path / 'home'
    marker = home / 'skills/video-producer-setup/project-root.txt'
    marker.parent.mkdir(parents=True)
    marker.write_text(str(repo))
    harness = tmp_path / 'discover.ps1'
    harness.write_text('''param($Common, $HermesPath)
. $Common
Find-Repo $null $HermesPath $false
''')
    result = subprocess.run([PS, '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass',
                             '-File', str(harness), str(ROOT / 'review-tools/VpCommon.ps1'), str(home)],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.strip()) == repo


@pytest.mark.parametrize('entry', ['Remove-VideoProducer.ps1', 'Check-VideoProducer.ps1', 'Diagnose-Search.ps1'])
@pytest.mark.parametrize('empty', ['empty-string', 'null'])
def test_explicit_empty_repo_is_rejected_at_every_caller(tmp_path, entry, empty):
    tools = tmp_path / 'review-tools'
    tools.mkdir()
    for name in [entry, 'VpCommon.ps1', 'VpComponents.ps1']:
        shutil.copyfile(ROOT / 'review-tools' / name, tools / name)
    # Refuse all downstream environment inspection; never construct/apply a removal.
    with (tools / 'VpComponents.ps1').open('a') as handle:
        handle.write("\nfunction Get-VpContext { throw 'unexpected fallback inspection' }\n")
    repo = tmp_path / 'registered'
    (repo / 'deploy').mkdir(parents=True)
    (repo / 'deploy/install.ps1').write_text('protected checkout')
    home = tmp_path / 'home'
    marker = home / 'skills/video-producer-setup/project-root.txt'
    marker.parent.mkdir(parents=True)
    marker.write_text(str(repo))
    harness = tmp_path / 'harness.ps1'
    harness.write_text('''param($Entry, $HermesPath, $EmptyKind)
$failure = $null
$repoValue = if ($EmptyKind -eq 'null') { $null } else { '' }
try { & $Entry -Repo $repoValue -HermesHome $HermesPath | Out-Null } catch { $failure = $_.Exception.Message }
@{ Failure=$failure } | ConvertTo-Json -Compress
''')
    result = subprocess.run([PS, '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass',
                             '-File', str(harness), str(tools / entry), str(home), empty],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    snapshot = json.loads(result.stdout.splitlines()[-1])
    assert snapshot['Failure'] and snapshot['Failure'].startswith('Invalid explicit -Repo'), snapshot
    assert (repo / 'deploy/install.ps1').read_text() == 'protected checkout'
    assert marker.read_text() == str(repo)
