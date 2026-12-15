"""Exercise Windows discovery with a venv-like PATH and no running Ollama."""
import base64
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
POWERSHELL = shutil.which('powershell')
pytestmark = pytest.mark.skipif(os.name != 'nt' or not POWERSHELL, reason='Windows paths')


def resolve(local, path):
    helper = str(ROOT / 'deploy/ollama-path.ps1').replace("'", "''")
    command = f"""$ErrorActionPreference = 'Stop'
$exe = & '{helper}'
@{{ resolved = $exe; on_path = (Get-Command ollama.exe -CommandType Application | Select-Object -First 1).Source }} | ConvertTo-Json
"""
    encoded = base64.b64encode(command.encode('utf-16-le')).decode('ascii')
    return subprocess.run([POWERSHELL, '-NoProfile', '-NonInteractive', '-EncodedCommand', encoded],
                          env=dict(os.environ, LOCALAPPDATA=str(local), PATH=str(path)),
                          capture_output=True, text=True, timeout=30)


@pytest.mark.parametrize('default_exists', [True, False])
def test_ollama_is_found_outside_venv(tmp_path, default_exists):
    local = tmp_path / 'Local AppData'
    alternate = tmp_path / 'existing Ollama'
    alternate.mkdir()
    (alternate / 'ollama.exe').touch()
    expected = alternate / 'ollama.exe'
    if default_exists:
        expected = local / 'Programs/Ollama/ollama.exe'
        expected.parent.mkdir(parents=True)
        expected.touch()
    result = resolve(local, alternate)
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert Path(data['resolved']) == expected
    assert Path(data['on_path']) == expected
    assert not (tmp_path / '.venv').exists()


def test_missing_ollama_reports_application_install_not_pip(tmp_path):
    result = resolve(tmp_path, tmp_path / '.venv/Scripts')
    assert result.returncode != 0
    assert 'https://ollama.com/download/windows' in result.stderr
    assert 'Ollama does not belong in .venv' in result.stderr
