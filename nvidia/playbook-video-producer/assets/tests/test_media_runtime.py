"""A native PE header must not hide a crashing or missing media executable."""
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import media_runtime


@pytest.mark.parametrize('code,output,passed', [
    (0, 'ffmpeg version n9.0.1-test\nbuilt with clang', True),
    (3221225477, '', False),
    (-1073741819, '', False),
    (0, '', False),
    (0, 'ffprobe version n9.0.1-test', False),
])
def test_probe_requires_success_and_version(monkeypatch, code, output, passed):
    monkeypatch.setattr(media_runtime.subprocess, 'run', lambda *a, **k: SimpleNamespace(
        returncode=code, stdout=output, stderr=''))
    result = media_runtime.probe_version('ffmpeg.exe')
    assert result['passed'] is passed
    if code:
        assert '0xc0000005' in result['error']


@pytest.mark.parametrize('failure', [FileNotFoundError('missing'), subprocess.TimeoutExpired('ffmpeg', 15)])
def test_probe_reports_unavailable_or_hung_tool(monkeypatch, failure):
    def fail(*a, **k):
        raise failure
    monkeypatch.setattr(media_runtime.subprocess, 'run', fail)
    result = media_runtime.probe_version('ffmpeg.exe')
    assert not result['passed']
    assert result['error']
