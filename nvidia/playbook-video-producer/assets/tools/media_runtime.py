"""Bounded startup checks for installed FFmpeg tools, without touching footage."""
from pathlib import Path
import subprocess


def probe_version(path):
    path = Path(path)
    try:
        proc = subprocess.run([str(path), '-version'], capture_output=True,
                              text=True, encoding='utf-8', errors='replace', timeout=15)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'passed': False, 'error': str(exc)}
    output = (proc.stdout + '\n' + proc.stderr).strip()
    version = next((line for line in output.splitlines()
                    if line.startswith(path.stem + ' version ')), '')
    passed = proc.returncode == 0 and bool(version)
    result = {'passed': passed, 'exit_code': proc.returncode, 'version': version}
    if not passed:
        result['error'] = (f'{path.name} -version failed (exit {proc.returncode}, '
                           f'0x{proc.returncode & 0xffffffff:08x}): {output[:1000]}')
    return result
