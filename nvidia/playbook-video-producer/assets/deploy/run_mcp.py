"""Start the tool server in the project's isolated runtime, from any Desktop cwd."""
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    os.environ.pop('PYTHONPATH', None)
    os.environ.pop('PYTHONHOME', None)
    os.environ.update(PYTHONNOUSERSITE='1', PYTHONIOENCODING='utf-8',
                      VP_RESOLVE_BACKEND='mcp', VP_TRANSCRIBE_BACKEND='whispercpp',
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    os.environ['PATH'] = str(ROOT / 'vendor/ffmpeg') + os.pathsep + os.environ.get('PATH', '')
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / 'surfaces'))
    runpy.run_path(str(ROOT / 'surfaces/mcp_server.py'), run_name='__main__')


if __name__ == '__main__':
    main()
