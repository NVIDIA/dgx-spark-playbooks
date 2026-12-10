"""deploy/add-ollama-provider.ps1: make Devstral selectable in the default profile without changing its model."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'deploy' / 'add-ollama-provider.ps1'
POWERSHELL = shutil.which('powershell')
pytestmark = pytest.mark.skipif(os.name != 'nt' or not POWERSHELL, reason='Windows PowerShell required')

MODEL = 'devstral-small-2:hermes-static'


def run(home, *extra):
    return subprocess.run([POWERSHELL, '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File', str(SCRIPT),
                           '-HermesHome', str(home), *extra], capture_output=True, text=True, timeout=120)


def make(tmp_path, text):
    home = tmp_path / 'hermes'
    home.mkdir()
    (home / 'config.yaml').write_text(text, encoding='utf-8')
    return home


def load(home):
    return yaml.safe_load((home / 'config.yaml').read_text(encoding='utf-8'))


def ollama(cfg):
    return next(p for p in cfg['custom_providers'] if p['name'] == 'ollama')


BASE = "# my config — café\nmodel:\n  default: some-cloud-model\n  provider: openai\nplugins: {}\n"


def test_plan_only_changes_nothing_and_shows_what_it_would_add(tmp_path):
    home = make(tmp_path, BASE)
    done = run(home)
    assert done.returncode == 0 and 'PLAN ONLY' in done.stdout and 'name: ollama' in done.stdout
    assert (home / 'config.yaml').read_text(encoding='utf-8') == BASE
    assert not list(home.glob('config.yaml.before-ollama-*'))


def test_apply_adds_the_provider_keeps_everything_else_and_does_not_choose_a_model(tmp_path):
    home = make(tmp_path, BASE)
    done = run(home, '-Apply')
    assert done.returncode == 0, done.stdout + done.stderr
    cfg = load(home)
    provider = ollama(cfg)
    assert provider['base_url'] == 'http://127.0.0.1:11434/v1'
    assert provider['models'][MODEL]['context_length'] == 65536
    assert cfg['model'] == {'default': 'some-cloud-model', 'provider': 'openai'}     # the selected model is untouched
    text = (home / 'config.yaml').read_text(encoding='utf-8')
    assert text.startswith('# my config — café\n')                          # comments and non-ASCII survive
    assert not (home / 'config.yaml').read_bytes().startswith(b'\xef\xbb\xbf')        # no BOM
    backup = next(home.glob('config.yaml.before-ollama-*'))
    assert backup.read_text(encoding='utf-8') == BASE


def test_other_providers_are_preserved_and_an_existing_ollama_entry_is_left_alone(tmp_path):
    existing = BASE + "custom_providers:\n  - name: other\n    base_url: http://example/v1\n    api_key: k\n"
    home = make(tmp_path, existing)
    assert run(home, '-Apply').returncode == 0
    cfg = load(home)
    assert [p['name'] for p in cfg['custom_providers']] == ['other', 'ollama']
    assert cfg['custom_providers'][0]['api_key'] == 'k'
    before = (home / 'config.yaml').read_text(encoding='utf-8')
    again = run(home, '-Apply')
    assert again.returncode == 0 and 'already' in again.stdout
    assert (home / 'config.yaml').read_text(encoding='utf-8') == before              # idempotent


def test_an_empty_inline_list_is_replaced(tmp_path):
    home = make(tmp_path, BASE + "custom_providers: []\nafter: 1\n")
    assert run(home, '-Apply').returncode == 0
    cfg = load(home)
    assert ollama(cfg)['name'] == 'ollama' and cfg['after'] == 1


def test_a_compact_one_line_list_is_refused_and_left_untouched(tmp_path):
    text = BASE + "custom_providers: [{name: x, base_url: y}]\n"
    home = make(tmp_path, text)
    done = run(home, '-Apply')
    assert done.returncode == 2 and 'by hand' in done.stdout
    assert (home / 'config.yaml').read_text(encoding='utf-8') == text
