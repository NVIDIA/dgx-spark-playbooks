"""Review tools: component model, removal guards, and a sandboxed removal. Needs Windows PowerShell.

Every apply test keeps `shortcuts` and `minilm` (they live in the real user profile, outside any
sandbox) and skips Ollama, so running these never touches the developer's machine.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'review-tools'
POWERSHELL = shutil.which('powershell')
pytestmark = pytest.mark.skipif(os.name != 'nt' or not POWERSHELL, reason='Windows PowerShell required')

SAFE = ['-Keep', 'shortcuts,minilm', '-SkipOllamaModels', '-SkipProcessCheck', '-NoNotify']


def ps(*args, timeout=240):
    return subprocess.run([POWERSHELL, '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', *map(str, args)],
                          capture_output=True, text=True, timeout=timeout)


def remove(*args):
    return ps('-File', TOOLS / 'Remove-VideoProducer.ps1', *args)


def make_install(root):
    """A fake install: a Hermes home and a checkout, with things that must survive removal."""
    home, repo, precious = root / 'hermes', root / 'repo', root / 'precious'
    for d in ['profiles/video-producer', 'skills/video-producer-setup', 'skills/video-producer-remove', 'skills/someone-elses-skill']:
        (home / d).mkdir(parents=True)
    for d in ['deploy', 'skills/a', '.venv/Scripts', 'vendor/ffmpeg', 'vendor/whisper-cpp/models', 'vendor/downloads',
              'vendor/hermes-python', 'vendor/node', 'vendor/hermes-agent', 'vendor/hermes-home', 'data/setup', 'data/index', '.agents']:
        (repo / d).mkdir(parents=True)
    precious.mkdir()
    (home / 'config.yaml').write_text(
        f"model: keep-me\nmcp_servers:\n  video_producer:\n    command: py\n  resolve:\n    command: r\n"
        f"skills:\n  trusted_project_dirs:\n    - '{repo}'\n    - C:\\Other\n", encoding='utf-8')
    (home / 'profiles/video-producer/config.yaml').write_text('model: devstral\n', encoding='utf-8')
    for s in ['video-producer-setup', 'video-producer-remove', 'someone-elses-skill']:
        (home / 'skills' / s / 'SKILL.md').write_text(s, encoding='utf-8')
    (home / 'skills/video-producer-setup/project-root.txt').write_text(str(repo), encoding='utf-8')
    (repo / 'deploy/install.ps1').write_text('#', encoding='utf-8')
    (repo / 'skills/a/SKILL.md').write_text('s', encoding='utf-8')
    (repo / '.venv/Scripts/python.exe').write_text('x', encoding='utf-8')
    for f in ['vendor/ffmpeg/ffmpeg.exe', 'vendor/whisper-cpp/models/m.bin', 'vendor/downloads/z.zip', 'vendor/hermes-python/p', 'vendor/node/n']:
        (repo / f).write_text('x', encoding='utf-8')
    (repo / 'vendor/hermes-agent/legacy.txt').write_text('legacy', encoding='utf-8')
    (repo / 'vendor/hermes-home/keep.yml').write_text('legacy', encoding='utf-8')
    (repo / '.env').write_text('MY_TOKEN=abc123\nLLM_MODEL=m\nLLM_NUM_CTX=1\nVLM_MODEL=v\nLLM_BASE_URL=u\n'
                               'VP_RESOLVE_BACKEND=mcp\nVP_TRANSCRIBE_BACKEND=whispercpp\n', encoding='utf-8')
    (repo / 'data/model_config.json').write_text(
        '{"orchestrator":"x","vision":"y","num_ctx":1,"prep_concurrency":3}', encoding='utf-8')
    (repo / 'data/setup/r.json').write_text('{}', encoding='utf-8')
    (repo / 'data/index/KEEP.json').write_text('cache', encoding='utf-8')
    (precious / 'precious.txt').write_text('must survive', encoding='utf-8')
    for link, target in [(repo / '.agents/skills', repo / 'skills'), (repo / 'vendor/downloads/decoy', precious)]:
        done = ps('-Command', f"New-Item -ItemType Junction -Path '{link}' -Target '{target}' | Out-Null")
        assert done.returncode == 0, done.stderr
    return home, repo, precious


def unlink_then_delete(root):
    ps('-Command', f"Get-ChildItem '{root}' -Recurse -Force -Attributes ReparsePoint -ErrorAction SilentlyContinue | "
                   f"Sort-Object {{ $_.FullName.Length }} -Descending | ForEach-Object {{ try {{ [IO.Directory]::Delete($_.FullName) }} catch {{}} }}")
    shutil.rmtree(root, ignore_errors=True)


@pytest.fixture
def install(tmp_path):
    parts = make_install(tmp_path)
    yield parts
    unlink_then_delete(tmp_path)


def tree(root):
    return sorted((str(p.relative_to(root)), p.stat().st_size if p.is_file() else -1) for p in Path(root).rglob('*'))


def select(scope, remove_list='', keep_list=''):
    harness = (f". '{TOOLS / 'VpCommon.ps1'}'; . '{TOOLS / 'VpComponents.ps1'}'; "
               f"Resolve-VpSelection '{scope}' '{remove_list}' '{keep_list}' $false $false | ConvertTo-Json -Compress")
    out = ps('-Command', harness)
    assert out.returncode == 0, out.stderr
    value = json.loads(out.stdout)
    return value if isinstance(value, list) else [value]


def test_tiers_are_nested_and_never_include_hermes_or_user_data():
    unregister, agent, full = select('Unregister'), select('Agent'), select('Full')
    assert set(unregister) < set(agent) < set(full)
    for tier in (unregister, agent, full):
        assert 'data' not in tier and 'ollama-data' not in tier
        assert 'hermes' not in tier and 'hermes-app' not in tier       # Hermes is an application, never removed
    assert {'profile', 'config', 'junction'} <= set(unregister)
    assert {'venv', 'ffmpeg', 'whisper', 'derived-models'} <= set(agent) and not {'ollama', 'devstral', 'gemma'} & set(agent)
    assert {'ollama', 'devstral', 'gemma', 'keep-alive'} <= set(full)


def test_keep_remove_and_implied_components():
    assert 'venv' not in select('Agent', keep_list='venv') and 'ffmpeg' in select('Agent', keep_list='venv')
    assert select('', remove_list='ollama') == ['ollama']
    assert select('', remove_list='devstral') == ['derived-models', 'devstral']   # the base model implies its derived models
    assert 'data' in select('Agent', remove_list='data')


def test_plan_only_changes_nothing(install, tmp_path):
    home, repo, _ = install
    before = tree(tmp_path)
    for scope in ('Unregister', 'Agent', 'Full'):
        done = remove('-Scope', scope, '-Repo', repo, '-HermesHome', home, '-SkipOllamaModels', '-BackupRoot', tmp_path / 'bk')
        assert done.returncode == 0, done.stderr
        assert 'PLAN ONLY' in done.stdout
    assert tree(tmp_path) == before


def test_confirm_word_is_refused_for_shared_or_data_components(install, tmp_path):
    home, repo, _ = install
    before = tree(tmp_path)
    done = remove('-Remove', 'data', '-Apply', '-ConfirmWord', 'REMOVE', '-Repo', repo, '-HermesHome', home, *SAFE)
    assert done.returncode == 2 and 'must confirm it yourself' in done.stdout
    done = remove('-Scope', 'Agent', '-Apply', '-ConfirmWord', 'DELETE', '-Repo', repo, '-HermesHome', home, *SAFE)
    assert done.returncode == 2 and 'must be REMOVE' in done.stdout
    assert tree(tmp_path) == before


def test_apply_after_exit_needs_a_confirm_word(install, tmp_path):
    home, repo, _ = install
    before = tree(tmp_path)
    done = remove('-Scope', 'Agent', '-Apply', '-ApplyAfterExit', '-Repo', repo, '-HermesHome', home, *SAFE)
    assert done.returncode == 2 and 'needs -ConfirmWord' in done.stdout
    assert tree(tmp_path) == before


def test_agent_removal_keeps_user_data_and_other_peoples_files(install, tmp_path):
    home, repo, precious = install
    backup = tmp_path / 'bk'
    done = remove('-Scope', 'Agent', '-Apply', '-ConfirmWord', 'REMOVE', '-Repo', repo, '-HermesHome', home, '-BackupRoot', backup, *SAFE)
    assert done.returncode == 0, done.stdout + done.stderr
    # removed
    for gone in ['.venv', 'vendor/ffmpeg', 'vendor/whisper-cpp', 'vendor/downloads', 'vendor/hermes-python', 'vendor/node', 'data/setup', '.agents/skills']:
        assert not (repo / gone).exists(), gone
    assert not (home / 'profiles/video-producer').exists()
    assert not (home / 'skills/video-producer-setup').exists() and not (home / 'skills/video-producer-remove').exists()
    assert 'video_producer' not in (home / 'config.yaml').read_text()
    # kept: the user's own settings, work, and unrelated files
    assert (repo / '.env').read_text().splitlines() == ['MY_TOKEN=abc123']
    assert json.loads((repo / 'data/model_config.json').read_text()) == {'prep_concurrency': 3}
    assert (repo / 'data/index/KEEP.json').is_file()
    assert (repo / 'vendor/hermes-agent/legacy.txt').is_file() and (repo / 'vendor/hermes-home/keep.yml').is_file()
    assert (home / 'skills/someone-elses-skill/SKILL.md').is_file()
    assert 'C:\\Other' in (home / 'config.yaml').read_text() and 'resolve:' in (home / 'config.yaml').read_text()
    assert (repo / 'skills/a/SKILL.md').is_file()          # removing the junction must not touch its target
    assert (precious / 'precious.txt').is_file()           # a junction inside a removed folder must not be followed
    # recoverable
    assert (backup / 'profiles/video-producer/config.yaml').is_file()
    assert (backup / 'skills/video-producer-setup/SKILL.md').is_file()
    assert 'video_producer' in (backup / 'config.yaml').read_text()
    assert (backup / 'removal-log.txt').is_file()


@pytest.mark.parametrize('line,hidden', [
    ('llama-server.exe --host 127.0.0.1 --port 18434 --api-key xR3FHnoC4uEuF8NddElpFl9yIGslyN9m --models-max 2',
     'xR3FHnoC4uEuF8NddElpFl9yIGslyN9m'),
    ('server --api_key=abc123secret --port 1', 'abc123secret'),
    ('tool --token "a long token value" --verbose', 'a long token value'),
    ('tool --password hunter2 --x', 'hunter2'),
])
def test_command_lines_are_redacted_before_they_are_printed(line, hidden):
    harness = f". '{TOOLS / 'VpCommon.ps1'}'; Hide-Secrets '{line}'"
    done = ps('-Command', harness)
    assert done.returncode == 0, done.stderr
    assert hidden not in done.stdout and '***' in done.stdout
    assert '--port' in done.stdout or '--verbose' in done.stdout or '--x' in done.stdout    # the rest is kept


def test_command_lines_without_secrets_are_unchanged():
    line = 'llama-server.exe --host 127.0.0.1 --port 54385 --ctx-size 262144'
    done = ps('-Command', f". '{TOOLS / 'VpCommon.ps1'}'; Hide-Secrets '{line}'")
    assert done.stdout.strip() == line


def test_stop_hermes_lists_first_refuses_a_wrong_word_and_then_ends_only_the_model_server(tmp_path):
    """A stand-in named llama-server.exe under a fake Hermes folder: it is found as a local model server, left alone
    by list-only and by a wrong confirmation word, and ended (with nothing else) by -Apply and STOP."""
    import subprocess as sp
    fake = tmp_path / 'hermes'
    (fake / 'tools' / 'llamacpp').mkdir(parents=True)
    exe = fake / 'tools' / 'llamacpp' / 'llama-server.exe'
    shutil.copy(Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32' / 'PING.EXE', exe)
    child = sp.Popen([str(exe), '-n', '300', '127.0.0.1'], stdout=sp.DEVNULL, creationflags=0x08000000)
    try:
        def stop(*extra):
            return ps('-File', TOOLS / 'Stop-Hermes.ps1', '-HermesHome', fake, '-OnlyUnder', fake, *extra, timeout=120)
        listed = stop()
        assert listed.returncode == 0 and 'local model server' in listed.stdout and 'Nothing changed' in listed.stdout
        assert child.poll() is None
        refused = stop('-Apply', '-ConfirmWord', 'yes')
        assert 'Cancelled' in refused.stdout and child.poll() is None
        done = stop('-Apply', '-ConfirmWord', 'STOP')
        assert done.returncode == 0 and 'Done' in done.stdout
        child.wait(timeout=20)
        assert stop().stdout.strip().endswith('No Hermes-related processes are running.')
    finally:
        if child.poll() is None:
            child.kill()


def test_add_to_hermes_registers_both_skills(tmp_path):
    home = tmp_path / 'home'
    home.mkdir()
    done = ps('-File', ROOT / 'deploy/add-to-hermes.ps1', '-HermesHome', home, timeout=60)
    assert done.returncode == 0, done.stderr
    for name in ('video-producer-setup', 'video-producer-remove'):
        skill = home / 'skills' / name
        text = (skill / 'SKILL.md').read_text(encoding='utf-8')
        assert text.startswith('---\n') and f'name: {name}\n' in text.split('---')[1]
        assert Path((skill / 'project-root.txt').read_text()) == ROOT


def test_remove_skill_keeps_its_guardrails():
    text = (ROOT / 'deploy/skills/video-producer-remove/SKILL.md').read_text(encoding='utf-8')
    assert 'Hermes itself is an application and is never removed' in text
    assert 'never pass `-ConfirmWord`' in text
    assert 'Never apply without an explicit yes' in text
    assert 'Never use `-StopHermes`' in text
    assert '`data`' in text and '`ollama-data`' in text
    for flag in ('-Scope Unregister', '-Scope Agent', '-Scope Full', '-ApplyAfterExit'):
        assert flag in text
