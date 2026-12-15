"""Plugin registration and real subprocess protocol checks without video dependencies."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path, package=False):
    spec = importlib.util.spec_from_file_location(
        name, path, submodule_search_locations=[str(path.parent)] if package else None)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def plugin():
    return load_module('vp_test_plugin', ROOT / '.hermes/plugins/video_producer/__init__.py', True)


def test_registration_passes_skill_files_and_live_schemas(plugin, monkeypatch):
    class Client:
        def list_tools(self):
            return [{'name': 'example', 'description': 'Live description',
                     'inputSchema': {'type': 'object', 'properties': {'value': {'type': 'string'}}}}]

        def call_tool(self, name, args):
            return json.dumps({'name': name, 'arguments': args})

        def close(self):
            pass

    class Context:
        def __init__(self):
            self.skills, self.tools, self.cleanup = {}, {}, []

        def register_skill(self, name, path, description='', frontmatter=None):
            # Pinned Hermes requires a Path to SKILL.md, not a directory or string.
            assert isinstance(path, Path) and path.is_file() and path.name == 'SKILL.md'
            assert description == frontmatter['description']
            assert name not in self.skills
            self.skills[name] = path

        def register_tool(self, **kwargs):
            self.tools[kwargs['name']] = kwargs

        def on_unload(self, callback):
            self.cleanup.append(callback)

    monkeypatch.setattr(plugin.mcp_client, 'VideoProducerMCP', Client)
    ctx = Context()
    plugin.register(ctx)
    expected = {p.parent.name for p in (ROOT / 'skills').rglob('SKILL.md')}
    assert set(ctx.skills) == expected
    assert {'setup-workspace', 'analyze-slate-and-rename', 'open-clip-library',
            'reframe-all-ratios-fast'} <= set(ctx.skills)
    assert 'resolve-status' not in ctx.skills
    assert len(ctx.cleanup) == 1
    tool = ctx.tools['example']
    assert tool['schema']['description'] == 'Live description'
    assert tool['schema']['parameters']['properties']['value']['type'] == 'string'
    assert json.loads(tool['handler']({'value': 'hello'}))['arguments'] == {'value': 'hello'}


@pytest.fixture
def client(plugin, tmp_path, monkeypatch):
    server = tmp_path / 'server.py'
    server.write_text('''import json, os, sys, time
for line in sys.stdin:
    request = json.loads(line)
    if 'id' not in request:
        continue
    method = request['method']
    if method == 'hang':
        time.sleep(10)
    print(json.dumps({'jsonrpc': '2.0', 'method': 'notifications/progress'}), flush=True)
    if method == 'tools/list':
        result = {'tools': [{'name': 'echo'}]}
    elif method == 'tools/call':
        result = {'content': [{'type': 'text', 'text': request['params']['arguments']['text']}],
                  'isError': request['params']['name'] == 'fail'}
    else:
        result = {'offline': os.environ.get('HF_HUB_OFFLINE'),
                  'backend': os.environ.get('VP_RESOLVE_BACKEND')}
    print(json.dumps({'jsonrpc': '2.0', 'id': request['id'] + (method == 'wrong-id'),
                      'result': result}), flush=True)
''', encoding='utf-8')
    monkeypatch.setattr(plugin.mcp_client, 'VENV_PY', sys.executable)
    monkeypatch.setattr(plugin.mcp_client, 'SERVER', str(server))
    instance = plugin.mcp_client.VideoProducerMCP()
    yield instance
    instance.close()


def test_persistent_transport_handles_notifications_and_unicode(client):
    assert client.list_tools() == [{'name': 'echo'}]
    pid = client._proc.pid
    assert client.call_tool('echo', {'text': 'café 日本語'}) == 'café 日本語'
    assert client._proc.pid == pid
    assert client._request('environment', {}) == {'offline': '1', 'backend': 'mcp'}
    with pytest.raises(RuntimeError, match='tool rejected'):
        client.call_tool('fail', {'text': 'tool rejected'})


def test_timeout_closes_connection_without_retry(client):
    client.list_tools()
    with pytest.raises(TimeoutError, match='may have completed'):
        client._request('hang', {}, timeout=0.05)
    assert client._proc is None


def test_transport_does_not_import_hermes_python_packages(client, tmp_path, monkeypatch):
    foreign = tmp_path / 'hermes-python314-packages'
    foreign.mkdir()
    (foreign / 'json.py').write_text("raise RuntimeError('Hermes package leaked into project Python')\n")
    monkeypatch.setenv('PYTHONPATH', str(foreign))
    assert client.list_tools() == [{'name': 'echo'}]


def test_wrong_response_id_is_rejected(client):
    client.list_tools()
    with pytest.raises(RuntimeError, match='response id mismatch'):
        client._request('wrong-id', {})
    assert client._proc is None


def test_configuration_migrates_only_video_producer(tmp_path, monkeypatch):
    config = load_module('vp_test_config', ROOT / 'deploy/configure_hermes.py')
    home = tmp_path / 'vendor/hermes-home'
    home.mkdir(parents=True)
    path = home / 'config.yaml'
    path.write_text(yaml.safe_dump({
        'model': {'default': 'keep-model', 'provider': 'keep-provider'},
        'agent': {'reasoning_effort': 'high'},
        'mcp_servers': {'video_producer': {'command': 'old'}, 'other': {'command': 'keep'}},
        'plugins': {'enabled': ['other'], 'disabled': ['video_producer', 'disabled-other']},
    }), encoding='utf-8')
    monkeypatch.setattr(config, 'ROOT', tmp_path)
    monkeypatch.setattr(config, 'HOME', home)
    config.main()
    config.main()  # Idempotent, preserving unrelated configuration.
    result = yaml.safe_load(path.read_text(encoding='utf-8'))
    assert result['mcp_servers']['other'] == {'command': 'keep'}
    assert result['mcp_servers']['video_producer']['command'] == str(tmp_path / '.venv/Scripts/python.exe')
    assert result['plugins']['enabled'] == ['other']
    assert set(result['plugins']['disabled']) == {'disabled-other', 'video_producer'}
    assert (home / 'skills/find-something-in-a-clip/SKILL.md').is_file()
    assert result['model'] == {'default': 'keep-model', 'provider': 'keep-provider'}
    assert result['agent'] == {'reasoning_effort': 'high'}
    installed = load_module('vp_installed_client', home / 'plugins/video_producer/mcp_client.py')
    assert Path(installed.PROJECT_ROOT) == tmp_path
    assert Path(installed.SERVER) == tmp_path / 'surfaces/mcp_server.py'
    assert path.with_suffix('.yaml.before-vp').exists()


@pytest.mark.skipif(os.name != 'nt' or not shutil.which('powershell'), reason='Windows junction migration')
def test_configuration_preserves_existing_skill_junction(tmp_path, monkeypatch):
    config = load_module('vp_test_junction_config', ROOT / 'deploy/configure_hermes.py')
    target = tmp_path / 'skills'
    target.mkdir()
    marker = target / 'preserve.txt'
    marker.write_text('keep')
    (tmp_path / '.agents').mkdir()
    junction = tmp_path / '.agents/skills'
    def quote(path):
        return "'" + str(path).replace("'", "''") + "'"
    subprocess.run(['powershell', '-NoProfile', '-NonInteractive', '-Command',
                    f'New-Item -ItemType Junction -Path {quote(junction)} -Target {quote(target)} | Out-Null'],
                   check=True, capture_output=True, timeout=30)
    monkeypatch.setattr(config, 'ROOT', tmp_path)
    monkeypatch.setattr(config, 'HOME', tmp_path / 'vendor/hermes-home')
    config.main()
    assert junction.exists()
    assert marker.read_text() == 'keep'


def test_named_video_profile_configures_model_and_preserves_default(tmp_path, monkeypatch):
    config = load_module('vp_named_profile', ROOT / 'deploy/configure_hermes.py')
    default = tmp_path / 'config.yaml'
    default.write_text('model: keep-my-default\n')
    (tmp_path / 'SOUL.md').write_text('Keep the default persona.\n')
    home = tmp_path / 'profiles/video-producer'
    monkeypatch.setattr(config, 'ROOT', tmp_path)
    monkeypatch.setattr(config, 'HOME', home)
    config.main(video_profile=True)
    config.main(video_profile=True)
    result = yaml.safe_load((home / 'config.yaml').read_text())
    assert result['model']['default'] == config.MODEL
    assert result['terminal']['cwd'] == str(tmp_path)
    assert yaml.safe_load((home / 'profile.yaml').read_text())['display_name'] == 'Video Producer'
    assert default.read_text() == 'model: keep-my-default\n'
    from agent_core import SYSTEM
    assert (home / 'SOUL.md').read_text(encoding='utf-8') == SYSTEM + '\n'
    assert (tmp_path / 'SOUL.md').read_text() == 'Keep the default persona.\n'


def test_symlink_route_writes_only_project_settings(tmp_path, monkeypatch):
    config = load_module('vp_symlink_route', ROOT / 'deploy/configure_hermes.py')
    (tmp_path / '.env').write_text('KEEP_ME=1\nLLM_MODEL=old\n')
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data/model_config.json').write_text(json.dumps({'prep_concurrency': 3, 'num_ctx': 1}))
    monkeypatch.setattr(config, 'ROOT', tmp_path)
    monkeypatch.setattr(config, 'HOME', tmp_path / 'hermes-home-must-stay-untouched')
    config.write_project_settings()
    env = dict(line.split('=', 1) for line in (tmp_path / '.env').read_text().splitlines())
    assert env['KEEP_ME'] == '1'
    assert env['LLM_MODEL'] == config.MODEL and env['VLM_MODEL'] == 'gemma4:12b'
    assert env['VP_RESOLVE_BACKEND'] == 'mcp' and env['VP_TRANSCRIBE_BACKEND'] == 'whispercpp'
    data = json.loads((tmp_path / 'data/model_config.json').read_text())
    assert data['orchestrator'] == config.MODEL and data['vision'] == 'gemma4:12b' and data['num_ctx'] == 65536
    assert data['prep_concurrency'] == 3  # unrelated tuning is preserved
    assert not (tmp_path / 'hermes-home-must-stay-untouched').exists()
    assert not (tmp_path / '.agents').exists()


@pytest.mark.parametrize('other', ['--video-profile', '--bootstrap', '--reset-persona'])
def test_symlink_route_rejects_plugin_flags(other):
    proc = subprocess.run([sys.executable, str(ROOT / 'deploy/configure_hermes.py'), '--symlink-route', other],
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 2 and 'cannot be combined' in proc.stderr


def test_persona_repair_backs_up_existing_text_and_reruns_preserve_edits(tmp_path, monkeypatch):
    config = load_module('vp_persona_repair', ROOT / 'deploy/configure_hermes.py')
    home = tmp_path / 'profiles/video-producer'
    home.mkdir(parents=True)
    soul = home / 'SOUL.md'
    soul.write_text('Existing Hermes persona.\n', encoding='utf-8')
    monkeypatch.setattr(config, 'ROOT', tmp_path)
    monkeypatch.setattr(config, 'HOME', home)
    config.main(video_profile=True)
    assert soul.read_text() == 'Existing Hermes persona.\n'
    config.main(video_profile=True, reset_persona=True)
    backups = list(home.glob('SOUL.md.before-vp-*'))
    assert len(backups) == 1
    assert backups[0].read_text() == 'Existing Hermes persona.\n'
    from agent_core import SYSTEM
    assert soul.read_text(encoding='utf-8') == SYSTEM + '\n'
    config.main(video_profile=True, reset_persona=True)
    assert len(list(home.glob('SOUL.md.before-vp-*'))) == 1
    soul.write_text('My customized editing persona.\n', encoding='utf-8')
    config.main(video_profile=True)
    assert soul.read_text() == 'My customized editing persona.\n'


def test_bootstrap_setup_skill_survives_plugin_disabled_and_migration(tmp_path, monkeypatch):
    config = load_module('vp_bootstrap_config', ROOT / 'deploy/configure_hermes.py')
    home = tmp_path / 'vendor/hermes-home'
    monkeypatch.setattr(config, 'ROOT', tmp_path)
    monkeypatch.setattr(config, 'HOME', home)
    # No project Python, editing plugin or Resolve exists in this checkout.
    config.main(bootstrap=True)
    result = yaml.safe_load((home / 'config.yaml').read_text(encoding='utf-8'))
    assert 'video_producer' not in result['plugins']['enabled']
    assert 'video_producer' in result['plugins']['disabled']
    skill = home / 'skills/video-producer-setup/SKILL.md'
    assert skill.read_text(encoding='utf-8') == config.SETUP_SKILL.read_text(encoding='utf-8')
    metadata = yaml.safe_load(skill.read_text(encoding='utf-8').split('---', 2)[1])
    assert metadata['name'] == 'video-producer-setup'
    config.main()
    result = yaml.safe_load((home / 'config.yaml').read_text(encoding='utf-8'))
    assert 'video_producer' in result['mcp_servers']
    assert 'video_producer' in result['plugins']['disabled']
    assert skill.is_file()


def test_setup_slash_command_loads_instructions_without_editing_plugin(tmp_path, monkeypatch):
    hermes = ROOT / 'vendor/hermes-agent'
    python = hermes / 'venv/Scripts/python.exe'
    if not python.is_file():
        pytest.skip('Pinned Hermes runtime required for slash-command integration')
    config = load_module('vp_slash_config', ROOT / 'deploy/configure_hermes.py')
    home = tmp_path / 'hermes-home'
    monkeypatch.setattr(config, 'ROOT', tmp_path)
    monkeypatch.setattr(config, 'HOME', home)
    config.main(bootstrap=True)
    env = dict(os.environ, HERMES_HOME=str(home), HERMES_ENABLE_PROJECT_PLUGINS='false')
    result = subprocess.run([str(python), '-c', '''
from agent.skill_commands import build_skill_invocation_message
message = build_skill_invocation_message('/video-producer-setup', 'Set up Video Producer on this machine.')
assert message, 'Setup slash command was not registered'
assert 'powershell.exe -NoProfile -ExecutionPolicy Bypass -File ./deploy/install.ps1 -CheckOnly' in message
assert 'install.ps1 -EditingOnly' in message
assert 'Preserve' in message or 'preserves' in message
'''], cwd=hermes, env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


def test_hermes_background_install_pattern_survives_foreground_deadline(tmp_path):
    hermes = ROOT / 'vendor/hermes-agent'
    python = hermes / 'venv/Scripts/python.exe'
    if not python.is_file():
        pytest.skip('Pinned Hermes runtime required for background-process integration')
    env = dict(os.environ, HERMES_HOME=str(tmp_path), TERMINAL_ENV='local')
    result = subprocess.run([str(python), '-c', '''
import json
from tools.terminal_tool import _handle_terminal
from tools.process_registry import _handle_process
command = 'powershell.exe -NoProfile -Command "Start-Sleep -Seconds 3; Write-Output finished"'
foreground = json.loads(_handle_terminal({'command': command, 'timeout': 1}))
assert foreground.get('exit_code') == 124, foreground
background = json.loads(_handle_terminal({
    'command': command, 'timeout': 1, 'background': True, 'notify': True,
}))
session_id = background['session_id']
waiting = json.loads(_handle_process({'action': 'wait', 'session_id': session_id, 'timeout': 1}))
assert waiting.get('exit_code') is None, waiting
completed = json.loads(_handle_process({'action': 'wait', 'session_id': session_id, 'timeout': 15}))
assert completed.get('exit_code') == 0, completed
assert 'finished' in json.dumps(completed), completed
'''], cwd=hermes, env=env, capture_output=True, text=True, timeout=40)
    assert result.returncode == 0, result.stdout + result.stderr
