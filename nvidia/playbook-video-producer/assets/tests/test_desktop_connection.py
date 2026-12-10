"""Profile migration and real installed-Hermes discovery without changing user profiles."""
import importlib.util
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def config_module():
    spec = importlib.util.spec_from_file_location('vp_desktop_config', ROOT / 'deploy/configure_hermes.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_managed_persona_updates_but_customization_survives(tmp_path):
    config = config_module()
    soul = tmp_path / 'SOUL.md'
    digest = config.install_managed_text(soul, 'original')
    digest = config.install_managed_text(soul, 'new', digest)
    assert soul.read_text() == 'new'
    assert next(tmp_path.glob('SOUL.md.before-vp-*')).read_text() == 'original'
    soul.write_text('my customization')
    config.install_managed_text(soul, 'third', digest)
    assert soul.read_text() == 'my customization'


def test_failed_verification_preserves_working_profile(tmp_path, monkeypatch):
    config = config_module()
    home = tmp_path / 'hermes/profiles/video-producer'
    plugin = home / 'plugins/video_producer'
    plugin.mkdir(parents=True)
    (plugin / 'project-root.txt').write_text(str(tmp_path))
    (home / 'config.yaml').write_text('mcp_servers:\n  video_producer:\n    command: working\n')
    legacy = home / 'skills/_generated/find-moment-said/SKILL.md'
    legacy.parent.mkdir(parents=True)
    legacy.write_text('stale skill copy')
    runtime = tmp_path / 'hermes/hermes-agent'
    runtime.mkdir()
    (runtime / 'hermes_bootstrap.py').touch()
    monkeypatch.setattr(config, 'HOME', home)
    monkeypatch.setattr(config, 'ROOT', tmp_path)
    before = (home / 'config.yaml').read_bytes()
    def fail_probe(command, **kwargs):
        stage = Path(command[command.index('--home') + 1])
        assert (stage / legacy.relative_to(home)).read_text() == 'stale skill copy'
        return type('Result', (), {'returncode': 1, 'stderr': 'connection unavailable'})()
    monkeypatch.setattr(config.subprocess, 'run', fail_probe)
    with pytest.raises(RuntimeError, match='existing profile preserved'):
        config.configure_verified(sys.executable, video_profile=True)
    assert (home / 'config.yaml').read_bytes() == before
    assert not (home / 'SOUL.md').exists()
    assert legacy.read_text() == 'stale skill copy'


def test_verified_publication_preserves_profile_credentials(tmp_path, monkeypatch):
    config = config_module()
    home = tmp_path / 'hermes/profiles/video-producer'
    home.mkdir(parents=True)
    (home / '.env').write_text('EXAMPLE_KEY=preserve-me\n')
    runtime = tmp_path / 'hermes/hermes-agent'
    runtime.mkdir()
    (runtime / 'hermes_bootstrap.py').touch()
    monkeypatch.setattr(config, 'HOME', home)
    monkeypatch.setattr(config, 'ROOT', tmp_path)
    monkeypatch.setattr(config.subprocess, 'run', lambda *a, **k: type('Result', (), {'returncode': 0})())
    config.configure_verified(sys.executable, video_profile=True)
    assert (home / '.env').read_text() == 'EXAMPLE_KEY=preserve-me\n'
    cfg = yaml.safe_load((home / 'config.yaml').read_text())
    assert 'video_producer' in cfg['mcp_servers']
    assert (home / 'skills/find-something-in-a-clip/SKILL.md').is_file()


@pytest.mark.parametrize('existing', [False, True])
def test_video_profile_registers_resolve_and_preserves_existing_connection(tmp_path, monkeypatch, existing):
    config = config_module()
    home = tmp_path / 'profile'
    project = tmp_path / 'project'
    project.mkdir()
    monkeypatch.setattr(config, 'ROOT', project)
    monkeypatch.setattr(config, 'HOME', home)
    monkeypatch.delenv('VP_RESOLVE_MCP_EXE', raising=False)
    monkeypatch.setenv('ProgramFiles', str(tmp_path / 'Program Files'))
    connection = {'command': 'D:/Resolve/ResolveMCP.exe', 'args': [], 'timeout': 90}
    if existing:
        plugin = home / 'plugins/video_producer'
        plugin.mkdir(parents=True)
        (plugin / 'project-root.txt').write_text(str(project))
        (home / 'config.yaml').write_text(yaml.safe_dump({'mcp_servers': {
            'resolve': connection, 'unrelated': {'command': 'keep-me'}}}))
    config.main(video_profile=True)
    cfg = yaml.safe_load((home / 'config.yaml').read_text())
    assert 'resolve' in cfg['platform_toolsets']['cli']
    if existing:
        assert cfg['mcp_servers']['resolve'] == connection
        assert cfg['mcp_servers']['unrelated'] == {'command': 'keep-me'}
    else:
        assert Path(cfg['mcp_servers']['resolve']['command']) == (
            tmp_path / 'Program Files/Blackmagic Design/DaVinci Resolve/ResolveMCP.exe')


@pytest.mark.parametrize('transport,skill_state', [
    ('mcp', 'clean'), ('plugin', 'clean'), ('mcp', 'legacy-conflict'),
    ('mcp', 'customized'), ('mcp', 'project-customized'), ('mcp', 'resolve-missing')])
def test_installed_hermes_discovers_real_catalog_and_calls_help(tmp_path, monkeypatch, transport, skill_state):
    """Uses public Hermes loaders plus the real project server, with only test deps installed."""
    hermes = Path(os.environ.get('LOCALAPPDATA', '')) / 'hermes/hermes-agent'
    launcher = hermes / '.hermes/bin/hermes.cmd'
    if not launcher.is_file():
        pytest.skip('Public Hermes installation required')
    result = subprocess.run([str(launcher), '--print-runtime-command', '--module', 'hermes_cli.main'],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    hermes_python = json.loads(result.stdout)[0]
    config = config_module()
    home = tmp_path / 'profile'
    project = tmp_path / 'project'
    for directory in ('surfaces', 'tools', 'resolve_bridge', 'deploy'):
        shutil.copytree(ROOT / directory, project / directory,
                        ignore=shutil.ignore_patterns('__pycache__'))
    monkeypatch.setattr(config, 'ROOT', project)
    monkeypatch.setattr(config, 'HOME', home)
    config.main(video_profile=True, transport=transport)
    if skill_state in ('legacy-conflict', 'customized', 'project-customized'):
        skill = home / 'skills/find-moment-said/SKILL.md'
        changed = skill.read_text(encoding='utf-8') + '\nCustom routing from another checkout.\n'
        if skill_state == 'legacy-conflict':
            skill = home / 'skills/_generated/find-moment-said/SKILL.md'
            skill.parent.mkdir(parents=True)
        elif skill_state == 'project-customized':
            (project / '.git').mkdir()
            skill = project / '.agents/skills/find-moment-said/SKILL.md'
            skill.parent.mkdir(parents=True)
        skill.write_text(changed, encoding='utf-8')
    # Use the test interpreter; do not install models or change the user's project environment.
    cfg_path = home / 'config.yaml'
    cfg = yaml.safe_load(cfg_path.read_text())
    if skill_state == 'project-customized':
        cfg['skills'] = {'trusted_project_dirs': [str(project)]}
    if transport == 'mcp':
        cfg['mcp_servers']['video_producer']['command'] = sys.executable
    else:
        client = home / 'plugins/video_producer/mcp_client.py'
        client.write_text(client.read_text().replace(
            'VENV_PY = os.path.join(PROJECT_ROOT, ".venv", "Scripts", "python.exe")',
            f'VENV_PY = {sys.executable!r}'))
    # The real public Hermes discovers a fixture server; no Resolve installation
    # or editor calls are made here. Live vendor connectivity is a separate gate.
    fixture = tmp_path / 'fixture_resolve.py'
    fixture.write_text('''import json, sys
for line in sys.stdin:
    request = json.loads(line)
    if 'id' not in request:
        continue
    method = request['method']
    if method == 'initialize':
        result = {'protocolVersion': '2024-11-05', 'capabilities': {'tools': {}},
                  'serverInfo': {'name': 'fixture-resolve', 'version': '1'}}
    elif method == 'tools/list':
        result = {'tools': [{'name': 'fixture_status', 'description': 'Test fixture only',
                             'inputSchema': {'type': 'object', 'properties': {}}}]}
    else:
        result = {}
    print(json.dumps({'jsonrpc': '2.0', 'id': request['id'], 'result': result}), flush=True)
''')
    cfg['mcp_servers']['resolve'] = {'command': sys.executable, 'args': ['-u', str(fixture)]}
    if skill_state == 'resolve-missing':
        cfg['mcp_servers'].pop('resolve')
    cfg_path.write_text(yaml.safe_dump(cfg))
    sys.path.insert(0, str(ROOT / 'surfaces'))
    from agent_core import TOOLS
    expected = tmp_path / 'expected.json'
    expected.write_text(json.dumps({'tools': [t['function']['name'] for t in TOOLS],
                                   'resolve_mcp': True,
                                   'skills': [p.parent.name for p in (ROOT / 'skills').glob('*/SKILL.md')],
                                   'skill_hashes': {p.parent.name: hashlib.sha256(
                                       p.read_text(encoding='utf-8').encode('utf-8')).hexdigest()
                                       for p in (ROOT / 'skills').glob('*/SKILL.md')}}))
    output = tmp_path / 'report.json'
    result = subprocess.run([hermes_python, '-I', str(ROOT / 'deploy/check_hermes.py'),
                             '--home', str(home), '--hermes-root', str(hermes),
                             '--expected', str(expected), '--output', str(output)],
                            capture_output=True, text=True, encoding='utf-8', timeout=150)
    report = json.loads(output.read_text()) if output.exists() else {}
    if skill_state == 'resolve-missing':
        assert result.returncode != 0
        assert 'Resolve MCP tools unavailable' in report['error']
        return
    if skill_state == 'legacy-conflict':
        assert result.returncode != 0
        assert "Ambiguous skill name 'find-moment-said'" in report['error']
        assert '_generated' in report['error']
        return
    assert result.returncode == 0, (report, result.stderr[-4000:])
    assert report['tools'] == len(TOOLS)
    assert report['resolve_tools'] == 1
    assert report['help_call'] == 'passed'
    assert report['skill_lookup'] == 'passed'
    assert report['customized_skills'] == (['find-moment-said'] if skill_state.endswith('customized') else [])
