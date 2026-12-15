"""Add Video Producer to an existing Hermes profile without replacing its runtime."""
from pathlib import Path
import json
import hashlib
import os
import shutil
import sys
import subprocess
import tempfile
from uuid import uuid4

import yaml

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(os.environ.get('HERMES_HOME') or (Path(os.environ.get('LOCALAPPDATA', Path.home() / 'AppData/Local')) / 'hermes'))
MODEL = "devstral-small-2:hermes-static"
SETUP_SKILL = ROOT / 'deploy/skills/video-producer-setup/SKILL.md'
PLUGIN_SOURCE = ROOT / '.hermes/plugins/video_producer'
SKILLS_SOURCE = ROOT / 'skills'


def install_managed_text(path, text, previous_hash=None, reset=False):
    """Update installer-owned content; back up replacements and keep user edits."""
    digest = lambda value: hashlib.sha256(value.encode('utf-8')).hexdigest()
    if path.exists():
        old = path.read_text(encoding='utf-8')
        if old == text:
            return digest(text)
        if not reset and digest(old) != previous_hash:
            print(f'Preserved customized file: {path}')
            return previous_hash
        shutil.copy2(path, path.with_name(path.name + '.before-vp-' + uuid4().hex))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
    return digest(text)


def merge(target, update):
    for key, value in update.items():
        if isinstance(value, dict):
            child = target.setdefault(key, {})
            if not isinstance(child, dict):
                raise ValueError(f"Expected a mapping for {key}; existing config needs review")
            merge(child, value)
        else:
            target[key] = value


def main(bootstrap=False, video_profile=False, reset_persona=False, transport='mcp'):
    if reset_persona and not video_profile:
        raise ValueError('--reset-persona requires --video-profile')
    HOME.mkdir(parents=True, exist_ok=True)
    path = HOME / "config.yaml"
    if video_profile and path.exists() and not (HOME / 'plugins/video_producer/project-root.txt').is_file():
        raise ValueError(f'Existing Video Producer profile at {HOME} is not managed by this installer.')
    config = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
    config = config or {}
    state_path = HOME / 'video-producer-managed.json'
    managed = json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists() else {}
    if path.exists() and not path.with_suffix(".yaml.before-vp").exists():
        shutil.copy2(path, path.with_suffix(".yaml.before-vp"))
    merge(config, {
        "model_aliases": {"video_producer_local": {"model": MODEL, "provider": "custom",
                                                   "base_url": "http://127.0.0.1:11434/v1"}},
    })
    if video_profile:
        merge(config, {
            'model': {'default': MODEL, 'provider': 'custom', 'base_url': 'http://127.0.0.1:11434/v1', 'context_length': 65536},
            'agent': {'reasoning_effort': 'none'},
            'tools': {'tool_search': {'enabled': False}},
            'terminal': {'cwd': str(ROOT.resolve())},
            'platform_toolsets': {'cli': ['video_producer', 'skills', 'terminal', 'file']},
        })
    # Preserve the user's chosen Hermes model and unrelated runtime settings.
    # Enable exactly one Video Producer transport. Preserve unrelated connections.
    servers = config.setdefault('mcp_servers', {})
    if video_profile and not bootstrap:
        # Resolve ships this stdio server. Preserve any existing connection settings.
        servers.setdefault('resolve', {
            'command': os.environ.get('VP_RESOLVE_MCP_EXE') or str(
                Path(os.environ.get('ProgramFiles', r'C:\Program Files')) /
                'Blackmagic Design/DaVinci Resolve/ResolveMCP.exe'),
            'args': [],
        })
        config['platform_toolsets']['cli'].append('resolve')
    if not bootstrap and transport == 'mcp':
        servers['video_producer'] = {
            'command': str(ROOT / '.venv/Scripts/python.exe'),
            'args': ['-E', '-s', '-u', str(ROOT / 'deploy/run_mcp.py')],
        }
    elif not bootstrap:
        servers.pop('video_producer', None)
    plugins = config.setdefault('plugins', {})
    plugins['enabled'] = sorted(set(plugins.get('enabled') or []) | {'video_producer'})
    plugins['disabled'] = [name for name in (plugins.get('disabled') or []) if name != 'video_producer']
    if bootstrap or transport == 'mcp':
        plugins['enabled'].remove('video_producer')
        plugins['disabled'].append('video_producer')
    # Existing project skill junctions still work. Never remove a working discovery path.
    providers = config.setdefault("custom_providers", [])
    if not isinstance(providers, list):
        raise ValueError("custom_providers must be a list")
    provider = next((p for p in providers if p.get("name") == "ollama"), None)
    if provider is None:
        provider = {"name": "ollama", "base_url": "http://127.0.0.1:11434/v1", "api_key": "ollama"}
        providers.append(provider)
    models = provider.setdefault("models", {})
    if not isinstance(models, dict):
        # An early installer revision emitted a list; only migrate our sole demo entry.
        if models == [{"id": MODEL, "context_length": 65536}]:
            models = provider["models"] = {}
        else:
            raise ValueError("Provider models must be a mapping; existing config needs review")
    models[MODEL] = {"context_length": 65536}
    plugin_dir = HOME / 'plugins/video_producer'
    binding = plugin_dir / 'project-root.txt'
    if plugin_dir.exists() and not binding.is_file():
        raise ValueError(f'Existing plugin at {plugin_dir} is not managed by this installer.')
    if binding.is_file() and Path(binding.read_text(encoding='utf-8').strip()).resolve() != ROOT.resolve():
        raise ValueError(f'Video Producer is already linked to a different checkout: {binding}')
    plugin_dir.mkdir(parents=True, exist_ok=True)
    for name in ('__init__.py', 'mcp_client.py', 'plugin.yaml'):
        shutil.copy2(PLUGIN_SOURCE / name, plugin_dir / name)
    binding.write_text(str(ROOT.resolve()), encoding='utf-8')
    if video_profile:
        soul = HOME / 'SOUL.md'
        # Reuse the established editing persona; do not maintain a second prompt.
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'surfaces'))
        from agent_core import SYSTEM
        persona = SYSTEM + '\n'
        managed['persona'] = install_managed_text(soul, persona, managed.get('persona'), reset_persona)
        # AGENTS.md carries current routing even when a customized SOUL is preserved.
        managed['instructions'] = install_managed_text(
            HOME / 'AGENTS.md', (PLUGIN_SOURCE.parents[2] / 'AGENTS.md').read_text(encoding='utf-8'),
            managed.get('instructions'))
        (HOME / 'profile.yaml').write_text(yaml.safe_dump({
            'display_name': 'Video Producer',
            'description': 'Local video editing with DaVinci Resolve.',
            'description_auto': False,
        }), encoding='utf-8')
        if not (HOME / '.env').exists():
            (HOME / '.env').write_text('', encoding='utf-8')

    # Profile-local discovery works before the editing plugin or project deps exist.
    setup_skill = HOME / 'skills/video-producer-setup'
    setup_skill.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SETUP_SKILL, setup_skill / 'SKILL.md')
    (setup_skill / 'project-root.txt').write_text(str(ROOT.resolve()), encoding='utf-8')

    if not bootstrap:
        hashes = managed.setdefault('skills', {})
        for source in sorted(SKILLS_SOURCE.glob('*/SKILL.md')):
            target = HOME / 'skills' / source.parent.name / 'SKILL.md'
            hashes[source.parent.name] = install_managed_text(
                target, source.read_text(encoding='utf-8'), hashes.get(source.parent.name))
    state_path.write_text(json.dumps(managed, indent=2), encoding='utf-8')
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')

    write_project_settings()
    print(f"Added Video Producer to existing Hermes profile: {HOME}")
    print(f"Local model alias available: video_producer_local ({MODEL}).")


def write_project_settings():
    """Write the checkout's own model/backend settings (.env and data/model_config.json).

    Every route needs these: the MCP server reads them, not the Hermes config.
    """
    env_path = ROOT / ".env"
    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    settings = {"LLM_MODEL": MODEL, "LLM_NUM_CTX": "65536", "VLM_MODEL": "gemma4:12b",
                "LLM_BASE_URL": "http://127.0.0.1:11434/v1", "VP_RESOLVE_BACKEND": "mcp",
                "VP_TRANSCRIBE_BACKEND": "whispercpp"}
    lines = [line for line in lines if line.split("=", 1)[0].strip() not in settings]
    env_path.write_text("\n".join(lines + [f"{k}={v}" for k, v in settings.items()]) + "\n", encoding="utf-8")
    override = ROOT / "data/model_config.json"
    data = json.loads(override.read_text()) if override.exists() else {}
    data.update(orchestrator=MODEL, vision="gemma4:12b", num_ctx=65536)
    override.parent.mkdir(parents=True, exist_ok=True)
    override.write_text(json.dumps(data, indent=2), encoding="utf-8")


def configure_verified(hermes_python, **kwargs):
    """Verify a staged profile before replacing the active connection/configuration."""
    global HOME
    destination = HOME
    base = HOME.parent.parent if HOME.parent.name == 'profiles' else HOME
    hermes_root = base / 'hermes-agent'
    if not (hermes_root / 'hermes_bootstrap.py').is_file():
        raise RuntimeError(f'Public Hermes source runtime missing: {hermes_root}. Complete Hermes setup first.')
    with tempfile.TemporaryDirectory(prefix='vp-profile-') as directory:
        stage = Path(directory) / 'profile'
        stage.mkdir()
        # Only configuration and our skill/plugin files; no sessions, credentials or caches.
        for filename in ('config.yaml', 'SOUL.md', 'AGENTS.md', 'video-producer-managed.json'):
            if (destination / filename).is_file():
                shutil.copy2(destination / filename, stage / filename)
        for relative in ['plugins/video_producer', *[
                f'skills/{p.parent.name}' for p in SKILLS_SOURCE.glob('*/SKILL.md')]]:
            if (destination / relative).is_dir():
                shutil.copytree(destination / relative, stage / relative)
        # Include legacy/nested manifests in discovery checks. A stale _generated
        # copy can collide even though skills_list reports the expected name once.
        # These unowned files are read for verification only, never published.
        for source in (destination / 'skills').rglob('*.md'):
            target = stage / source.relative_to(destination)
            if source.is_file() and not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
        try:
            HOME = stage
            main(**kwargs)
        finally:
            HOME = destination
        from agent_core import TOOLS
        expected = Path(directory) / 'expected.json'
        expected.write_text(json.dumps({
            'tools': [t['function']['name'] for t in TOOLS],
            'skills': [p.parent.name for p in SKILLS_SOURCE.glob('*/SKILL.md')],
            'resolve_mcp': bool(kwargs.get('video_profile') and not kwargs.get('bootstrap')),
            'skill_hashes': {p.parent.name: hashlib.sha256(
                p.read_text(encoding='utf-8').encode('utf-8')).hexdigest()
                for p in SKILLS_SOURCE.glob('*/SKILL.md')},
        }), encoding='utf-8')
        report = ROOT / 'data/setup/agent-connection.json'
        env = dict(os.environ, HERMES_HOME=str(stage), HERMES_ENABLE_PROJECT_PLUGINS='false')
        # Do not load unrelated plugins or connect other servers during verification.
        cfg = yaml.safe_load((stage / 'config.yaml').read_text(encoding='utf-8'))
        staged_config = (stage / 'config.yaml').read_bytes()
        cfg['plugins']['enabled'] = ['video_producer'] if kwargs.get('transport') == 'plugin' else []
        checked_servers = {'video_producer', 'resolve'} if kwargs.get('video_profile') else {'video_producer'}
        cfg['mcp_servers'] = {k: v for k, v in cfg.get('mcp_servers', {}).items() if k in checked_servers}
        (stage / 'config.yaml').write_text(yaml.safe_dump(cfg), encoding='utf-8')
        proc = subprocess.run([str(hermes_python), '-I', str(ROOT / 'deploy/check_hermes.py'),
                               '--home', str(stage), '--hermes-root', str(hermes_root),
                               '--expected', str(expected), '--output', str(report)],
                              env=env, cwd=hermes_root, capture_output=True, text=True,
                              encoding='utf-8', errors='replace', timeout=180)
        if proc.returncode:
            detail = report.read_text(encoding='utf-8') if report.exists() else proc.stderr[-2000:]
            detail = detail.replace(str(stage), str(destination))
            raise RuntimeError(f'Agent verification failed; existing profile preserved. {detail}')
        (stage / 'config.yaml').write_bytes(staged_config)
        # Publish only authored configuration, never probe-created caches/logs.
        for relative in ('SOUL.md', 'AGENTS.md', 'profile.yaml', '.env',
                         'video-producer-managed.json', 'plugins/video_producer',
                         'skills/video-producer-setup',
                         *(f'skills/{p.parent.name}' for p in SKILLS_SOURCE.glob('*/SKILL.md')),
                         'config.yaml'):
            source = stage / relative
            target = destination / relative
            if source.is_dir():
                shutil.copytree(source, target, dirs_exist_ok=True)
            elif source.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                if relative == '.env' and target.exists():
                    continue  # Never replace existing profile credentials with the staged empty file.
                if relative == 'config.yaml' and target.exists():
                    shutil.copy2(target, target.with_name('config.yaml.before-vp-' + uuid4().hex))
                temporary = target.with_name(target.name + '.vp-' + uuid4().hex)
                shutil.copy2(source, temporary)
                temporary.replace(target)
        # Persona/skill backups created in staging must survive publication too.
        for backup in stage.glob('*.before-vp-*'):
            shutil.copy2(backup, destination / backup.name)
        print(f'Verified tool and skill connection; installed profile: {destination}')
        if report.exists():
            custom = json.loads(report.read_text(encoding='utf-8')).get('customized_skills', [])
            if custom:
                print('Preserved customized skills; review their routing: ' + ', '.join(custom))
        print('Desktop editing and export still require a live acceptance test.')


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bootstrap', action='store_true')
    # The PowerShell entry points resolve the public app's home before calling us.
    symlink_route = '--symlink-route' in sys.argv
    parser.add_argument('--home', type=Path, required=not symlink_route)
    parser.add_argument('--video-profile', action='store_true')
    parser.add_argument('--transport', choices=('mcp', 'plugin'), default='mcp',
                        help='Desktop uses direct MCP by default; plugin is an optional alternative.')
    parser.add_argument('--hermes-python', type=Path, required=not symlink_route,
                        help='Interpreter discovered from the existing public Hermes installation.')
    parser.add_argument('--reset-persona', action='store_true',
                        help='Back up and replace the named Video Producer profile persona.')
    parser.add_argument('--symlink-route', action='store_true',
                        help='Write only the checkout settings (.env, data/model_config.json). Leaves the '
                             'Hermes home, profile, persona and .agents/skills junction alone; '
                             'deploy/setup-symlink-route.ps1 wires an existing profile.')
    args = parser.parse_args()
    if args.symlink_route:
        if args.bootstrap or args.video_profile or args.reset_persona:
            parser.error('--symlink-route cannot be combined with --bootstrap, --video-profile or --reset-persona')
        write_project_settings()
        print(f"Wrote Video Producer settings for the symlink route: {ROOT / '.env'} and {ROOT / 'data/model_config.json'}")
        sys.exit(0)
    if args.home:
        HOME = args.home.expanduser().resolve()
    if args.video_profile:
        # HERMES_HOME can be the root or the active named profile.
        base = HOME.parent.parent if HOME.parent.name == 'profiles' else HOME
        HOME = base / 'profiles/video-producer'
    configure_verified(args.hermes_python, bootstrap=args.bootstrap, video_profile=args.video_profile,
                       reset_persona=args.reset_persona, transport=args.transport)
