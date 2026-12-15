"""Check the configured profile through the installed Hermes tool/skill loaders.

Run with Hermes's interpreter, not the video environment. Does not edit footage.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def check_skills(expected):
    """Listing can hide collisions: resolve the exact names the editor will use."""
    from tools.skills_tool import _find_all_skills, _skill_search_dirs, _locate_skill
    skills = {s['name'] for s in _find_all_skills(skip_disabled=True)}
    missing = set(expected['skills']) - skills
    # Resolve names before checking listing visibility: newer Hermes omits ambiguous
    # names from the list, but the locator reports their exact conflicting paths.
    search_dirs = _skill_search_dirs()
    # Current Hermes uses tiered roots; older releases used separate directory lists.
    if len(search_dirs) == 2:
        roots, _ = search_dirs
        locate_args = (roots,)
    else:
        project_dirs, all_dirs, _ = search_dirs
        locate_args = (project_dirs, all_dirs)
    customized = []
    for name in expected['skills']:
        error, _, path = _locate_skill(name, None, *locate_args)
        if error:
            raise RuntimeError(f'Cannot load skill {name}: {error}')
        content = path.read_text(encoding='utf-8')
        digest = hashlib.sha256(content.encode('utf-8')).hexdigest()
        wanted = expected.get('skill_hashes', {}).get(name)
        if wanted and wanted != digest:
            customized.append(name)
    if missing:
        raise RuntimeError(f'Missing or disabled profile skills: {sorted(missing)}')
    return customized


def check(home, hermes_root, expected):
    # Activate dependencies from the existing installation before entering the staged
    # profile. A temporary HERMES_HOME otherwise points PM at an empty runtime store.
    os.environ['HERMES_HOME'] = str(hermes_root.parent)
    os.environ['HERMES_ENABLE_PROJECT_PLUGINS'] = 'false'
    sys.path.insert(0, str(hermes_root))
    # Do not import hermes_bootstrap: it may resume a source update/build. This
    # read-only check activates only the dependency generation already installed.
    from pm.environments import activate_dependencies
    activate_dependencies(hermes_root)
    os.environ['HERMES_HOME'] = str(home)
    try:
        import hermes_yaml as yaml
    except ModuleNotFoundError as exc:
        if exc.name != 'hermes_yaml':
            raise
        import yaml
    from hermes_cli.plugins import discover_plugins, get_plugin_manager
    from hermes_cli.tools_config import _get_platform_tools
    from tools.registry import registry
    # Older Hermes versions export these from mcp_tool directly.
    try:
        from tools.mcp_tool_discovery import register_mcp_servers
        from tools.mcp_tool_lifecycle import shutdown_mcp_servers
    except ImportError:
        from tools.mcp_tool import register_mcp_servers, shutdown_mcp_servers

    config = yaml.safe_load((home / 'config.yaml').read_text(encoding='utf-8'))
    workdir = config.get('terminal', {}).get('cwd')
    if workdir:
        # Match Desktop's workspace when checking trusted project skill overrides.
        os.environ['TERMINAL_CWD'] = str(workdir)
    try:
        discover_plugins()
        servers = {k: v for k, v in config.get('mcp_servers', {}).items()
                   if k == 'video_producer' or (k == 'resolve' and expected.get('resolve_mcp'))}
        if servers:
            register_mcp_servers(servers)
        server = servers.get('video_producer')
        if server:
            from tools.mcp_tool_schema import mcp_prefixed_tool_name
            tool_name = lambda name: mcp_prefixed_tool_name('video_producer', name)
        else:
            tool_name = lambda name: name
        names = {tool_name(name) for name in expected['tools']}
        missing = sorted(names - set(registry.get_all_tool_names()))
        if missing:
            errors = [p.get('error') for p in get_plugin_manager().list_plugins()
                      if p['name'] == 'video_producer' and p.get('error')]
            raise RuntimeError(f'Missing tools: {missing}. Plugin errors: {errors}')
        enabled = _get_platform_tools(config, 'cli')
        # Resolve the actual selection; a valid catalog can still be disabled in the profile.
        from toolsets import resolve_toolset
        selected = set().union(*(set(resolve_toolset(ts)) for ts in enabled))
        if not names <= selected:
            raise RuntimeError(f'Profile tool selection hides: {sorted(names - selected)}')
        resolve_names = set()
        if expected.get('resolve_mcp'):
            resolve_names = set(registry.get_tool_names_for_toolset('mcp-resolve'))
            if not resolve_names:
                raise RuntimeError('Resolve MCP tools unavailable. Check the resolve connection in config.yaml, '
                                   'install Resolve Studio with ResolveMCP.exe, enable Local external scripting, '
                                   'and open a saved project before retrying.')
            if not resolve_names <= selected:
                raise RuntimeError('Profile tool selection hides Resolve MCP tools.')
        customized_skills = check_skills(expected)
        result = registry.dispatch(tool_name('help'), {})
        if isinstance(result, str):
            try:
                result = json.loads(result)
            except ValueError:
                pass
        if not result or (isinstance(result, dict) and (result.get('error') or result.get('isError'))) or 'ERROR:' in str(result):
            raise RuntimeError(f'Harmless help call failed: {result}')
        return {'passed': True, 'transport': 'mcp' if server else 'plugin',
                'tools': len(names), 'skills': len(expected['skills']), 'help_call': 'passed',
                'skill_lookup': 'passed', 'customized_skills': customized_skills,
                'resolve_tools': len(resolve_names),
                'desktop_editing_verified': False}
    finally:
        shutdown_mcp_servers()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--home', type=Path, required=True)
    parser.add_argument('--hermes-root', type=Path, required=True)
    parser.add_argument('--expected', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        report = check(args.home, args.hermes_root,
                       json.loads(args.expected.read_text(encoding='utf-8')))
    except Exception as exc:
        report = {'passed': False, 'error': str(exc), 'desktop_editing_verified': False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report))
    raise SystemExit(0 if report['passed'] else 1)
