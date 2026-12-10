"""video_producer Hermes plugin - registration.

Deliberately does NOT hand-duplicate tool schemas (48 as of 2026-09-21, always check
agent_core.TOOLS for the current real count - this comment WILL go stale, that's the point of
discovering live instead) the way Hermes's own calculator example
duplicates 2 (schemas.py/tools.py with hardcoded dicts). That pattern is exactly what caused the
tool-count drift this project's public-packaging audit found and fixed on 2026-09-18 (4 different
stale counts across 4 docs). Instead: tools + their schemas are discovered LIVE from this
project's own mcp_server.py subprocess at register() time (mcp_client.py), so this plugin can
never drift from agent_core.TOOLS/DISPATCH, the one real source of truth.

Skills work the same way: every skills/<name>/SKILL.md - the generated ones (produced by
tools/gen_skills.py directly from agent_core.TOOLS) and the hand-authored recipes live flat,
side by side (no separate _generated/ subfolder as of 2026-09-21) - are registered by walking the
one directory, not by a hardcoded list or a special case for either kind.
"""
import json
import logging
import os
from pathlib import Path

try:
    import hermes_yaml as yaml  # public Hermes on Python 3.14 uses ruamel.yaml
except ModuleNotFoundError as exc:
    if exc.name != 'hermes_yaml':
        raise
    import yaml  # older Hermes and standalone plugin tests

from . import mcp_client

logger = logging.getLogger(__name__)

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = mcp_client.PROJECT_ROOT
SKILLS_DIR = os.path.join(PROJECT_ROOT, "skills")


def _make_handler(client, tool_name):
    def handler(args: dict, **kwargs) -> str:
        del kwargs
        try:
            return client.call_tool(tool_name, args or {})
        except Exception as e:  # noqa: BLE001 - surface the real error to the model, don't swallow it
            return json.dumps({"error": f"{tool_name} failed: {e}"})
    return handler


def _register_tools(ctx):
    client = mcp_client.VideoProducerMCP()
    ctx.on_unload(client.close)
    tools = client.list_tools()
    if not tools:
        raise RuntimeError('Video Producer returned an empty tool catalog; check project setup.')
    for t in tools:
        name = t["name"]
        schema = {
            "name": name,
            "description": t.get("description", ""),
            "parameters": t.get("inputSchema", {"type": "object", "properties": {}}),
        }
        ctx.register_tool(name=name, toolset="video_producer", schema=schema, handler=_make_handler(client, name))
    return len(tools)


def _register_skills(ctx):
    paths = sorted(Path(SKILLS_DIR).glob('*/SKILL.md'))
    for path in paths:
        text = path.read_text(encoding='utf-8')
        metadata = yaml.safe_load(text.split('---', 2)[1])
        ctx.register_skill(path.parent.name, path,
                           description=metadata.get('description', ''), frontmatter=metadata)
    return len(paths)


def register(ctx):
    n_tools = _register_tools(ctx)
    n_skills = _register_skills(ctx)
    logger.info("video_producer plugin: registered %d tools, %d skills", n_tools, n_skills)
    if n_tools == 0:
        logger.warning("video_producer plugin: 0 tools registered - the project's tool server "
                        "could not be reached; nothing will work until that's fixed")
