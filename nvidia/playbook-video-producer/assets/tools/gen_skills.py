"""
gen_skills.py - generate one SKILL.md per tool in agent_core.TOOLS/DISPATCH, so the project has a
real, honest "N skills" count to point to. GENERATED, not hand-maintained: agent_core.py's TOOLS list is the single source
of truth for both the live MCP tool schema AND these files, so they can't drift out of sync.

Writes directly into skills/<slug>/SKILL.md, alongside the hand-authored recipes (find-something-
in-a-clip/, reframe-9x16/, advanced-rename-slate/, ...) - NOT into a separate _generated/
subfolder (that nesting was removed 2026-09-21, by request: "skills should live in skills"). The
distinction between generated and hand-authored is carried by each file's own frontmatter/banner,
not by directory placement - see the GUARD below, which refuses to overwrite anything that doesn't
already carry the GENERATED banner, so this can never silently clobber a hand-authored recipe even
if a future tool name happens to collide with one.

This is DELIBERATELY additive, not a runtime change. The thin client and Hermes both still call
DISPATCH directly / over MCP - nothing here is loaded by either surface. These packages exist so
the project can be discussed and eventually adopted in a skill-discovery-based harness (Claude
Skills, Hermes skills, etc.) without changing today's tested, reliable direct-tool-call path.
See skills/README.md for the generated and authored skill catalog.

Run: .venv/Scripts/python.exe tools/gen_skills.py
"""
import os
import functools
import json
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "surfaces"))
sys.path.insert(0, HERE)

GENERATED_DIR = os.path.join(ROOT, "skills")
_GENERATED_MARKER = "GENERATED - do not hand-edit"


def _slug(name):
    return re.sub(r"_", "-", name.strip().lower())


def _wrap(text, width=100):
    import textwrap
    return "\n".join(textwrap.wrap(text, width=width)) or text


def _param_lines(params):
    props = (params or {}).get("properties") or {}
    required = set((params or {}).get("required") or [])
    lines = []
    for pname, pschema in props.items():
        ptype = pschema.get("type", "any")
        pdesc = pschema.get("description", "")
        req = " (required)" if pname in required else ""
        lines.append(f"- `{pname}` ({ptype}){req}: {pdesc}".rstrip())
    return lines


def main():
    import agent_core

    os.makedirs(GENERATED_DIR, exist_ok=True)
    written = []
    for entry in agent_core.TOOLS:
        fn = entry["function"]
        name = fn["name"]
        desc = fn.get("description", "").strip()
        params = fn.get("parameters") or {}
        impl = agent_core.DISPATCH.get(name)
        impl_base = impl.func if isinstance(impl, functools.partial) else impl
        impl_name = getattr(impl_base, "__name__", "?") if impl_base else "?"
        slug = _slug(name)
        skill_dir = os.path.join(GENERATED_DIR, slug)
        path = os.path.join(skill_dir, "SKILL.md")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                existing = f.read()
            if _GENERATED_MARKER not in existing:
                raise RuntimeError(
                    f"refusing to overwrite {path} - it exists but doesn't carry the GENERATED "
                    f"banner, so it looks hand-authored. A tool is now named '{slug}', colliding "
                    f"with a hand-authored skill folder - rename one of them.")
        os.makedirs(skill_dir, exist_ok=True)

        short_desc = json.dumps(desc, ensure_ascii=False)
        param_block = "\n".join(_param_lines(params)) or "- (no parameters)"

        content = f"""---
name: {slug}
description: {short_desc}
when_to_use: {json.dumps(desc, ensure_ascii=False)}
generated_from: surfaces/agent_core.py TOOLS["{name}"]
---

# {name}

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["{name}"]` ->
> `{impl_name}()` directly (or over MCP) - this file is a label, not a code path.

## Parameters
{param_block}
"""
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        written.append(slug)

    try:
        label = os.path.relpath(GENERATED_DIR, ROOT)
    except ValueError:
        label = os.path.abspath(GENERATED_DIR)
    print(f"Wrote {len(written)} SKILL.md files under {label}/")
    return written


if __name__ == "__main__":
    main()
