---
name: open-project
description: "Open/load a DaVinci Resolve PROJECT by name (Resolve's own Project Manager, not a clip/timeline). Use for 'open the X project', 'load the X project', 'switch to project X'. Different from ingest/reframe/etc. which act on clips within the currently open project."
when_to_use: "Open/load a DaVinci Resolve PROJECT by name (Resolve's own Project Manager, not a clip/timeline). Use for 'open the X project', 'load the X project', 'switch to project X'. Different from ingest/reframe/etc. which act on clips within the currently open project."
generated_from: surfaces/agent_core.py TOOLS["open_project"]
---

# open_project

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["open_project"]` ->
> `_open_project()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `name` (string) (required): exact project name as it appears in Resolve's Project Manager
