---
name: setup-workspace
description: "Create this project's standard top-level Media Pool bins - default Inbox, Edited, Templates, Audio, Effects, Social Cuts - reusing any bin that already exists by that exact name (never creates a duplicate, safe to run again on the same project). Use for 'set up my workspace', 'set up my project bins', 'create my usual folders', 'organize a new project the way I always do'."
when_to_use: "Create this project's standard top-level Media Pool bins - default Inbox, Edited, Templates, Audio, Effects, Social Cuts - reusing any bin that already exists by that exact name (never creates a duplicate, safe to run again on the same project). Use for 'set up my workspace', 'set up my project bins', 'create my usual folders', 'organize a new project the way I always do'."
generated_from: surfaces/agent_core.py TOOLS["setup_workspace"]
---

# setup_workspace

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["setup_workspace"]` ->
> `_setup_workspace()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `bins` (array): optional list of bin names to create instead of the default six
