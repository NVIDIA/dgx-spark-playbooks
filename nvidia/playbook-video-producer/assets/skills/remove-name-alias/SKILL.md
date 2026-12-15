---
name: remove-name-alias
description: "Undo add_name_alias - stop treating `alias` as a taught name mapping. Use when a previously-taught alias was wrong, no longer applies, or needs to be removed for any reason. Every add/remove is logged, so this is always traceable afterward."
when_to_use: "Undo add_name_alias - stop treating `alias` as a taught name mapping. Use when a previously-taught alias was wrong, no longer applies, or needs to be removed for any reason. Every add/remove is logged, so this is always traceable afterward."
generated_from: surfaces/agent_core.py TOOLS["remove_name_alias"]
---

# remove_name_alias

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["remove_name_alias"]` ->
> `_remove_name_alias()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `alias` (string) (required): the alias to remove, e.g. 'reachy' or 'golden gate bridge'
- `canonical` (string): optional: remove only this one mapping; omit to remove every mapping of the alias
