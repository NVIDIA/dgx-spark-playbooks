---
name: save-edit-recipe
description: "Save the LAST timeline edit as a portable, resolution-independent 'edit recipe' (timecodes + crop intent) so it can be applied to full-res footage on another machine. Use for 'save that as an edit recipe', 'save these cuts to apply to the full-res footage', 'save the edit so I can conform it on my workstation'."
when_to_use: "Save the LAST timeline edit as a portable, resolution-independent 'edit recipe' (timecodes + crop intent) so it can be applied to full-res footage on another machine. Use for 'save that as an edit recipe', 'save these cuts to apply to the full-res footage', 'save the edit so I can conform it on my workstation'."
generated_from: surfaces/agent_core.py TOOLS["save_edit_recipe"]
---

# save_edit_recipe

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["save_edit_recipe"]` ->
> `_save_edit_recipe()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `name` (string): name for the recipe (defaults to the timeline name)
