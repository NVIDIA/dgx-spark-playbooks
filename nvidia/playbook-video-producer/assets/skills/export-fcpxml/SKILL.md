---
name: export-fcpxml
description: "Export the edit for a DIFFERENT, non-Resolve editor - Premiere or Final Cut. Use ONLY when the user names another app/editor: 'export for Premiere', 'for Final Cut', 'my editor uses Premiere', 'give me an XML for another app'. NOT for moving between Resolve machines (that's apply_edit_recipe / conform). Writes FCPXML (cuts + source in-points; relink to full-res)."
when_to_use: "Export the edit for a DIFFERENT, non-Resolve editor - Premiere or Final Cut. Use ONLY when the user names another app/editor: 'export for Premiere', 'for Final Cut', 'my editor uses Premiere', 'give me an XML for another app'. NOT for moving between Resolve machines (that's apply_edit_recipe / conform). Writes FCPXML (cuts + source in-points; relink to full-res)."
generated_from: surfaces/agent_core.py TOOLS["export_fcpxml"]
---

# export_fcpxml

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["export_fcpxml"]` ->
> `_export_fcpxml()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `name` (string) (required):
- `master_path` (string): optional path to the master file for the media link
