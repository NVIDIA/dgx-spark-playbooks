---
name: export-drt
description: "Export the current timeline as a Resolve-native .drt file — the clean Resolve→Resolve handoff (open it directly in Resolve on a workstation, no relink dance). Use for 'export this as a Resolve timeline', 'give me a Resolve file / .drt', 'export the timeline for the workstation', 'a file to open in Resolve'. Prefer this over FCPXML/EDL for Resolve→Resolve."
when_to_use: "Export the current timeline as a Resolve-native .drt file — the clean Resolve→Resolve handoff (open it directly in Resolve on a workstation, no relink dance). Use for 'export this as a Resolve timeline', 'give me a Resolve file / .drt', 'export the timeline for the workstation', 'a file to open in Resolve'. Prefer this over FCPXML/EDL for Resolve→Resolve."
generated_from: surfaces/agent_core.py TOOLS["export_drt"]
---

# export_drt

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["export_drt"]` ->
> `_export_drt()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `name` (string): optional file name (defaults to resolve_timeline)
