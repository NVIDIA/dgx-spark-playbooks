---
name: make-vertical-highlights
description: "Find key moments and export each as a reframed vertical clip (FFmpeg, local). If a clip is named or already selected/open in Resolve, call this directly - do NOT call resolve_status first to check, that is not a precondition for this tool."
when_to_use: "Find key moments and export each as a reframed vertical clip (FFmpeg, local). If a clip is named or already selected/open in Resolve, call this directly - do NOT call resolve_status first to check, that is not a precondition for this tool."
generated_from: surfaces/agent_core.py TOOLS["make_vertical_highlights"]
---

# make_vertical_highlights

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["make_vertical_highlights"]` ->
> `_make_vertical_highlights()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `input_path` (string): optional clip path/name if not the main one - if the user names a clip pass it, otherwise OMIT this and the tool resolves the selected clip or open Resolve bin itself
- `n` (integer): Number of highlights to find and export; default 3.
- `ratio` (string): Output aspect ratio; default 9x16. Accepts 9x16, 1x1, 16x9, 4x5, 2x1, 21x9 (or colon spelling).
