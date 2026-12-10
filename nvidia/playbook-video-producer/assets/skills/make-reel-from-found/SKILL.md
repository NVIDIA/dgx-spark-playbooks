---
name: make-reel-from-found
description: "Put the FOUND moments onto a DaVinci Resolve timeline as SEPARATE, adjustable clips - editable, NOT flattened into one video. Use for 'make a reel of these', 'put these moments on a timeline', 'chain them so I can adjust'. By DEFAULT the clips are placed at their NATIVE framing (no crop) so the artist decides. After they trim, use export_timeline."
when_to_use: "Put the FOUND moments onto a DaVinci Resolve timeline as SEPARATE, adjustable clips - editable, NOT flattened into one video. Use for 'make a reel of these', 'put these moments on a timeline', 'chain them so I can adjust'. By DEFAULT the clips are placed at their NATIVE framing (no crop) so the artist decides. After they trim, use export_timeline."
generated_from: surfaces/agent_core.py TOOLS["make_reel_from_found"]
---

# make_reel_from_found

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["make_reel_from_found"]` ->
> `_make_reel_from_found()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `ratio` (string): e.g. 9:16, 16:9, 1:1 - only matters if reframe=true
- `reframe` (boolean): ONLY set true if the user explicitly asks to crop/reframe/track to an aspect ratio in THIS request (e.g. 'put them on a timeline in 9:16', '...and track them vertical'). If they just say 'put them on a timeline / as separate clips I can adjust', leave false so nothing is cropped.
- `timeline_name` (string): name for the new timeline if the user gave one (e.g. 'a timeline called GPUs' -> 'GPUs'). Omit to use the default name.
