---
name: make-resolve-highlights
description: "Find the best moments in a clip and lay them on a NEW EDITABLE Resolve timeline as separate clips the user can trim/reorder. Use ONLY when the user explicitly asks for a Resolve timeline or reel: 'make a highlights timeline', 'build a reel in Resolve', 'cut the highlights into a timeline', 'lay the highlights on a timeline'. DO NOT use for 'pull the best moments', 'top moments', 'best clips', 'key moments', 'show me the highlights' — those are find_key_moments. Default 3 highlights at NATIVE framing - no cropping/render unless asked."
when_to_use: "Find the best moments in a clip and lay them on a NEW EDITABLE Resolve timeline as separate clips the user can trim/reorder. Use ONLY when the user explicitly asks for a Resolve timeline or reel: 'make a highlights timeline', 'build a reel in Resolve', 'cut the highlights into a timeline', 'lay the highlights on a timeline'. DO NOT use for 'pull the best moments', 'top moments', 'best clips', 'key moments', 'show me the highlights' — those are find_key_moments. Default 3 highlights at NATIVE framing - no cropping/render unless asked."
generated_from: surfaces/agent_core.py TOOLS["make_resolve_highlights"]
---

# make_resolve_highlights

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["make_resolve_highlights"]` ->
> `_make_resolve_highlights()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `n` (integer): How many highlights. Default 3. Pass the number the user asks for ('give me 5 highlights' -> 5, 'just two' -> 2).
- `ratio` (string): ONLY set this if the user explicitly asks for an aspect ratio (e.g. '9:16', 'vertical', 'square'). Omit otherwise - highlights keep their native framing, and cropping is a separate step.
- `render` (boolean): ONLY true if the user asks to render/export/bake it out to a file. Omit to leave an editable timeline.
- `clip` (string): clip name if the user names one; omit to use the selected/open clip
