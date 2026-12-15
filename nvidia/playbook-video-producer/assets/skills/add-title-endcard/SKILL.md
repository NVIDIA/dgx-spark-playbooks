---
name: add-title-endcard
description: "Put an NVIDIA-branded TITLE card (and/or an END card) on a clip - a consistent, reusable open/close without hand-building it. Use for 'add a title card', 'put a title on this / on the reframe', 'add an end card / outro / call-to-action', 'brand this clip', 'add an intro'. Cards the clip you name (path/filename), or the MOST RECENT produced clip if none. Matches the clip's shape (vertical/landscape) and keeps its audio."
when_to_use: "Put an NVIDIA-branded TITLE card (and/or an END card) on a clip - a consistent, reusable open/close without hand-building it. Use for 'add a title card', 'put a title on this / on the reframe', 'add an end card / outro / call-to-action', 'brand this clip', 'add an intro'. Cards the clip you name (path/filename), or the MOST RECENT produced clip if none. Matches the clip's shape (vertical/landscape) and keeps its audio."
generated_from: surfaces/agent_core.py TOOLS["add_title_endcard"]
---

# add_title_endcard

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["add_title_endcard"]` ->
> `_add_title_endcard()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `clip` (string): clip file name/path to card; omit to use the most recent produced clip
- `title` (string): the big title line for the opening card (omit if only an end card)
- `subtitle` (string): optional smaller line under the title
- `eyebrow` (string): optional small uppercase label above the title (default 'Video Producer')
- `endcard` (string): the big line for a closing/outro card (omit if only a title)
- `end_sub` (string): optional smaller line under the end card
