---
name: sort-clips
description: "Sort the clips in a Media Pool bin into sub-bins. by='duration' -> **Long/Medium/Short Format** by length (Resolve metadata, no footage touched). by='perspective' -> the GAMING clips into **Gaming - First Person** / **Gaming - Third Person** by camera view (vision model). by='content' -> GAMING clips into **Gaming - Fast / Slow** by measured motion. Non-gaming clips are left in place. Use for 'sort these clips by length' (duration); 'sort the gaming clips into first-person and third-person', 'split the gameplay by camera view / perspective', 'first person vs third person', 'split by camera angle' (perspective); 'sort the gaming clips into fast and slow', 'by pace', 'by speed/motion' (content). If the phrasing doesn't clearly name one, infer: mentions of 'view'/'angle'/'person' -> perspective; 'pace'/'speed'/'motion'/'fast-slow' -> content; otherwise default 'duration' - do not ask unless truly ambiguous. MOVES clips into new sub-bins; acts on the named bin else the open one - never ask which bin unless none is open/named."
when_to_use: "Sort the clips in a Media Pool bin into sub-bins. by='duration' -> **Long/Medium/Short Format** by length (Resolve metadata, no footage touched). by='perspective' -> the GAMING clips into **Gaming - First Person** / **Gaming - Third Person** by camera view (vision model). by='content' -> GAMING clips into **Gaming - Fast / Slow** by measured motion. Non-gaming clips are left in place. Use for 'sort these clips by length' (duration); 'sort the gaming clips into first-person and third-person', 'split the gameplay by camera view / perspective', 'first person vs third person', 'split by camera angle' (perspective); 'sort the gaming clips into fast and slow', 'by pace', 'by speed/motion' (content). If the phrasing doesn't clearly name one, infer: mentions of 'view'/'angle'/'person' -> perspective; 'pace'/'speed'/'motion'/'fast-slow' -> content; otherwise default 'duration' - do not ask unless truly ambiguous. MOVES clips into new sub-bins; acts on the named bin else the open one - never ask which bin unless none is open/named."
generated_from: surfaces/agent_core.py TOOLS["sort_clips"]
---

# sort_clips

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["sort_clips"]` ->
> `_sort_clips()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `by` (string): 'duration' (length), 'perspective' (gaming -> first/third person by camera view), or 'content' (gaming -> fast/slow by motion). Default 'duration'.
- `source_bin` (string): name of the bin to sort; omit to use the current/open Media Pool bin
