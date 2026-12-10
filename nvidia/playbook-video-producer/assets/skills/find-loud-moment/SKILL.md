---
name: find-loud-moment
description: "Find moments by SOUND - the loudest reaction beats (applause, cheers, reveals, emphasis). Use for 'the moment everyone applauds', 'the big reveal', 'the exciting / loud part'. No transcript needed. Uses the clip the user names (`clip`), else the selected/open clip."
when_to_use: "Find moments by SOUND - the loudest reaction beats (applause, cheers, reveals, emphasis). Use for 'the moment everyone applauds', 'the big reveal', 'the exciting / loud part'. No transcript needed. Uses the clip the user names (`clip`), else the selected/open clip."
generated_from: surfaces/agent_core.py TOOLS["find_loud_moment"]
---

# find_loud_moment

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["find_loud_moment"]` ->
> `_find_loud_moment()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `n` (integer):
- `clip` (string): clip name if named; omit to use the selected/open clip
