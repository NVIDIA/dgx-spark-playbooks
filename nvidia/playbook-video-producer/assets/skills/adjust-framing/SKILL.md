---
name: adjust-framing
description: "Nudge the framing of the CURRENT clip in the DaVinci Resolve timeline (under the playhead) - for the artist to adjust after an auto-reframe. Use for 'reframe tighter', 'zoom out a bit', 'pan left', 'recenter'. Non-destructive; adjustable again."
when_to_use: "Nudge the framing of the CURRENT clip in the DaVinci Resolve timeline (under the playhead) - for the artist to adjust after an auto-reframe. Use for 'reframe tighter', 'zoom out a bit', 'pan left', 'recenter'. Non-destructive; adjustable again."
generated_from: surfaces/agent_core.py TOOLS["adjust_framing"]
---

# adjust_framing

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["adjust_framing"]` ->
> `_adjust_framing()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `direction` (string) (required): tighter | wider | left | right | up | down | recenter
- `amount` (number): strength, default 1
