---
name: set-prep-quality
description: "Set the visual analysis frame density for future prep runs using a named preset. Use for 'set prep to fast', 'use slow prep', 'prep with high accuracy', 'change prep quality', 'how accurate is prep', 'what prep settings am I using', 'make prep faster', 'more accurate prep'. Presets: fast (1 frame/8s — quick, coarser search), medium (1 frame/2s — default), accurate (1 frame/1s — densest, slowest). Call with no args to show current setting."
when_to_use: "Set the visual analysis frame density for future prep runs using a named preset. Use for 'set prep to fast', 'use slow prep', 'prep with high accuracy', 'change prep quality', 'how accurate is prep', 'what prep settings am I using', 'make prep faster', 'more accurate prep'. Presets: fast (1 frame/8s — quick, coarser search), medium (1 frame/2s — default), accurate (1 frame/1s — densest, slowest). Call with no args to show current setting."
generated_from: surfaces/agent_core.py TOOLS["set_prep_quality"]
---

# set_prep_quality

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["set_prep_quality"]` ->
> `_set_prep_quality()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `quality` (string): fast / medium / accurate (or slow/high/low as aliases). Omit to show current setting.
