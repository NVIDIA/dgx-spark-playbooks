---
name: reframe-all-ratios-fast
description: "FAST/DEMO PATH for subject-tracking reframe. Use ONLY when the user explicitly says 'fast'/'quick'/'quickly' reframe (e.g. 'fast reframe this to all ratios', 'quick crop for socials'). Instead of reframe_all_ratios' one-SmartReframe-per-clip, this NESTS the whole source timeline into each target-ratio timeline as ONE item and runs SmartReframe ONCE per ratio - much faster on a multi-clip timeline, at the cost of tracking the whole nest as one composite instead of re-centering per shot. Always needs a source TIMELINE (never a bare clip name) - that IS the mechanism. Same ratio/social semantics as reframe_all_ratios."
when_to_use: "FAST/DEMO PATH for subject-tracking reframe. Use ONLY when the user explicitly says 'fast'/'quick'/'quickly' reframe (e.g. 'fast reframe this to all ratios', 'quick crop for socials'). Instead of reframe_all_ratios' one-SmartReframe-per-clip, this NESTS the whole source timeline into each target-ratio timeline as ONE item and runs SmartReframe ONCE per ratio - much faster on a multi-clip timeline, at the cost of tracking the whole nest as one composite instead of re-centering per shot. Always needs a source TIMELINE (never a bare clip name) - that IS the mechanism. Same ratio/social semantics as reframe_all_ratios."
generated_from: surfaces/agent_core.py TOOLS["reframe_all_ratios_fast"]
---

# reframe_all_ratios_fast

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["reframe_all_ratios_fast"]` ->
> `_reframe_all_ratios_fast()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `timeline_name` (string): name of the existing Resolve timeline to nest and reframe. Pass 'current' (or omit) to use whatever timeline is open right now in Resolve.
- `social` (boolean): true = social delivery mode: platform-named timelines, rendered to data/publish_for_media/
- `ratio` (string): a single ratio e.g. '9:16'; omit for all 5; ignored when social=true
- `duration_s` (number):
