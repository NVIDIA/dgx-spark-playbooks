---
name: analyze-slate-and-rename
description: "Detect the clapperboard/slate in a clip (Resolve's native AnalyzeForSlate), read the title text off it with the vision model (Resolve's own analysis only detects WHERE the slate is, never what's written on it - confirmed live), then rename the clip to match, with the clip's duration appended (e.g. 'WESTERN HORIZON_00m12s'). If no slate is detected, falls back to a 3-5 word description of the overall shot read off frames sampled across the whole clip, same duration suffix. Use for 'analyze the slate and rename', 'run slate analysis on this clip', 'rename this based on the slate', 'read the slate and rename the clip'. Works on ONE clip - name it, or have exactly one clip selected in Resolve's Media Pool. If the title/description can't be read clearly, says so honestly and leaves the clip name unchanged."
when_to_use: "Detect the clapperboard/slate in a clip (Resolve's native AnalyzeForSlate), read the title text off it with the vision model (Resolve's own analysis only detects WHERE the slate is, never what's written on it - confirmed live), then rename the clip to match, with the clip's duration appended (e.g. 'WESTERN HORIZON_00m12s'). If no slate is detected, falls back to a 3-5 word description of the overall shot read off frames sampled across the whole clip, same duration suffix. Use for 'analyze the slate and rename', 'run slate analysis on this clip', 'rename this based on the slate', 'read the slate and rename the clip'. Works on ONE clip - name it, or have exactly one clip selected in Resolve's Media Pool. If the title/description can't be read clearly, says so honestly and leaves the clip name unchanged."
generated_from: surfaces/agent_core.py TOOLS["analyze_slate_and_rename"]
---

# analyze_slate_and_rename

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["analyze_slate_and_rename"]` ->
> `_analyze_slate_and_rename()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `name` (string): optional clip name - omit to use the single selected clip
