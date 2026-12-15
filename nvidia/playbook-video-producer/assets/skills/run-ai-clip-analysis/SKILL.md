---
name: run-ai-clip-analysis
description: "Run Resolve Studio's own native Neural-Engine transcription (speaker-detecting, frame-accurate) on up to 5 selected clips or the open bin - an alternative source to the Whisper+Gemma prep pipeline, not a replacement for it. Stores results in data/resolve_ai/ and they become searchable the same way as any other transcript (e.g. find_moment_said) once cached. Clips with only this data appear Teal in the media pool. Use for 'run AI analysis', 'analyze with Resolve AI', 'run Resolve's AI on these clips', 'use Resolve AI analysis', 'run AI clip analysis', 'analyze clips with native AI', 'transcribe natively', 'use Resolve's own transcription'. Takes optional source (defaults to selected clips or open bin); more than 5 clips at once asks you to narrow the selection - each clip is a real ~10-20s blocking call."
when_to_use: "Run Resolve Studio's own native Neural-Engine transcription (speaker-detecting, frame-accurate) on up to 5 selected clips or the open bin - an alternative source to the Whisper+Gemma prep pipeline, not a replacement for it. Stores results in data/resolve_ai/ and they become searchable the same way as any other transcript (e.g. find_moment_said) once cached. Clips with only this data appear Teal in the media pool. Use for 'run AI analysis', 'analyze with Resolve AI', 'run Resolve's AI on these clips', 'use Resolve AI analysis', 'run AI clip analysis', 'analyze clips with native AI', 'transcribe natively', 'use Resolve's own transcription'. Takes optional source (defaults to selected clips or open bin); more than 5 clips at once asks you to narrow the selection - each clip is a real ~10-20s blocking call."
generated_from: surfaces/agent_core.py TOOLS["run_ai_clip_analysis"]
---

# run_ai_clip_analysis

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["run_ai_clip_analysis"]` ->
> `_run_ai_clip_analysis()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `source` (string): clips to analyze: 'resolve_bin' (default) or 'selected'
