---
name: reframe-video
description: "CENTER crop a video to an aspect ratio (9x16, 1x1, 16x9, 4x5, 2x1, 21x9) with FFmpeg. This does NOT track the subject - it's a fixed centered crop. Use ONLY when the user explicitly wants a plain/centered crop with NO tracking. For ANY 'subject tracking'/'tracked'/'keep them in frame' request, use reframe_all_ratios instead. native=true = native-resolution crop, no upscaling. start_s/duration_s limit to a segment."
when_to_use: "CENTER crop a video to an aspect ratio (9x16, 1x1, 16x9, 4x5, 2x1, 21x9) with FFmpeg. This does NOT track the subject - it's a fixed centered crop. Use ONLY when the user explicitly wants a plain/centered crop with NO tracking. For ANY 'subject tracking'/'tracked'/'keep them in frame' request, use reframe_all_ratios instead. native=true = native-resolution crop, no upscaling. start_s/duration_s limit to a segment."
generated_from: surfaces/agent_core.py TOOLS["reframe_video"]
---

# reframe_video

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["reframe_video"]` ->
> `_reframe_video()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `input_path` (string): optional clip path/name if not the main one - if the user names a clip pass it, otherwise OMIT this and the tool resolves the selected clip or open Resolve bin itself, same as every other tool's clip/input_path argument (SCOPE RULE) - do not call resolve_status first to figure this out
- `ratio` (string) (required):
- `native` (boolean):
- `start_s` (number):
- `duration_s` (number):
