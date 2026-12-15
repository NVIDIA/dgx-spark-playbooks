---
name: reframe-all-ratios
description: "THE subject-tracking reframe tool (DaVinci Resolve SmartReframe - Neural Engine keeps the subject in frame). Use for ANY request with 'crop this', 'make this square', 'track the person', 'subject tracking', 'keep them in frame', whether one ratio or all. CALL IT IMMEDIATELY - do NOT ask the user which clip or look up clip names first. SOURCE: omit all source args when the user says 'this' / 'the current' / points at the open timeline - the tool automatically uses whatever timeline is open in Resolve. Only pass `timeline_name` when the user explicitly names a different timeline ('reframe the H100 timeline'); only pass `clip` when user names a specific media-pool clip. SOCIAL MODE: set `social=true` when the user says 'for my socials / for social media / crop for Instagram TikTok YouTube LinkedIn'. Creates platform-named timelines (TikTok_Reels_Vertical, Instagram_Square, YouTube_Twitter_Horizontal, etc.) and renders to data/publish_for_media/. `ratio` = a single ratio like '1:1' or '9:16' (omit = all 5); ignored when social=true. It never falls back silently - if it cannot resolve the source, it reports why. This reframes EVERY clip on the source timeline individually (one SmartReframe pass per clip) - if the user says 'fast'/'quick'/'quickly' reframe, use reframe_all_ratios_fast instead (one pass for the whole timeline, much faster)."
when_to_use: "THE subject-tracking reframe tool (DaVinci Resolve SmartReframe - Neural Engine keeps the subject in frame). Use for ANY request with 'crop this', 'make this square', 'track the person', 'subject tracking', 'keep them in frame', whether one ratio or all. CALL IT IMMEDIATELY - do NOT ask the user which clip or look up clip names first. SOURCE: omit all source args when the user says 'this' / 'the current' / points at the open timeline - the tool automatically uses whatever timeline is open in Resolve. Only pass `timeline_name` when the user explicitly names a different timeline ('reframe the H100 timeline'); only pass `clip` when user names a specific media-pool clip. SOCIAL MODE: set `social=true` when the user says 'for my socials / for social media / crop for Instagram TikTok YouTube LinkedIn'. Creates platform-named timelines (TikTok_Reels_Vertical, Instagram_Square, YouTube_Twitter_Horizontal, etc.) and renders to data/publish_for_media/. `ratio` = a single ratio like '1:1' or '9:16' (omit = all 5); ignored when social=true. It never falls back silently - if it cannot resolve the source, it reports why. This reframes EVERY clip on the source timeline individually (one SmartReframe pass per clip) - if the user says 'fast'/'quick'/'quickly' reframe, use reframe_all_ratios_fast instead (one pass for the whole timeline, much faster)."
generated_from: surfaces/agent_core.py TOOLS["reframe_all_ratios"]
---

# reframe_all_ratios

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["reframe_all_ratios"]` ->
> `_reframe_all_ratios()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `timeline_name` (string): name of an existing Resolve timeline to reframe (iterates all its clips). Pass 'current' to use whatever timeline is open right now in Resolve. Pass the explicit name when the user names it ('the Jensen timeline', 'reframe H100'). Use when the user says 'take that timeline', 'reframe the current timeline', 'reframe this for social' after a find-all step.
- `clip` (string): clip name to reframe, or 'selected' for highlighted/open-bin clip. Omit when using timeline_name or the last found moment.
- `social` (boolean): true = social delivery mode: platform-named timelines, rendered to data/publish_for_media/
- `ratio` (string): a single ratio e.g. '9:16'; omit for all 5; ignored when social=true
- `start_s` (number): seconds into the clip; omit when using timeline_name or the whole clip
- `duration_s` (number):
