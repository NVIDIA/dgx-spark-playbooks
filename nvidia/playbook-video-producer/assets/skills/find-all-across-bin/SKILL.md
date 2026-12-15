---
name: find-all-across-bin
description: "Search for a thing across the PREPPED videos in the open bin (a whole LIBRARY) and put all the matches on ONE new timeline. ONLY when the user EXPLICITLY refers to many videos: 'across these videos', 'go through these videos and find every X', 'search the whole bin / library for X', 'look through my PREPPED footage for X', 'search whatever's READY / already prepped', 'all my footage'. NOT for 'find all the clips with X' when a clip is selected and no bin/library/videos is mentioned - that is find_all_to_timeline (ONE long video vs MANY videos are two different jobs). It naturally searches only prepped clips (skipping + reporting the rest), so it's the right tool to work with ready footage WHILE the rest is still prepping."
when_to_use: "Search for a thing across the PREPPED videos in the open bin (a whole LIBRARY) and put all the matches on ONE new timeline. ONLY when the user EXPLICITLY refers to many videos: 'across these videos', 'go through these videos and find every X', 'search the whole bin / library for X', 'look through my PREPPED footage for X', 'search whatever's READY / already prepped', 'all my footage'. NOT for 'find all the clips with X' when a clip is selected and no bin/library/videos is mentioned - that is find_all_to_timeline (ONE long video vs MANY videos are two different jobs). It naturally searches only prepped clips (skipping + reporting the rest), so it's the right tool to work with ready footage WHILE the rest is still prepping."
generated_from: surfaces/agent_core.py TOOLS["find_all_across_bin"]
---

# find_all_across_bin

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["find_all_across_bin"]` ->
> `_find_all_across_bin()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `query` (string) (required): the thing to find across the videos, e.g. 'robots'
- `timeline_name` (string): name for the new timeline if the user gave one
- `quick` (boolean): TRUE for a fast/rough pass - set it when the user says 'quick', 'fast', 'rough', 'instant', 'just which clips have X', or 'I don't need exact timing'. Skips the precise VLM confirm (approximate in/out, near-instant). Default false = precise.
- `fresh` (boolean): TRUE when the user wants a FRESH search - says 'fresh', 'from scratch', 'don't use cached results', 'no cache', 'clear the cache', 're-run it properly', or is timing/benchmarking. Ignores the result cache and re-searches every clip. THIS is how to clear/bypass the cache - never delete files to do it. Default false = reuse cached per-clip results (instant repeats).
- `place` (boolean): FALSE when the user only wants to see the matches and did not ask for a timeline (plain 'find X'): lists them instead of building a timeline. Default true = build the timeline.
