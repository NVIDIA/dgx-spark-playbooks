---
name: find-all-to-timeline
description: "Find EVERY segment matching a thing across the whole clip and put them, trimmed to when it's visible, BACK-TO-BACK on a new editable Resolve timeline. Use for 'find every/all clips with X and put them on a timeline', 'make a supercut of X', 'find all the robot moments'. THE DEFAULT for any 'find X' / 'find all the clips/moments/segments with X' - an editor's 'clips' means moments INSIDE the one video they have selected, and a find with no number means ALL the matches in it (never just a few). Only switch to find_all_across_bin when the user explicitly says bin / library / 'these videos' / 'all my footage' / 'across the videos'. Use a number only if the user gives one ('find 3 moments with X' -> find_moment_about). Pass place=false when the user only wants to SEE the matches and did not ask for a timeline: it lists them, and 'put them on a timeline' places those afterwards. Say 'every/all' -> broad (all of them); a specific name -> just that. If the user names the timeline ('make a new timeline called X'), pass it as timeline_name. This is ONE step - do NOT also call find/make_reel separately. Searches the clip the user NAMES (pass `clip`), else the clip selected/open in Resolve; if none is resolvable or it isn't prepped, it tells the user - it never guesses a default clip."
when_to_use: "Find EVERY segment matching a thing across the whole clip and put them, trimmed to when it's visible, BACK-TO-BACK on a new editable Resolve timeline. Use for 'find every/all clips with X and put them on a timeline', 'make a supercut of X', 'find all the robot moments'. THE DEFAULT for any 'find X' / 'find all the clips/moments/segments with X' - an editor's 'clips' means moments INSIDE the one video they have selected, and a find with no number means ALL the matches in it (never just a few). Only switch to find_all_across_bin when the user explicitly says bin / library / 'these videos' / 'all my footage' / 'across the videos'. Use a number only if the user gives one ('find 3 moments with X' -> find_moment_about). Pass place=false when the user only wants to SEE the matches and did not ask for a timeline: it lists them, and 'put them on a timeline' places those afterwards. Say 'every/all' -> broad (all of them); a specific name -> just that. If the user names the timeline ('make a new timeline called X'), pass it as timeline_name. This is ONE step - do NOT also call find/make_reel separately. Searches the clip the user NAMES (pass `clip`), else the clip selected/open in Resolve; if none is resolvable or it isn't prepped, it tells the user - it never guesses a default clip."
generated_from: surfaces/agent_core.py TOOLS["find_all_to_timeline"]
---

# find_all_to_timeline

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["find_all_to_timeline"]` ->
> `_find_all_to_timeline()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `query` (string) (required): the thing to find, e.g. 'robots' or 'the reachy robot'
- `timeline_name` (string): name for the new timeline if the user gave one
- `clip` (string): clip name to search IF the user names one (e.g. 'CESvideoplayback'); omit to use the selected/open clip
- `ratio` (string): only if the user asks to crop; else omit
- `reframe` (boolean): true ONLY if the user asks to crop/reframe in this request
- `place` (boolean): FALSE when the user only wants to see the matches and did not ask for a timeline (plain 'find X'): lists them instead of building a timeline. Default true.
