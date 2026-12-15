---
name: find-moment-about
description: "Find moments by CONTENT - what is visible on screen (objects, people, robots, products, 3D renders, on-screen text, 'beautiful visuals'). Use WHENEVER the moment is described by its appearance/content - 'find the moment with the robot', 'where's the car render', 'three key moments with beautiful render visuals', 'shots of X'. PREFER THIS over find_key_moments any time the request names what should be on screen. Returns timecodes + what's there. Semantic visual search over ONE clip. A find with NO number returns EVERY confirmed match, so OMIT n; set n ONLY when the user gives a count ('find 3 moments with X', 'the best one' -> n=1). Use find_all_across_bin when the whole bin / library is meant."
when_to_use: "Find moments by CONTENT - what is visible on screen (objects, people, robots, products, 3D renders, on-screen text, 'beautiful visuals'). Use WHENEVER the moment is described by its appearance/content - 'find the moment with the robot', 'where's the car render', 'three key moments with beautiful render visuals', 'shots of X'. PREFER THIS over find_key_moments any time the request names what should be on screen. Returns timecodes + what's there. Semantic visual search over ONE clip. A find with NO number returns EVERY confirmed match, so OMIT n; set n ONLY when the user gives a count ('find 3 moments with X', 'the best one' -> n=1). Use find_all_across_bin when the whole bin / library is meant."
generated_from: surfaces/agent_core.py TOOLS["find_moment_about"]
---

# find_moment_about

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["find_moment_about"]` ->
> `_find_moment_about()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `query` (string) (required): what to look for, e.g. 'humanoid robot'
- `n` (integer): ONLY if the user states a number of moments; otherwise omit it (omitted = all matches). Never invent a default such as 3.
- `clip` (string): clip name/path if the user names one; otherwise omit to use the selected/open clip
