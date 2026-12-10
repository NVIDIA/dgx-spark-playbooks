---
name: find-key-moments
description: "Find the top N key moments by audio energy + scene cuts, when NO specific content is described - generic 'find the key moments' / 'top 3 moments'. IF the user describes WHAT the moment should contain (a render, object, robot, car, person, on-screen text, 'beautiful visuals'), use find_moment_about instead - even if they say 'key moments'. If a clip is named or already selected/open in Resolve, call this directly - do NOT call resolve_status first to check, that is not a precondition for this tool."
when_to_use: "Find the top N key moments by audio energy + scene cuts, when NO specific content is described - generic 'find the key moments' / 'top 3 moments'. IF the user describes WHAT the moment should contain (a render, object, robot, car, person, on-screen text, 'beautiful visuals'), use find_moment_about instead - even if they say 'key moments'. If a clip is named or already selected/open in Resolve, call this directly - do NOT call resolve_status first to check, that is not a precondition for this tool."
generated_from: surfaces/agent_core.py TOOLS["find_key_moments"]
---

# find_key_moments

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["find_key_moments"]` ->
> `_find_key_moments()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `input_path` (string): optional clip path/name if not the main one - if the user names a clip pass it, otherwise OMIT this and the tool resolves the selected clip or open Resolve bin itself
- `n` (integer):
