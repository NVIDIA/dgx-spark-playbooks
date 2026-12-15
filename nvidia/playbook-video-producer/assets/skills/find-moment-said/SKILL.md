---
name: find-moment-said
description: "Find moments by what is SPOKEN - the words in the audio. Use for 'find where they say / mention / talk about X'. A name alone does not imply spoken search: use find_moment_about for objects, people or landmarks the user wants to SEE. Searches the clip's transcript. Returns timecodes + the quote."
when_to_use: "Find moments by what is SPOKEN - the words in the audio. Use for 'find where they say / mention / talk about X'. A name alone does not imply spoken search: use find_moment_about for objects, people or landmarks the user wants to SEE. Searches the clip's transcript. Returns timecodes + the quote."
generated_from: surfaces/agent_core.py TOOLS["find_moment_said"]
---

# find_moment_said

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["find_moment_said"]` ->
> `_find_moment_said()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `query` (string) (required):
- `n` (integer):
- `clip` (string): clip name/path if the user names one; otherwise omit to use the selected/open clip
