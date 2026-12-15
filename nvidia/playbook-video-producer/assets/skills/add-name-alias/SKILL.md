---
name: add-name-alias
description: "Teach BOTH transcript search AND visual (on-screen) search that a NAME the user says shows up differently in the data - auto-transcripts garble proper nouns, and vision descriptions often name a landmark/object generically instead of by its proper noun. Call this whenever the user tells you a name's real/other spelling, corrects one, or tells you what something visible actually is - e.g. 'the robot is called Rechi', 'reachy is spelled rechi', 'it's written Ritchie', 'that iconic orange suspension bridge is the Golden Gate Bridge'. After this, searching that name is exact in whichever modality has it. An alias can have SEVERAL canonicals - call it again with another one (e.g. 'jensen' = 'man in a leather jacket' and also 'man with grey hair') and a search matches any of them; it does not replace the earlier one."
when_to_use: "Teach BOTH transcript search AND visual (on-screen) search that a NAME the user says shows up differently in the data - auto-transcripts garble proper nouns, and vision descriptions often name a landmark/object generically instead of by its proper noun. Call this whenever the user tells you a name's real/other spelling, corrects one, or tells you what something visible actually is - e.g. 'the robot is called Rechi', 'reachy is spelled rechi', 'it's written Ritchie', 'that iconic orange suspension bridge is the Golden Gate Bridge'. After this, searching that name is exact in whichever modality has it. An alias can have SEVERAL canonicals - call it again with another one (e.g. 'jensen' = 'man in a leather jacket' and also 'man with grey hair') and a search matches any of them; it does not replace the earlier one."
generated_from: surfaces/agent_core.py TOOLS["add_name_alias"]
---

# add_name_alias

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["add_name_alias"]` ->
> `_add_name_alias()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `alias` (string) (required): what the user says/types, e.g. 'reachy' or 'golden gate bridge'
- `canonical` (string) (required): how it appears in the transcript or visual description, e.g. 'Rechi' or 'iconic orange suspension bridge'
