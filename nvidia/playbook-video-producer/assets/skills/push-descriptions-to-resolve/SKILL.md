---
name: push-descriptions-to-resolve
description: "Write our prepped VLM descriptions + keywords onto the open bin's clips as Resolve clip METADATA, so the artist can search the footage in Resolve's OWN Media Pool search and build Smart Bins on it - natively, from our prep index. Use for 'make these searchable in Resolve', 'push the descriptions/keywords to Resolve', 'write our index to the clip metadata', 'make my footage searchable in the media pool', 'tag the clips in Resolve', 'write the descriptions and keywords back onto the clips', 'sync our index to Resolve'. Takes NO arguments - it always uses the already-prepped index for whatever's open. Do NOT ask which clips or which descriptions/keywords to use; just call it and relay the exact reply (how many clips were written, which were skipped as unprepped)."
when_to_use: "Write our prepped VLM descriptions + keywords onto the open bin's clips as Resolve clip METADATA, so the artist can search the footage in Resolve's OWN Media Pool search and build Smart Bins on it - natively, from our prep index. Use for 'make these searchable in Resolve', 'push the descriptions/keywords to Resolve', 'write our index to the clip metadata', 'make my footage searchable in the media pool', 'tag the clips in Resolve', 'write the descriptions and keywords back onto the clips', 'sync our index to Resolve'. Takes NO arguments - it always uses the already-prepped index for whatever's open. Do NOT ask which clips or which descriptions/keywords to use; just call it and relay the exact reply (how many clips were written, which were skipped as unprepped)."
generated_from: surfaces/agent_core.py TOOLS["push_descriptions_to_resolve"]
---

# push_descriptions_to_resolve

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["push_descriptions_to_resolve"]` ->
> `_push_descriptions_to_resolve()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- (no parameters)
