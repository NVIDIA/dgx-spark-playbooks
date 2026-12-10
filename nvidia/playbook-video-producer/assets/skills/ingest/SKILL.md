---
name: ingest
description: "Unzip an archive (.zip/.7z) or a folder of footage and import the videos into a Media Pool bin (default 'Inbox'). Use for 'unzip and ingest it', 'import my footage', 'ingest the zip in my downloads', 'load the tutorial footage', 'bring in these clips'. If no archive is named, grabs the most recent .zip/.7z in Downloads."
when_to_use: "Unzip an archive (.zip/.7z) or a folder of footage and import the videos into a Media Pool bin (default 'Inbox'). Use for 'unzip and ingest it', 'import my footage', 'ingest the zip in my downloads', 'load the tutorial footage', 'bring in these clips'. If no archive is named, grabs the most recent .zip/.7z in Downloads."
generated_from: surfaces/agent_core.py TOOLS["ingest"]
---

# ingest

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["ingest"]` ->
> `_ingest()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `archive` (string): path or filename of a .zip/.7z or a folder; omit to use the newest archive in Downloads
- `bin_name` (string): the Media Pool bin to import into (default 'Inbox')
