---
name: export-project-archive
description: "Archive a Resolve PROJECT to a portable .dra file (project structure only, NO media - the with-media path crashed Resolve live and is disabled pending investigation). Open directly on another machine via File > Restore Project Archive, then relink media separately. Use for 'archive this project', 'export the project archive', 'back up this project's structure'. Different from export_drt (a single TIMELINE) - this is the whole PROJECT. Defaults to the CURRENTLY OPEN project if none named."
when_to_use: "Archive a Resolve PROJECT to a portable .dra file (project structure only, NO media - the with-media path crashed Resolve live and is disabled pending investigation). Open directly on another machine via File > Restore Project Archive, then relink media separately. Use for 'archive this project', 'export the project archive', 'back up this project's structure'. Different from export_drt (a single TIMELINE) - this is the whole PROJECT. Defaults to the CURRENTLY OPEN project if none named."
generated_from: surfaces/agent_core.py TOOLS["export_project_archive"]
---

# export_project_archive

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["export_project_archive"]` ->
> `_export_project_archive()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `name` (string): project name; omit to use the currently open project
- `path` (string): output file path; omit for the default data/archives/ location
