---
name: open-output-folder
description: "Open an output folder in Windows Explorer so the user can see their files directly. Use for 'open my clips', 'show me the files', 'open the folder', 'open that in Explorer', 'show me where they are', 'open the publish folder', 'open my renders', 'open highlights'. Defaults to whichever output folder has the most recently modified file. Optional folder hint: 'publish' = data/publish_for_media, 'render' = data/resolve_render, 'highlights' = data/highlights, 'packages' = data/media_packages."
when_to_use: "Open an output folder in Windows Explorer so the user can see their files directly. Use for 'open my clips', 'show me the files', 'open the folder', 'open that in Explorer', 'show me where they are', 'open the publish folder', 'open my renders', 'open highlights'. Defaults to whichever output folder has the most recently modified file. Optional folder hint: 'publish' = data/publish_for_media, 'render' = data/resolve_render, 'highlights' = data/highlights, 'packages' = data/media_packages."
generated_from: surfaces/agent_core.py TOOLS["open_output_folder"]
---

# open_output_folder

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["open_output_folder"]` ->
> `_open_output_folder()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `folder` (string): Optional: which folder to open - 'publish', 'render', 'highlights', 'packages', or a relative path. Omit to open the most recently active output folder.
