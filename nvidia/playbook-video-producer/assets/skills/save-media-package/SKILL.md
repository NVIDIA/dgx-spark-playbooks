---
name: save-media-package
description: "Save/export the finished media as a delivery PACKAGE: renders any reframed timelines from reframe_all_ratios/_fast that haven't been exported yet (reframing no longer auto-exports - this IS the export step), then bundles everything produced this session into one dated folder with a browsable index. Use when the user says save / export / package / deliver / 'save out all the videos' / 'save the media package'. Example: 'save the media package as jensen_demo' -> call with name='jensen_demo'. The name is OPTIONAL - if none is given, omit it (a dated name is used)."
when_to_use: "Save/export the finished media as a delivery PACKAGE: renders any reframed timelines from reframe_all_ratios/_fast that haven't been exported yet (reframing no longer auto-exports - this IS the export step), then bundles everything produced this session into one dated folder with a browsable index. Use when the user says save / export / package / deliver / 'save out all the videos' / 'save the media package'. Example: 'save the media package as jensen_demo' -> call with name='jensen_demo'. The name is OPTIONAL - if none is given, omit it (a dated name is used)."
generated_from: surfaces/agent_core.py TOOLS["save_media_package"]
---

# save_media_package

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["save_media_package"]` ->
> `_save_media_package()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `name` (string): optional package name pulled from the request, e.g. 'as jensen_demo' -> 'jensen_demo'
- `path` (string): optional destination folder, e.g. 'save the package to D:\\Delivery' -> pass 'D:\\Delivery'. Omit to use the default data/packages/<name>/.
