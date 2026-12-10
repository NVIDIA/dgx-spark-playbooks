---
name: show-resolve
description: "Bring DaVinci Resolve to the FRONT and/or switch it to the right PAGE. Use for 'show me Resolve', 'bring Resolve up', 'where's Resolve', 'focus Resolve'. ALSO - and this is the important one - use it for NAVIGATION-BY-INTENT: **'I need to color grade something', 'I need to edit something', 'I need to export something', 'I want to grade/edit/render this', 'take me to the color/edit/deliver page', 'I need to do some VFX', 'let me mix the audio'**. These are requests to OPEN THAT PAGE - pass the user's phrase as `page` and open it. Do NOT explain HOW to color grade / edit / export; just switch Resolve to the page so they can do it. Map: grade/color/'the colors' -> color; edit/trim/timeline -> edit; export/render/deliver/output/publish -> deliver; composite/VFX/effects/'green screen'/key -> fusion; audio/sound/mix -> fairlight; import/ingest -> media. Just pass the phrase as page - the tool normalizes it."
when_to_use: "Bring DaVinci Resolve to the FRONT and/or switch it to the right PAGE. Use for 'show me Resolve', 'bring Resolve up', 'where's Resolve', 'focus Resolve'. ALSO - and this is the important one - use it for NAVIGATION-BY-INTENT: **'I need to color grade something', 'I need to edit something', 'I need to export something', 'I want to grade/edit/render this', 'take me to the color/edit/deliver page', 'I need to do some VFX', 'let me mix the audio'**. These are requests to OPEN THAT PAGE - pass the user's phrase as `page` and open it. Do NOT explain HOW to color grade / edit / export; just switch Resolve to the page so they can do it. Map: grade/color/'the colors' -> color; edit/trim/timeline -> edit; export/render/deliver/output/publish -> deliver; composite/VFX/effects/'green screen'/key -> fusion; audio/sound/mix -> fairlight; import/ingest -> media. Just pass the phrase as page - the tool normalizes it."
generated_from: surfaces/agent_core.py TOOLS["show_resolve"]
---

# show_resolve

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["show_resolve"]` ->
> `_show_resolve()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `page` (string): optional Resolve page to open: media|cut|edit|fusion|color|fairlight|deliver (synonyms ok: grade->color, render/export->deliver, audio->fairlight)
