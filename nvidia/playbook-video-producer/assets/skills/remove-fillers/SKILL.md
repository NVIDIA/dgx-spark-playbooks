---
name: remove-fillers
description: "Tighten a TALKING clip by cutting filler words ('um / uh / er / ah / hmm') and long dead-air pauses, then rejoining what's left (ripple edit). Use for 'cut the ums', 'remove filler words', 'remove the ums and uhs', 'tighten this / tighten the audio', 'cut the dead air / long pauses / silences', 'clean up my narration', 'make it snappier'. Works on the clip you name, or the MOST RECENT produced clip. The original is never changed (undo = keep the original). For 'show me what you'd cut' set preview=true first."
when_to_use: "Tighten a TALKING clip by cutting filler words ('um / uh / er / ah / hmm') and long dead-air pauses, then rejoining what's left (ripple edit). Use for 'cut the ums', 'remove filler words', 'remove the ums and uhs', 'tighten this / tighten the audio', 'cut the dead air / long pauses / silences', 'clean up my narration', 'make it snappier'. Works on the clip you name, or the MOST RECENT produced clip. The original is never changed (undo = keep the original). For 'show me what you'd cut' set preview=true first."
generated_from: surfaces/agent_core.py TOOLS["remove_fillers"]
---

# remove_fillers

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["remove_fillers"]` ->
> `_remove_fillers()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `clip` (string): clip file name/path to tighten; omit to use the most recent produced clip
- `dead_air` (boolean): also cut long silent pauses (default true); set false to remove ONLY filler words and keep the pauses ('just the ums, leave the pauses')
- `aggressive` (boolean): also cut risky discourse-marker fillers (like/so/actually/'you know'/'i mean') that can be real words - only when the user asks to 'also cut likes / you-knows' or 'be aggressive'. Default false = safe disfluencies only.
- `preview` (boolean): true = report what WOULD be cut (counts + seconds) WITHOUT making the file, for 'show me what you'd cut / preview first'. Default false = do the cut.
