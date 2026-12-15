---
name: prep-media
description: "PREP videos so later searches are instant + accurate - builds the visual, audio, and (optionally) transcript indexes once, in the background. Use for 'prep these videos', 'prep this folder', 'get these ready', 'index these', 'prep this footage', 'make these searchable'. If the user does NOT name a folder or say 'these files', default to source='resolve_bin' (the open/selected Resolve bin) - do NOT ask which footage unless NOTHING is open or selected in Resolve at all. source='resolve_bin' for the SELECTED clips in Resolve (else the open bin), or a folder path like 'data/batch_in'. Set transcripts=false when the user says 'no transcripts' / 'without transcripts' / the footage has no speech (skips Whisper - much faster). Frame sampling auto-scales to clip length. IMPORTANT: for a big bin (>12 clips) prep asks you to confirm and does NOT start until you do - when the user says 'prep ALL / every clip / the whole bin', set force=true so it starts immediately. ALWAYS relay the tool's exact reply - if it says it did NOT start, tell the user that; never claim prep started when it didn't."
when_to_use: "PREP videos so later searches are instant + accurate - builds the visual, audio, and (optionally) transcript indexes once, in the background. Use for 'prep these videos', 'prep this folder', 'get these ready', 'index these', 'prep this footage', 'make these searchable'. If the user does NOT name a folder or say 'these files', default to source='resolve_bin' (the open/selected Resolve bin) - do NOT ask which footage unless NOTHING is open or selected in Resolve at all. source='resolve_bin' for the SELECTED clips in Resolve (else the open bin), or a folder path like 'data/batch_in'. Set transcripts=false when the user says 'no transcripts' / 'without transcripts' / the footage has no speech (skips Whisper - much faster). Frame sampling auto-scales to clip length. IMPORTANT: for a big bin (>12 clips) prep asks you to confirm and does NOT start until you do - when the user says 'prep ALL / every clip / the whole bin', set force=true so it starts immediately. ALWAYS relay the tool's exact reply - if it says it did NOT start, tell the user that; never claim prep started when it didn't."
generated_from: surfaces/agent_core.py TOOLS["prep_media"]
---

# prep_media

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["prep_media"]` ->
> `_prep_media()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `source` (string): 'resolve_bin' or a folder path
- `transcripts` (boolean): false to skip the Whisper transcript step (faster; for footage with no meaningful speech)
- `force` (boolean): true when the user clearly wants ALL clips in a big bin prepped (skips the many-clips confirm)
