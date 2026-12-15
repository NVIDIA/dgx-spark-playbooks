---
name: batch-cut
description: "Cut videos into smaller segments IN BULK (a whole folder or the current Resolve bin - it reads the bin automatically). Modes: 'time' (value=seconds, e.g. 60 for 1-min clips), 'size' (value=MB), 'scene' (shot boundaries), 'frames' (value=frame count, e.g. 300 for 300-frame segments - a CONSTANT frame count even across mixed fps; exact via resolve backend or accurate=true). BACKENDS: 'ffmpeg' = fast, writes segment FILES directly (data/cuts/<video>/). 'resolve' = runs the Resolve pipeline: a timeline of adjustable clips in a sub-bin per video; if the user wants FILES too, set export=true and it ALSO renders each segment out (data/cuts/<video>/, GPU, slower). ROUTING: if the project is open in Resolve / the source is a Resolve bin, or the user says 'in Resolve' / 'the resolve pipeline' / 'adjustable' -> backend='resolve'; if they ALSO want the clips saved/exported ('export them out', 'save the clips', 'render them') -> export=true. Only plain 'just give me the files fast' with no Resolve context -> backend='ffmpeg'. name_with_timecode -> files/clips named by their <clip>_HH-MM-SS timestamp. DO NOT use this to replay a PREVIOUSLY SAVED edit recipe (that's apply_edit_recipe) - this tool always makes a fresh bulk split, it has no concept of a saved recipe."
when_to_use: "Cut videos into smaller segments IN BULK (a whole folder or the current Resolve bin - it reads the bin automatically). Modes: 'time' (value=seconds, e.g. 60 for 1-min clips), 'size' (value=MB), 'scene' (shot boundaries), 'frames' (value=frame count, e.g. 300 for 300-frame segments - a CONSTANT frame count even across mixed fps; exact via resolve backend or accurate=true). BACKENDS: 'ffmpeg' = fast, writes segment FILES directly (data/cuts/<video>/). 'resolve' = runs the Resolve pipeline: a timeline of adjustable clips in a sub-bin per video; if the user wants FILES too, set export=true and it ALSO renders each segment out (data/cuts/<video>/, GPU, slower). ROUTING: if the project is open in Resolve / the source is a Resolve bin, or the user says 'in Resolve' / 'the resolve pipeline' / 'adjustable' -> backend='resolve'; if they ALSO want the clips saved/exported ('export them out', 'save the clips', 'render them') -> export=true. Only plain 'just give me the files fast' with no Resolve context -> backend='ffmpeg'. name_with_timecode -> files/clips named by their <clip>_HH-MM-SS timestamp. DO NOT use this to replay a PREVIOUSLY SAVED edit recipe (that's apply_edit_recipe) - this tool always makes a fresh bulk split, it has no concept of a saved recipe."
generated_from: surfaces/agent_core.py TOOLS["batch_cut"]
---

# batch_cut

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["batch_cut"]` ->
> `_batch_cut()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `folder` (string): folder of videos, a single file, or a Resolve bin
- `mode` (string): time | size | scene | frames
- `value` (number): seconds (time), MB (size), MIN segment seconds for scene (default 2), or FRAME COUNT for frames (default 300)
- `backend` (string): 'ffmpeg' (fast files) or 'resolve' (Resolve pipeline; use when a Resolve project is open / bin source / 'in resolve')
- `export` (boolean): resolve backend only: also RENDER each segment out to a file (for 'export them out', 'save the clips', 'render them'). Slower (GPU render).
- `accurate` (boolean): true if the user asks for frame-accurate / exact cuts (re-encode, slower); default false = fast stream-copy
- `name_with_timecode` (boolean): true if the user wants files named by timestamp (e.g. 'same name + timestamp'); names each <clip>_HH-MM-SS
- `per_clip_timelines` (boolean): resolve backend only. ONLY true when the user EXPLICITLY asks for each clip on its OWN/separate timeline ('put each clip in its own timeline', 'separate timelines', 'one timeline per clip'). Default (omit) puts a video's segments as clips on ONE timeline - which already exports each segment individually, so do NOT set this just because the user mentions exporting.
