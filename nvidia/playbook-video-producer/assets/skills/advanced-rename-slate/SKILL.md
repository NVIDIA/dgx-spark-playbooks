---
name: advanced-rename-slate
description: Detect a clapperboard/slate in footage and rename the clip to match its title — a two-tool composition, not a single Resolve feature.
when_to_use: >-
  "Analyze the slate and rename [this clip]" / "run slate analysis and rename" / "rename this based on the slate" / "read the slate and rename the clip" — any request to identify+apply a clip's real name from a physical/on-screen slate.
---

# Advanced Rename Slate

Resolve's own Slate analysis does **not** read the clapperboard's text — verified live, it only
detects WHERE a slate is (a marker), never WHAT is written on it. `analyze_slate_and_rename` covers
the full workflow in one call: detect → read the title with the vision model → rename. Just call it.

## Procedure

1. **One clip at a time.** Name it, or have exactly one clip selected in Resolve's Media Pool.
2. **Call `analyze_slate_and_rename`.** It handles detection, frame reading, and the rename itself.
3. **Relay the real result, honestly:**
   - No slate detected → say so, don't guess a name. Most footage has no clapperboard at all.
   - Title unreadable → leave the clip name unchanged, say so. A wrong automatic rename is worse
     than no rename.
   - Success → report the actual old → new name, not what was expected.

## Tools
[[../analyze-slate-and-rename/SKILL]] — the one agent tool wrapping this whole recipe (detect,
read, rename). Don't try to compose Resolve's raw scripting calls yourself; the tool already
handles the frame-sampling and vision-read gotchas that make a naive single-call approach fail.

## Related
[[../find-something-in-a-clip/SKILL]] — same lesson, different domain: one obvious-sounding
request needs several genuinely different tools/steps chosen correctly, not one API call.
