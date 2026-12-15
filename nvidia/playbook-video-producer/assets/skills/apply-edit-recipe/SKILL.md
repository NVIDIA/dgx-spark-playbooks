---
name: apply-edit-recipe
description: "Replay a PREVIOUSLY SAVED edit recipe (made via save_edit_recipe) onto footage - the 'edit small on a proxy, apply big on the master' workflow. backend='resolve' rebuilds the timeline against the target master reel (conform on a workstation); backend='ffmpeg' cuts a quick preview from any file. Use for 'apply recipe X to <clip/reel>', 'conform the edit to the full-res footage', 'apply the saved edit'. DO NOT use this for a fresh bulk split of raw footage with no saved recipe involved - that's batch_cut."
when_to_use: "Replay a PREVIOUSLY SAVED edit recipe (made via save_edit_recipe) onto footage - the 'edit small on a proxy, apply big on the master' workflow. backend='resolve' rebuilds the timeline against the target master reel (conform on a workstation); backend='ffmpeg' cuts a quick preview from any file. Use for 'apply recipe X to <clip/reel>', 'conform the edit to the full-res footage', 'apply the saved edit'. DO NOT use this for a fresh bulk split of raw footage with no saved recipe involved - that's batch_cut."
generated_from: surfaces/agent_core.py TOOLS["apply_edit_recipe"]
---

# apply_edit_recipe

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["apply_edit_recipe"]` ->
> `_apply_edit_recipe()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `name` (string) (required): Required saved recipe name, as returned by save_edit_recipe.
- `target_clip` (string): the master reel/clip name (Resolve) or file (ffmpeg)
- `backend` (string): 'resolve' (default) or 'ffmpeg' for a no-suite preview
