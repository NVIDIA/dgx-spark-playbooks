# Skills — Index

Two different kinds of file live here, on purpose — don't confuse them.

## Hand-authored recipes (the real ones)

These explain *how to decide*, not just *what a tool's schema is*. Written for a human or an LLM
that needs the judgment calls a flat tool description can't carry.

- [find-something-in-a-clip](find-something-in-a-clip/SKILL.md) — the multi-stage decision behind "find X in this clip": scope
  (one clip vs. whole bin), which of 4 search signals to use, clip-targeting precedence, the
  transcript-then-vision-refine two-pass, and when to build the timeline in the same step.
- [reframe-9x16](reframe-9x16/SKILL.md) — backend selection (SmartReframe vs. deterministic pan/tilt/zoom vs.
  headless fallback) for cropping a clip to 9:16.
- [advanced-rename-slate](advanced-rename-slate/SKILL.md) — why "call AnalyzeForSlate and use what it generates" is wrong
  (Resolve's Slate analysis never reads the slate's text, only detects WHERE it is — verified
  live); the real recipe composes Resolve's detection with this project's own vision model.
- [build-a-resolve-tool](build-a-resolve-tool/SKILL.md) — onboarding, not a runtime recipe: the order of operations for
  going from "just Claude Code + the vendor Resolve MCP" to a real tested tool like the ones above.
  Full version: `resolve_bridge/BUILDING_TOOLS.md`.

## Everything else here — one flat file per tool, regenerated, not hand-maintained

One file (`skills/<tool-name>/SKILL.md`) per entry in `agent_core.TOOLS`, produced by
`tools/gen_skills.py` directly from the live tool schema — same source of truth the real MCP
tool-calling path uses, so there's no hand-maintained description to drift. They live **flat,
side by side with the hand-authored recipes above** — there is no separate `_generated/`
subfolder (removed 2026-09-21, by request: skills should live in `skills/`, not nested one level
deeper). The distinction is carried by each file's own frontmatter, not by directory placement:
generated files open with a **"GENERATED - do not hand-edit"** banner; the generator itself
refuses to overwrite any file that doesn't carry that banner, so a hand-authored recipe can never
be silently clobbered even if a future tool name happened to collide with one. Re-run the
generator after any `agent_core.TOOLS` schema change:

```powershell
.venv/Scripts/python.exe tools/gen_skills.py
```

These are genuinely live via the Hermes plugin (`.hermes/plugins/video_producer/`,
`ctx.register_skill()` per file, walks this whole directory with zero special-casing) — see the
next section for installation and discovery.

## Making Hermes see these

The [installer](../docs/reviewer-installation.md) copies the plugin into the named
Video Producer profile in the existing Hermes app. It binds the plugin to this
checkout and registers each flat skill with its metadata for on-demand loading.
Use `skills_list`, then `skill_view` with `video_producer:<skill-name>` to verify.
