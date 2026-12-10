---
name: build-a-resolve-tool
description: The onboarding path from "just Claude Code + the Resolve MCP" to a real, callable, tested tool like the ones in this project — what to do first, and in what order.
when_to_use: Someone new is starting from just Claude Code and the DaVinci Resolve MCP connection and wants to build a tool/capability like this project's ("how do I build something like the Video Producer Agent", "how do I add a new Resolve tool", "where do I even start").
---

# Build a Resolve Tool

Full reference: [[../../resolve_bridge/BUILDING_TOOLS.md]] — Part 1 is the methodology (why),
Part 2 is a literal, no-fluff step-by-step walkthrough (exactly what to do/say/run and what to
expect back, using `setup_workspace` end to end). This file is the short version of Part 1 — the
order and the reasoning, not the literal commands.

## The order matters — don't skip ahead

0. **Connect Claude to Resolve first.** In DaVinci Resolve: File → Setup AI Assistants... → select
   Claude. That's the whole setup — it registers the vendor's `ResolveMCP.exe` as an MCP server
   Claude can talk to. From there you never call a tool by name yourself; you just talk in plain
   English and Claude decides when to use one. E.g. to trigger `get_whats_new`, just ask "what's
   new in this version of Resolve?" — see `BUILDING_TOOLS.md`'s Phase 0 table for more examples.
1. **Explore live, don't guess.** Ask Claude what Resolve's API can do, ask to see the real
   signature, then ask it to actually run the call against a real clip and tell you what came back
   (behind the scenes: `search_scripting_api` / `get_scripting_api` / `get_scripting_docs` /
   `run_script`, but you never type those names). An API name that sounds right can still be wrong
   — this project's slate tool exists because `AnalyzeForSlate()` sounds like it reads a slate's
   text and verifiably does not.
2. **Turn what you proved into one reusable operation body.** Builtins only (the sandbox blocks
   every `import`, even nested), one round trip, returns a `result` dict. This is the real unit of
   reuse — not a Python function, a script string `run_script` executes.
3. **Only if you need it: make that body portable.** Not a day-one step — add it only once you
   actually need the same operation reachable from a second machine/configuration.
4. **Name it.** A small module under `resolve_bridge/` with one function per step.
5. **Make it agent-callable.** An orchestration function (does whatever the sandboxed body can't —
   frame extraction, model calls, branching) plus a `TOOLS` schema entry and a `DISPATCH` mapping.
6. **Know what "our own MCP" actually is.** `agent_core.py` IS the `TOOLS`/`DISPATCH` pair plus one
   orchestrator loop; `mcp_server.py` serves that same pair as a real (hand-rolled, no SDK) MCP
   server. Once a tool is in `TOOLS`+`DISPATCH` it's callable both ways — no separate registration.
7. **Write the skill.** Generated (mechanical, from the schema) is enough unless using the tool
   correctly needs a judgment call the schema can't carry — then hand-author a recipe instead (see
   `skills/README.md` for which kind is which, and when to pick each). Not just tidiness: this
   project measured a routing fix move tool-selection accuracy from 76.7% to 90-100% on documented
   failure cases — guidance beyond the raw schema changes whether the right tool gets picked.
8. **Install both pieces into Hermes.** Two independent steps: `hermes mcp add video_producer
   --command "<venv>\python.exe" --args "<repo>\surfaces\mcp_server.py"` for the tools, and a
   `.agents\skills` junction to your `skills/` folder + `hermes skills trust "<repo>"` for the
   skill files. Full commands: `BUILDING_TOOLS.md` Phase 8.
9. **Verify live again, on real footage, before calling it done.** Tests catch logic regressions,
   not wrong assumptions about what Resolve's API actually does.

## Related
[[../advanced-rename-slate/SKILL]] — a hand-authored recipe that exists *because* step 1 caught a
wrong assumption; read it as the "what this looks like once built" companion to this "how to get
there" guide.
