# Building a Resolve-Backed Tool, From Zero

**Who this is for:** someone building their own DaVinci Resolve agent — tool methods uniquely
tailored to their own productions, running reliably. The tools don't exist by default: the DaVinci
Resolve MCP is what lets you *discover and build* them. All you need to start is **Claude Code (or
another MCP-capable agent) and the DaVinci Resolve MCP server connected**. Nothing else.

This doc has two parts. **Part 1** explains *why* each step exists — read it once, skim it after.
**Part 2** is the literal walkthrough — follow it in order, step by step, with exactly what to do
and what to expect back. Two real worked examples run through both parts: `analyze_slate_and_rename`
(reads a clapperboard, renames the clip) and `setup_workspace` (creates a project's standard bins).

You can use the DaVinci Resolve MCP by itself to build something useful you trigger from Resolve's
own console, and only need Part 1 up through Phase 2 for that. Everything past Phase 2 is what
turns a one-off script into a named, reusable, agent-callable tool — one piece of Resolve API
capability, saved for good.

**For the whole picture beyond "build one tool"** — how the tools built here become skills, get
served by your own MCP, get driven by a router model, and get wired into Hermes — see
[development guidance](../docs/development.md) and the [skill catalog](../skills/README.md).

---

# Part 1 — The Methodology

## Phase 0 — Connect Claude to Resolve (one-time setup)

The vendor Resolve MCP is made up of 14 "tools" — but because it's an MCP, you never call a tool
yourself. You talk to your agent in plain English, and it decides when a tool call is warranted.
Resolve MCP currently works with Claude or Codex. To set it up:

1. **In DaVinci Resolve:** File → Setup AI Assistants... → select Claude. This registers and
   launches the vendor's own `ResolveMCP.exe` as an MCP server your agent can talk to. Nothing else
   to install or configure by hand.
2. **In Claude:** once connected, the DaVinci Resolve MCP tools just show up as available for that
   session. You'll typically see a confirmation the first time it checks (something like "DaVinci
   Resolve Studio 21.1 is running").
3. **You never type a tool name yourself.** Claude reads your request, picks the matching tool, and
   fills in the arguments — that's what "it's an MCP" means in practice.

That's the entire starting surface — all 14 vendor tools, what each does, and a concrete request
that would trigger it (your own wording doesn't have to match; Claude matches intent, not text):

| Tool | What it does | A request that triggers it |
|---|---|---|
| `get_resolve_status` | Checks whether Resolve is running and reachable | "Is Resolve running right now?" |
| `launch_resolve` | Starts Resolve if it isn't open | "Launch DaVinci Resolve." |
| `get_whats_new` | Recent feature/API changes for the installed build | "What's new in this version of Resolve?" |
| `search_scripting_api` | Keyword search across the whole scripting API surface | "Does Resolve's API have a way to detect a clapperboard/slate in a clip?" |
| `get_scripting_api` | Full stub/signature for a specific class or method | "Show me the full signature for `AnalyzeForSlate`." |
| `get_scripting_docs` | Prose developer documentation on a topic | "What do the docs say about how markers work?" |
| `run_script` | Runs a script against the live project, sandboxed (builtins only) | "Run `AnalyzeForSlate` on the clip I have selected right now and tell me exactly what it returns." |
| `run_script_unsafe` | Same, but with real file/OS/network access | "Run that against the actual file on disk — it needs ffmpeg." |
| `list_luts` | Lists installed LUTs | "What LUTs do I have installed?" |
| `generate_lut` | Creates a new LUT file | "Generate a LUT that pushes this footage warmer." |
| `delete_lut` | Removes a LUT | "Delete that LUT I just made." |
| `list_dctls` | Lists installed DCTLs (custom shader effects) | "What DCTLs are installed?" |
| `update_dctl` | Writes/edits a DCTL file | "Update that DCTL so the effect is stronger." |
| `delete_dctl` | Removes a DCTL | "Delete that DCTL." |

Everything below follows the same rule: any time this doc says "call `X`," read that as "ask for
the thing `X` does" — not as a literal command you type.

## Phase 1 — Explore your idea and verify it live

Resolve's scripting API is large and ships new features often. Ask "what's new in this build of
Resolve" before assuming you know the current surface. The only trustworthy way to learn a
capability is to try it for real, in conversation:

1. Ask whether Resolve's API can do the thing you want (triggers `search_scripting_api`) —
   e.g. "does Resolve have anything for detecting a slate/clapperboard in a clip?"
2. Ask to see that method's real signature and behavior (`get_scripting_api`/`get_scripting_docs`)
   — e.g. "show me `AnalyzeForSlate`'s actual signature and what it's documented to do."
3. Ask Claude to actually run it against a real clip and tell you what came back (`run_script`) —
   e.g. "run that on the clip I've got selected and show me the raw result." An API name that
   *sounds* like what you want can lie — agents aren't perfect, and only a real call on real
   footage proves it.

**Worked example — the assumption that turned out wrong:** the daily workflow this project's user
described was "detect the slate, then rename using what it says." The natural read of
`AnalyzeForSlate()` is that it does both. Live testing against a real slated clip
(`resolve_bridge/analyze_slate.py`'s docstring has the full trail) proved it only detects *where*
a slate is — a marker — and never reads the text on it. That single live check changed the whole
design: reading the text needed a second, different mechanism (a vision model over an extracted
frame), not a second Resolve API call. Skipping this step would have shipped a tool that silently
did the wrong thing.

## Phase 2 — Turn a proven capability into a reusable *operation*

Once a `run_script` call proves a capability works, don't leave it as a one-off script — write it
as a standalone **operation body**: a self-contained script string that:

- Uses **builtins only** — no `import` of anything, anywhere, even nested inside a function. The
  MCP sandbox blocks imports at every scope; this is not a style preference, `run_script` raises
  `PermissionError` the moment it sees one. Anything needing real file/OS/network access is a
  deliberate exception (`unsafe=True` → `run_script_unsafe`), not a default.
- Receives `resolve` and `project` **pre-injected** (the server does this for you) plus whatever
  `args` you pass in.
- Sets a single `result` dict as its only channel back out. Resolve objects themselves aren't
  JSON-serialisable — pull names/paths/numbers off them *inside* the body.
- Does the **whole logical operation** in one body, not several chatty round trips — each crossing
  into Resolve has a fixed cost (~150 ms), so five small calls where one would do is a real
  regression, not just untidy.

**Worked example:** `resolve_bridge/analyze_slate.py`'s `ANALYZE_BODY` — finds the named clip in
the current bin, calls `AnalyzeForSlate`, reads back whatever marker it dropped, and returns
`{clip, fps, file_path, duration_s, slate_detected, marker_frame, marker_duration}` in one round
trip. Everything the caller needs, nothing it has to fetch separately.

**Example 2:** `resolve_bridge/setup_workspace.py`'s `SETUP_BODY` — the user's other stated daily
habit ("I always set up my projects the same way — Inbox, Edited, Templates, Audio, Effects,
Social Cuts"). One body: read the Media Pool root's existing sub-bins, create only the ones missing
by name, return `{created, already_existed, project}`. Idempotent on purpose — a naive version that
just called `AddSubFolder` for every name, every time, would duplicate the bins on a second run.

**Example 3 — when a tool ISN'T a single operation body:** "find the key moments in this footage
and put them on a timeline" doesn't fit the Phase 2 pattern at all. There's no single Resolve API
call that finds "a laptop" in a video — that requires searching an already-built transcript/visual
index, refining candidate spans with a vision model, *then* one short Resolve call at the very end
to lay the results onto a timeline. This project actually has **two** tools for it, because "find
key moments" means two different things depending on your footage:

- **`find_all_to_timeline`** — one long clip, many moments *within* it (a keynote, a long take). This
  is a single-clip example: *"find every
  moment with a laptop and put them on a timeline called Spark"* matches this project's deterministic
  router for that exact phrasing (`find every/all ... with X ... and put them on a timeline called
  Y`) and calls `find_all_to_timeline` on the single resolved clip.
- **`find_all_across_bin`** — many separate clips in the open bin (a whole shoot, a library), same
  query searched across every prepped one, matches laid onto one combined timeline.
  This is the [playbook walkthrough](../../overview.md)'s Golden Gate Bridge search. Triggered by
  different phrasing — "search the whole bin for X" / "across these videos, find X" — a different
  router (`_find_bin_intent`) catches that pattern specifically, *because devstral was observed
  silently searching only one clip when the user actually meant the whole bin* (reproduced live,
  2026-09-14) — wrong-scope-but-succeeds is worse than an obvious failure, so the phrasing gap got a
  dedicated deterministic route rather than being left to the model to infer. **Unlike
  `find_all_to_timeline`, this router doesn't parse a "called Y" name out of the sentence** — checked
  live, 2026-09-28: adding "...and put them on a timeline called X" to the phrase gets swallowed
  whole into the search query instead, producing a garbled timeline name. Say the query and stop;
  the timeline gets an auto-generated name (`"<Query title> (library)"`).

**The lesson, not just the tool names:** once a capability is genuinely more than "one Resolve call,"
stop forcing it into an operation body. Build it as ordinary Python that composes whatever pieces it
actually needs (here: a transcript/vision search over already-prepped data, `resolve_op`/`run_script`
only for the final timeline write), and if two real scenarios need different tools rather than one
tool with a mode flag, build two — `skills/find-something-in-a-clip/SKILL.md` is the hand-authored
recipe that carries this exact scope decision for whichever model or person is picking between them.

## Phase 3 — Portability: skip this on a first build

**If you're starting from a truly empty folder — nothing else built yet — you can skip this whole
phase.** Your saved `setup()` function will just call `run_script` directly, and that's correct.
Nothing here is required to have a working tool. Go straight to Phase 4.

This phase only matters if the file Claude saves for you *already* calls something other than
`run_script` directly — which will only happen if you're working inside a project that already has
a small dispatcher module like this one's `resolve_op.py`. (That's why *this project's* real
`resolve_bridge/setup_workspace.py` has `import resolve_op` in it: `resolve_op.py` already existed
here from earlier work, so Claude reused it. On a fresh folder with none of this project's other
files, Claude has nothing like that to reuse, and won't invent one unless you specifically ask.)

If you ever *do* build (or inherit) one, here's the concrete problem it solves. There's more than
one way to reach a running copy of Resolve from Python:

- **`mcp`** — talk to the vendor's `ResolveMCP.exe`, the one Part 2's Step 1 connects. Works on any
  machine with Resolve installed. This project's default.
- **`native`** — a faster, direct connection some machines have if a private package happens to be
  installed. Not something you'll have by default.
- **`shim`** — an older fallback for machines that have neither of the above.

If every operation body called `run_script` directly, getting the *same* capability to work on a
machine without the vendor MCP server would mean copy-pasting that body and rewriting the
connection part — now two near-identical copies exist, and a bug fixed in one can silently survive
in the other. A small dispatcher fixes that: you still write the body **exactly once**, the same
string from Phase 2, and the dispatcher (`resolve_op.run(BODY, args)` here) checks which connection
method is actually available on the current machine and runs your one body through it.

**The short version:** on a first build, ignore this entirely. Only come back to it once you've got
more than one way to reach Resolve and don't want to maintain duplicate copies of the same logic.

## Phase 4 — Give it a name and a stable interface

Wrap the operation body in a small module under `resolve_bridge/` with one function per logical
step, so callers never see the raw string. `resolve_bridge/analyze_slate.py`'s `analyze(name)` and
`rename(name, new_name)` are the pattern: thin, typed-by-convention functions over
`resolve_op.run(...)`.

## Phase 5 — Wire it up as an agent-callable tool

A Resolve operation on its own isn't yet something an agent (or a person, by name) can invoke. Two
more pieces, both living in `surfaces/agent_core.py`:

1. A **Python orchestration function** — anything the sandboxed body itself can't do lives here:
   extracting video frames, calling a local vision model, formatting a duration string, deciding
   which of two code paths to take. `_analyze_slate_and_rename()` is this: it calls
   `analyze_slate.analyze()`, branches on whether a slate was found, extracts frames, calls the
   vision model with a different prompt depending on which branch, sanitizes the result, then calls
   `analyze_slate.rename()`.
2. A **`TOOLS` entry + `DISPATCH` entry** — a JSON-schema description (name, description, parameter
   schema) plus a `name -> function` mapping. This is what makes the tool *nameable* and
   *callable-by-arguments*, the same shape as any OpenAI-style function tool.

**Example 2:** `_setup_workspace(bins=None)` — no frame extraction or vision model needed here, just
orchestration: call `setup_workspace.setup()`, then turn its `{created, already_existed, project}`
back into a sentence a person would actually want to read. `setup_workspace` in `TOOLS`, same entry
in `DISPATCH`.

**Example 3:** `_find_all_to_timeline()` / `_find_all_across_bin()` — the orchestration function IS
most of the tool here, not a thin wrapper: it runs the transcript search, decides whether to spend
the vision model refining candidate spans, and only calls into `resolve_bridge/` at the very last
step to actually build the timeline. Two `TOOLS` entries, two `DISPATCH` entries, because they solve
different scopes (one clip vs. the whole bin) — see Phase 2's Example 3 for why that's two tools and
not one tool with a scope argument.

## Phase 6 — How "our own MCP" is actually built

This is the part that looks like magic until you see the two pieces it's really made of — both live
in `surfaces/`, and neither is complicated:

- **`agent_core.py` IS the `TOOLS` list + `DISPATCH` dict**, plus one orchestrator loop
  (`run_turn()`) that: sends `TOOLS` to a model alongside the conversation, gets back "call tool X
  with these arguments," looks up `DISPATCH[X]`, calls it, and feeds the result back in. That loop
  is what makes *this* project's own chat surface work — but the `TOOLS`/`DISPATCH` pair underneath
  it doesn't need that loop to be useful to someone else.
- **`mcp_server.py` serves that same pair as a real MCP server** — hand-rolled stdio JSON-RPC
  (~150 lines, no SDK dependency; the same protocol technique as talking *to* the vendor Resolve
  server, just the other side of the wire this time). `TOOLS`'s JSON-schema `"parameters"` field is
  already valid MCP `inputSchema` — zero conversion needed to expose it.

Put together: the moment a tool is in `TOOLS`+`DISPATCH`, it's callable two ways for free — through
your own orchestrator loop, or through any external MCP client (Codex, Hermes, Claude Code itself)
talking to `mcp_server.py`. Nothing extra to register for either path. This is "our MCP" — a tool
built *through* the vendor's Resolve MCP, now served back out *through our own*.

## Phase 7 — Turn the tool into a skill (and why it measurably matters)

A `TOOLS` description tells a caller *what arguments a tool takes*. It often can't carry *when* or
*why* to use it, or a wrong assumption a newcomer would naturally make — and for smaller/local
models in particular, that gap is not just cosmetic. This project measured one routing fix move
tool-selection accuracy from 76.7% to 90-100% on documented failure cases; the underlying lesson —
guidance beyond the raw schema changes whether the right tool actually gets picked — is exactly why
skill files exist as a separate step, not an afterthought.

Two kinds of skill exist in `skills/`, and it matters which one a given tool needs (see
`skills/README.md`):

- **Generated, 1:1 with the tool schema** (`tools/gen_skills.py`) — enough when the tool's own
  description already covers the judgment calls. Mechanical, always in sync with `TOOLS`, zero
  upkeep.
- **Hand-authored recipe** — needed when using the tool *correctly* requires knowledge the schema
  alone can't carry. `skills/advanced-rename-slate/SKILL.md` exists because "just call
  `AnalyzeForSlate` and use what it returns" is the wrong, natural-sounding approach — the skill
  states the real gotcha up front so nobody re-derives it the hard way.

## Phase 8 — Install both pieces into your agent system (Hermes)

Building `TOOLS`/`DISPATCH` and the `skills/` files doesn't make anything visible to Hermes by
itself — both need one registration step each, and they're independent of each other: registering
the MCP server makes the tools callable; trusting the skills folder makes the guidance visible.
Exact commands are in Part 2, Step 8.

## Phase 9 — Verify live again before calling it done

Unit tests catch regressions in logic you already trust; they don't catch a wrong assumption about
what Resolve's API actually does. Every claim in this doc was checked against a real running
Resolve instance with a real clip, not asserted from documentation. Do the same for anything new:
run the tool end-to-end against real footage, and report the *actual* before/after, not the
expected one.

## The whole path, one line each

```text
run_script (learn+verify live)
  -> operation body (builtins-only, one round trip, returns `result`)
    -> [optional] resolve_op.run() (same body, any connection method)
      -> resolve_bridge/<name>.py (named, stable functions)
        -> agent_core.py: orchestration fn + TOOLS entry + DISPATCH entry
          -> live for free on surfaces/mcp_server.py (our own MCP)
            -> skills/<name>/SKILL.md (generated, or hand-authored if judgment is needed)
              -> hermes mcp add (tools) + .agents/skills junction + hermes skills trust (skills)
                -> verify live, on real footage, before calling it done
```

---

# Part 2 — Build With Us: Step by Step

No rationale here — that's Part 1. This is the literal sequence: what to do, exactly what to say or
run, and exactly what to expect back. Walkthrough example: **`setup_workspace`** — a tool that
creates a project's standard Media Pool bins (Inbox, Edited, Templates, Audio, Effects, Social
Cuts), reusing any that already exist. Every command and every expected output below is copied from
this project's own real, live run of these exact steps — not hypothetical.

**If you truly have nothing yet — no repo, no other files** — Steps 6 and 7 below reference
`surfaces/agent_core.py` and `tools/gen_skills.py` as if they already exist, because in *this*
project they do (they were built once, earlier, the same way you're about to build them now). On
your first-ever tool, those two files don't exist — you're not "adding to" them, you're asking
Claude to **create** them, in the shape Part 1's Phase 6 and Phase 7 describe. Say so explicitly:
"I don't have an agent_core.py yet — create one with a TOOLS list, a DISPATCH dict, and this one
tool in it." Every tool after your first one really is just "add an entry" to what you already
built.

### Step 1 — Connect Claude to Resolve

**Do:** In DaVinci Resolve, go to **File → Setup AI Assistants... → select Claude**.
**Then:** In Claude, ask: `Is Resolve running?`
**Expect:** A confirmation naming the running build, e.g. `DaVinci Resolve Studio 21.1 is running.`

### Step 2 — Find the Resolve API call you need

**Say:** `Does Resolve's API have a way to create a folder/bin in the Media Pool, and can I check what bins already exist first?`
**Expect:** Claude names `MediaPool.AddSubFolder(folder, name)` and `Folder.GetSubFolderList()`, and
flags that `AddSubFolder` creates a **duplicate** if called again on a name that already exists —
so any real version must look up existing bins first.

### Step 3 — Verify it live, on your real project

**Say:** `Run that against my current project — list the Media Pool root's current sub-bins.`
**Expect:** Claude runs a real script and reports the *actual* bin names in your open project right
now — not placeholder text. If your project has no sub-bins yet, expect an empty list.

### Step 4 — Turn it into one reusable operation

**Say:** `Turn this into ONE script: takes a list of bin names, creates only the ones missing, and returns what it created vs. what already existed.`
**Expect:** Claude writes back a single Python source string (an "operation body") using only
Python builtins — no `import` statements anywhere in it.

### Step 5 — Save it as a real file

**Say:** `Save that as resolve_bridge/setup_workspace.py, with a setup(bins=None) function I can call from other code — default to Inbox, Edited, Templates, Audio, Effects, Social Cuts.`
**Expect:** A new file at `resolve_bridge/setup_workspace.py` containing the operation body plus a
`setup(bins=None)` wrapper function that calls `run_script` directly. Confirm it exists before
moving on — that's a complete, working tool as-is, nothing else required.

(If you're following this walkthrough inside a project that *already* has a small dispatcher module
— like this project's own `resolve_op.py` — Claude may reuse it instead, so your `setup()` might
call `resolve_op.run(BODY, args)` rather than `run_script` directly. Either is correct; see Part 1,
Phase 3, if you want to know what that dispatcher is for. On a brand-new folder you won't see it.)

### Step 6 — Make it callable by name

**Say:** `Add setup_workspace as a real tool: an orchestration function in surfaces/agent_core.py, plus a TOOLS entry and a DISPATCH entry, so I can trigger it by asking "set up my workspace."`
**Expect:** `surfaces/agent_core.py` now has a `_setup_workspace()` function, a `TOOLS` entry
describing it in plain language, and `"setup_workspace": _setup_workspace` in `DISPATCH`.

### Step 7 — Generate the skill file

**Run:**

```powershell
.venv/Scripts/python.exe tools/gen_skills.py
```

**Expect:**

```text
Wrote 50 SKILL.md files under skills/
```

(the number grows by one for your new tool) — and `skills/setup-workspace/SKILL.md` now exists.

### Step 8 — Install it into Hermes

**Run** (swap in your own project's venv and repo paths):

```powershell
hermes mcp add video_producer --command "D:\video_producer\.venv\Scripts\python.exe" --args "D:\video_producer\deploy\run_mcp.py"
cmd /c mklink /J ".agents\skills" "skills"
hermes skills trust "D:\video_producer"
```

**Expect:** `hermes mcp add` confirms `video_producer` was registered. `hermes skills trust`
reports how many project skills will load (it will include `setup-workspace`). If Hermes shows
`skills_index: 0` afterward, run `hermes tools enable skills` — that's the separate toggle that
makes the trusted index visible to the model.

### Step 9 — Test it for real

**Say (in Hermes):** `Set up my workspace.`
**Expect (first run):**

```text
Workspace set up in '<your project>' — created Inbox, Edited, Templates, Audio, Effects, Social Cuts.
```

**Say it again:** `Set up my workspace.`
**Expect (second run):**

```text
Workspace set up in '<your project>' — already had Inbox, Edited, Templates, Audio, Effects, Social Cuts.
```

Check the Media Pool directly — there should be exactly **one** of each bin, not two. If a second
run ever creates duplicates, Step 4's lookup-before-create logic is broken — fix that before
anything else, it's the one gotcha every version of this pattern has to get right.
