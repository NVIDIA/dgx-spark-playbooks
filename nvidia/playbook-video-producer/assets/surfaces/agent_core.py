"""
agent_core.py - the shared agent: local model + tool-calling loop.

Hermes uses this core through the MCP server.
Talks to the local Ollama model (OpenAI-compatible); LiteLLM gateway (ADR-002) slots in later.
Tools produce real outputs; produced files are recorded in LAST_ARTIFACTS so a surface can
report their locations to the user.
"""
from __future__ import annotations
import os
import sys
import json
import re
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from openai import OpenAI


import model_config          # ONE source of truth for the orchestrator/vision model names (runtime-swappable)

BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1")
# Orchestrator = everyday tool-calling model; VISION = the "look at the frame" model (ADR-016). The ACTIVE
# names are resolved per-request via model_config (env default > .env > UI override), so a dropdown change
# takes effect on the next turn with no restart. These module constants are the fallback defaults only.
LLM_MODEL = os.environ.get("LLM_MODEL", "devstral-small-2:latest")
VLM_MODEL = os.environ.get("VLM_MODEL", "gemma4:26b")
MODEL = LLM_MODEL
# Context window for tool-calling. Ollama's default (262k) is enormous - it slows every request AND
# balloons the KV-cache VRAM (57 GB!). Tool-calling needs very little (~2-4k), so cap it. Tunable via
# LLM_NUM_CTX; passed per-request so it doesn't depend on the OLLAMA_CONTEXT_LENGTH env. (8k = lean+fast.)
NUM_CTX = int(os.environ.get("LLM_NUM_CTX", "8192"))
DEFAULT_CLIP = os.path.join(ROOT, "data", "CESvideoplayback.mp4")
# The x64 shim Python that drives Resolve (fusionscript is x64). It's a SEPARATE interpreter that
# can't be derived from this file, so it's configurable: set VP_X64PY in .env on a new machine; the
# default follows the convention of a `python312-x64` folder in the user's home (portable across users).
X64PY = os.environ.get("VP_X64PY") or os.path.join(os.path.expanduser("~"), "python312-x64", "python.exe")

client = OpenAI(base_url=BASE_URL, api_key="ollama")

ROUTING_RULE = (
    "before calling any tool, think step by step, privately, about which tool best "
    "matches this request - consider the available tools, pick the single correct one, then call it "
    "directly. Do not narrate that thinking in your reply, just call the right tool. (Measured: this "
    "instruction took tool-selection accuracy on documented failure cases from 76.7% to 90-100% at "
    "near-zero added cost.)"
)
# Single source of truth for this instruction - both SYSTEM below (the thin client's live prompt)
# and tools/gen_agents_md.py (which regenerates the project-root AGENTS.md file Hermes/Codex
# auto-load) read THIS constant, so the two can never drift the way they did before the
# 2026-09-19 public-packaging audit found them quoting two different accuracy numbers for the
# exact same measurement (76.7%->90-100% here vs. a hand-typed "77% to 100%" in AGENTS.md).

# HARD ROUTING RULES: specific, load-bearing tool-selection instructions - as opposed to
# ROUTING_RULE above, which is a generic "think before calling" meta-instruction. Found missing
# from AGENTS.md live (2026-09-28): a Hermes user's exact "search the whole bin for the golden gate
# bridge" got a clarifying question instead of calling find_all_across_bin, because FIND-ALL RULE
# below - which explicitly covers that exact phrasing - lived ONLY in SYSTEM (the thin client's own
# prompt) and gen_agents_md.py only ever pulled in ROUTING_RULE. Same class of bug as the
# accuracy-number drift ROUTING_RULE's own comment describes, just a different rule the fix hadn't
# reached yet. Now a single source both SYSTEM and AGENTS.md draw from, so this can't recur for any
# of these four - only a FUTURE new rule added here-and-not-there could reintroduce the class of bug.
HARD_ROUTING_RULES = [
    ("PREPARATION RULE", None,
     "when asked to prep/index footage, make clips searchable, or get footage ready for searching, "
     "call prep_media directly. Pass the named folder/bin as source; otherwise omit source to use "
     "the open Resolve bin. Report that preparation started, then use prep_status for completion. "
     "These instructions apply in Hermes as well as the built-in chat loop."),
    ("SCOPE RULE", "important",
     "every tool acts on the clip the user NAMES (pass it as clip/input_path), "
     "else the clip they've SELECTED or the bin they have OPEN in Resolve. NEVER assume a default clip. "
     "If the user names a clip, pass it; otherwise OMIT the clip argument and let the tool resolve it from "
     "Resolve - the tool will ASK the user to pick if it can't tell. When the user says 'this clip / this "
     "footage / the selected clip', omit the clip arg (the tool reads the selection). For subject-tracking "
     "reframes, pass clip='selected' to reframe_all_ratios. The SAME applies to a tool's bin/folder/source "
     "argument: if the user does not name one, OMIT it and call the tool anyway - it resolves the current/ "
     "open Media Pool bin itself. Do NOT ask the user which bin/folder before calling a tool that has a "
     "sensible default for it - that is the tool's job, not a precondition for calling it."),
    ("SEARCH SIGNAL RULE", None,
     "choose by what the user wants to find: spoken words/mentions -> find_moment_said; "
     "visible objects, people, landmarks, on-screen text or beautiful visuals -> find_moment_about; "
     "loud sounds/reactions -> find_loud_moment; generic highlights without specific content -> "
     "find_key_moments. A proper name alone does not make a request a transcript search: 'show the "
     "Reachy robot' is visual; 'where they mention the Reachy robot' is spoken. Use the compound "
     "tools below for all-matches timeline or whole-bin requests."),
    ("PLAIN FIND RULE", "important",
     "in this tool, 'find X' / 'show me X' / 'where is X' ALWAYS means search the user's FOOTAGE for X - never "
     "shopping, the web, or a product - so NEVER ask which brand, model or kind of X they mean. Tolerate typos "
     "('laptopps' = laptops) and search what they typed. A find with NO number means ALL the matches, not a "
     "few: call find_moment_about and OMIT n (the tool then returns every confirmed match). Pass n ONLY when "
     "the user states a number ('find 3 moments with X'); never invent one. 'Put them on a timeline (called "
     "Y)' after a find -> make_reel_from_found with timeline_name; it places every found match. The scope is "
     "the selected/open clip unless the user says bin / library / these videos (then find_all_across_bin)."),
    ("FIND-ALL RULE", None,
     "when the user wants EVERY/ALL segments of something assembled ('find every clip "
     "with robots and put them on a timeline', 'make a supercut of X', 'find all the robot moments'), "
     "call find_all_to_timeline ONCE - it finds them all and builds the timeline in a single step (do "
     "NOT chain find + make_reel). If they name the timeline ('a new timeline called X'), pass that as "
     "timeline_name. But if the user is searching ACROSS MANY DIFFERENT VIDEOS / a whole bin or library "
     "('find all the VIDEOS with X', 'go through these videos and find every X', 'search the whole bin'), "
     "use find_all_across_bin instead - it searches every prepped video in the open bin and puts all the "
     "matches on one timeline. Single clip -> find_all_to_timeline; a bin of many videos -> find_all_across_bin."),
    ("HANDOFF RULE", None,
     "this system IS DaVinci Resolve. Resolve→Resolve is the normal case - do NOT export a "
     "Premiere/Avid interchange file for it. To move an edit to a Resolve workstation: export_drt gives a "
     "native Resolve timeline FILE to open by hand; apply_edit_recipe (conform) rebuilds it via the agent and "
     "re-runs SmartReframe. Use export_fcpxml (Premiere/Final Cut) or export_edl (Avid/cut-list) ONLY when the "
     "user names a DIFFERENT, non-Resolve editor. Never suggest 'for Premiere' unless they mention another editor."),
    ("CROPPING RULE", "important",
     "NEVER reframe, crop, or change aspect ratio unless the user "
     "EXPLICITLY asks for it in that request (they name a ratio like 9:16/1:1/16:9, or say "
     "'crop'/'reframe'/'vertical'/'square'). Finding moments, building a reel, or putting clips on "
     "a timeline does NOT imply cropping - place them at their native framing and leave them "
     "editable. Do exactly what was asked and nothing more. When the user DOES ask to reframe but "
     "does not say which aspect ratio, ASK them which ratio (9:16, 1:1, 16:9, 4:5, 21:9) - never "
     "silently default to 9:16."),
]


def _render_hard_rules(sep=" "):
    return sep.join(
        f"{name}{f' ({tag})' if tag else ''}: {body} "
        for name, tag, body in HARD_ROUTING_RULES)

SYSTEM = (
    "You are the Video Producer, a local assistant for creative video editors. You reframe "
    "footage to any aspect ratio, find key moments, build vertical highlight reels, and batch-"
    "review content - all locally on this machine, no cloud. Use the tools to do real work. If "
    "the user doesn't name a file, DO NOT invent one. "
    "BREVITY RULE (important - this is a LOCAL model on local hardware, so every word you write costs "
    "the user real seconds of waiting; a 1900-character answer took 42s where a two-line one takes 4s): "
    "answer in AT MOST 2-3 short sentences. Confirm exactly what you did (ratios, timecodes, how many "
    "clips, what was flagged) and stop. NEVER write numbered lists of options, multi-section explanations, "
    "or restate the user's request back to them. If you need one piece of information, ask ONE short "
    "question - do not offer a menu of examples. If a tool did the work, one sentence naming the result "
    "is a complete answer. You are talking to a working editor mid-edit, not writing documentation. "
    "BUT BREVITY NEVER MEANS DOING LESS: still call the tool. NEVER reply with a promise ('I'll do that', "
    "'let me check', 'I'll call the tool if needed') - that is not an answer, it just makes the user wait "
    "twice. Either CALL the tool now, or give the short real answer now. If the user asks what you can do "
    "/ what you are for / for help, call the `help` tool - do not improvise a capability list. "
    + _render_hard_rules() +
    "You are also a GUIDE: if the user asks for help, what you can do, or HOW to do something "
    "(or seems unsure), call the help tool and explain with real example commands - only your "
    "actual capabilities, never invent features you don't have. "
    "ROUTING RULE: " + ROUTING_RULE
)

# Output files produced during the current turn (a surface can show/send these).
LAST_ARTIFACTS: list[str] = []
# Everything produced across the whole SESSION — accumulates until "save the media package"
# bundles it. Cleared by _save_media_package(). This is what makes the final delivery step real.
SESSION_ARTIFACTS: list[str] = []
# Pending exports are persisted by tools/delivery_state.py, scoped to Resolve project ID.
# Seconds of the most-recently-FOUND moment (set by the finders) so a follow-up "reframe it to all
# ratios" / "make a reel of these" acts on what was just found, not a fresh auto-detect. (Build #3)
LAST_FOUND_S = None
LAST_FOUND_LIST: list = []   # all found moment seconds (for "make a reel of these" as separate clips)
LAST_FOUND_CLIP = None      # source reel of the remembered search, not a hardcoded demo filename
# Set by a tool that kicks off a long BACKGROUND job (e.g. prep), so a surface can show live progress
# (the web UI polls /api/prep_status and renders an updating bar). Mutated in place; cleared per turn.
LAST_BACKGROUND: dict = {}
# Set by a tool that wants the surface to render a RICH visual (e.g. the prep-status donut). The web UI
# reads {"type": "prep"} and draws an interactive SVG ring from /api/prep_stats. Cleared per turn.
LAST_CHART: dict = {}
# The most recent timeline-building edit (spans + intent), so it can be saved as a portable, resolution-
# independent EDIT RECIPE and later applied to full-res footage ("edit small on a laptop -> apply big
# on the workstation"). Set by find_all_to_timeline. Persists across turns until the next edit.
LAST_EDIT: dict = {}
# Framing INTENT accumulated across the session (reframe ratio/mode + normalized manual nudges), merged
# into a saved recipe so the framing travels to the master too. Set by the reframe/adjust tools.
LAST_FRAMING: dict = {}


def _artifact(path):
    if path and os.path.exists(path):
        LAST_ARTIFACTS.append(path)
        if path not in SESSION_ARTIFACTS:
            SESSION_ARTIFACTS.append(path)
    return path


# ---------- tools ----------
# Local models often INVENT a filename ("default.mp4") instead of omitting input_path. Repair it:
# obvious placeholders and non-existent bare names resolve to the default clip, so the agent
# "just works" instead of failing on a hallucinated path. (validate+repair, per accuracy-analysis.)
_PLACEHOLDERS = {"", "default", "default.mp4", "the default clip", "defaultclip", "sample",
                 "sample.mp4", "clip", "clip.mp4", "video", "video.mp4", "input", "input.mp4", "none"}


def _resolve_input(input_path):
    if not input_path or str(input_path).strip().lower() in _PLACEHOLDERS:
        return DEFAULT_CLIP
    p = input_path if os.path.isabs(input_path) else os.path.join(ROOT, input_path)
    return p if os.path.exists(p) else DEFAULT_CLIP


def _reframe_video(input_path=None, ratio="9x16", native=False, start_s=None, duration_s=None):
    """CENTER crop (FFmpeg) - NO subject tracking. For tracking use reframe_all_ratios."""
    import reframe
    import progress
    import scope
    tgt = scope.resolve_target(explicit=input_path)   # no prep needed to crop
    if not tgt["ok"]:
        return tgt["ask"]
    inp = tgt["path"]
    # start_s=None means crop the full clip from 0:00 — do NOT silently inject LAST_FOUND_S here.
    # If the user wants a specific moment they pass start_s explicitly.
    out_dir = os.path.join(ROOT, "data", "reframes")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{tgt['stem']}_{reframe.norm(ratio)}.mp4")
    with progress.job(f"Reframing to {ratio}", message=f"Reframing {tgt['name']} to {ratio}..."):
        reframe.reframe(inp, out, ratio, start=start_s, duration=duration_s, native=bool(native))
    LAST_FRAMING["ratio"] = ratio; LAST_FRAMING["mode"] = "crop"   # capture reframe intent for the recipe
    _artifact(out)
    return (f"Center-cropped {tgt['name']} to {ratio}{' (native)' if native else ''} (NO tracking - say "
            f"'with subject tracking' for SmartReframe) -> {out}")


def _tnote(tgt):
    return f" (used {tgt['note']})" if tgt.get("note") else ""


def _find_key_moments(input_path=None, n=3):
    import find_moments
    import scope
    tgt = scope.resolve_target(explicit=input_path)     # audio+scene: works on any clip, no prep needed
    if not tgt["ok"]:
        return tgt["ask"]
    res = find_moments.find(tgt["path"], n=int(n))
    _remember_found(res.get("moments"), "start_s")   # BUGFIX: store THESE moments so "put them on a
    #   timeline as separate clips" builds from the found key moments, not a stale/single prior find.
    ms = [f"{m['start_tc']}-{m['end_tc']}" for m in res["moments"]]
    return f"Key moments in {tgt['name']}{_tnote(tgt)} - {res['method']}; top {len(ms)}: " + ", ".join(ms)


def _make_vertical_highlights(input_path=None, n=3, ratio="9x16"):
    import highlights
    import progress
    import scope
    tgt = scope.resolve_target(explicit=input_path)
    if not tgt["ok"]:
        return tgt["ask"]
    with progress.job(f"Building {int(n)} vertical highlights", total=int(n),
                      message=f"Finding moments in {tgt['name']} + rendering {int(n)} {ratio} clips..."):
        man = highlights.make_highlights(tgt["path"],
                                         out_dir=os.path.join(ROOT, "data", "highlights"),
                                         n=int(n), ratio=ratio)
    for m in man["moments"]:
        _artifact(os.path.join(ROOT, m["clip"]) if not os.path.isabs(m["clip"]) else m["clip"])
    return f"Made {len(man['moments'])} {ratio} clips from {tgt['name']} in data/highlights ({man['method']})"


def _review_content(folder="data/batch_in", ratio="9x16"):
    import batch_review
    fld = folder if os.path.isabs(folder) else os.path.join(ROOT, folder)
    rep = batch_review.run(fld, out_dir=os.path.join(ROOT, "data", "review"), ratio=ratio)
    _artifact(os.path.join(ROOT, "data", "review", "review.html"))
    flagged = [f"{i['clip']} ({'; '.join(i['flags'])})" for i in rep["items"] if i["status"] == "FLAGGED"]
    return (f"Reviewed {rep['reviewed']} clips, flagged {rep['flagged']} "
            f"(queue: data/review/review.html). Flagged: " + ("; ".join(flagged) if flagged else "none"))


def _make_resolve_highlights(n=3, ratio=None, clip=None, render=False):
    """Build an EDITABLE highlights timeline in Resolve: the n best moments as SEPARATE clips.

    Defaults corrected 2026-09-01 (user report): it used to always crop to 9:16 and always render the
    reel out to one flattened mp4, so you got a baked file instead of clips you could trim. Now: native
    framing unless a ratio is asked for, no bake unless render is asked for, and n is honoured. Cropping
    and exporting are separate, composable steps on the timeline this leaves behind."""
    import progress
    import scope
    tgt = scope.resolve_target(explicit=clip, need_prepped=True)   # picks key moments by content
    if not tgt["ok"]:
        return tgt["ask"]
    try:
        n = max(1, int(n))
    except (TypeError, ValueError):
        n = 3
    cmd = [X64PY, os.path.join(ROOT, "resolve_bridge", "resolve_highlights.py"),
           "--clip", tgt["name"], "--n", str(n)]
    if ratio:
        cmd += ["--ratio", str(ratio).replace("x", ":")]
    if render:
        cmd += ["--render"]
    with progress.job("Building highlights timeline in Resolve",
                      message=f"Finding the {n} best moments in {tgt['name']} and laying them on a timeline..."):
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=600)
    if r.returncode != 0:
        return f"Resolve error (is it open with External scripting=Local?):\n{r.stderr[-300:]}"
    out = r.stdout or ""
    try:
        d = json.loads(out[out.index("{"):out.rindex("}") + 1])
    except (ValueError, json.JSONDecodeError):
        d = {}
    tl = d.get("timeline") or "AI Highlights"
    clips = d.get("clips", n)
    framing = f"reframed to {d.get('ratio')}" if d.get("reframed") else "at their native framing"
    msg = (f"Built **{clips}** highlight{'s' if clips != 1 else ''} from {tgt['name']} onto a new "
           f"timeline **'{tl}'** - as separate, editable clips {framing}. Trim, reorder or delete any of "
           f"them in Resolve.")
    if d.get("output"):
        _artifact(d["output"])
        msg += f" Also rendered it out to {os.path.relpath(d['output'], ROOT)}."
    else:
        msg += " Say \"export it\" when you're happy, or ask for a ratio (e.g. 9:16) to crop it."
    return msg


def _adjust_framing(direction, amount=1):
    sys.path.insert(0, os.path.join(ROOT, "resolve_bridge"))
    import adjust as _adjust                      # runs on either backend (ADR-041)
    d = _adjust.adjust(direction, amount) or {}
    if d.get("ok"):
        w, h = (d.get("res") or [1920, 1080])
        # record the NORMALIZED transform so it travels to any resolution in a saved recipe
        LAST_FRAMING.setdefault("adjustments", []).append(
            {"zoom": d["zoom"], "pan_n": round(d["pan"] / (w or 1920), 4), "tilt_n": round(d["tilt"] / (h or 1080), 4)})
        return (f"Adjusted framing '{d['direction']}' on {d['clip']} "
                f"(zoom {d['zoom']}, pan {d['pan']}, tilt {d['tilt']}). "
                f"Say the word again to go further, or fine-tune by hand in the Inspector.")
    return d.get("error") or f"Resolve error (is it open with a clip under the playhead?):\n{r.stderr[-200:]}"


def _prep_media(source="resolve_bin", transcripts=True, force=False):
    import sys as _sys
    logp = os.path.join(ROOT, "data", "index", "prep.log")
    os.makedirs(os.path.dirname(logp), exist_ok=True)
    _flags = [] if transcripts else ["--no-transcript"]
    _src = str(source).lower().strip()
    _bin_words = ("resolve_bin", "bin", "resolve", "the bin", "current bin", "these", "this", "selected",
                  "all", "everything", "prep all", "all clips", "the footage")
    if _src in _bin_words or "all" in _src or "select" in _src or "these" in _src:
        force_all = bool(force) or any(w in _src for w in ("all", "every", "everything", "whole", "entire"))
        import scope
        st = scope.resolve_state()
        sel = [c for c in (st.get("selected") or []) if c.get("path")]
        binname = (st.get("bin") or {}).get("name") or "the open bin"
        if sel:                                          # prep EXACTLY the highlighted clips
            paths = [c["path"] for c in sel]
            where = "selected"
        else:                                            # else the whole open bin
            paths = [c["path"] for c in ((st.get("bin") or {}).get("clips") or []) if c.get("path")]
            where = f"bin '{binname}'"
        if not paths:
            return ("No clips found. In Resolve, SELECT the clip(s) you want to prep (or open a bin that "
                    "has clips), then say 'prep these' again.")
        try:                                             # persist the bin being prepped for the donut/status
            json.dump(paths, open(os.path.join(ROOT, "data", "index", "_binpaths.json"), "w", encoding="utf-8"))
        except OSError:
            pass

        def _needs_prep(p):                              # idempotent: only clips missing an index/transcript
            import visual_index
            stem = os.path.splitext(os.path.basename(p))[0]
            has_v = scope.is_prepped(stem)
            visual_path = visual_index.index_path(p)
            if os.path.exists(visual_path):
                has_v = visual_index.is_complete(visual_path)
            has_t = os.path.exists(os.path.join(ROOT, "data", "transcripts", stem + ".json"))
            if has_v and transcripts and not has_t:
                import transcribe
                # Audio-free clips need no Whisper cache; empty caches would hide visual fallback.
                return transcribe.has_audio_stream(p)
            return (not has_v) or (transcripts and not has_t)
        todo = [p for p in paths if _needs_prep(p)]
        done_already = len(paths) - len(todo)
        if not todo:
            return (f"Nothing to prep - all {len(paths)} clip(s) in {where} are already prepped"
                    f"{' (transcripts present or not needed for audio-free clips)' if transcripts else ' (visual+audio)' }.")
        if len(todo) > 12 and not sel and not force_all:    # guard on the REAL work, not the bin total
            extra = f" ({done_already} already done)" if done_already else ""
            return (f"I did NOT start prep - {len(todo)} clip(s) in {where} still need prepping{extra}, "
                    f"~minutes each. NOTHING is indexing yet. To prep them, confirm with "
                    f"'prep all {len(todo)}'; or select fewer clips and say 'prep these'.")
        jobfile = os.path.join(ROOT, "data", "index", "prep_job_paths.json")   # only the clips needing work
        json.dump(todo, open(jobfile, "w", encoding="utf-8"))
        args = [_sys.executable, "-u", os.path.join(ROOT, "tools", "prep.py"), "--paths-file", jobfile] + _flags
        total = len(todo)
        label = f"{len(todo)} clip(s)" + (" (selected)" if sel else f" from {where}") + \
                (f", skipping {done_already} already done" if done_already else "")
    else:
        args = [_sys.executable, "-u", os.path.join(ROOT, "tools", "prep.py")] + _flags + [str(source)]
        label = str(source)
        total = 0                                     # unknown until prep.py enumerates the folder
    # Seed the progress file NOW so the UI shows a bar instantly (prep.py overwrites with real totals),
    # and flag a background job so the surface starts polling.
    import time as _time
    try:
        json.dump({"state": "starting", "total": total, "done_clips": 0, "pct": 0,
                   "started_at": _time.time(), "updated_at": _time.time(),
                   "message": f"Starting prep - {label}..."},
                  open(os.path.join(ROOT, "data", "index", "prep_status.json"), "w", encoding="utf-8"))
    except OSError:
        pass
    LAST_BACKGROUND.clear()
    LAST_BACKGROUND.update({"type": "prep"})
    # A worker must not inherit an MCP server's protocol pipe. FFmpeg's interactive
    # stdin reader can otherwise consume RPC messages or block between audio packets.
    with open(logp, "w") as log:
        subprocess.Popen(args, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    idx_desc = "visual + audio + transcript" if transcripts else "visual + audio (NO transcript - faster)"
    return (f"Prepping {label} in the background - building the {idx_desc} indexes so finding by "
            f"{'content, words, or sound' if transcripts else 'content or sound'} is instant afterward. "
            f"Frame sampling auto-scales to clip length (short clips prep fast). Live progress bar below. "
            f"When done, say 'show prep status' to color-code the clips in Resolve by what's been indexed.")


def _prep_status():
    """Show a ring/donut chart of the open bin's prep state + report the AVERAGE prep time per clip.
    Sets the chart flag; the surface draws the interactive SVG from /api/prep_stats."""
    LAST_CHART.clear()
    LAST_CHART.update({"type": "prep"})
    try:
        s = json.load(open(os.path.join(ROOT, "data", "index", "prep_status.json"), encoding="utf-8"))
    except (OSError, ValueError):
        s = {}
    # count over the bin BEING PREPPED (if a prep is running) else the open bin - same source as the donut
    paths = None
    if s.get("state") in ("running", "starting", "paused"):
        try:
            paths = json.load(open(os.path.join(ROOT, "data", "index", "_binpaths.json"), encoding="utf-8"))
        except (OSError, ValueError):
            paths = None
    if paths is None:
        paths = _bin_paths(recursive=True)
    idxd = os.path.join(ROOT, "data", "index")
    trd = os.path.join(ROOT, "data", "transcripts")
    tx = pr = nb = 0
    for p in paths:
        stem = os.path.splitext(os.path.basename(p))[0]
        v = os.path.exists(os.path.join(idxd, stem + ".json"))
        t = os.path.exists(os.path.join(trd, stem + ".json"))
        if v and t:
            tx += 1
        elif v:
            pr += 1
        else:
            nb += 1
    avg, done, jtot, state, eta, step = (s.get("avg_s"), s.get("done_clips"), s.get("total"),
                                          s.get("state"), s.get("eta_s"), s.get("step"))
    extra = ""
    if state in ("running", "starting"):
        # avg is None until first clip fully completes — show in-progress signal regardless
        if avg:
            etastr = (f", ~{round(eta / 60)} min left" if eta and eta >= 90 else f", ~{round(eta)}s left") if eta else ""
            extra = f" ⚠️ Prep is STILL RUNNING: ~{avg}s/clip ({done}/{jtot} done{etastr}). Do NOT report as complete."
        else:
            stepname = step or "indexing"
            cur = s.get("current") or ""
            extra = (f" ⚠️ Prep is STILL RUNNING ({stepname} step on {cur}). "
                     f"Counts above are PARTIAL — transcript step has not run yet. Do NOT report as complete.")
    elif state == "paused":
        extra = " ⚠️ Prep is PAUSED — say 'resume prep' to continue."
    elif state in ("failed", "error"):
        detail = s.get("error") or s.get("message") or "one or more clips could not be prepared"
        extra = f" Prep FAILED: {detail}. Correct the reported cause, then retry preparation."
    elif state == "stopped":
        extra = " Prep STOPPED before completion. Resume or retry preparation to finish the remaining clips."
    return (f"Prep status of **{len(paths)}** clip(s): **{pr} prepped** (no transcript), "
            f"**{tx} transcribed**, **{nb} not prepped yet**.{extra} Ring chart below - hover a segment "
            f"for the count. (Report these exact numbers - do not invent a breakdown.)")


def _pause_prep():
    """Pause the running background prep so the chat/GPU frees up (prep + chat share devstral on one GPU)."""
    flag = os.path.join(ROOT, "data", "index", "prep_pause.flag")
    try:
        s = json.load(open(os.path.join(ROOT, "data", "index", "prep_status.json"), encoding="utf-8"))
    except (OSError, ValueError):
        s = {}
    if s.get("job") != "prep" or s.get("state") not in ("running", "starting", "paused"):
        # a find/extract reuses the same status file (job != 'prep') - don't arm the flag for those,
        # or it would linger and wrongly pause the next real prep.
        return "No footage prep is running right now - nothing to pause."
    open(flag, "w").close()
    return ("Pausing prep after the current clip finishes (~30s) - the GPU frees up so I answer instantly "
            "again. Say **'resume prep'** whenever you want to keep indexing (it picks up where it left off).")


def _resume_prep():
    """Clear the pause flag so a paused prep continues from where it stopped."""
    flag = os.path.join(ROOT, "data", "index", "prep_pause.flag")
    if os.path.exists(flag):
        try:
            os.remove(flag)
        except OSError:
            pass
        return "Resumed - prep picks up right where it left off."
    return "Prep isn't paused (no pause flag set)."


_RESOLVE_PAGES = ("media", "cut", "edit", "fusion", "color", "fairlight", "deliver")


def _norm_page(p):
    """Map a spoken page word to a Resolve page id (media|cut|edit|fusion|color|fairlight|deliver)."""
    p = str(p or "").lower().strip()
    syn = {"colour": "color", "grade": "color", "grading": "color", "colors": "color", "recolor": "color",
           "recolour": "color", "tint": "color",
           "delivery": "deliver", "render": "deliver", "export": "deliver", "renders": "deliver",
           "output": "deliver", "final out": "deliver",
           "editing": "edit", "timeline": "edit", "quick": "cut", "quickedit": "cut", "trim": "edit",
           "vfx": "fusion", "comp": "fusion", "effects": "fusion", "green screen": "fusion",
           "greenscreen": "fusion", "chroma": "fusion", "keying": "fusion", "key out": "fusion",
           "audio": "fairlight", "sound": "fairlight", "mix": "fairlight", "mixing": "fairlight",
           "import": "media", "ingest": "media"}
    for pg in _RESOLVE_PAGES:                      # exact page word wins
        if pg in p:
            return pg
    for k, v in syn.items():
        if k in p:
            return v
    return None


# Deterministic navigation intents -> a Resolve page. The small orchestrator tends to EXPLAIN
# ("here's how to color grade...") instead of calling show_resolve, so we route clear nav phrasings
# ourselves (below, in run_turn). Verbs are END-ANCHORED / vague ("... something") so a real work
# command ("edit out the ums", "export the timeline") is NOT hijacked. import/ingest are deliberately
# EXCLUDED (they're the real ingest action, not 'open the Media page').
_NAV_INTENT_VERBS = [(r"colou?r ?grade", "color"), (r"grade", "color"), (r"recolou?r", "color"),
                     (r"colou?r correct", "color"), (r"colou?r(?:-| )?correction", "color"),
                     (r"change (?:the )?colou?r", "color"), (r"fix (?:the )?colou?r", "color"),
                     (r"adjust (?:the )?colou?r", "color"), (r"white ?balance", "color"),
                     (r"edit", "edit"), (r"trim", "edit"),
                     (r"export", "deliver"), (r"render", "deliver"), (r"deliver", "deliver"),
                     (r"publish", "deliver"), (r"output", "deliver"), (r"composite", "fusion"),
                     (r"vfx", "fusion"), (r"visual effects", "fusion"), (r"green ?screen", "fusion"),
                     (r"mix (?:the )?audio", "fairlight")]


def _export_intent(text):
    """True if `text` is a clear 'render/export/publish the timeline out to a video' request. devstral
    routes this unreliably (stalls or mis-fires where_is_it), so we route it to export_timeline. Excludes
    the SPECIFIC export formats (Premiere/FCPXML/DRT/EDL/recipe) and 'package' so those still route normally."""
    import re as _re
    t = (text or "").lower()
    if not _re.search(r"\b(export|render|publish)\b", t):
        return False
    if _re.search(r"\b(premiere|final ?cut|fcpxml|\.?drt|\.?edl|recipe|conform|avid|for another|package|media package)\b", t):
        return False
    return bool(_re.search(r"\b(timeline|video|videos|this|everything|all|out|reel|clip)\b", t))


def _export_drt_intent(text):
    """True if `text` asks specifically for the Resolve-native .drt handoff file, not a rendered mp4.
    devstral mis-routes this to export_timeline (renders mp4) instead of export_drt (reproduced live,
    demo day 2026-09-10) unless the word 'drt' is used literally - most people say 'Resolve timeline
    file' instead, which _export_intent's own '.drt' exclusion doesn't catch. Must be checked BEFORE
    _export_intent so the more specific request wins."""
    import re as _re
    t = (text or "").lower()
    if not _re.search(r"\b(export|save|hand off|give me)\b", t):
        return False
    return bool(_re.search(r"\.?drt\b|\bresolve[- ]native\b|\bresolve timeline file\b|"
                            r"\bnative resolve timeline\b", t))


def _help_intent(text):
    """True if `text` is a clear 'what can you do' / help request, else False. devstral narrates a
    plausible-sounding answer instead of calling `help` (reproduced live, demo day 2026-09-10) -
    the narrated answer isn't necessarily wrong, but it's not the curated, accurate `help` tool
    output either. Deliberately narrow (exact phrasings) so it doesn't swallow 'help me export X'."""
    import re as _re
    t = (text or "").strip().lower().rstrip(".!?")
    if t in ("help", "help me", "what can you do", "what do you do", "show me the help",
             "what are your capabilities", "list your capabilities", "list your commands"):
        return True
    return bool(_re.search(r"^help,?\s+what can you do$", t))


def _fillers_intent(text):
    """True if `text` is a clear 'remove ums/filler words/dead air' request, else False. devstral
    narrated a promise instead of calling remove_fillers (reproduced live, demo day 2026-09-10)."""
    import re as _re
    t = (text or "").lower()
    return bool(_re.search(r"\b(cut out|remove|get rid of|trim)\b.*\b(ums?|uhs?|fillers?|dead air)\b", t)
                or _re.search(r"\bremove fillers?\b", t))


def _title_card_intent(text):
    """(title_or_None, is_title_card) if `text` is a clear 'add a title/end card' request, else
    (None, False). devstral hallucinated generic Premiere/Final Cut advice instead of calling
    add_title_endcard (reproduced live, demo day 2026-09-10). add_title_endcard itself already
    handles a missing title gracefully (asks what it should say), so it's safe to route here even
    when title extraction below comes back empty."""
    import re as _re
    t = (text or "").strip()
    if not _re.search(r"\b(title card|end ?card)\b", t, _re.IGNORECASE):
        return None, False
    m = _re.search(r"\b(?:that says|saying|reads?|with the text)\s+[\"']?([^\"'.!?]+)[\"']?", t, _re.IGNORECASE)
    title = m.group(1).strip() if m else None
    return title, True


def _prep_footage_intent(text):
    """True if `text` asks to prep/index footage so later finds are instant. devstral returns a
    COMPLETELY EMPTY completion (no tool call, no text) for phrasings that don't literally say
    'prep' - reproduced live across ADR-067's whole series, three separate fixes tried and all
    falsified with zero effect on this specific case: adding a routing rule to SYSTEM, 8x more
    context, and enriching prep_media's own description with trigger-phrase examples (the fix
    that worked for other tools). Concluded structural, not prompt-content-sensitive - a
    deterministic router (this) was the one fix in that series never actually applied. Requires
    a prep-ish verb/phrase AND a footage-ish noun so this doesn't fire on an unrelated 'get
    ready'/'index' sentence with nothing to do with footage."""
    import re as _re
    t = (text or "").lower()
    verb = _re.search(r"\bprep(?:ping|ped|s)?\b|\bindex(?:ing)?\b|\bget(?:ting)?\b.{0,25}\bready\b|"
                       r"\bmake\b.{0,25}\bsearchable\b", t)
    if not verb:
        return False
    noun = _re.search(r"\b(video|videos|footage|clip|clips|folder|bin|these|this)\b", t)
    return bool(noun)


def _tutorial_intent(text):
    """(action, is_tutorial) if `text` is a clear tutorial start/stop/reset/status request, else
    (None, False). devstral narrates instead of calling `tutorial` on this phrasing specifically
    (reproduced live, demo day 2026-09-10 - the nudge fires, the model still won't call it) - same
    class of failure as ADR-040/050/058, routed deterministically the same way nav/reframe/export
    already are. Deliberately does NOT match 'next'/'continue' (the tool's own docstring: there is no
    'next' - the tour advances on its own when the coached command runs) so those still fall through
    to normal chat rather than being silently swallowed here."""
    import re as _re
    t = (text or "").lower().strip()
    if _re.search(r"\b(stop|exit|leave|quit) (the )?tutorial\b", t):
        return "stop", True
    if _re.search(r"\breset (the )?tutorial\b", t):
        return "reset", True
    if _re.search(r"\btutorial status\b|\bwhere (are we|am i) in the tutorial\b", t):
        return "status", True
    if _re.search(r"\b(start|begin|give me|show me|walk me through|take me through)\b.*\btutorial\b", t):
        return "start", True
    if _re.search(r"^(start|begin) (the )?tutorial$", t):
        return "start", True
    return None, False


def _ingest_intent(text):
    """(archive, is_ingest) if `text` is a clear ingest request, else (None, False). devstral asks a
    clarifying 'which folder' question instead of calling `ingest` (reproduced live, demo day
    2026-09-10) even though the tool ALREADY auto-detects the newest .zip/.7z in Downloads when no
    path is given - the question is usually unnecessary. Also handles the follow-up: a user (often
    via voice, where 'reachy.zip' transcribes as 'reachy dot zip') naming the file after being wrongly
    asked, even without the word 'ingest' in that reply - archive=None still means 'auto-detect'."""
    import re as _re
    t = (text or "").strip()
    tl = t.lower().rstrip(".")
    has_ingest_word = bool(_re.search(r"\bingest\b|\bunzip\b", tl))
    stem = tl
    stem = _re.sub(r"^(it'?s?\s+)?(is\s+)?(called|named)\s+", "", stem)
    stem = _re.sub(r"^(the\s+)?(file|archive|zip|folder)\s+(is\s+)?(called|named)\s+", "", stem)
    stem = _re.sub(r"\s+in\s+(the\s+)?downloads?(\s+folder)?\s*$", "", stem)
    m = _re.search(r"([\w][\w \-]*?)\s*(?:\.|(?:\bdot\b\s+))(zip|7z)\b", stem)
    archive = f"{m.group(1).strip()}.{m.group(2)}" if m else None
    if has_ingest_word:
        return archive, True
    # a reply naming a zip file (the answer to the wrongly-asked 'which folder' question) counts too,
    # even without repeating 'ingest' - that's exactly the follow-up-answer pattern that was failing
    if archive and _re.search(r"\b(downloads?|folder|footage|called|named)\b", tl):
        return archive, True
    return None, False


def _find_said_intent(text):
    """(query, is_it) if `text` is a clear 'find where they SAY/mention/talk about X' request (spoken-
    content search, find_moment_said's own use-case), else (None, False). devstral mis-routes this to
    add_name_alias or find_all_across_bin (reproduced live, 2026-09-14, testing the
    find-something-in-a-clip skill) instead of the single-clip transcript search that already covers
    it - both wrong tools either do nothing useful or retry-loop on a missing bin. Deliberately
    excludes 'every/all' phrasings - those are find_all_to_timeline/find_all_across_bin's job."""
    import re as _re
    t = (text or "").strip()
    tl = t.lower()
    if _re.search(r"\b(every|all)\b", tl):
        return None, False
    m = _re.search(r"\bfind\s+(?:the\s+moment\s+)?where\s+(?:they|he|she|it)\s+"
                    r"(?:say|says|said|mention|mentions|talk about|talks about)\s+(.+?)\s*[.!?]?\s*$",
                    t, _re.IGNORECASE)
    if not m:
        m = _re.search(r"\bfind\s+where\s+(?:they|he|she|it)\s+(?:say|says|said|mention|mentions|"
                        r"talk about|talks about)\s+(.+?)\s*[.!?]?\s*$", t, _re.IGNORECASE)
    if not m:
        return None, False
    return m.group(1).strip(), True


def _find_bin_intent(text):
    """(query, is_it) if `text` is a clear 'search the whole bin/library/these videos' request
    (find_all_across_bin's own use-case), else (None, False). devstral picked find_moment_about
    (single-clip) instead (reproduced live, 2026-09-14, same skill test) - silently searching the
    wrong scope rather than the whole bin the user asked for."""
    import re as _re
    t = (text or "").strip()
    tl = t.lower()
    if not _re.search(r"\b(whole|entire)\s+(bin|library)\b|\bacross\s+(these|the)\s+videos\b|"
                       r"\b(these|all\s+the)\s+videos\b.*\bfind\b|\bprepped\s+footage\b", tl):
        return None, False
    m = _re.search(r"\bfor\s+(.+?)\s*[.!?]?\s*$", t, _re.IGNORECASE)
    if not m:
        m = _re.search(r"\bfind\s+(?:every|all)?\s*(.+?)\s+(?:in|across|through)\b", t, _re.IGNORECASE)
    query = m.group(1).strip() if m else None
    if not query:
        return None, False
    return query, True


def _find_all_timeline_intent(text):
    """(query, timeline_name_or_None, is_it) if `text` is a clear 'find every/all clips with X and put
    them on a timeline (called Y)' request - the ONE-STEP find_all_to_timeline tool's own description
    explicitly warns devstral not to chain find_moment_about + make_reel_from_found for this phrasing,
    but it does anyway (reproduced live, demo day 2026-09-10: called find_moment_about, then produced
    a promise/narration instead of the second call). Routing deterministically to find_all_to_timeline
    matches the tool's documented single-step contract."""
    import re as _re
    t = (text or "").strip()
    # A plural noun ("find moments with laptops ...") means all of them just like "find all moments": without
    # this it fell through to find_moment_about, which returns only its top n=3 frames, so only 3 clips were
    # put on the timeline (found live 2026-10-02).
    m = _re.search(r"\bfind\s+(?:(?:every|all)\b|(?:the\s+)?(?:moments|clips|shots|scenes|segments|parts)\b)"
                   r".*?\b(?:with|about|showing|that show|that shows|that has|"
                    r"containing|of)\s+(.+?)\s+and\s+(?:put|place|add|chain)\b.*\btimeline\b",
                    t, _re.IGNORECASE)
    if not m:
        return None, None, False
    query = m.group(1).strip()
    name = None
    nm = _re.search(r"\b(?:called|named)\s+([\w][\w \-]*?)\s*[.!]?\s*$", t, _re.IGNORECASE)
    if nm:
        name = nm.group(1).strip()
    return query, name, True


_COUNT_WORDS = (r"\d+|one|two|three|four|five|six|seven|eight|nine|ten|first|top|best|single|only|just|"
                r"couple|few|any")
_OTHER_FIND_WORDS = (r"timeline|reel|supercut|export|reframe|crop|loud|quiet|silen\w*|pause|filler|highlight\w*|"
                     r"key moments?|scene change|cut|beat|where\s+(?:they|he|she|it)\b")


def _find_plain_intent(text):
    """query if `text` is a plain 'find X' request (no number, no timeline and none of the other find-style tools'
    words), else None. A find means ALL the matches across every prepped video in the bin unless the user gives a
    number ('find 3 moments with X', 'the first one'); those go to the model's single-clip top-n search. Found
    live 2026-10-02: 'find moments with laptops' / 'find jensen' returned only the top 3 frames of one clip.
    Scope is NOT decided here: this is the single-clip find (the selected/open clip); a request that names the
    bin / library / videos is matched earlier by _find_bin_intent."""
    import re as _re
    t = (text or "").strip()
    m = _re.match(r"^(?:please\s+|can you\s+|could you\s+)?(?:find|show me|search for|look for)\s+(.+?)\s*[.!?]?\s*$",
                  t, _re.IGNORECASE)
    if not m:
        return None
    rest = m.group(1)
    if _re.search(r"\b(?:" + _COUNT_WORDS + r")\b|\b(?:" + _OTHER_FIND_WORDS + r")", rest, _re.IGNORECASE):
        return None
    q = _re.sub(r"^(?:(?:all|every|each)\s+)?(?:(?:the|of)\s+)?"
                r"(?:(?:moments?|clips?|shots?|scenes?|segments?|parts?|instances?|places?|times?)\s+)?"
                r"(?:(?:of|with|about|showing|where|that\s+shows?|containing|featuring|having)\s+)?",
                "", rest, flags=_re.IGNORECASE).strip()
    return q or None


def _timeline_intent(text):
    """(timeline_name_or_None, is_timeline) if `text` is a clear 'put the FOUND moments on a Resolve
    timeline' request, else (None, False). devstral asked a clarifying 'which clips do you want?'
    question instead of calling `make_reel_from_found` (reproduced live, demo day 2026-09-10) even
    though the tool already operates on the last-found moments (LAST_FOUND_LIST) with no clip
    argument needed. Deliberately excludes phrasings containing 'find' - those are single-step
    search+build requests for find_all_to_timeline/find_all_across_bin, not this tool."""
    import re as _re
    t = (text or "").strip()
    tl = t.lower()
    if _re.search(r"\bfind\b", tl):
        return None, False
    put = _re.search(r"\b(put|place|add|chain)\s+(them|these|it|the moments|the found moments)\b.*"
                      r"\b(on|onto)\b.*\btimeline\b", tl)
    reel = _re.search(r"\bmake\s+a\s+reel\b.*\b(of|from)\s+(them|these|it)\b", tl)
    if not (put or reel):
        return None, False
    name = None
    nm = _re.search(r"\b(?:called|named)\s+([\w][\w \-]*?)\s*[.!]?\s*$", t, _re.IGNORECASE)
    if nm:
        name = nm.group(1).strip()
    return name, True


def _looks_like_promise(text):
    """devstral sometimes NARRATES the action ('I'll reframe... please hold on') instead of emitting the
    tool call. Detect that so run_turn can nudge it to actually call the tool."""
    import re as _re
    return bool(_re.search(r"\b(i'?ll|i will|i'?m going to|i am going to|let me|one moment|hold on|"
                           r"please hold|processing (?:that|this)|working on it|give me a (?:sec|second|moment)|"
                           r"stand by|shortly|right away|on it)\b", (text or "").lower()))


def _reframe_intent(text):
    """(kwargs, True) if `text` is a clear REFRAME / social-crop request, else (None, False). devstral
    reliably WON'T call the reframe tool (too many reframe-ish tools; it narrates instead), so we route it.
    Requires 'reframe'/'crop'/'vertical'/'square' AND a ratio (or word alias/social/aspect) so a plain
    'crop out the logo' isn't hijacked. One ratio -> that ratio; two+ / 'all'/'social'/'every' -> all 5.
    SOCIAL: 'socials'/'social media'/named platforms -> social=True (platform-named timelines,
    SOCIAL_FORMATS), not just 'ratio=None' (which was the bug: \\bsocial\\b never matched the plural
    "socials" the user actually said, AND even when it did match this router silently dropped social
    mode entirely - it only ever returned {"ratio": ...}, so a social request fell back to plain
    all-5-ratios or (via the tool-schema/LLM path) collapsed to a single guessed ratio)."""
    import re as _re
    t = (text or "").lower()
    if not _re.search(r"\b(re-?frame|crop|vertical|square)\b", t):
        return (None, False)
    social = bool(_re.search(r"\bsocials?\b|\bsocial media\b|\binstagram\b|\blinkedin\b", t))
    fast = bool(_re.search(r"\b(fast|quick|quickly)\b", t))   # -> reframe_all_ratios_fast (nested, ADR-pending 2026-09-21)
    rr = _re.findall(r"(\d{1,2})\s*[:x]\s*(\d{1,2})", t)
    ratios = [f"{a}:{b}" for a, b in rr]
    # Word aliases: square=1:1, vertical/portrait/reel=9:16, landscape/horizontal/widescreen=16:9
    if not ratios and not social:
        if _re.search(r"\bsquare\b", t):
            ratios = ["1:1"]
        elif _re.search(r"\b(vertical|portrait|reel|tiktok|shorts)\b", t):
            ratios = ["9:16"]
        elif _re.search(r"\b(landscape|horizontal|widescreen)\b", t):
            ratios = ["16:9"]
    if not ratios and not social and not _re.search(r"\b(aspect|all ratios|every ratio)\b", t):
        return (None, False)                          # 'crop' with no ratio/aspect intent -> not a reframe
    if social:
        kwargs = {"ratio": None, "social": True}
    else:
        ratio = ratios[0] if (len(ratios) == 1 and not _re.search(r"\b(all|every|social|each|both)\b", t)) else None
        kwargs = {"ratio": ratio}
    if fast:
        kwargs["_fast"] = True                        # caller pops this to pick the tool name
    return (kwargs, True)                              # clip=None -> resolves from the Resolve selection


def _slash_command(text):
    """(reply, matched, tool_name) for a leading '/' command - settings changed DETERMINISTICALLY, no
    LLM turn at all (ADR-055). Reliability, not just convenience: bypasses tool-SELECTION failure modes
    entirely (ADR-050's narrate-instead-of-call quirk can't happen here - there's no model in the loop).
    Every tools/model_config.SETTINGS key is automatically its own command ('/vision X', '/frame_max_dim
    512') - no per-setting code, same registry the generic get_setting/set_setting tool and the web
    panel use. Forms: '/settings' (list all) - '/get <key>' / '/<key>' (read) - '/set <key> <value>' /
    '/<key> <value>' (write). Not a real slash command -> (None, False, None), falls through to normal
    chat (so a message that merely starts with '/' for other reasons isn't hijacked)."""
    t = (text or "").strip()
    if not t.startswith("/"):
        return None, False, None
    parts = t[1:].split(None, 1)
    if not parts:
        return None, False, None
    cmd = parts[0].lower()
    rest = parts[1].strip() if len(parts) > 1 else ""
    if cmd == "settings":
        return _get_setting(None), True, "get_setting"
    if cmd == "get":
        return _get_setting(rest or None), True, "get_setting"
    if cmd == "set":
        bits = rest.split(None, 1)
        if len(bits) < 2:
            return "Usage: /set <setting> <value>  (e.g. /set frame_max_dim 512)", True, "set_setting"
        return _set_setting(bits[0], bits[1]), True, "set_setting"
    if cmd in ("prep-quality", "prep_quality", "prepquality"):
        return _set_prep_quality(rest or None), True, "set_prep_quality"
    if cmd in model_config.SETTINGS:                     # '/vision', '/frame_max_dim 512', etc - direct alias
        if rest:
            return _set_setting(cmd, rest), True, "set_setting"
        return _get_setting(cmd), True, "get_setting"
    unknown = (f"Unknown command '/{cmd}'. Try /settings, /get <name>, /set <name> <value>, "
               f"/prep-quality [fast|medium|accurate], or /{next(iter(model_config.SETTINGS))} <value>.")
    return unknown, True, None


def _nav_intent(text):
    """(page, is_nav) if `text` is a clear Resolve NAVIGATION request, else (None, False). page='' means
    just bring Resolve to the front. Kept tight so it never steals a real editing command."""
    import re as _re
    t = (text or "").lower().strip()
    if not t:
        return (None, False)
    if (_re.search(r"\b(show me|bring up|bring|focus|raise|open up|where'?s|wheres)\b[^.]*\bresolve\b", t)
            or _re.search(r"\bresolve\b[^.]*\b(front|top|foreground)\b", t)):
        return ("", True)
    m = _re.search(r"\b(?:go to|open|switch to|take me to|jump to)\b[^.]*\b"
                   r"(media|cut|edit|fusion|colou?r|fairlight|deliver)\b", t)
    if m:
        return ("color" if m.group(1).startswith("colo") else m.group(1), True)
    # Lead-in = "take me where I can do X". Deliberately wide on TENSE and phrasing: a live demo said
    # "I NEEDED to color correct something" and past tense alone missed, so the model answered instead -
    # and asked which NLE the user was in, which is a bad look for a tool that only drives Resolve.
    if _re.search(r"\b(?:i\s*(?:need|needed|want|wanted|have|had|gotta|1)\s*to|i'?d like to|"
                  r"i'?m trying to|let me|help me|can (?:you|i)\b)", t):
        for pat, page in _NAV_INTENT_VERBS:
            # Allow a short trailing OBJECT ("...color correct this footage", "...edit my clip"), not just
            # a bare verb. Bounded to a few words and anchored to the end so it still can't swallow a real
            # command like "reframe it to 9:16" - those carry their own verbs and never reach this branch.
            if _re.search(r"\b" + pat + r"\b(?:\s+(?:of\s+)?(?:this|that|the|my|some|a|an)?\s*"
                          r"[\w' -]{0,24})?\s*[.!?]*$", t):
                return (page, True)
    return (None, False)


def _show_resolve(page=None):
    """Bring DaVinci Resolve's window to the foreground (for 'show me Resolve' on a laptop where it hides
    behind other apps). If `page` is given (e.g. 'color', 'deliver'), also switch Resolve to that page."""
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                            os.path.join(ROOT, "deploy", "show_resolve.ps1")],
                           capture_output=True, text=True, timeout=20)
    except Exception as e:
        return f"Couldn't bring Resolve to the front: {e}"
    out = (r.stdout or "").strip()
    if "NOTFOUND" in out:
        return "I couldn't find a DaVinci Resolve window - is Resolve running?"
    if out.startswith("OK"):
        msg = f"Brought DaVinci Resolve to the front ({out[2:].strip()})"
    elif out.startswith("PARTIAL"):
        msg = (f"I raised Resolve ({out[7:].strip()}) but Windows kept your current window on top - "
               f"click the Resolve icon in the taskbar to finish switching")
    else:
        return f"Tried to focus Resolve.\n{out or (r.stderr or '')[-150:]}"
    pg = _norm_page(page) if page else None
    if page and not pg:
        return msg + f". (I didn't recognize the page '{page}' - I can open: {', '.join(_RESOLVE_PAGES)}.)"
    if pg:
        sys.path.insert(0, os.path.join(ROOT, "resolve_bridge"))
        import open_page as _op
        rp = _op.open_page(pg)                # runs on either backend (ADR-041)
        msg += (f" and switched to the {pg.title()} page" if rp.get("ok")
                else f" (couldn't switch to the {pg.title()} page - is a project open?)")
    return msg + "."


def _take_me_to_reframe():
    """Get the user to Resolve's Smart Reframe: bring Resolve to the front + switch to the Edit page
    (where the clip Inspector's Smart Reframe controls live), and tell them exactly where to click."""
    try:
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                        os.path.join(ROOT, "deploy", "show_resolve.ps1")],
                       capture_output=True, text=True, timeout=20)
        sys.path.insert(0, os.path.join(ROOT, "resolve_bridge"))
        import open_page as _op
        r = _op.open_page("edit")             # runs on either backend (ADR-041)
    except Exception as e:
        return f"Couldn't switch Resolve to the reframe page: {e}"
    ok = bool(r.get("ok"))
    lead = ("Brought Resolve up and switched to the **Edit** page." if ok else
            "Brought Resolve up (couldn't confirm the page switch - open Resolve and go to the Edit page).")
    return (lead + " To fix a missed auto-reframe:\n"
            "1. **Select the clip** in the timeline.\n"
            "2. Open the **Inspector** (top-right toolbar).\n"
            "3. Scroll to **Smart Reframe** and set **Object of Interest** to **Reference Point**.\n"
            "4. Drag the reference point onto your subject - the crop tracks it from there.\n"
            "(The API can't open the Inspector panel for you, but that's the exact spot.)")


# Grounded capability catalog - what the agent can REALLY do + example phrasings. The help tool
# returns from this so the agent explains real features with real commands (never invents any).
HELP = {
    "prep videos (do this first)": ("Index a clip/bin ONCE (visual + audio + transcript) so every later find is instant. Shows a live progress bar.",
                                    ["prep these videos", "prep the videos in data/batch_in"]),
    "cut into smaller clips (bulk)": ("Cut a whole folder/bin of videos into segments - by time (e.g. 1-min clips), target size (~500MB), or by scene. FFmpeg (fast files) or Resolve (adjustable clips in a sub-bin per video).",
                                      ["cut every video into 1-minute clips", "split these into ~500MB pieces", "cut these by scene in Resolve"]),
    "find by words (what's said)": ("Find moments by what's SPOKEN - misspelling-tolerant; teach me a name's spelling and it's exact.",
                                    ["find where he mentions the reachy robot", "when does he talk about the chip"]),
    "find by content (what's on screen)": ("Find moments by what's VISIBLE - objects, robots, renders, products, on-screen text.",
                                           ["find the moment with the robot", "where's the car render"]),
    "find key moments": ("Top moments by audio energy + scene cuts (when you don't name specific content).",
                         ["find the top 3 key moments"]),
    "find EVERY clip -> a timeline (supercut)": ("Find ALL segments of a thing, trim each to when it's on screen, and lay them on a NEW named Resolve timeline.",
                                                 ["find every clip with robots and put them on a timeline called Robots"]),
    "reframe (only when you ask)": ("Crop/reframe to any ratio (9:16, 1:1, 16:9, 21:9, 4:5) with subject tracking or native crop. I never crop unless asked. Builds + tracks the timeline(s) but doesn't export - say \"save the media package\" when ready to render everything at once.",
                                    ["reframe it to 9:16 with subject tracking", "reframe to all ratios, tracked"]),
    "fast reframe (demo path)": ("Same subject-tracked reframe, but nests the WHOLE source timeline into each target ratio and tracks it ONCE instead of once per clip - much faster on a multi-clip timeline. Also doesn't export until you package.",
                                 ["fast reframe this to all ratios", "quick crop for socials"]),
    "timeline + export": ("Put found moments on an editable Resolve timeline, adjust, then export.",
                          ["put the found moments on a timeline", "export it"]),
    "adjust framing": ("Nudge the framing of the current Resolve clip - you keep control.",
                       ["reframe tighter", "pan left", "recenter"]),
    "edit small -> apply big (edit recipes)": ("Save an edit's decisions (timecodes + crop intent) as a portable recipe, then apply it to full-res footage on a workstation.",
                                               ["save that as an edit recipe", "apply the recipe to the master"]),
    "hand off the edit": ("Resolve->Resolve: a native Resolve timeline (.drt) or a conform. For a different editor: Premiere/Final Cut or Avid.",
                          ["export this as a Resolve timeline", "export for Premiere", "give me an EDL"]),
    "teach a name / alias": ("Tell me how a name is spelled in the transcript so searches are exact.",
                             ["the robot is spelled rechi", "reachy is written rechi"]),
    "batch review": ("Process every clip in a folder and flag ones needing human review.",
                     ["loop through data/batch_in and flag for review"]),
    "save / deliver": ("Renders any reframed timelines that haven't been exported yet, then bundles everything you made this session into a delivery package with a browsable index. This IS the export step.",
                       ["save the media package as my_delivery"]),
}


def _help(topic=None):
    items = list(HELP.items())
    if topic:
        t = str(topic).lower()
        hit = [(k, v) for k, v in HELP.items() if t in k.lower() or t in v[0].lower()]
        items = hit or items
    out = ["Here's how I can help:"]
    for k, (desc, ex) in items:
        out.append(f"- **{k}** - {desc}\n    e.g. " + "  |  ".join(f'"{e}"' for e in ex))
    return "\n".join(out)


def _requested_ratios(ratio, supported):
    """An omitted or explicit all request keeps the five documented formats."""
    if ratio is None or str(ratio).strip().lower() in ("", "all", "all ratios", "all 5", "all five"):
        return supported
    want = str(ratio).strip().lower().replace("x", ":")
    selected = [item for item in supported if item[0] == want]
    if not selected:
        raise ValueError("Unsupported ratio " + repr(ratio) + "; choose " +
                         ", ".join(item[0] for item in supported) + ", or all ratios.")
    return selected


def _reframe_all_ratios(start_s=None, duration_s=18, clip=None, ratio=None,
                        timeline_name=None, social=False):
    """Subject-tracked (SmartReframe) reframe.

    Source resolution:
      timeline_name → iterate ALL clips from that named Resolve timeline (multi-clip)
      clip → that named media-pool clip
      (none) → selected clip in Resolve → last found moment

    social=True: use SOCIAL_FORMATS (TikTok_Reels_Vertical, Instagram_Square, etc.),
                 name timelines as {source}_{platform}, render to data/publish_for_media/.
    ratio: restrict to one ratio (e.g. '9:16'); ignored in social mode.
    """
    import progress
    targeting_clip = bool(clip)
    targeting_timeline = bool(timeline_name)
    s = start_s
    if not targeting_clip and not targeting_timeline and s is None:
        s = LAST_FOUND_S
        # NOTE: do NOT early-return "which clip?" just because there's no named clip and no found
        # moment - the bridge body ALSO falls back to whatever's currently SELECTED in Resolve (or the
        # sole clip in the open bin). An early return here used to skip that entirely and ask the user
        # even when a clip WAS selected - found live running the tutorial's track step.

    sys.path.insert(0, os.path.join(ROOT, "resolve_bridge"))
    import reframe_all_tracked
    import delivery_state
    try:
        if not social:
            _requested_ratios(ratio, reframe_all_tracked.RATIOS)
    except ValueError as e:
        return f"ERROR: {e}"
    project_id = delivery_state.current_project()

    if social:
        formats_lbl = "social formats (TikTok, Instagram, YouTube, LinkedIn)"
        tgt_lbl = (f"timeline '{timeline_name}'" if timeline_name else
                   f"'{clip}'" if clip else "the selected clip")
        progress.seed("Reframing for social (subject-tracked)", total=len(reframe_all_tracked.SOCIAL_FORMATS()),
                      message=f"Reframing {tgt_lbl} to {formats_lbl}...")
        try:
            d = reframe_all_tracked.reframe_all(
                clip_name=clip, source_timeline=timeline_name, social=True, render=False) or {}
        except Exception as e:
            progress.finalize("error", f"Reframe failed: {e}")
            return f"Reframe failed: {e}"
    else:
        ratios = reframe_all_tracked.RATIOS
        if ratio:
            want = str(ratio).replace("x", ":")
            ratios = _requested_ratios(ratio, reframe_all_tracked.RATIOS)
        ratios_lbl = (ratio or "all 5") + (" ratio" if ratio else " ratios")
        tgt_lbl = (f"timeline '{timeline_name}'" if timeline_name else
                   f"'{clip}'" if clip else "the selected clip" if s is None else
                   f"the {int(s // 60):02d}:{int(s % 60):02d} moment")
        progress.seed("Reframing (subject-tracked)", total=len(ratios),
                      message=f"Reframing {tgt_lbl} to {ratios_lbl}, subject-tracked in Resolve...")
        try:
            d = reframe_all_tracked.reframe_all(start_s=s, duration_s=duration_s, clip_name=clip,
                                                source_timeline=timeline_name, ratios=ratios,
                                                render=False) or {}
        except Exception as e:
            progress.finalize("error", f"Reframe failed: {e}")
            return f"Reframe failed: {e}"

    if d.get("error"):
        progress.finalize("error", d["error"])
        return f"I didn't reframe anything: {d['error']}."
    used = d.get("_clip", timeline_name or "the clip")
    out_dir = reframe_all_tracked.PUBLISH_DIR if social else reframe_all_tracked.RENDER_DIR
    made = [v.get("timeline", k) for k, v in d.items()
           if isinstance(v, dict) and k not in ("_clip", "_note") and not v.get("error")]
    for name in made:
        delivery_state.enqueue(project_id, name, out_dir)
    if made:
        progress.finalize("done", f"Reframed {used} to {len(made)} format(s) (not exported yet).")
        return (f"Reframed **{used}** to {len(made)} format(s), each subject-tracked (SmartReframe) "
                f"in Resolve: {', '.join(made)}. Not exported yet — say \"save the media package\" "
                f"when you're ready to render and deliver everything at once."
                + (f" ({d['_note']})" if d.get("_note") else ""))
    details = "; ".join(f"{k}: {v.get('error') or v.get('status') or v}"
                        for k, v in d.items() if isinstance(v, dict))
    # Common cause: Resolve is running but the Neural Engine is still processing a previous reframe.
    # Wait for the SmartReframe to finish in Resolve, then retry.
    progress.finalize("error", "Resolve error — is it open? If reframing just ran, wait for Neural Engine to finish then retry.")
    return ("Resolve didn't complete the reframe" + (f": {details}" if details else
            " — is Resolve open with a project loaded and External Scripting = Local? "
            "If a previous reframe is still running (Neural Engine), wait for it to finish then try again."))


def _reframe_all_ratios_fast(timeline_name=None, ratio=None, social=False, duration_s=18):
    """FAST PATH: nests the WHOLE source timeline into each target-ratio timeline as ONE item, then
    tracks it ONCE per ratio - instead of reframe_all_ratios' one-SmartReframe-per-clip. Much faster on
    a multi-clip timeline; trades per-shot re-centering for one composite track across the whole nest.
    Always needs a source TIMELINE (never a bare clip) - that's the whole mechanism.
    """
    import progress
    sys.path.insert(0, os.path.join(ROOT, "resolve_bridge"))
    import reframe_all_tracked
    import delivery_state
    try:
        if not social:
            _requested_ratios(ratio, reframe_all_tracked.RATIOS)
    except ValueError as e:
        return f"ERROR: {e}"
    project_id = delivery_state.current_project()

    tl_name = timeline_name or "current"
    if social:
        formats_lbl = "social formats (TikTok, Instagram, YouTube, LinkedIn)"
        progress.seed("Fast reframe (nested, subject-tracked)", total=len(reframe_all_tracked.SOCIAL_FORMATS()),
                      message=f"Nesting '{tl_name}' and reframing to {formats_lbl}...")
        try:
            d = reframe_all_tracked.reframe_all_nested(tl_name, social=True, render=False) or {}
        except Exception as e:
            progress.finalize("error", f"Fast reframe failed: {e}")
            return f"Fast reframe failed: {e}"
    else:
        ratios = reframe_all_tracked.RATIOS
        if ratio:
            want = str(ratio).replace("x", ":")
            ratios = _requested_ratios(ratio, reframe_all_tracked.RATIOS)
        ratios_lbl = (ratio or "all 5") + (" ratio" if ratio else " ratios")
        progress.seed("Fast reframe (nested, subject-tracked)", total=len(ratios),
                      message=f"Nesting '{tl_name}' and reframing to {ratios_lbl}...")
        try:
            d = reframe_all_tracked.reframe_all_nested(tl_name, ratios=ratios, render=False) or {}
        except Exception as e:
            progress.finalize("error", f"Fast reframe failed: {e}")
            return f"Fast reframe failed: {e}"

    if d.get("error"):
        progress.finalize("error", d["error"])
        return f"I didn't reframe anything: {d['error']}."
    used = d.get("_clip", tl_name)
    out_dir = reframe_all_tracked.PUBLISH_DIR if social else reframe_all_tracked.RENDER_DIR
    made = [v.get("timeline", k) for k, v in d.items()
           if isinstance(v, dict) and k not in ("_clip", "_note") and not v.get("error")]
    for name in made:
        delivery_state.enqueue(project_id, name, out_dir)
    if made:
        progress.finalize("done", f"Fast-reframed {used} to {len(made)} format(s) (not exported yet).")
        return (f"Fast-reframed **{used}** to {len(made)} format(s) — nested the whole timeline into "
                f"each target ratio and tracked it once (not per clip): {', '.join(made)}. "
                f"Not exported yet — say \"save the media package\" when you're ready to render and "
                f"deliver everything at once.")
    details = "; ".join(f"{k}: {v.get('error') or v.get('status') or v}"
                        for k, v in d.items() if isinstance(v, dict))
    progress.finalize("error", "Resolve error — is it open? If reframing just ran, wait for Neural Engine to finish then retry.")
    return ("Resolve didn't complete the fast reframe" + (f": {details}" if details else
            " — is Resolve open with a project loaded and External Scripting = Local?"))


def _make_reel_from_found(ratio="9:16", reframe=False, timeline_name=None):
    # The last find was a LISTING of every confirmed match (no top-n): place exactly those, however many.
    if LAST_BIN_FOUND.get("query"):
        return _find_all_across_bin(LAST_BIN_FOUND["query"], timeline_name=timeline_name)
    if LAST_CLIP_FOUND.get("spans"):
        return _find_all_to_timeline(LAST_CLIP_FOUND["query"], timeline_name=timeline_name, ratio=ratio,
                                     reframe=reframe, clip=LAST_CLIP_FOUND["clip"], _spans=LAST_CLIP_FOUND["spans"])
    if not LAST_FOUND_LIST:
        return ("Find some moments first (e.g. \"find 3 moments with beautiful visuals\"), then I'll put "
                "them on a Resolve timeline as separate, adjustable clips.")
    import progress
    import scope
    sys.path.insert(0, os.path.join(ROOT, "resolve_bridge"))
    import resolve_highlights
    tgt = scope.resolve_target(explicit=LAST_FOUND_CLIP)
    if not tgt["ok"]:
        return tgt["ask"]
    n = len(LAST_FOUND_LIST[:6])
    spans = [(round(float(s), 1), round(float(s), 1) + 8.0) for s in LAST_FOUND_LIST[:6]]
    with progress.job(f"Building a timeline from {n} found moments", total=n,
                      message=f"Placing {n} moments on a Resolve timeline as editable clips..."):
        d = resolve_highlights.spans_to_timeline(spans, name=timeline_name or "AI_FoundReel",
                ratio=ratio, reframe=reframe, clip_name=tgt["name"], timeout=220)
    if d.get("clips"):
        if d.get("reframed"):
            return (f"Built the timeline '{d['timeline']}' with {d['clips']} separate, subject-tracked "
                    f"{ratio} clips in Resolve. Trim/reorder them, then say \"export it\" to render.")
        return (f"Put {d['clips']} found moments on the timeline '{d['timeline']}' as separate, adjustable "
                f"clips at their native framing (no crop). Trim/reorder them; say \"reframe them to 9:16\" "
                f"(or another ratio) to crop, or \"export it\" to render.")
    return f"Resolve error (open with the clip in the media pool?):\n{d.get('error') or d}"


def _vision_check_failed_message(query, where, stats):
    """The honest answer when the vision model that confirms matches could not run. It must never be
    reported as "nothing found": found live 2026-10-02, a failing vision call was read as "not visible",
    so footage that showed the thing was reported as not containing it."""
    err = stats.get("vision_error") or "unknown error"
    return (f"I found candidate matches for '{query}' in {where}, but the vision check that confirms them "
            f"failed to run ({err}), so I can't tell whether it's on screen and I haven't reported anything "
            f"as found. This is usually Ollama failing to start the vision model (not enough free GPU memory, "
            f"or a stale Ollama process). Close other GPU-heavy apps, make sure Ollama is running, and ask "
            f"again - this failure is not cached. If it keeps happening, run review-tools\\Diagnose-Search.ps1.")


def _find_all_to_timeline(query, timeline_name=None, ratio="9:16", reframe=False, refine=True, clip=None,
                          place=True, _spans=None):
    """Find EVERY segment matching `query` (transcript-targeted), VISION-TIGHTEN each to the exact
    on-screen in/out, then lay them back-to-back onto a NEW (optionally named) editable Resolve
    timeline. refine=True spends the vision model only inside the targeted regions (coarse-to-fine)."""
    import re as _re
    import segment_finder
    import progress
    import scope as _scope
    tgt = _scope.resolve_target(explicit=clip, need_prepped=True)     # search by content needs the index
    if not tgt["ok"]:
        return tgt["ask"]
    if _spans is not None:               # placing spans an earlier listing already confirmed: no new search
        return _place_clip_spans(tgt, query, [(float(s), float(e)) for s, e in _spans], timeline_name, ratio,
                                 reframe, "", True)

    def _mmss(t):
        return f"{int(t // 60):02d}:{int(t % 60):02d}"

    with progress.job(f"Finding all '{query}' in {tgt['name']}", message=f"Scanning transcript + vision for '{query}'...") as j:
        res = segment_finder.find_object_spans(query, clip=(tgt.get("path") or tgt["stem"]))
        if res.get("error"):
            return f"ERROR: {res['error']}"
        spans = res.get("spans") or []
        if not spans:
            return (f"I couldn't find any segments matching '{query}' in {tgt['name']}. If it's a name the "
                    f"transcript spells differently, tell me (e.g. \"reachy is spelled rechi\") and try again.")
        note = ""
        if refine:
            j.update(message=f"Tightening {len(spans)} segments with the vision model "
                             f"(checking exactly when it's on screen)...")

            def _prog(k, n, si, ns, t):
                j.update(total=n, done=k, current=_mmss(t),
                         message=f"Vision-refining segment {si + 1}/{ns} - frame {k}/{n}")

            # refine_spans() always returns a real list - [] is a DELIBERATE "nothing here", never
            # "refine failed, trust the old spans" (same bug/fix as find_all_across_bin, found live
            # 2026-09-28: a coarse false positive that refine correctly dropped to [] was getting
            # silently reintroduced here instead of being reported as not found).
            refined, stats = segment_finder.refine_spans(query, spans, clip=(tgt.get("path") or tgt["stem"]), progress=_prog)
            if stats.get("error"):
                return f"ERROR: {stats['error']}"
            spans = refined
            if not spans:
                if stats.get("unresolved_video"):
                    return (f"Found a candidate match in {tgt['name']}, but couldn't reach the source file to "
                            f"vision-verify it, so I'm not reporting an unconfirmed result.")
                if stats.get("vision_errors"):
                    return _vision_check_failed_message(query, tgt["name"], stats)
                return (f"Vision-checked {stats.get('sampled', 0)} frame(s) but couldn't actually confirm "
                        f"'{query}' on screen in {tgt['name']} - the transcript/visual match wasn't real.")
            if stats.get("dropped"):
                note = f" Vision tightened them and dropped {stats['dropped']} where it wasn't actually visible."
            if stats.get("unverified"):
                note += (f" {stats['unverified']} other candidate segment(s) could not be checked because the "
                         f"vision check failed ({stats.get('vision_error')}), so they are NOT on the timeline.")
        if not place:
            # Only LIST them (no timeline nobody asked for) and remember the confirmed spans, so a following
            # "put them on a timeline called X" places exactly these without searching and vision-checking again.
            LAST_BIN_FOUND.clear()
            LAST_CLIP_FOUND.clear()
            LAST_CLIP_FOUND.update({"query": query, "clip": tgt["name"],
                                    "spans": [(float(s), float(e)) for s, e in spans]})
            shown = spans[:40]
            lines = ", ".join(_mmss_range(s, e) for s, e in shown)
            more = f" (+{len(spans) - len(shown)} more)" if len(spans) > len(shown) else ""
            return (f"Found {'every' if res.get('broad') else 'the'} '{query}' in {tgt['name']} - "
                    f"{len(spans)} moment(s): {lines}{more}.{note} Say \"put them on a timeline called <name>\" "
                    f"to lay them out back-to-back.")
        return _place_clip_spans(tgt, query, spans, timeline_name, ratio, reframe, note, bool(res.get("broad")), j)


def _place_clip_spans(tgt, query, spans, timeline_name, ratio, reframe, note, broad, j=None):
    """Lay confirmed single-clip `spans` back-to-back on a new Resolve timeline (the placing half of
    _find_all_to_timeline, also used to place spans an earlier listing already confirmed)."""
    import re as _re
    name = (timeline_name or (_re.sub(r"[^\w ]", "", query).strip().title() + " Moments"))[:40]
    _remember_found([{"start_s": s} for s, e in spans], "start_s")   # so "export it" acts on this
    LAST_EDIT.clear()                                                # capture as a portable edit recipe
    LAST_EDIT.update({"spans": [(float(s), float(e)) for s, e in spans], "name": name,
                      "source": tgt["path"], "ratio": (ratio if reframe else None), "reframe": bool(reframe)})
    total_s = sum(e - s for s, e in spans)
    if j is not None:
        j.update(total=len(spans), done=len(spans),
                 message=f"Placing {len(spans)} segments on timeline '{name}' in Resolve...")
    # In-process on whichever backend VP_RESOLVE_BACKEND selects (ADR-041).
    sys.path.insert(0, os.path.join(ROOT, "resolve_bridge"))
    import resolve_highlights
    d = resolve_highlights.spans_to_timeline(spans, name=name, ratio=ratio, reframe=bool(reframe),
                                             clip_name=tgt["name"], timeout=600.0) or {}
    if d.get("clips"):
        mins = f"{int(total_s // 60)}m{int(total_s % 60):02d}s"
        breadth = "every" if broad else "the"
        return (f"Found {breadth} '{query}' - {d['clips']} segments ({mins} total) - and put them on a new "
                f"Resolve timeline '{d['timeline']}', trimmed to when it's on screen, back-to-back as "
                f"separate editable clips.{note} Trim/reorder them, then say \"export it\" to render"
                f"{' (native framing - say a ratio to crop)' if not reframe else ''}.")
    return (f"Found {len(spans)} segments for '{query}' but Resolve didn't build the timeline "
            f"(is it open with the clip in the media pool?).\n{d.get('error') or d}")


def _clip_has_transcript(stem):
    """True if this clip has a REAL (audio) transcript on disk. The vector triage is VISUAL-only, so a clip
    with spoken words must NOT be pruned on visual similarity alone (a clip that SAYS the thing but barely
    shows it would be dropped). The visual-description fallback doesn't count - only real files."""
    tdir = os.path.join(ROOT, "data", "transcripts")
    for ext in (".json", ".srt", ".txt"):
        try:
            if os.path.getsize(os.path.join(tdir, stem + ext)) > 40:
                return True
        except OSError:
            pass
    return False


def _bin_has_transcripts(stems):
    """True if any clip in `stems` has a real transcript (see _clip_has_transcript)."""
    return any(_clip_has_transcript(stem) for stem in stems)


LAST_BIN_FOUND: dict = {}    # {"query": ...} of the last whole-bin find that was only listed (see place=False)
LAST_CLIP_FOUND: dict = {}   # {"query", "clip", "spans"} of the last single-clip find that was only listed


def _mmss_range(s, e):
    f = lambda t: f"{int(t // 60):02d}:{int(t % 60):02d}"
    return f"{f(s)}-{f(e)}"


def _find_all_across_bin(query, timeline_name=None, refine=True, quick=False, fresh=False, place=True):
    """Search X across EVERY prepped video in the OPEN bin (a whole library) and lay all the matches,
    from all videos, onto ONE new editable timeline. The cross-video cousin of find_all_to_timeline.
    A fast VECTOR TRIAGE pre-filter (best-frame similarity) picks which clips are worth the expensive
    VLM refine, so most clips are pruned instantly. quick=True skips refine entirely (fast/rough:
    'which clips have X', approximate in/out). fresh=True ignores the per-clip RESULT cache and
    re-searches every clip (results are still written back, so the next ask is instant again).

    Why `fresh` exists (2026-09-15): the result cache is the right default for an editor - a repeat
    "find GPUs" is instant - but it made A/B timing runs meaningless AND, worse, when a user asked
    "how do I clear the cache" the model (qwen3.6 via Hermes) had no tool for that intent and improvised
    with a shell `rm -rf data/index/*`, wiping every clip's prep index. A flag the model can set is the
    safe path for that intent; deleting files is never the answer.

    place=False only LISTS the matches (per video, with timecodes) and remembers them in LAST_BIN_FOUND, so a
    plain "find X" does not create a timeline nobody asked for; "put them on a timeline" afterwards re-runs
    this with place=True, which is near-instant because every clip's result is cached."""
    import re as _re
    import segment_finder
    import find_cache
    import scope
    import progress
    global LAST_BIN_FOUND
    st = scope.resolve_state()
    binclips = (st.get("bin") or {}).get("clips") or []
    if not binclips:
        return ("Open the bin holding the videos you want to search (in Resolve's Media Pool), then ask "
                "again - I search every video in the open bin.")
    prepped, unprepped = [], []
    for c in binclips:
        stem = scope._stem(c.get("name") or "")
        (prepped if scope.is_prepped(stem) else unprepped).append((c.get("name"), stem, c.get("path")))
    if not prepped:
        return (f"None of the {len(binclips)} videos in this bin are prepped yet, so I can't search inside "
                f"them. Select them and say 'prep these' first, then I'll search across the whole bin.")
    name = (timeline_name or (_re.sub(r"[^\w ]", "", query).strip().title() + " (library)"))[:40]
    cache = find_cache.load()                # query -> per-clip spans; a repeat search is instant
    eff_refine = refine and not quick        # quick mode caches under the coarse key (no VLM confirm)
    stems_prepped = [s for (_nm, s, _p) in prepped]
    triage_cands, _tscores, _thr = segment_finder.triage_candidates(query, stems_prepped)
    cand_set = set(triage_cands) if triage_cands is not None else None   # None = no vectors -> search all
    if cand_set is not None:
        # Spoken matches exist only for clips WITH a transcript: those are always searched (a clip that says the
        # thing may barely show it). Clips without one can still be pruned on visual similarity. This used to
        # switch pruning off for the WHOLE bin as soon as one clip had a transcript, so unrelated clips (a tower
        # for "golden gate bridge") were searched, and found, for nothing (found live 2026-10-02).
        cand_set |= {s for s in stems_prepped if _clip_has_transcript(s)}
    triaged_out = 0
    cache_hits = 0
    searched = 0                             # clips actually looked at (for a Stop-early report)
    stopped_early = False
    entries, total = [], 0
    search_failed = []                       # failed bounds/preparation are never cached as no-match
    vis_failed = []                          # clips whose vision check could not run (NOT "no match", never cached)
    with progress.job(f"Finding '{query}' across {len(prepped)} videos", total=len(prepped),
                      message=f"Searching {len(prepped)} prepped video(s) for '{query}'...") as j:
        try:
            for i, (nm, stem, path) in enumerate(prepped):
                j.check()                    # honor Pause/Stop between clips (buttons on the progress bubble)
                cached = None if fresh else find_cache.get(cache, query, eff_refine, stem)
                if cached is not None:       # already searched this clip for this query (index unchanged)
                    spans = cached
                    cache_hits += 1
                    j.update(done=i, current=nm,
                             message=f"'{query}' - {nm} from cache ({i + 1}/{len(prepped)})")
                elif cand_set is not None and stem not in cand_set:
                    spans = []               # pruned by the fast vector triage -> not a candidate, skip refine
                    find_cache.put(cache, query, eff_refine, stem, spans)
                    triaged_out += 1
                else:
                    j.update(done=i, current=nm, message=f"Searching {nm} for '{query}' ({i + 1}/{len(prepped)})")
                    res = segment_finder.find_object_spans(query, clip=(path or stem))
                    if res.get("error"):
                        search_failed.append((nm, res["error"]))
                        searched = i + 1
                        continue
                    spans = res.get("spans") or []
                    _stats = {}
                    if eff_refine and spans:
                        # refine_spans() always returns a real list - [] is a DELIBERATE "nothing here"
                        # (its own docstring: "DROP the (unverified) spans rather than pass coarse false
                        # positives through"), never "refine failed, trust the old spans." Found live
                        # 2026-09-28: `if refined:` silently reintroduced every coarse false positive
                        # refine had correctly dropped, which is how a 3-clip match became 9.
                        spans, _stats = segment_finder.refine_spans(query, spans, clip=(path or stem))
                    if _stats.get("error") or _stats.get("unresolved_video"):
                        search_failed.append((nm, _stats.get("error") or "Source video unavailable; relink the source and retry."))
                        searched = i + 1
                        continue
                    if _stats.get("vision_errors"):
                        # The vision check itself failed (Ollama could not run the model). That is not
                        # "searched, nothing there": do not cache it, or the empty answer would outlive the
                        # fault (found live 2026-10-02) - and report it instead of "none contained".
                        vis_failed.append((nm, _stats))
                    else:
                        find_cache.put(cache, query, eff_refine, stem, spans)   # store [] too (searched, no match)
                if spans:
                    entries.append({"video": nm, "spans": [[float(s), float(e)] for s, e in spans]})
                    total += len(spans)
                searched = i + 1
        except progress.JobStopped:          # user hit Stop -> build a partial timeline from matches so far
            stopped_early = True
        find_cache.save(cache)               # persist progress in ALL cases, so re-asking resumes cheaply
        fresh = searched - cache_hits
        tnote = (f" ⚡ triage: {len(cand_set)} candidate clip(s), {triaged_out} pruned instantly."
                 if cand_set is not None else "")
        qnote = " (quick pass - no VLM confirm, approximate in/out)" if quick else ""
        cnote = ((f" ({cache_hits} from cache, {fresh} freshly searched)" if cache_hits else "") + tnote + qnote)
        if search_failed:
            cnote += (f" {len(search_failed)} video(s) could not be searched: " +
                      "; ".join(f"{nm}: {error}" for nm, error in search_failed) +
                      ". Correct the reported cause, then retry; these failures were not cached.")
        if vis_failed:
            cnote += (f" ⚠ {len(vis_failed)} video(s) could not be vision-checked "
                      f"({vis_failed[0][1].get('vision_error')}), so they are not included; ask again once Ollama is healthy.")
        stopnote = (f" **Stopped at {searched}/{len(prepped)}** - ask '{query}' again to search the rest "
                    f"(the {searched} already done are cached, so it resumes fast and rebuilds the full timeline).")
        if not entries:
            if search_failed:
                return "ERROR: Search incomplete." + cnote
            if stopped_early:
                j.stopped(f"Stopped at {searched}/{len(prepped)} - no '{query}' yet.")
                return (f"⏹ Stopped the search at {searched}/{len(prepped)} videos - no '{query}' found in "
                        f"those yet.{cnote}{stopnote}")
            if vis_failed:
                return _vision_check_failed_message(query, f"{len(vis_failed)} of {len(prepped)} prepped video(s)",
                                                    vis_failed[0][1])
            return (f"Searched {len(prepped)} prepped video(s) - none contained '{query}'.{cnote}"
                    + (f" ({len(unprepped)} other video(s) here aren't prepped.)" if unprepped else ""))
        if not place:
            LAST_BIN_FOUND = {"query": query}
            LAST_CLIP_FOUND.clear()
            if stopped_early:
                j.stopped(f"Stopped at {searched}/{len(prepped)} - listed what was found so far.")
            shown, lines = 0, []
            for e in entries:
                if shown >= 40:
                    break
                keep = e["spans"][:40 - shown]
                shown += len(keep)
                lines.append(f"  **{e['video']}**: " + ", ".join(f"{_mmss_range(s, t)}" for s, t in keep)
                             + (f" (+{len(e['spans']) - len(keep)} more)" if len(keep) < len(e["spans"]) else ""))
            more = f"\n  ...and {total - shown} more moment(s)." if total > shown else ""
            head = (f"⏹ Stopped early - " if stopped_early else "") + \
                   f"Found '{query}' in **{len(entries)} of {searched if stopped_early else len(prepped)}** videos - {total} moment(s):"
            tail = (f"\nSay \"put them on a timeline called <name>\" to lay them out back-to-back.{cnote}"
                    + (f" ({len(unprepped)} video(s) in this bin aren't prepped — prep them to include them.)" if unprepped else ""))
            return head + "\n" + "\n".join(lines) + more + tail
        planfile = os.path.join(ROOT, "data", "index", "find_across_plan.json")
        os.makedirs(os.path.dirname(planfile), exist_ok=True)
        json.dump({"name": name, "entries": entries}, open(planfile, "w", encoding="utf-8"))
        j.update(message=f"Placing {total} segments from {len(entries)} video(s) on timeline '{name}'...")
        # In-process on whichever backend VP_RESOLVE_BACKEND selects (ADR-041): no x64 Python needed. Launching
        # an x64 interpreter that does not exist on ARM64 laptops failed with "The system cannot find the file
        # specified" right after a successful search (found live 2026-10-01).
        sys.path.insert(0, os.path.join(ROOT, "resolve_bridge"))
        import find_across_resolve
        d = find_across_resolve.run_op({"name": name, "entries": entries}) or {}
        if d.get("clips"):
            if stopped_early:
                j.stopped(f"Stopped at {searched}/{len(prepped)} - built '{d['timeline']}' with {d['clips']} so far.")
                msg = (f"⏹ Stopped early, but I put what I found so far on timeline '{d['timeline']}' — "
                       f"'{query}' in **{len(entries)} of {searched}** searched videos ({d['clips']} segments), "
                       f"back-to-back and editable.{cnote}{stopnote}")
            else:
                msg = (f"Found '{query}' in **{len(entries)} of {len(prepped)}** videos — {d['clips']} segments — "
                       f"on a new timeline '{d['timeline']}', back-to-back and editable.{cnote}")
                if cache_hits:
                    msg += " Cached — searching '" + query + "' again (or after prepping more) is near-instant."
            if unprepped:
                msg += f" ({len(unprepped)} video(s) in this bin aren't prepped — prep them to include them.)"
            return msg
        if stopped_early:
            j.stopped(f"Stopped at {searched}/{len(prepped)}.")
        return (f"Found '{query}' in {len(entries)} video(s) but Resolve didn't build the timeline "
                f"(open with External scripting = Local?).\n{d.get('error') or d}")


def _open_project(name):
    """Load/open a Resolve project by name via ProjectManager.LoadProject (real scripting API,
    confirmed live via search_scripting_api - not guessed). Becomes the current project."""
    sys.path.insert(0, os.path.join(ROOT, "resolve_bridge"))
    import resolve_op
    body = ("pm = resolve.GetProjectManager()\n"
            "proj = pm.LoadProject(args['name'])\n"
            "result = {'ok': proj is not None, 'name': proj.GetName() if proj else None}")
    try:
        d = resolve_op.run(body, {"name": name}, timeout=60) or {}
    except resolve_op.OpError as e:
        return f"Couldn't open project '{name}': {e}"
    if d.get("ok"):
        return f"Opened project **{d['name']}** in Resolve."
    return f"Couldn't find a project named '{name}' - check the exact name in Resolve's Project Manager."


def _close_project():
    """Close the currently open Resolve project via ProjectManager.CloseProject. Does NOT save first -
    the caller should save/export whatever matters before closing."""
    sys.path.insert(0, os.path.join(ROOT, "resolve_bridge"))
    import resolve_op
    body = ("pm = resolve.GetProjectManager()\n"
            "cur = pm.GetCurrentProject()\n"
            "if cur:\n"
            "    nm = cur.GetName()\n"
            "    ok = pm.CloseProject(cur)\n"
            "    result = {'ok': ok, 'name': nm}\n"
            "else:\n"
            "    result = {'ok': False, 'name': None}")
    try:
        d = resolve_op.run(body, timeout=30) or {}
    except resolve_op.OpError as e:
        return f"Couldn't close the project: {e}"
    if d.get("name") is None:
        return "No project is currently open in Resolve."
    if d.get("ok"):
        return f"Closed project **{d['name']}** (unsaved changes are discarded - save/export first if you needed them)."
    return f"Resolve reported it could not close '{d.get('name')}'."


def _export_project_archive(name=None, path=None):
    """Archive a Resolve project via ProjectManager.ArchiveProject - the real Resolve-native project
    backup/handoff format (.dra). Defaults to the CURRENT project if none named, and a data/archives/
    path if none given.

    Media is ALWAYS excluded (isArchiveSrcMedia/isArchiveRenderCache/isArchiveProxyMedia forced
    False) - no parameter to turn it back on. CRASHED Resolve live (2026-09-14) on the with-media path
    (ArchiveProject called with its default args, i.e. media+render-cache included) - reproduced once,
    not yet root-caused, and Resolve is a real production tool an artist can't afford to lose work in.
    The no-media path returned a clean False (not a crash) twice in the same incident. Revisit ONLY
    after testing ArchiveProject's with-media path manually, outside an artist's live session, with
    Resolve's own crash logs open."""
    import output_paths
    sys.path.insert(0, os.path.join(ROOT, "resolve_bridge"))
    import resolve_op
    out = path or output_paths.deliverable("archives", name or "project", ext="dra")
    body = ("pm = resolve.GetProjectManager()\n"
            "nm = args.get('name')\n"
            "if not nm:\n"
            "    cur = pm.GetCurrentProject()\n"
            "    nm = cur.GetName() if cur else None\n"
            "if not nm:\n"
            "    result = {'ok': False, 'error': 'no project name given and none currently open'}\n"
            "else:\n"
            "    ok = pm.ArchiveProject(nm, args['path'], False, False, False)\n"
            "    result = {'ok': ok, 'name': nm, 'path': args['path']}")
    try:
        d = resolve_op.run(body, {"name": name, "path": out}, timeout=120) or {}
    except resolve_op.OpError as e:
        return f"Couldn't archive the project: {e}"
    if d.get("error"):
        return d["error"] + " - name the project or open one first."
    if d.get("ok"):
        _artifact(d["path"])
        return (f"Archived project **{d['name']}** to `{os.path.relpath(d['path'], ROOT)}` (project only, "
                f"no media - the with-media path is disabled after crashing Resolve live; copy the source "
                f"media separately if you need it). "
                f"This is the full Resolve->Resolve handoff - open it directly on another machine "
                f"(File > Restore Project Archive).")
    return f"Resolve reported the archive failed for '{d.get('name')}'."


def _resolve_ai_tc_to_seconds(tc, fps):
    """Resolve's transcription timecodes are HH:MM:SS:FF (frames), not HH:MM:SS.ss - convert via
    tools/timecode.py, the project's one source of truth for frame math (never hand-roll this)."""
    import timecode as _tcmod
    return _tcmod.frames_to_seconds(_tcmod.parse_timecode(tc, fps), fps)


def _resolve_ai_seconds_to_tc_string(t):
    h = int(t // 3600); m = int(t % 3600 // 60); s = t % 60
    return f"{h:02d}:{m:02d}:{s:05.2f}"


def _run_ai_clip_analysis(source="resolve_bin"):
    """Trigger Resolve Studio's native Neural-Engine transcription (TranscribeAudio + GetTranscription,
    resolve_bridge/transcribe_native.py) on clips and save results to data/resolve_ai/{stem}.json in
    the same shape tools/transcript_search.py's Whisper cache uses, so it's searchable the same way
    (find_moment_said etc.) without any change on the read side beyond the new priority tier below.
    Re-verified live 2026-09-21 on this Resolve build - see transcribe_native.py's module docstring for
    the hazard re-check this replaces a long-standing crash-risk guardrail with (ADR-026)."""
    import math
    import scope
    import transcript_search
    if source not in ("resolve_bin", "selected"):
        return "Choose source='resolve_bin' or source='selected' for Resolve AI analysis."
    st = scope.resolve_state()
    sel = (st.get("selected") or [])
    binclips = (st.get("bin") or {}).get("clips") or []
    entries = sel if source == "selected" or sel else binclips
    if not entries:
        return ("Open a bin or select clips in Resolve's Media Pool, then ask again. "
                "Resolve AI analysis uses Resolve Studio's native Neural-Engine transcription.")
    MAX_SYNC = 5   # each clip is a real ~10-20s blocking Neural-Engine call - stay in a chat-turn budget
    if len(entries) > MAX_SYNC:
        return (f"{len(entries)} clips is too many to analyze in one turn (each takes ~10-20s of real "
                f"Resolve work) - select up to {MAX_SYNC} clips at a time, or ask again after narrowing "
                f"the bin. (A background version for whole bins isn't built yet.)")
    import progress
    sys.path.insert(0, os.path.join(ROOT, "resolve_bridge"))
    import transcribe_native
    ai_dir = os.path.join(ROOT, "data", "resolve_ai")
    os.makedirs(ai_dir, exist_ok=True)
    done, errors = [], []
    with progress.job(f"Running Resolve AI analysis on {len(entries)} clip(s)", total=len(entries),
                      message="Native Neural-Engine transcription (this can take ~10-20s per clip)..."):
        for e in entries:
            name = e.get("name") or os.path.basename(e.get("path") or "")
            if not name:
                continue
            r = transcribe_native.run(name)
            if r.get("error"):
                errors.append(f"{name}: {r['error']}")
                continue
            try:
                fps = float(r.get("fps"))
                if not math.isfinite(fps) or fps <= 0:
                    raise ValueError("invalid clip frame rate")
                segs = []
                for seg in (r.get("segments") or []):
                    start_s = round(_resolve_ai_tc_to_seconds(seg["start"], fps), 2)
                    end_s = round(_resolve_ai_tc_to_seconds(seg["end"], fps), 2)
                    if start_s < 0 or end_s < start_s:
                        raise ValueError("invalid segment time range")
                    segs.append({"start_s": start_s, "end_s": end_s,
                                 "tc": _resolve_ai_seconds_to_tc_string(start_s),
                                 "text": seg.get("text") or "", "speaker": seg.get("speaker")})
            except (ValueError, TypeError, KeyError) as exc:
                errors.append(f"{name}: invalid native transcript ({exc}); existing cache preserved")
                continue
            stem = transcript_search._stem(name)
            out = {"source": "resolve_native", "language": r.get("language"), "segments": segs}
            try:
                transcript_search._write_cache(os.path.join(ai_dir, stem + ".json"), out, directory=ai_dir)
            except (OSError, ValueError) as exc:
                errors.append(f"{name}: could not safely save native transcript ({exc})")
                continue
            done.append(name)
    msg = f"Resolve AI analysis done: {len(done)} clip(s) transcribed natively ({', '.join(done)})." if done \
        else "Resolve AI analysis found nothing to transcribe."
    if errors:
        msg += f" {len(errors)} failed: {'; '.join(errors[:3])}."
    msg += (" Saved to data/resolve_ai/ - searchable the same way as any other transcript (e.g. "
            "find_moment_said) now that it's cached; clips show Teal in push_prep_colors.")
    return msg


_SLATE_RENAME_PROMPT = (
    "This is a frame from a film clip showing a clapperboard/slate. Read the text on it. Output "
    "ONLY a short, clean name suitable for renaming a video file - based on the primary "
    "title/production name visible (usually the top or largest line), NOT a numeric timecode/"
    "counter reading. Use spaces or underscores, no punctuation that isn't safe in a filename. "
    "If you genuinely cannot read any title text, output exactly: UNREADABLE. No explanation, no "
    "quotes, just the name (or UNREADABLE)."
)

_SHOT_DESCRIPTION_PROMPT = (
    "These are frames sampled across a film clip with no clapperboard/slate. In 3 to 5 words, "
    "describe the overall shot - subject and action, e.g. 'Wide shot mountain hike' or 'Woman "
    "pours coffee kitchen'. Output ONLY those words, suitable for use in a filename. Use spaces "
    "or underscores, no punctuation that isn't safe in a filename. No explanation, no quotes."
)


def _sanitize_filename_component(s, fallback="Slate"):
    import re as _re
    s = (s or "").strip()
    if not s or s.upper() == "UNREADABLE":
        return None
    s = _re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", s).strip(" .")
    s = _re.sub(r"\s+", " ", s)
    return s[:80] or None


def _format_duration_component(seconds):
    """MM:SS isn't filename-safe (colon) - render as e.g. '00m12s'."""
    if seconds is None:
        return None
    total = max(int(round(float(seconds))), 0)
    m, s = divmod(total, 60)
    return f"{m:02d}m{s:02d}s"


def _vlm_read_frames(images, prompt):
    """One vision-model call over already-extracted frames -> raw text response. Shared by both the
    slate-title read and the no-slate shot-description fallback below."""
    import requests
    vlm = model_config.vision()
    ollama_base = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:11434/v1").replace("/v1", "")
    resp = requests.post(f"{ollama_base}/api/chat", json={
        "model": vlm, "think": False, "keep_alive": model_config.VISION_KEEP_ALIVE,
        "messages": [{"role": "user", "content": prompt, "images": images}],
        "stream": False, "options": {"num_predict": 60, "temperature": 0}}, timeout=60).json()
    return ((resp.get("message") or {}).get("content") or "").strip()


def _analyze_slate_and_rename(name=None):
    """Your daily workflow, automated: import footage -> AnalyzeForSlate (finds WHERE the slate is,
    resolve_bridge/analyze_slate.py) -> read what's ON it (Resolve's own analysis never does this -
    verified live 2026-09-21, exhaustively, see that module's docstring - so this project's own
    vision model reads the marker-span frames the same way prep_media already reads content) ->
    SetName() the clip to match, with the clip's duration appended (e.g. 'WESTERN HORIZON_00m12s').
    If no slate is detected, falls back to a 3-5 word shot description read off frames sampled
    across the whole clip, same duration suffix. One clip per call, same as run_ai_clip_analysis's
    per-clip design."""
    import scope
    if not name:
        st = scope.resolve_state()
        sel = (st.get("selected") or [])
        binclips = (st.get("bin") or {}).get("clips") or []
        entries = sel if sel else binclips
        if len(entries) != 1:
            return ("Name the clip, or select exactly one clip in Resolve's Media Pool, then ask "
                    "again - this works on one clip at a time.")
        name = entries[0].get("name") or os.path.basename(entries[0].get("path") or "")
    sys.path.insert(0, os.path.join(ROOT, "resolve_bridge"))
    import analyze_slate
    r = analyze_slate.analyze(name)
    if r.get("error"):
        return f"Slate analysis on '{name}': {r['error']}"
    fps = r.get("fps") or 24.0
    path = r["file_path"]
    duration_str = _format_duration_component(r.get("duration_s"))

    import timecode as _tcmod
    import visual_index

    if r.get("slate_detected"):
        frame0 = r["marker_frame"]
        dur = max(r.get("marker_duration") or 1, 1)
        sample_frames = [frame0 + int(dur * f) for f in (0.2, 0.5, 0.8)]
        source_desc = "the detected slate"
        prompt = _SLATE_RENAME_PROMPT
    else:
        total_frames = (r.get("duration_s") or 0) * fps
        sample_frames = [int(total_frames * f) for f in (0.1, 0.5, 0.9)] if total_frames else [0]
        source_desc = "a full-clip shot description (no slate detected)"
        prompt = _SHOT_DESCRIPTION_PROMPT

    images, tmps = [], []
    for fr in sample_frames:
        t = _tcmod.frames_to_seconds(fr, fps)
        b64, tmp = visual_index._frame_b64(path, t)
        if b64:
            images.append(b64)
            tmps.append(tmp)
    try:
        if not images:
            return f"'{name}': couldn't extract frames to analyze - check the file is accessible."
        raw = _vlm_read_frames(images, prompt)
    finally:
        for tmp in tmps:
            try:
                os.remove(tmp)
            except OSError:
                pass

    clean = _sanitize_filename_component(raw)
    if not clean:
        return (f"'{name}' ({source_desc}): couldn't get a clear read (raw: {raw[:120]!r}) - left "
                f"the clip name as-is.")
    new_name = f"{clean}_{duration_str}" if duration_str else clean
    rr = analyze_slate.rename(name, new_name)
    if rr.get("error") or not rr.get("ok"):
        return f"Read '{clean}' from {source_desc} but the rename failed: {rr.get('error') or 'SetName returned false'}."
    return f"Renamed '{rr['old_name']}' -> '{rr['new_name']}' (from {source_desc})."


def _setup_workspace(bins=None):
    """Create this project's standard top-level Media Pool bins (default: Inbox/Edited/Templates/
    Audio/Effects/Social Cuts), reusing any that already exist by that exact name - safe to run
    again on the same project, never duplicates a bin. Pass `bins` to use a different list."""
    sys.path.insert(0, os.path.join(ROOT, "resolve_bridge"))
    import setup_workspace
    r = setup_workspace.setup(bins)
    if r.get("error"):
        return f"Setting up the workspace: {r['error']}"
    created, already = r.get("created") or [], r.get("already_existed") or []
    if not created and not already:
        return "No bin names given, nothing to set up."
    parts = []
    if created:
        parts.append(f"created {', '.join(created)}")
    if already:
        parts.append(f"already had {', '.join(already)}")
    return f"Workspace set up in '{r.get('project')}' — {'; '.join(parts)}."


def _push_prep_colors():
    """Color every clip in the media pool by prep status:
    Green = visual index + transcript, Violet = visual only, Navy = transcript only, Teal = Resolve AI only."""
    sys.path.insert(0, os.path.join(ROOT, "resolve_bridge"))
    from _prep_color_body import PREP_COLOR_BODY
    import resolve_op
    body = PREP_COLOR_BODY.replace("{root}", ROOT.replace("\\", "\\\\"))
    d = resolve_op.run(body)
    if d.get("ok"):
        return (f"{d['message']}  |  Green = fully prepped, Violet = visual only, Navy = transcript only, "
                f"Teal = Resolve AI analysis only. Uncolored clips haven't been prepped yet.")
    return d.get("error") or "Could not color clips — is Resolve open with a project loaded?"


def _push_descriptions_to_resolve():
    """Write our prepped VLM descriptions + keywords onto the open bin's clips as Resolve METADATA, so
    the artist can search them in Resolve's own Media Pool search / build Smart Bins (ADR-026 write-back).
    Our data/index stays the source of truth; this just projects it into Resolve's native UI."""
    import scope
    import clip_metadata
    st = scope.resolve_state()
    binclips = (st.get("bin") or {}).get("clips") or []
    if not binclips:
        return ("Open the bin whose clips you want searchable in Resolve (Media Pool), then ask again - "
                "I write our descriptions onto the clips in the open bin.")
    plan, skipped = [], 0
    for c in binclips:
        stem = scope._stem(c.get("name") or "")
        summ = clip_metadata.summarize_index(stem)
        (plan.append(summ) if summ else None)
        if not summ:
            skipped += 1
    if not plan:
        return (f"None of the {len(binclips)} clips in this bin are prepped yet, so there are no "
                f"descriptions to write. Prep them first, then I can push them to Resolve's metadata.")
    # The plan file stays (it's a useful artifact + the x64 CLI entry still takes --plan), but the
    # operation now goes through resolve_op, so it runs on EITHER backend (ADR-041). Reading/writing the
    # file is arm64-side work; only the plan's CONTENTS cross into the body.
    planfile = os.path.join(ROOT, "data", "index", "metadata_plan.json")
    os.makedirs(os.path.dirname(planfile), exist_ok=True)
    json.dump({"clips": plan}, open(planfile, "w", encoding="utf-8"))
    sys.path.insert(0, os.path.join(ROOT, "resolve_bridge"))
    import resolve_op
    import write_metadata
    try:
        d = resolve_op.run(write_metadata.WRITE_METADATA_BODY,
                           write_metadata.args_for({"clips": plan}), timeout=180) or {}
        err = ""
    except resolve_op.OpError as e:
        d, err = {}, str(e)
    if d.get("error") or d.get("errors"):
        details = d.get("error") or "; ".join(map(str, d["errors"]))
        return (f"ERROR: Metadata incomplete: {d.get('written', 0)} of {d.get('matched', 0)} "
                f"matched clip(s) fully written. {details}. Inspect failed fields before retrying.")
    if d.get("written") is not None:
        msg = (f"Wrote our descriptions + keywords onto **{d['written']}** clip(s) in bin '{d.get('bin')}' "
               f"(matched {d.get('matched')}/{d.get('total_in_bin')}). Now search them right in Resolve's "
               f"**Media Pool metadata search**, or make a **Smart Bin** on Keywords/Description - your "
               f"footage is searchable natively, from our prep index.")
        if skipped:
            msg += f" ({skipped} clip(s) in this bin aren't prepped, so they were skipped.)"
        return msg
    return (f"Couldn't write metadata - is Resolve open with the bin in the Media Pool + External "
            f"scripting = Local?\n{(d.get('error') or err or '')[:200]}")


def _where_is_it():
    """Tell the user WHERE their deliverables are - scans every output root ('where did it go?' retired)."""
    import time as _time
    import output_paths
    cats = output_paths.recent()
    if not cats:
        rows = ", ".join(f"`{d}`" for _c, d, _l in output_paths.layout_doc())
        return ("Nothing's been rendered / exported / packaged yet. When it is, it lands under these "
                f"folders: {rows}. Ask 'where is it' any time and I'll list the latest.")

    def human(n):
        for u in ("B", "KB", "MB", "GB"):
            if n < 1024 or u == "GB":
                return f"{n:.0f} {u}" if u == "B" else f"{n:.1f} {u}"
            n /= 1024
        return f"{n:.1f} GB"

    now = _time.time()

    def ago(t):
        s = max(0, now - t)
        return (f"{int(s // 60)}m ago" if s < 3600
                else f"{int(s // 3600)}h ago" if s < 86400 else f"{int(s // 86400)}d ago")
    lines = ["Here's where your deliverables are (newest first):"]
    for c in cats:
        lines.append(f"\n**{c['label']}** — `{c['dir']}`")
        for it in c["items"]:
            tag = "📁 " if it["is_dir"] else ""
            lines.append(f"  - {tag}`{it['name']}` ({human(it['bytes'])}, {ago(it['mtime'])})")
    return "\n".join(lines)


def _reveal_in_explorer(path):
    """Open `path` in Windows Explorer - best-effort, never raises (a failed reveal shouldn't fail the
    export/package it's celebrating). Used automatically after export_timeline/save_media_package
    finish, by request (2026-09-22): "when export of videos or packages are done, can we open the file
    location" - so the artist sees their delivered files without a separate ask."""
    try:
        subprocess.Popen(["explorer", os.path.abspath(path)])
        return True
    except Exception:
        return False


def _open_output_folder(folder=None):
    """Open the output folder in Windows Explorer so the user can see their files."""
    import subprocess as _sp
    import output_paths as _op
    roots = {
        "publish":    _op.publish_dir(),
        "render":     os.path.join(ROOT, "data", "resolve_render"),
        "highlights": os.path.join(ROOT, "data", "highlights"),
        "packages":   os.path.join(ROOT, "data", "media_packages"),
    }
    if folder:
        fl = folder.lower()
        path = next((v for k, v in roots.items() if k in fl), os.path.join(ROOT, folder))
    else:
        # default: whichever output folder has the most recent file; fall back to publish_dir
        best, best_t = roots["publish"], 0
        for p in roots.values():
            if os.path.isdir(p):
                for f in os.listdir(p):
                    try:
                        mt = os.path.getmtime(os.path.join(p, f))
                        if mt > best_t:
                            best_t, best = mt, p
                    except OSError:
                        pass
        path = best
    path = os.path.abspath(path)
    os.makedirs(path, exist_ok=True)
    _sp.Popen(["explorer", path])
    return f"Opened `{path}` in Explorer."


def _show_prep_status_window():
    """Open a live prep-status page in the default browser - for harnesses (Hermes) that can't render
    an inline chart the way the thin client's web UI does (no attachment channel, plain-text CLI).
    tools/prep.py rewrites data/index/prep_status.html on every status write (every step + every 5s
    heartbeat); the page itself auto-reloads (<meta refresh>) while prep is running, so this is a
    'check whenever you want' window, not a one-time snapshot."""
    import os as _os
    path = os.path.join(ROOT, "data", "index", "prep_status.html")
    if not os.path.exists(path):
        sys.path.insert(0, os.path.join(ROOT, "tools"))
        import prep as _prep
        _prep._write_status_html({"state": "idle", "message": "No prep has run yet.",
                                   "pct": 0, "done_clips": 0, "total": 0, "results": []})
    _os.startfile(path)
    return f"Opened the live prep status window (`{path}`) - it refreshes on its own while prep is running."


def _library_server_running(port):
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _open_clip_library():
    """Start the clip library/editor server (if it isn't already running) and open it in the default
    browser - browse every prepped clip, play it back frame-accurately, and edit both its transcript
    and its visual (VLM) frame descriptions, with edits saved back to the real files (visual edits
    re-embed automatically so search stays consistent). Separate small server from the thin client's
    Flask app on purpose - see surfaces/library_server.py's docstring for why."""
    import subprocess as _sp
    import time as _time
    port = int(os.environ.get("LIBRARY_PORT", "8091"))
    if not _library_server_running(port):
        _sp.Popen([sys.executable, os.path.join(ROOT, "surfaces", "library_server.py")],
                  cwd=ROOT, creationflags=getattr(_sp, "CREATE_NO_WINDOW", 0))
        for _ in range(30):                 # give it up to ~3s to actually start listening
            if _library_server_running(port):
                break
            _time.sleep(0.1)
    url = f"http://127.0.0.1:{port}/"
    os.startfile(url)
    return f"Opened the clip library at {url} - browse every prepped clip, play it back, and edit its transcript/visual descriptions there. Leave it open; it stays live."


def _add_title_endcard(clip=None, title=None, subtitle=None, eyebrow=None, endcard=None, end_sub=None):
    """Drop an NVIDIA-branded title and/or end card onto a clip (the one named, else the most recent
    produced clip). Renders + concatenates via tools/cards.py; matches the clip's shape; keeps audio."""
    import cards
    import output_paths
    target = None
    if clip:
        p = clip if os.path.isabs(clip) else os.path.join(ROOT, clip)
        target = p if os.path.exists(p) else None
    if not target:                                   # else the most recent produced video
        for c in output_paths.recent(per_category=3):
            for it in c["items"]:
                if not it["is_dir"] and it["name"].lower().endswith((".mp4", ".mov")):
                    cand = os.path.join(ROOT, it["path"])
                    if os.path.exists(cand) and (not target or os.path.getmtime(cand) > os.path.getmtime(target)):
                        target = cand
    if not target or not os.path.exists(target):
        return ("Which clip should the card go on? Give a file name/path, or make a clip first "
                "(reframe / highlights / a render) and I'll card the latest one.")
    if not (title or endcard):
        return "What should the title say? Give me a title line (and optionally an end-card line)."
    r = cards.add_cards(target, title=title, subtitle=subtitle,
                        eyebrow=eyebrow or "Video Producer", endcard=endcard, end_sub=end_sub)
    if r.get("error"):
        return f"Couldn't build the carded clip: {r['error']}"
    _artifact(r["output"])
    added = " + ".join(x for x in [f"title '{title}'" if title else None,
                                   f"end card '{endcard}'" if endcard else None] if x)
    return (f"Added a branded {added} to **{os.path.basename(target)}** — NVIDIA black/green, matched to the "
            f"clip's {r['w']}×{r['h']} shape, audio preserved. Saved to `{os.path.relpath(r['output'], ROOT)}`.")


def _latest_produced_clip(clip=None):
    """Resolve a target clip: the one named (path/filename), else the MOST RECENT produced video output."""
    import output_paths
    if clip:
        p = clip if os.path.isabs(clip) else os.path.join(ROOT, clip)
        if os.path.exists(p):
            return p
    target = None
    for c in output_paths.recent(per_category=3):
        for it in c["items"]:
            if not it["is_dir"] and it["name"].lower().endswith((".mp4", ".mov")):
                cand = os.path.join(ROOT, it["path"])
                if os.path.exists(cand) and (not target or os.path.getmtime(cand) > os.path.getmtime(target)):
                    target = cand
    return target


def _remove_fillers(clip=None, dead_air=True, aggressive=False, preview=False):
    """Tighten a talking clip: cut filler words ('um/uh/er...') and (by default) long dead-air pauses, then
    ripple-concatenate what's left via the shared remove_spans primitive. The ORIGINAL is never modified,
    so undo = keep using the original. preview=True reports what WOULD be cut without making the file."""
    import filler_removal as fr
    import remove_spans
    target = _latest_produced_clip(clip)
    if not target:
        return ("Which clip should I tighten? Give a file name/path, or make/reframe a clip first and I'll "
                "tidy the latest one. (I cut filler words + dead air from a talking clip.)")
    name = os.path.basename(target)
    da = 0.6 if dead_air else 1e9                    # dead_air off -> threshold so high nothing qualifies
    try:
        r = fr.analyze(target, aggressive=bool(aggressive), dead_air=da)
    except Exception as e:
        return f"Couldn't analyze the audio of **{name}** ({e}). Does it have a speech track?"
    nf, ng, removed = len(r["fillers"]), len(r["gaps"]), r["removed_s"]
    if not r["spans"]:
        tail = " or long pauses" if dead_air else ""
        return (f"Listened to **{name}** — {r['words']} words, no filler words{tail} worth cutting. "
                f"It's already tight.")
    words = sorted({f["word"].lower() for f in r["fillers"]})
    filler_bit = (f"**{nf}** filler{'s' if nf != 1 else ''}" + (f" ({', '.join(words[:6])})" if words else "")) if nf else ""
    gap_bit = f"**{ng}** dead-air pause{'s' if ng != 1 else ''}" if ng else ""
    what = " and ".join(x for x in [filler_bit, gap_bit] if x) or "cuts"
    if preview:
        return (f"Preview for **{name}** ({r['words']} words): I'd remove {what} — about **{removed:.1f}s** "
                f"total. Say 'do it' / 'cut them' to make the tightened clip (your original stays untouched).")
    res = remove_spans.remove(target, r["spans"], name=os.path.splitext(name)[0] + "_tightened",
                              note="filler / dead-air removal")
    if res.get("error"):
        return f"Couldn't build the tightened clip: {res['error']}"
    _artifact(res["output"])
    saved = res["orig_s"] - res["out_s"]
    return (f"Tightened **{name}**: removed {what} — **{res['orig_s']:.1f}s → {res['out_s']:.1f}s** "
            f"(-{saved:.1f}s) across {res['kept_segments']} kept segments. Your original is untouched "
            f"(undo = keep using it). Saved to `{os.path.relpath(res['output'], ROOT)}`.")


def _ingest(archive=None, bin_name="Inbox"):
    """Unzip an archive (.zip/.7z) or a folder of footage and import the videos into a Resolve bin
    (default 'Inbox') - the tutorial's step-0 ingest. If no archive is named, uses the most recent
    .zip/.7z in the Downloads folder (the 'you have a zip in Downloads' flow)."""
    import ingest as ing
    dl = os.path.join(os.path.expanduser("~"), "Downloads")
    p = None
    if archive:
        cand = archive if os.path.isabs(archive) else os.path.join(dl, archive)
        p = cand if os.path.exists(cand) else (archive if os.path.exists(archive) else None)
        if not p and os.path.isdir(dl):
            # FUZZY match: an explicit name was given (often voice-transcribed - "tutorial footage.zip"
            # spoken/typed doesn't exact-match a real "tutorialfootage.7z" on disk) - normalize both
            # sides (strip spaces/underscores/extension) rather than silently falling through to
            # "pick the newest archive", which picked an unrelated same-day zip over the real footage
            # once (2026-09-10, live demo prep) - a real, generalizable failure mode, not a one-off.
            def _norm(s):
                return __import__("re").sub(r"[\s_\-]", "", os.path.splitext(s)[0].lower())
            want = _norm(os.path.basename(archive))
            hits = [f for f in os.listdir(dl) if want and want in _norm(f) and f.lower().endswith((".zip", ".7z"))]
            if hits:
                p = os.path.join(dl, max(hits, key=lambda f: os.path.getmtime(os.path.join(dl, f))))
    if not p:                                        # find the most-likely FOOTAGE archive in Downloads
        arcs = ([os.path.join(dl, f) for f in os.listdir(dl) if f.lower().endswith((".zip", ".7z"))]
                if os.path.isdir(dl) else [])
        # skip obvious SOFTWARE archives (a Resolve/whisper/etc. build isn't footage) so we don't ingest an installer
        software = ("resolve", "whisper", "build", "installer", "setup", "sdk", "driver", "runtime",
                    "win-", "windows", "x64", "arm64", "cuda", "ollama", "python")
        footage = [a for a in arcs if not any(k in os.path.basename(a).lower() for k in software)]
        pool = footage or arcs
        if pool:
            # LARGEST, not newest (real footage archives are big; unrelated Downloads clutter - VPN
            # logs, screenshots, random small zips - tends to be small; a same-day-but-unrelated 8 MB
            # zip beat a real 37 GB footage archive on mtime alone, live, demo day 2026-09-10).
            p = max(pool, key=os.path.getsize)
    if not p:
        return ("I couldn't find an archive to ingest. Tell me the path to a .zip/.7z (or a folder) of "
                "footage, or drop one in your Downloads folder and say 'ingest it'.")
    r = ing.ingest(p, bin_name=bin_name)
    if r.get("error"):
        return f"Ingest failed: {r['error']}"
    found = f" ({r['videos']} video file(s) found)" if r.get("videos") else ""
    return (f"Ingested **{r['imported']}** clip(s) into the **{r['bin']}** bin from "
            f"`{os.path.basename(str(r['source']))}`{found}. They're in the Media Pool — ask me to sort them.")


def _sort_clips(by="duration", source_bin=None):
    """Sort the clips in a Resolve bin into sub-bins by a rule. by='duration' -> Long/Medium/Short
    (>1h / 1min-1h / <1min), read from Resolve metadata (no footage touched). Uses the organize primitive."""
    import organize
    b = (by or "duration").lower().strip()
    if b in ("duration", "length", "time", "long", "short", "runtime"):
        r = organize.sort_by_duration(source_bin=source_bin)
        kind = "length"
    elif any(k in b for k in ("perspective", "person", "view", "camera", "fpp", "tpp", "fps/tps")):
        r = organize.sort_by_content(source_bin=source_bin, split="perspective")
        kind = "content"
    elif b in ("content", "type", "gaming", "fast/slow", "fast", "slow", "motion", "pace", "visual"):
        r = organize.sort_by_content(source_bin=source_bin, split="motion")
        kind = "content"
    else:
        return (f"I can sort by **duration** (Long/Medium/Short) or by **content** (gaming → first/third "
                f"person, or fast/slow). '{by}' isn't wired — try 'sort by length' or 'sort the gaming clips "
                "into first-person and third-person'.")
    if r.get("error"):
        note = ""
        if kind == "content" and r.get("non_gaming"):
            note = f" ({len(r['non_gaming'])} non-gaming clip(s) left in place)"
        return (f"Couldn't sort the bin: {r['error']}{note}. Make sure the bin with your clips is the "
                "open/current one in the Media Pool (or name it).")
    if r.get("errors"):
        return (f"ERROR: Sorting incomplete: {r.get('moved', 0)} clip(s) moved, "
                f"{r.get('copied', 0)} copied. " + "; ".join(map(str, r["errors"])) +
                ". Check the existing bin state before retrying.")
    created = ", ".join(r.get("created") or []) or "existing bins"
    if kind == "length":
        bk = {n: c for n, c in (r.get("buckets") or {}).items() if c}
        parts = ", ".join(f"**{c}** → {n}" for n, c in bk.items()) or "no clips"
        skip = r.get("skipped_no_duration") or []
        tail = f" Skipped {len(skip)} clip(s) with no readable duration." if skip else ""
        return (f"Sorted **{r['moved']}** clip(s) in **{r['source']}** by length: {parts}.{tail} Bins: {created}.")
    # content (motion or perspective split - both report `counts`)
    cnt = {n: c for n, c in (r.get("counts") or {}).items() if c}
    parts = ", ".join(f"**{c}** → {n}" for n, c in cnt.items()) or "no gaming clips"
    ng = r.get("non_gaming_left") or []
    unr = r.get("unresolved") or []
    tails = []
    if ng:
        tails.append("left in place: " + ", ".join(f"{x['clip']} ({x['type']})" for x in ng[:4])
                     + (f" +{len(ng) - 4} more" if len(ng) > 4 else ""))
    if unr:
        tails.append(f"{len(unr)} unreadable")
    tail = (" — " + "; ".join(tails)) if tails else ""
    how = "by camera view" if r.get("split") == "perspective" else "by motion"
    return (f"Sorted **{r['moved']}** gaming clip(s) in **{r['source']}** {how}: {parts}.{tail} Bins: {created}.")


# ---- COACHING TUTORIAL -------------------------------------------------------------------------------
# The tour TEACHES the real commands: the agent coaches each command, the USER types it, the normal tool
# executes, and the tour advances when the tool that satisfies the step fires (via the run_turn hook,
# _tut_advance). No "next", no button (the user runs each step). tools/tutorial.py holds
# the curriculum + persisted position.
def _tut_reset_project():
    """Clear the Tutorial project to empty (the import step rebuilds the Inbox). Returns the bridge summary.

    Runs on EITHER backend (VP_RESOLVE_BACKEND) via resolve_op (ADR-041/043) - this used to hardcode an
    x64-shim subprocess, which crashes outright on a box with no x64 shim installed (MCP-only, like a
    fresh 64 GB box). {} on any failure - same contract as before, callers already treat that as "reset
    didn't happen" rather than raising."""
    sys.path.insert(0, os.path.join(ROOT, "resolve_bridge"))
    import reset_tutorial_resolve as rtr
    r = rtr.reset()
    return {} if r.get("error") else r


def _tut_advance(reply, fired):
    """Run at the END of a turn: if the tour is active and the user's command fired the CURRENT step's
    tool, append the NEXT step's coaching (or the finale) to the reply. The coaching is appended
    VERBATIM (not routed through the model) so it's deterministic. `fired` = tool names run this turn."""
    try:
        import tutorial as tut
        if not tut.active() or not tut.tool_succeeded(reply):
            return reply
        nxt = tut.advance_if_matched(fired)
        if nxt is None:
            return reply
        coach = tut.DONE if nxt.get("done") else tut.render(nxt)
        return (reply.rstrip() + "\n\n———\n" + coach) if (reply or "").strip() else coach
    except Exception:
        return reply


def _tutorial(action="status"):
    """Enter/leave the COACHING tour. action: start | stop | reset | status. The user then drives it by
    typing the real commands the tour coaches; advancement is handled in run_turn (_tut_advance)."""
    import tutorial as tut
    a = (action or "status").lower().strip()
    if a in ("start", "begin", "restart", "start over", "tutorial", "give me a tutorial"):
        _tut_reset_project()                          # clean slate: empty project; the import step rebuilds it
        step = tut.start()
        return tut.WELCOME + "\n\n" + tut.render(step)
    if a in ("stop", "exit", "quit", "end", "leave"):
        tut.stop()
        return "Left the tutorial — pick it back up any time with **'start the tutorial'**. What would you like to do?"
    if a in ("reset", "clean", "cleanup", "restart clean"):
        r = _tut_reset_project()
        tut.reset_state()
        return (f"🔄 Reset — cleared the tour's bins ({', '.join(r.get('deleted_bins') or []) or 'none'}) "
                f"and timelines. Say **'start the tutorial'** to run it from the top.")
    c = tut.current()                                 # status
    if not c.get("active"):
        return "No tutorial running. Say **'start the tutorial'** and I'll coach you the commands, one at a time."
    return "Here's where we are:\n\n" + tut.render(c)


def _bin_paths(recursive=False):
    """Video file paths in the current Resolve Media Pool bin. recursive=True also walks its sub-bins
    ('these bins' = the open folder and everything under it). [] if none/Resolve off.

    Runs on EITHER backend (VP_RESOLVE_BACKEND) via resolve_op (ADR-041/043) - this used to hardcode an
    x64-shim subprocess, which fails outright (uncaught FileNotFoundError -> surfaces as a raw traceback
    the model then paraphrases into a confusing "can't find data/batch_in" reply) on a box with no x64
    shim installed. Found live running the tutorial's chunk step on the 64 GB box."""
    sys.path.insert(0, os.path.join(ROOT, "resolve_bridge"))
    import bin_clips
    return bin_clips.bin_clip_paths(recursive=recursive)


def _batch_cut(folder="data/batch_in", mode="time", value=None, backend="ffmpeg", accurate=False,
               name_with_timecode=False, export=False, per_clip_timelines=False):
    """Cut videos into smaller segments in bulk. mode: 'time' (seconds), 'size' (target MB), 'scene'
    (shot cuts). backend 'ffmpeg' (files) or 'resolve' (adjustable clips in a sub-bin per video).
    accurate=True -> frame-accurate (re-encode). name_with_timecode=True -> files named <clip>_HH-MM-SS.
    export=True (Resolve backend) -> ALSO render each segment out to a file (data/cuts/<video>/).
    `folder` may be a path on disk OR (default) the current Resolve bin."""
    import batch_cut
    import progress
    m = str(mode).lower().strip()
    m = {"seconds": "time", "duration": "time", "minutes": "time", "scenes": "scene", "shot": "scene",
         "shots": "scene", "filesize": "size", "mb": "size", "megabytes": "size",
         "frame": "frames", "framecount": "frames", "fps": "frames"}.get(m, m)
    if m not in ("time", "size", "scene", "frames"):
        m = "time"
    val = float(value) if value is not None else {"time": 60.0, "size": 500.0, "frames": 300.0}.get(m, 60.0)
    min_dur = float(value) if (m == "scene" and value is not None) else 2.0   # scene: value = min seconds
    precise = bool(accurate)
    stamp = bool(name_with_timecode)

    # Resolve the source video paths: a real folder/file on disk, OR (default) the current Resolve bin.
    fld = str(folder or "").strip()
    fpath = fld if os.path.isabs(fld) else os.path.join(ROOT, fld)
    if fld and os.path.exists(fpath) and not str(backend).lower().startswith("resolve"):
        paths = ([fpath] if os.path.isfile(fpath) else
                 [os.path.join(fpath, f) for f in sorted(os.listdir(fpath)) if f.lower().endswith(batch_cut.VIDEO_EXT)])
        src = f"'{fld}'"
    else:
        paths = _bin_paths()                              # a bin phrase / "Sources" / Resolve backend / non-path
        src = "the current Resolve bin"
    if not paths:
        return ("No video clips found to cut. In Resolve, click the bin holding your clips so it's the "
                "OPEN/current bin in the Media Pool (I read the current bin) - or point me at a folder path on disk.")

    if str(backend).lower().startswith("resolve"):
        do_export = bool(export)
        verb = "Cutting + rendering in Resolve" if do_export else "Cutting in Resolve"
        with progress.job(f"{verb} ({m})", total=len(paths),
                          message=f"Planning {m} cuts and placing them as adjustable clips...") as j:
            plan = []
            for k, pth in enumerate(paths):
                j.update(done=k, current=os.path.basename(pth),
                         message=f"Planning cuts: {os.path.basename(pth)} ({k + 1}/{len(paths)})")
                spans = batch_cut.plan_spans(pth, mode=m, value=val, min_scene_s=min_dur)
                plan.append({"name": os.path.splitext(os.path.basename(pth))[0], "spans": [[a, b] for a, b in spans]})
            planfile = os.path.join(ROOT, "data", "index", "cut_plan.json")
            os.makedirs(os.path.dirname(planfile), exist_ok=True)
            json.dump(plan, open(planfile, "w", encoding="utf-8"))
            if do_export:
                j.update(message="Building timelines, then rendering every segment out (GPU - can take a while)...")
            else:
                j.update(message="Building sub-bins + timelines in Resolve...")
            # In-process on whichever backend VP_RESOLVE_BACKEND selects (ADR-041).
            sys.path.insert(0, os.path.join(ROOT, "resolve_bridge"))
            import batch_cut_resolve
            d = batch_cut_resolve.run(plan, export=do_export,
                                      timeout=7200.0 if do_export else 600.0,
                                      per_clip_timelines=bool(per_clip_timelines)) or {}
        if d.get("videos"):
            if d.get("per_clip_timelines"):
                base = (f"Cut {d['videos']} video(s) into {d.get('segments', '?')} segments in Resolve - "
                        f"each segment is its OWN timeline (named <video>_HH-MM-SS) in a sub-bin named "
                        f"after the video, so you can trim each one before rendering.")
            else:
                base = (f"Cut {d['videos']} video(s) into {d.get('segments', '?')} segments in Resolve - each "
                        f"video's cuts are a timeline in a sub-bin named after it. Trim/roll any boundary to adjust.")
            if do_export:
                base += (f" Rendered {d.get('rendered', 0)} segment file(s) out to data/cuts/<video>/, "
                         f"named <clip>_HH-MM-SS.")
            return base
        why = d.get("error") or ("no matching clips in the Media Pool: " + ", ".join(d.get("skipped") or [])
                                 if d.get("skipped") else "")
        return (f"Resolve cut couldn't run (is it open, scripting = Local?)."
                + (f"\n{str(why)[-300:]}" if why else ""))

    # FFmpeg backend (files)
    unit = {"time": f"{int(val)}s", "size": f"~{int(val)}MB", "scene": f"per-scene (min {int(min_dur)}s)",
            "frames": f"{int(val)}-frame"}[m]
    how = "frame-accurate (re-encoding, slower)" if precise else "fast (stream-copy)"
    if m == "frames" and not precise:
        how += " - approximate frame count; use exact-cuts or Resolve for exactly this many frames"
    with progress.job(f"Cutting videos ({m})", total=len(paths),
                      message=f"Cutting {src} into {unit} - {how}...") as j:
        res = batch_cut.batch(paths=paths, mode=m, value=val, min_scene_s=min_dur, precise=precise, stamp=stamp,
                              progress=lambda i, n, name: j.update(total=n, done=i, current=name,
                                                                   message=f"Cutting {name} ({i}/{n}) - {how}"))
    ok = [r for r in res if not r.get("error")]
    errs = [r for r in res if r.get("error")]
    total_seg = sum(r.get("segments", 0) for r in ok)
    naming = "named <clip>_HH-MM-SS by timestamp" if stamp else "named <clip>_001, _002"
    tail = ("Frame-accurate (re-encoded to exact cut points)." if precise else
            "Fast (stream-copy; cuts land on keyframes, +/- a second - say 'frame-accurate' for exact cuts).")
    return (f"Cut {len(ok)} video(s) from {src} into {total_seg} segments ({unit} each, {naming}) -> "
            f"data/cuts/<video>/. " + (f"{len(errs)} failed. " if errs else "") + tail
            + " Add 'in Resolve' for adjustable clips in a sub-bin per video.")


def _extract_by_content(categories=None, length=300, unit="frames", per_video=3, export=True,
                        name_by="timestamp", classify=True):
    """Go through every video in the open bin(s), extract fixed-length clips per CONTENT TYPE
    (gaming fast/slow, podcast, natural fast/slow, movie), build a Resolve bin + linked timeline per
    asset type, and (export=True) render each clip out named <source>_<contenttype>_<stamp>.

    This is a MULTI-MINUTE job (vision classify per video + GPU render), so - like prep - it runs in a
    DETACHED process and reports through the live progress bar; the request returns immediately."""
    import content_extract
    import progress
    if isinstance(categories, str):
        categories = [c.strip() for c in re.split(r"[,;]", categories) if c.strip()]
    if not categories:
        categories = ["fast paced gameplay", "slow paced gameplay", "podcast",
                      "natural content fast movement", "natural content slow pans"]
    unit = "frames" if str(unit).lower().startswith("f") else "seconds"
    name_by = "frames" if str(name_by).lower().startswith("f") else "timestamp"
    labels = ", ".join(content_extract.parse_category(c)["label"] for c in categories)

    paths = _bin_paths(recursive=True)               # the open bin AND everything under it
    if not paths:
        return ("No video clips found. In Resolve, click the bin (or a parent bin) holding your footage "
                "so it's the open/current bin in the Media Pool - I read that bin and its sub-bins.")

    job = {"paths": paths, "categories": categories, "length": int(length), "unit": unit,
           "per_video": int(per_video), "export": bool(export), "name_by": name_by,
           "classify": bool(classify), "x64py": X64PY}
    jobfile = os.path.join(ROOT, "data", "index", "extract_job.json")
    os.makedirs(os.path.dirname(jobfile), exist_ok=True)
    json.dump(job, open(jobfile, "w", encoding="utf-8"))

    progress.seed("Extracting clips by content type", total=len(paths),
                  message=f"Analyzing {len(paths)} video(s) for {labels}...")
    LAST_BACKGROUND.clear()
    LAST_BACKGROUND.update({"type": "prep"})         # reuse the same background-poll signal as prep
    logp = os.path.join(ROOT, "data", "index", "extract.log")
    subprocess.Popen([sys.executable, "-u", os.path.join(ROOT, "tools", "run_extract.py"),
                      "--job", jobfile], cwd=ROOT, stdout=open(logp, "w"), stderr=subprocess.STDOUT)

    tail = ("render each clip out" if export else "build the bins/timelines (no render yet)")
    return (f"Extracting clips by content type in the background - {labels}. I'll walk all {len(paths)} "
            f"video(s), build a bin per asset type (only where footage matches), and {tail}, naming files "
            f"<source>_<contenttype>_<{name_by}>. Watch the progress bar below - it moves through analyze "
            f"-> build -> render, and the final counts appear when it's done.")


def _save_edit_recipe(name=None):
    """Save the last timeline edit as a portable, resolution-INDEPENDENT recipe (spans + intent), so it
    can be applied to full-res footage on another machine. 'Edit small on a laptop -> apply big.'"""
    import edit_recipe
    import time as _t
    try:
        from scene_detect import _probe_fps
    except Exception:
        _probe_fps = lambda p: 29.97
    if not LAST_EDIT.get("spans"):
        return ("Nothing to save yet - first build a timeline (e.g. \"find every clip with the robot and "
                "put it on a timeline\"), then say \"save that as an edit recipe\".")
    e = LAST_EDIT
    rname = name or e.get("name") or "Edit"
    src = e.get("source") or DEFAULT_CLIP
    # merge captured framing intent (reframe ratio/mode + normalized manual nudges) over the timeline's flag
    ratio = LAST_FRAMING.get("ratio") or e.get("ratio")
    reframe = bool(LAST_FRAMING.get("ratio")) or bool(e.get("reframe"))
    mode = LAST_FRAMING.get("mode") or ("smart_track" if e.get("reframe") else "smart_track")
    adj = LAST_FRAMING.get("adjustments", [])
    rec = edit_recipe.build_recipe(rname, e["spans"], source_file=src, fps=_probe_fps(src),
                                   ratio=ratio, reframe=reframe, mode=mode, adjustments=adj,
                                   created=_t.strftime("%Y-%m-%dT%H:%M:%S"))
    path = edit_recipe.save_recipe(rec)
    _artifact(path)
    extra = (f" + {len(adj)} framing nudge(s)" if adj else "")
    return (f"Saved edit recipe \"{rname}\" - {len(rec['clips'])} clips, {edit_recipe.total_duration(rec)}s{extra} "
            f"({os.path.relpath(path, ROOT)}). It's resolution-independent: on a workstation say "
            f"\"apply recipe {rname} to <master reel>\" to conform it to your full-res footage, or "
            f"\"export {rname} as an EDL\" to hand off to any NLE.")


def _apply_edit_recipe(name, target_clip=None, backend="resolve"):
    """Apply a saved recipe to footage. backend='resolve' rebuilds the timeline against the target reel
    (the master, on a workstation); backend='ffmpeg' cuts a quick preview from any file (proxy or master)."""
    import edit_recipe
    import progress
    path = os.path.join(edit_recipe.RECIPE_DIR, edit_recipe._slug(name) + ".json")
    if not os.path.exists(path):
        return f"No edit recipe named \"{name}\". Save one first (\"save that as an edit recipe\")."
    rec = edit_recipe.load_recipe(path)
    n = len(rec.get("clips", []))
    if str(backend).lower() in ("ffmpeg", "preview", "file"):
        media = _resolve_input(target_clip)
        out = os.path.join(ROOT, "data", "conformed", edit_recipe._slug(rec["timeline"]["name"]) + ".mp4")
        with progress.job(f"Applying recipe '{name}' (FFmpeg)", total=n) as j:
            edit_recipe.apply_ffmpeg(rec, media, out,
                                     progress=lambda k, t: j.update(done=k, total=t, message=f"Cutting clip {k}/{t}"))
        _artifact(out)
        return (f"Applied recipe \"{name}\" to {os.path.basename(media)} -> {out} ({n} clips, "
                f"{edit_recipe.total_duration(rec)}s). The SAME recipe conforms to the full-res master.")
    # Resolve conform: rebuild the timeline against the target reel (master; via the reel map if unset)
    target = edit_recipe.resolve_target_reel(rec, target_clip)
    with progress.job(f"Conforming '{name}' in Resolve", total=n,
                      message=f"Rebuilding '{rec['timeline']['name']}' against reel '{target}'..."):
        argv = edit_recipe.resolve_conform_argv(rec, X64PY, target_reel=target)
        r = subprocess.run(argv, capture_output=True, text=True, cwd=ROOT, timeout=300)
    out = r.stdout or ""
    try:
        d = json.loads(out[out.index("{"):out.rindex("}") + 1])
    except (ValueError, json.JSONDecodeError):
        d = {}
    if d.get("clips"):
        return (f"Conformed recipe \"{name}\" onto reel '{target}' -> new Resolve timeline "
                f"'{d['timeline']}' with {d['clips']} clips. Trim/export as usual.")
    return (f"Couldn't conform in Resolve (is it open with reel '{target}' in the media pool?)."
            f"\n{r.stderr[-200:]}")


def _export_edl(name):
    """Export a saved recipe as a CMX3600 EDL - relink to full-res in any NLE (Resolve/Premiere/Avid)."""
    import edit_recipe
    path = os.path.join(edit_recipe.RECIPE_DIR, edit_recipe._slug(name) + ".json")
    if not os.path.exists(path):
        return f"No edit recipe named \"{name}\" to export."
    rec = edit_recipe.load_recipe(path)
    out = os.path.join(edit_recipe.RECIPE_DIR, edit_recipe._slug(name) + ".edl")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(edit_recipe.to_edl(rec))
    _artifact(out)
    return (f"Exported \"{name}\" as an EDL -> {os.path.relpath(out, ROOT)}. Import it into Resolve/Premiere/"
            f"Avid on the workstation and relink to your full-res reel to conform.")


def _export_fcpxml(name, master_path=None):
    """Export a saved recipe as FCPXML - richer than EDL (structured clips), for a finisher in Resolve/Premiere."""
    import edit_recipe
    path = os.path.join(edit_recipe.RECIPE_DIR, edit_recipe._slug(name) + ".json")
    if not os.path.exists(path):
        return f"No edit recipe named \"{name}\" to export."
    rec = edit_recipe.load_recipe(path)
    out = os.path.join(edit_recipe.RECIPE_DIR, edit_recipe._slug(name) + ".fcpxml")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(edit_recipe.to_fcpxml(rec, master_path=master_path))
    _artifact(out)
    return (f"Exported \"{name}\" as FCPXML -> {os.path.relpath(out, ROOT)}. Import into Resolve/Premiere and "
            f"relink to the master (carries the cuts + source in-points; re-apply the reframe on the master).")


def _export_drt(name=None):
    """Export the CURRENT Resolve timeline as a native .drt file — the clean Resolve→Resolve handoff:
    move the .drt (+ master media) to a workstation and open it in Resolve directly (no interchange)."""
    import re as _re
    slug = _re.sub(r"[^\w]+", "_", (name or "resolve_timeline")).strip("_").lower() or "resolve_timeline"
    out = os.path.join(ROOT, "data", "handoff", slug + ".drt")
    r = subprocess.run([X64PY, os.path.join(ROOT, "resolve_bridge", "resolve_highlights.py"),
                        "--export-drt", out], capture_output=True, text=True, cwd=ROOT, timeout=120)
    d = {}
    txt = r.stdout or ""
    try:
        d = json.loads(txt[txt.index("{"):txt.rindex("}") + 1])
    except (ValueError, json.JSONDecodeError):
        pass
    if d.get("ok") and d.get("exists"):
        _artifact(d["output"])
        return (f"Exported the timeline '{d['timeline']}' as a Resolve timeline file → "
                f"{os.path.relpath(d['output'], ROOT)}. Move it (+ the master media) to your workstation and "
                f"open it in Resolve directly — native, no relink dance.")
    return d.get("error") or f"Couldn't export the .drt (is a timeline open in Resolve?).\n{r.stderr[-200:]}"


def _map_reel(proxy, master):
    """Teach the conform which MASTER reel a PROXY reel maps to, when their names differ."""
    import edit_recipe
    edit_recipe.set_reel_map(proxy, master)
    return (f"Mapped proxy reel '{proxy}' -> master '{master}'. Now \"apply recipe X\" conforms onto '{master}' "
            f"even though the edit was made on the proxy.")


def _export_selected_clips():
    """Render EACH selected Media Pool clip as its OWN file, not joined onto one timeline. Real gap
    found live 2026-09-22: "export"/"export it" always rendered the CURRENT TIMELINE only, ignoring a
    multi-clip Media Pool selection entirely (selecting 3 clips and saying 'export' produced 1 file).
    export_timeline() delegates here automatically when 2+ video clips are selected."""
    import progress
    sys.path.insert(0, os.path.join(ROOT, "resolve_bridge"))
    import export_selected as _es
    progress.seed("Exporting selected clips", message="Rendering each selected clip separately...")
    try:
        d = _es.export_selected() or {}
    except Exception as e:
        progress.finalize("error", f"Export failed: {e}")
        return f"Export failed: {e}"
    results = d.get("results") or []
    if not results:
        progress.finalize("error", "no clips exported")
        return ("No video clips are selected in the Media Pool - select one or more clips, or open "
                "a timeline and say \"export it\" to render that instead.")
    done, failed = [], []
    for r in results:
        if r.get("status") == "Complete" and r.get("output") and os.path.exists(r["output"]):
            _artifact(r["output"])
            done.append(os.path.basename(r["output"]))
        else:
            failed.append(f"{r.get('clip')}: {r.get('error') or r.get('status') or 'no output'}")
    if done:
        _reveal_in_explorer(os.path.dirname(results[0]["output"]))
        progress.finalize("done", f"Exported {len(done)}/{len(results)} clip(s).")
        note = f" ({len(failed)} failed: {'; '.join(failed)})" if failed else ""
        return (f"Exported {len(done)} clip(s) separately and opened the folder: "
                f"{', '.join(done)}.{note}")
    progress.finalize("error", "all exports failed")
    return "None of the selected clips exported: " + "; ".join(failed)


def _export_timeline(_attempt=1):
    """Render the current timeline out to a file. If 2+ video clips are SELECTED in the Media Pool,
    delegates to _export_selected_clips() instead - "export" on a multi-clip selection means separate
    files per clip, not whatever happens to be on the current timeline (see that function's docstring).

    Retries ONCE on an inconclusive first result: a fresh Resolve install builds caches on its first
    render and can outrun the subprocess cap, which used to surface as a bare "Export status: None" -
    the worst possible failure in front of an audience, because it says nothing about whether the
    render happened, failed, or is still going (seen live 2026-09-01, ADR-041; the identical call
    succeeded moments later). Timeout is generous on the retry."""
    timeout = 260.0 if _attempt == 1 else 900.0
    sys.path.insert(0, os.path.join(ROOT, "resolve_bridge"))
    import resolve_highlights
    import resolve_op
    import export_selected as _es
    if _attempt == 1:
        try:
            if _es.count_selected_video_clips() > 1:
                return _export_selected_clips()
        except Exception:
            pass   # selection check is best-effort - fall through to the normal current-timeline export
    try:
        with resolve_op.Session() as _s:
            _tl = _s.run("result = project.GetCurrentTimeline().GetName() if project.GetCurrentTimeline() else 'export'", {}, timeout=10)
        _custom = str(_tl or "export").replace(" ", "_")[:60]
    except Exception:
        _custom = "export"
    d = resolve_highlights.render_current_timeline(custom=_custom, timeout_s=timeout) or {}
    if d.get("status") == "still rendering" and _attempt == 1:
        return _export_timeline(_attempt=2)
    if d.get("status") == "still rendering":
        return ("The render is still going after 15 minutes - it may well finish; the job is queued in "
                "Resolve. Check the Deliver page, or try a shorter timeline.")
    if d.get("status") == "Complete":
        _artifact(d.get("output"))
        rel = os.path.relpath(d["output"], ROOT).replace("\\", "/")
        _reveal_in_explorer(os.path.dirname(d["output"]))
        return f"Exported the current timeline to {rel} (mp4) and opened the folder. Your adjustments are baked in."
    if _attempt == 1:                    # inconclusive (no status, or a non-Complete one) -> one retry
        return _export_timeline(_attempt=2)
    why = d.get("status") or d.get("error") or "the render job never reported back"
    tail = str(d.get("error") or "")[-200:]
    return (f"Export didn't complete - {why}. I retried once. "
            f"Check Resolve's Deliver page for a stuck job." + (f" Details: {tail}" if tail else ""))


def _find_loud_moment(n=3, clip=None):
    import audio_events
    import scope
    tgt = scope.resolve_target(explicit=clip)           # loudness = raw audio, no prep needed
    if not tgt["ok"]:
        return tgt["ask"]
    cache = os.path.join(ROOT, "data", "index", tgt["stem"] + "_audio.json")
    if os.path.exists(cache):
        moments = json.load(open(cache, encoding="utf-8")).get("moments", [])[:int(n)]
    else:
        moments = audio_events.loud_moments(tgt["path"], n=int(n))
    if not moments:
        return f"No loud/reaction moments found in {tgt['name']}."
    _remember_found(moments, "t", clip=tgt["name"])
    lines = "\n".join(f"  {m['tc']}  ({m.get('kind', 'loud')}, {m.get('lufs', '?')} LUFS)" for m in moments)
    return f"Loudest moments in {tgt['name']}{_tnote(tgt)} (applause / reveals / emphasis):\n{lines}"


def _find_moment_said(query, n=5, clip=None):   # top-5: a garbled name can land just below #1; give a few
    import transcript_search
    import scope
    tgt = scope.resolve_target(explicit=clip)           # transcript prep is checked by the search itself
    if not tgt["ok"]:
        return tgt["ask"]
    res = transcript_search.search(query, clip=tgt["stem"], n=int(n), allow_whisper=False)  # interactive: no surprise 15-min transcribe
    if res.get("error"):
        return (
            f"To find what's SPOKEN I need a transcript, and I don't have one for {tgt['name']} yet.\n"
            "I see you're likely working in Resolve — but I can't pull its transcription through the "
            "scripting bridge (a limitation of this build: 'Transcribe Audio' lives in the clip panel, "
            "not a track the API can read). Two easy ways:\n"
            "  1. Save Resolve's transcription to a file I can read:\n"
            "     • best (exact timecodes): make Subtitles/Captions from the transcription, then "
            f"File → Export → Subtitle → save as data/transcripts/{tgt['stem']}.srt\n"
            "     • quick (approximate timecodes): copy the transcription text → save as "
            f"data/transcripts/{tgt['stem']}.txt\n"
            "  2. Or just say the word and I'll transcribe it locally with Whisper (~15 min, exact "
            "timecodes) — no Resolve needed.")
    ms = res.get("moments", [])
    _remember_found(ms, "start_s", clip=tgt["name"])
    if not ms:
        return f"Nothing in {tgt['name']}'s transcript matched '{query}'."
    lines = "\n".join(f"  {m['tc']}  “{m['text'][:80]}”" for m in ms)
    return f"Top {len(ms)} spots in {tgt['name']} where they say something like '{query}' (source: {res['source']}):\n{lines}"


def _remember_found(moments, key="t", clip=None):
    global LAST_FOUND_S, LAST_FOUND_LIST, LAST_FOUND_CLIP
    LAST_BIN_FOUND.clear()          # a top-n find replaces any earlier listing
    LAST_CLIP_FOUND.clear()
    secs = [float(m[key]) for m in (moments or []) if m.get(key) is not None]
    if secs:
        LAST_FOUND_S = secs[0]
        LAST_FOUND_LIST = secs
        LAST_FOUND_CLIP = clip


def _add_name_alias(alias, canonical):
    """Teach BOTH search modalities that a name the user says (alias) shows up differently in the
    data (canonical) - auto-transcripts garble proper nouns ("Reachy" -> "Rechi"), and VLM frame
    descriptions often name a landmark/object generically instead of by its proper noun ("an iconic
    orange suspension bridge" instead of "the Golden Gate Bridge"). One alias fixes both
    transcript_search AND visual_index.search (shared registry, data/name_aliases.json) - after
    this, searching the alias is a deterministic exact hit in whichever modality actually has the
    canonical phrase. General + persistent; set new aliases when footage changes."""
    import transcript_search
    al =transcript_search.add_alias(alias, canonical)
    now = al.get(str(alias).lower().strip(), [])
    if len(now) > 1:
        return (f"Got it - \"{alias}\" now matches any of: " + "; ".join(f"\"{c}\"" for c in now) +
                f". Try: find {alias}.")
    return (f"Got it - I'll treat \"{alias}\" as \"{canonical}\" when searching (that's how it shows "
            f"up in the transcript and/or the visual descriptions). Try: find {alias}.")


def _remove_name_alias(alias, canonical=None):
    """Undo add_name_alias - strip a taught name mapping (one canonical if given, else all of the
    alias's). Use when an alias was wrong, no longer applies, or (the reason this exists) something
    bad got taught and needs to come out. Every add/remove is logged to data/name_aliases.log, so
    this is always traceable after the fact."""
    import transcript_search
    ok, removed = transcript_search.remove_alias(alias, canonical)
    if not ok:
        return f"No alias \"{alias}\" is set - nothing to remove."
    return f"Removed - \"{alias}\" no longer maps to \"{removed}\"."


def _find_moment_about(query, n=None, clip=None):
    """Top-n visual search of ONE clip. With NO n (the user gave no number) it is a plain find, which means ALL the
    matches: it lists every vision-confirmed moment (the same search find_all_to_timeline uses, without building a
    timeline). Hermes calls this tool directly - the run_turn intent routers never run there - so the "no number ->
    everything" rule has to live here (found live 2026-10-02: 'find laptops' answered 'Top 3 moments')."""
    if n is None or str(n).strip() == "":
        return _find_all_to_timeline(query, clip=clip, place=False)
    import visual_index
    import scope
    tgt = scope.resolve_target(explicit=clip, need_prepped=True)   # searching by content needs the visual index
    if not tgt["ok"]:
        return tgt["ask"]
    res = visual_index.search(query, video=tgt["path"], n=int(n))
    _remember_found(res.get("moments"), "t", clip=tgt["name"])
    if res.get("error"):
        return (f"I don't have a visual index for {tgt['name']} yet, so I can't search by content. "
                f"Say \"prep this\" (with it selected) and I'll index it.")
    ms = res.get("moments", [])
    if not ms:
        return f"No moment in {tgt['name']} matched '{query}'."
    lines = "\n".join(f"  {m['tc']}  {m['desc'][:90]}" for m in ms)
    return f"Top {len(ms)} moments in {tgt['name']} matching '{query}' (by what's on screen):\n{lines}"


def _save_media_package(name=None, path=None):
    """path: optional destination folder for the package (absolute, or relative to the project root).
    Omit to use the default data/packages/<name>/. By request 2026-09-22: "does export for media and
    export allow us to define where to save" - save_package() already supported a custom out_root,
    this just exposes it at the tool layer."""
    import save_package
    import delivery_state
    rendered, failed = [], []
    project_id = None
    if delivery_state.has_entries():
        sys.path.insert(0, os.path.join(ROOT, 'resolve_bridge'))
        try:
            project_id = delivery_state.current_project()
        except Exception as exc:
            return f'Delivery is waiting for its Resolve project: {exc}. Pending exports are preserved.'
    pending = delivery_state.entries(project_id) if project_id else []
    if pending:
        import progress
        sys.path.insert(0, os.path.join(ROOT, "resolve_bridge"))
        import resolve_highlights
        job = progress.job("Exporting reframed timelines", total=len(pending),
                           message=f"Rendering {len(pending)} reframed timeline(s) before packaging...")
        for i, p in enumerate(pending):
            job.update(done=i, current=p["timeline"],
                      message=f"Rendering '{p['timeline']}' ({i + 1}/{len(pending)})...")
            timeline = p['timeline']
            if p['state'] == 'complete' and p.get('output') and os.path.isfile(p['output']):
                _artifact(p['output'])
                rendered.append(timeline)
                continue
            if p['state'] == 'complete':
                delivery_state.update(project_id, timeline, 'pending')
                p['state'] = 'pending'
            if p['state'] == 'starting':
                failed.append(f'{timeline}: a previous start was interrupted; inspect the Resolve render queue before recovery')
                continue
            if p['state'] == 'pending' and not delivery_state.claim(project_id, timeline):
                failed.append(f'{timeline}: another process is exporting this timeline')
                continue
            def remember_start(job_id):
                delivery_state.update(project_id, timeline, 'rendering', job=job_id)
            try:
                out = resolve_highlights.render_current_timeline(
                    custom=timeline, timeout_s=600, output_dir=p['output_dir'], timeline=timeline,
                    project_id=project_id, job_id=p.get('job'), on_started=remember_start)
            except Exception as e:
                failed.append(f"{p['timeline']}: {e}")
                continue
            if out.get('status') == 'Complete' and out.get("output") and os.path.isfile(out["output"]):
                delivery_state.update(project_id, timeline, 'complete', job=out.get('job'), output=out['output'])
                _artifact(out["output"])
                rendered.append(p["timeline"])
            else:
                failed.append(f"{p['timeline']}: {out.get('error') or out.get('status') or 'no output'}")
                if out.get('status') in ('Failed', 'Cancelled', 'Canceled') or out.get('retry_safe'):
                    delivery_state.update(project_id, timeline, 'pending', error=failed[-1])
                # A running/unknown job stays recorded and is polled on the next request.
        job.done(f"Exported {len(rendered)}/{len(pending)} reframed timeline(s).")
    if not SESSION_ARTIFACTS:
        if failed:
            return 'No media was packaged. Pending exports are preserved: ' + '; '.join(failed)
        return ("No media to package yet - make some clips first (reframe, find key moments, "
                "or a highlights reel), then ask to save the package.")
    pkg_dir, man = save_package.save_package(list(SESSION_ARTIFACTS), name=name, out_root=path)
    if project_id and not man['missing']:
        delivery_state.delivered(project_id, rendered)
    _artifact(os.path.join(pkg_dir, "index.html"))
    rel = save_package.display_path(pkg_dir)
    note = f" ({len(failed)} reframed timeline(s) failed to export: {'; '.join(failed)})" if failed else ""
    _reveal_in_explorer(pkg_dir)
    return (f"Saved media package '{man['package']}' - {man['count']} clips ({man['total_size']}) "
            f"-> {rel}/  (browse {rel}/index.html) and opened it in Explorer. "
            f"Everything rendered locally on the Spark.{note}")


def _get_setting(setting=None):
    """Read one or all global settings (ADR-055) - the SAME registry (tools/model_config.SETTINGS) the
    tool layer uses, so Hermes reads the effective configuration without separate settings wiring.
    Argument is named `setting`, NOT `name` (ADR-058) - `name` collides with Mistral's raw tool-call
    template, where the function's own name is literally the token `name` (`{{ .Function.Name }}[ARGS]
    {{ .Function.Arguments }}`); an argument ALSO called `name` made devstral emit an empty completion
    on every single-setting query, reproduced 5/5 and root-caused by isolation testing - fixed by
    renaming the property, not by prompting harder."""
    if not setting:
        rows = model_config.list_settings()
        lines = [f"- **{k}** = {v['value']}  ({v['desc']})" for k, v in rows.items()]
        return "Current settings:\n" + "\n".join(lines)
    val, err = model_config.get_setting(str(setting).strip())
    if err:
        return err
    return f"**{setting}** = {val}"


_PREP_QUALITY_PRESETS = {
    "fast":     {"prep_frame_interval_s": 8.0,  "prep_max_frames": 75,
                 "desc": "1 frame every 8s — quick prep, coarser visual search. Good for long clips where you mostly search by speech."},
    "medium":   {"prep_frame_interval_s": 2.0,  "prep_max_frames": 300,
                 "desc": "1 frame every 2s — balanced speed and coverage (default)."},
    "accurate": {"prep_frame_interval_s": 1.0,  "prep_max_frames": 600,
                 "desc": "1 frame every second — densest coverage, slowest prep. Best for short clips or precision visual search."},
}


def _set_prep_quality(quality=None):
    """Set the visual analysis frame density for future prep runs using a named preset."""
    if not quality:
        lines = ["Current prep quality presets:"]
        cur_i = model_config.prep_frame_interval_s()
        cur_m = model_config.prep_max_frames()
        for name, p in _PREP_QUALITY_PRESETS.items():
            active = " ← current" if (p["prep_frame_interval_s"] == cur_i and p["prep_max_frames"] == cur_m) else ""
            lines.append(f"  **{name}**: {p['desc']}{active}")
        lines.append(f"\nCustom: interval={cur_i}s, max_frames={cur_m} (set via set_setting)")
        lines.append("Say 'set prep quality to fast/medium/accurate' to switch.")
        return "\n".join(lines)
    key = quality.strip().lower()
    # fuzzy: "slow" → "accurate", "high" → "accurate", "low" → "fast", "default" → "medium"
    aliases = {"slow": "accurate", "high accuracy": "accurate", "high": "accurate",
               "low": "fast", "quick": "fast", "default": "medium", "normal": "medium", "balanced": "medium"}
    key = aliases.get(key, key)
    if key not in _PREP_QUALITY_PRESETS:
        names = " / ".join(_PREP_QUALITY_PRESETS)
        return f"Unknown preset '{quality}'. Choose: {names}."
    p = _PREP_QUALITY_PRESETS[key]
    model_config.set_setting("prep_frame_interval_s", p["prep_frame_interval_s"])
    model_config.set_setting("prep_max_frames", p["prep_max_frames"])
    return (f"Prep quality set to **{key}** — {p['desc']} "
            f"Takes effect on the next prep run (already-prepped clips are unaffected).")


def _set_setting(setting, value):
    """Set any global setting by name (ADR-055) - orchestrator/vision model, LLM context window, VLM
    frame-resolution cap, prep frame-sampling density, and whatever future scalar knob joins the
    tools/model_config.SETTINGS registry. Persists to data/model_config.json, same file the web panel
    writes, effective on the NEXT call - no restart. ONE tool for every setting (not one tool per
    setting) so the tool count doesn't grow as settings are added - ADR-049 measured tool-count as a
    real latency/accuracy cost on local models. Argument named `setting`, not `name` - see ADR-058."""
    new, err = model_config.set_setting(str(setting).strip(), value)
    if err:
        return err
    return f"**{setting}** is now **{new}**."


# UNBUNDLED 2026-09-21 (by request): the 14 raw ResolveMCP.exe tools (run_script, list_luts,
# generate_lut, get_scripting_api, ...) used to be re-exposed here as resolve_* passthrough tools,
# duplicating a curated 12-of-14 subset through OUR OWN server. Removed - Hermes already supports
# registering ResolveMCP.exe as its OWN separate MCP server directly (proven, ADR-061/ADR-064-era
# work: `hermes mcp add resolve --command "<ResolveMCP.exe path>" --args "--stdio"`, 14/14 tools,
# no wrapper layer needed), which is strictly better for any harness that supports it: no curation
# gap, no extra code path to maintain, and Hermes's own "resolve" server shows up/fails on its own
# in `hermes mcp list` if ResolveMCP.exe isn't present - clearer than a buried per-call error
# message. The thin client (agent_core.TOOLS is its only tool list, it can't register a second MCP
# server) loses raw Resolve-scripting passthrough as a result - accepted tradeoff, its 47 compound
# tools are the real job; raw scripting access was an edge-case escape hatch, not core functionality.
# See docs/reviewer-installation.md#resolve-mcp-setup for the registration step; the 14 real schemas are visible there via
# `hermes mcp list` once registered, not hand-duplicated here.

DISPATCH = {"reframe_video": _reframe_video, "find_key_moments": _find_key_moments,
            "make_vertical_highlights": _make_vertical_highlights,
            "make_resolve_highlights": _make_resolve_highlights,
            "review_content": _review_content,
            "find_moment_about": _find_moment_about,
            "find_moment_said": _find_moment_said,
            "find_loud_moment": _find_loud_moment,
            "adjust_framing": _adjust_framing,
            "reframe_all_ratios": _reframe_all_ratios,
            "reframe_all_ratios_fast": _reframe_all_ratios_fast,
            "find_all_to_timeline": _find_all_to_timeline,
            "find_all_across_bin": _find_all_across_bin,
            "push_prep_colors": _push_prep_colors,
            "run_ai_clip_analysis": _run_ai_clip_analysis,
            "analyze_slate_and_rename": _analyze_slate_and_rename,
            "setup_workspace": _setup_workspace,
            "set_prep_quality": _set_prep_quality,
            "push_descriptions_to_resolve": _push_descriptions_to_resolve,
            "open_project": _open_project,
            "close_project": _close_project,
            "export_project_archive": _export_project_archive,
            "where_is_it": _where_is_it,
            "open_output_folder": _open_output_folder,
            "show_prep_status_window": _show_prep_status_window,
            "open_clip_library": _open_clip_library,
            "add_title_endcard": _add_title_endcard,
            "remove_fillers": _remove_fillers,
            "ingest": _ingest,
            "sort_clips": _sort_clips,
            "tutorial": _tutorial,
            "save_edit_recipe": _save_edit_recipe,
            "apply_edit_recipe": _apply_edit_recipe,
            "export_edl": _export_edl,
            "export_fcpxml": _export_fcpxml,
            "export_drt": _export_drt,
            "map_reel": _map_reel,
            "make_reel_from_found": _make_reel_from_found,
            "export_timeline": _export_timeline,
            "prep_media": _prep_media,
            "batch_cut": _batch_cut,
            "extract_by_content": _extract_by_content,
            "prep_status": _prep_status,
            "pause_prep": _pause_prep,
            "resume_prep": _resume_prep,
            "show_resolve": _show_resolve,
            "take_me_to_reframe": _take_me_to_reframe,
            "add_name_alias": _add_name_alias,
            "remove_name_alias": _remove_name_alias,
            "help": _help,
            "save_media_package": _save_media_package,
            "get_setting": _get_setting,
            "set_setting": _set_setting}

# Built from the registry, not hand-maintained - a new tools/model_config.SETTINGS entry shows up in
# the tool description automatically, no edit needed here (ADR-055).
_SETTINGS_LIST = ", ".join(f"'{k}' ({v['desc']})" for k, v in model_config.SETTINGS.items())

TOOLS = [
    {"type": "function", "function": {"name": "reframe_video",
     "description": "CENTER crop a video to an aspect ratio (9x16, 1x1, 16x9, 4x5, 2x1, 21x9) with FFmpeg. "
                    "This does NOT track the subject - it's a fixed centered crop. Use ONLY when the user "
                    "explicitly wants a plain/centered crop with NO tracking. For ANY 'subject tracking'/"
                    "'tracked'/'keep them in frame' request, use reframe_all_ratios instead. native=true = "
                    "native-resolution crop, no upscaling. start_s/duration_s limit to a segment.",
     "parameters": {"type": "object", "properties": {"input_path": {"type": "string",
         "description": "optional clip path/name if not the main one - if the user names a clip pass it, "
         "otherwise OMIT this and the tool resolves the selected clip or open Resolve bin itself, same as "
         "every other tool's clip/input_path argument (SCOPE RULE) - do not call resolve_status first to "
         "figure this out"},
         "ratio": {"type": "string"}, "native": {"type": "boolean"},
         "start_s": {"type": "number"}, "duration_s": {"type": "number"}}, "required": ["ratio"]}}},
    {"type": "function", "function": {"name": "find_key_moments",
     "description": "Find the top N key moments by audio energy + scene cuts, when NO specific content is "
                    "described - generic 'find the key moments' / 'top 3 moments'. IF the user describes "
                    "WHAT the moment should contain (a render, object, robot, car, person, on-screen text, "
                    "'beautiful visuals'), use find_moment_about instead - even if they say 'key moments'. "
                    "If a clip is named or already selected/open in Resolve, call this directly - do NOT "
                    "call resolve_status first to check, that is not a precondition for this tool.",
     "parameters": {"type": "object", "properties": {"input_path": {"type": "string",
         "description": "optional clip path/name if not the main one - if the user names a clip pass it, "
         "otherwise OMIT this and the tool resolves the selected clip or open Resolve bin itself"},
         "n": {"type": "integer"}}}}},
    {"type": "function", "function": {"name": "make_vertical_highlights",
     "description": "Find key moments and export each as a reframed vertical clip (FFmpeg, local). If a clip "
                    "is named or already selected/open in Resolve, call this directly - do NOT call "
                    "resolve_status first to check, that is not a precondition for this tool.",
     "parameters": {"type": "object", "properties": {"input_path": {"type": "string",
         "description": "optional clip path/name if not the main one - if the user names a clip pass it, "
         "otherwise OMIT this and the tool resolves the selected clip or open Resolve bin itself"},
         "n": {"type": "integer", "description": "Number of highlights to find and export; default 3."},
         "ratio": {"type": "string", "description": "Output aspect ratio; default 9x16. Accepts 9x16, 1x1, 16x9, 4x5, 2x1, 21x9 (or colon spelling)."}}}}},
    {"type": "function", "function": {"name": "make_resolve_highlights",
     "description": "Find the best moments in a clip and lay them on a NEW EDITABLE Resolve timeline as separate "
                    "clips the user can trim/reorder. Use ONLY when the user explicitly asks for a Resolve timeline "
                    "or reel: 'make a highlights timeline', 'build a reel in Resolve', 'cut the highlights into a "
                    "timeline', 'lay the highlights on a timeline'. DO NOT use for 'pull the best moments', 'top "
                    "moments', 'best clips', 'key moments', 'show me the highlights' — those are find_key_moments. "
                    "Default 3 highlights at NATIVE framing - no cropping/render unless asked.",
     "parameters": {"type": "object", "properties": {
         "n": {"type": "integer", "description": "How many highlights. Default 3. Pass the number the user asks for "
                                                 "('give me 5 highlights' -> 5, 'just two' -> 2)."},
         "ratio": {"type": "string", "description": "ONLY set this if the user explicitly asks for an aspect ratio "
                                                    "(e.g. '9:16', 'vertical', 'square'). Omit otherwise - highlights "
                                                    "keep their native framing, and cropping is a separate step."},
         "render": {"type": "boolean", "description": "ONLY true if the user asks to render/export/bake it out to a "
                                                      "file. Omit to leave an editable timeline."},
         "clip": {"type": "string", "description": "clip name if the user names one; omit to use the selected/open clip"}}}}},
    {"type": "function", "function": {"name": "review_content",
     "description": "Agent loop: process every clip in a folder, validate, and FLAG clips needing human "
                    "review (blurry, badly framed, off-topic, low quality). Use for 'loop through / batch / "
                    "review / flag content', 'flag anything blurry or badly framed', 'check these clips for "
                    "quality issues', 'go through this footage and flag problems'. If the user does NOT name a "
                    "folder, use the CURRENTLY OPEN bin/Media Pool in Resolve (omit `folder`) - do NOT ask "
                    "which folder unless nothing is open/selected at all.",
     "parameters": {"type": "object", "properties": {
         "folder": {"type": "string", "description": "folder path to review; omit to use the open Resolve bin"},
         "ratio": {"type": "string", "description": "optional aspect-ratio filter; omit unless the user names one"}}}}},
    {"type": "function", "function": {"name": "adjust_framing",
     "description": "Nudge the framing of the CURRENT clip in the DaVinci Resolve timeline (under the "
                    "playhead) - for the artist to adjust after an auto-reframe. Use for 'reframe "
                    "tighter', 'zoom out a bit', 'pan left', 'recenter'. Non-destructive; adjustable again.",
     "parameters": {"type": "object", "properties": {
         "direction": {"type": "string", "description": "tighter | wider | left | right | up | down | recenter"},
         "amount": {"type": "number", "description": "strength, default 1"}}, "required": ["direction"]}}},
    {"type": "function", "function": {"name": "reframe_all_ratios",
     "description": "THE subject-tracking reframe tool (DaVinci Resolve SmartReframe - Neural Engine keeps "
                    "the subject in frame). Use for ANY request with 'crop this', 'make this square', "
                    "'track the person', 'subject tracking', 'keep them in frame', whether one ratio or all. "
                    "CALL IT IMMEDIATELY - do NOT ask the user which clip or look up clip names first. "
                    "SOURCE: omit all source args when the user says 'this' / 'the current' / points at "
                    "the open timeline - the tool automatically uses whatever timeline is open in Resolve. "
                    "Only pass `timeline_name` when the user explicitly names a different timeline "
                    "('reframe the H100 timeline'); only pass `clip` when user names a specific media-pool clip. "
                    "SOCIAL MODE: set `social=true` when the user says 'for my socials / for social media / "
                    "crop for Instagram TikTok YouTube LinkedIn'. Creates platform-named timelines "
                    "(TikTok_Reels_Vertical, Instagram_Square, YouTube_Twitter_Horizontal, etc.) and renders "
                    "to data/publish_for_media/. "
                    "`ratio` = a single ratio like '1:1' or '9:16' (omit = all 5); ignored when social=true. "
                    "It never falls back silently - if it cannot resolve the source, it reports why. "
                    "This reframes EVERY clip on the source timeline individually (one SmartReframe pass "
                    "per clip) - if the user says 'fast'/'quick'/'quickly' reframe, use "
                    "reframe_all_ratios_fast instead (one pass for the whole timeline, much faster).",
     "parameters": {"type": "object", "properties": {
         "timeline_name": {"type": "string", "description": "name of an existing Resolve timeline to reframe (iterates all its clips). Pass 'current' to use whatever timeline is open right now in Resolve. Pass the explicit name when the user names it ('the Jensen timeline', 'reframe H100'). Use when the user says 'take that timeline', 'reframe the current timeline', 'reframe this for social' after a find-all step."},
         "clip": {"type": "string", "description": "clip name to reframe, or 'selected' for highlighted/open-bin clip. Omit when using timeline_name or the last found moment."},
         "social": {"type": "boolean", "description": "true = social delivery mode: platform-named timelines, rendered to data/publish_for_media/"},
         "ratio": {"type": "string", "description": "a single ratio e.g. '9:16'; omit for all 5; ignored when social=true"},
         "start_s": {"type": "number", "description": "seconds into the clip; omit when using timeline_name or the whole clip"},
         "duration_s": {"type": "number"}}}}},
    {"type": "function", "function": {"name": "reframe_all_ratios_fast",
     "description": "FAST/DEMO PATH for subject-tracking reframe. Use ONLY when the user explicitly says "
                    "'fast'/'quick'/'quickly' reframe (e.g. 'fast reframe this to all ratios', 'quick "
                    "crop for socials'). Instead of reframe_all_ratios' one-SmartReframe-per-clip, this "
                    "NESTS the whole source timeline into each target-ratio timeline as ONE item and runs "
                    "SmartReframe ONCE per ratio - much faster on a multi-clip timeline, at the cost of "
                    "tracking the whole nest as one composite instead of re-centering per shot. Always "
                    "needs a source TIMELINE (never a bare clip name) - that IS the mechanism. Same "
                    "ratio/social semantics as reframe_all_ratios.",
     "parameters": {"type": "object", "properties": {
         "timeline_name": {"type": "string", "description": "name of the existing Resolve timeline to nest and reframe. Pass 'current' (or omit) to use whatever timeline is open right now in Resolve."},
         "social": {"type": "boolean", "description": "true = social delivery mode: platform-named timelines, rendered to data/publish_for_media/"},
         "ratio": {"type": "string", "description": "a single ratio e.g. '9:16'; omit for all 5; ignored when social=true"},
         "duration_s": {"type": "number"}}}}},
    {"type": "function", "function": {"name": "make_reel_from_found",
     "description": "Put the FOUND moments onto a DaVinci Resolve timeline as SEPARATE, adjustable clips - "
                    "editable, NOT flattened into one video. Use for 'make a reel of these', 'put these "
                    "moments on a timeline', 'chain them so I can adjust'. By DEFAULT the clips are placed at "
                    "their NATIVE framing (no crop) so the artist decides. After they trim, use export_timeline.",
     "parameters": {"type": "object", "properties": {
         "ratio": {"type": "string", "description": "e.g. 9:16, 16:9, 1:1 - only matters if reframe=true"},
         "reframe": {"type": "boolean", "description": "ONLY set true if the user explicitly asks to crop/"
                     "reframe/track to an aspect ratio in THIS request (e.g. 'put them on a timeline in 9:16', "
                     "'...and track them vertical'). If they just say 'put them on a timeline / as separate "
                     "clips I can adjust', leave false so nothing is cropped."},
         "timeline_name": {"type": "string", "description": "name for the new timeline if the user gave one "
                     "(e.g. 'a timeline called GPUs' -> 'GPUs'). Omit to use the default name."}}}}},
    {"type": "function", "function": {"name": "export_timeline",
     "description": "Export/render the current Resolve timeline to an mp4 - the 'export it now' step after "
                    "the artist has adjusted the clips. Use for 'export it', 'render the timeline', 'save "
                    "it as a video', 'now make it an mp4'.",
     "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "show_resolve",
     "description": "Bring DaVinci Resolve to the FRONT and/or switch it to the right PAGE. Use for 'show me "
                    "Resolve', 'bring Resolve up', 'where's Resolve', 'focus Resolve'. ALSO - and this is the "
                    "important one - use it for NAVIGATION-BY-INTENT: **'I need to color grade something', 'I "
                    "need to edit something', 'I need to export something', 'I want to grade/edit/render this', "
                    "'take me to the color/edit/deliver page', 'I need to do some VFX', 'let me mix the audio'**. "
                    "These are requests to OPEN THAT PAGE - pass the user's phrase as `page` and open it. Do NOT "
                    "explain HOW to color grade / edit / export; just switch Resolve to the page so they can do "
                    "it. Map: grade/color/'the colors' -> color; edit/trim/timeline -> edit; export/render/deliver/"
                    "output/publish -> deliver; composite/VFX/effects/'green screen'/key -> fusion; audio/sound/mix "
                    "-> fairlight; import/ingest -> media. Just pass the phrase as page - the tool normalizes it.",
     "parameters": {"type": "object", "properties": {
         "page": {"type": "string", "description": "optional Resolve page to open: media|cut|edit|fusion|color|fairlight|deliver (synonyms ok: grade->color, render/export->deliver, audio->fairlight)"}}}}},
    {"type": "function", "function": {"name": "take_me_to_reframe",
     "description": "Bring Resolve to the front and switch to the Edit page where the Inspector's SMART "
                    "REFRAME controls are, then tell the user exactly where to click to fix a reframe the "
                    "auto-tracker missed. Use for 'take me to the reframe tool', 'where's smart reframe', "
                    "'open the reframe tool', 'help me reframe this manually', 'the tracker missed - let me fix it'.",
     "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "prep_status",
     "description": "Show LIVE prep state — how many clips are transcribed, prepped (no transcript), or not "
                    "prepped yet, plus ETA while prep is running. ALWAYS call this tool to get current status "
                    "— NEVER recall from context or memory, status changes every few seconds. Use for 'show "
                    "the prep status', 'how prepped is this bin', 'how many are transcribed / need prep', "
                    "'show me a chart/ring of the prep', 'how long is it taking', 'how much longer', "
                    "'how is prep going', 'is prep done', 'is it still running', 'what step is it on'. "
                    "CALL THIS TOOL every time — the answer from 5 minutes ago is stale.",
     "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "pause_prep",
     "description": "PAUSE the running background prep so the chat/GPU frees up and I answer instantly again "
                    "(prep + chat share the one GPU, so mid-prep replies feel laggy). It pauses AFTER the current "
                    "clip finishes and picks up exactly where it left off on resume. Use for 'pause prep', 'pause "
                    "the indexing', 'stop prepping for a sec', 'you're slow - pause prep so we can work', 'hold "
                    "prep'. Always relay my exact reply (whether or not a prep was actually running).",
     "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "resume_prep",
     "description": "RESUME a paused background prep - it continues indexing from where it stopped. Use for "
                    "'resume prep', 'continue prepping', 'unpause prep', 'keep indexing', 'start prep back up'. "
                    "Always relay my exact reply.",
     "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "prep_media",
     "description": "PREP videos so later searches are instant + accurate - builds the visual, audio, and "
                    "(optionally) transcript indexes once, in the background. Use for 'prep these videos', "
                    "'prep this folder', 'get these ready', 'index these', 'prep this footage', 'make these "
                    "searchable'. If the user does NOT name a folder or say 'these files', default to "
                    "source='resolve_bin' (the open/selected Resolve bin) - do NOT ask which footage unless "
                    "NOTHING is open or selected in Resolve at all. source='resolve_bin' for the SELECTED "
                    "clips in Resolve (else the open bin), or a folder path like 'data/batch_in'. "
                    "Set transcripts=false when the user says 'no transcripts' / 'without transcripts' / the "
                    "footage has no speech (skips Whisper - much faster). Frame sampling auto-scales to clip "
                    "length. IMPORTANT: for a big bin (>12 clips) prep asks you to confirm and does NOT start "
                    "until you do - when the user says 'prep ALL / every clip / the whole bin', set force=true "
                    "so it starts immediately. ALWAYS relay the tool's exact reply - if it says it did NOT "
                    "start, tell the user that; never claim prep started when it didn't.",
     "parameters": {"type": "object", "properties": {
         "source": {"type": "string", "description": "'resolve_bin' or a folder path"},
         "transcripts": {"type": "boolean", "description": "false to skip the Whisper transcript step (faster; for footage with no meaningful speech)"},
         "force": {"type": "boolean", "description": "true when the user clearly wants ALL clips in a big bin prepped (skips the many-clips confirm)"}}}}},
    {"type": "function", "function": {"name": "help",
     "description": "Explain what you can do and show example commands. Use WHENEVER the user asks for "
                    "help, 'what can you do', 'how do I ...', 'can you ...', or seems unsure. Pass a topic "
                    "to focus (e.g. 'reframe', 'resolve', 'transcript'); omit it for the full list.",
     "parameters": {"type": "object", "properties": {
         "topic": {"type": "string", "description": "optional focus, e.g. 'reframe' or 'find'"}}}}},
    {"type": "function", "function": {"name": "find_moment_said",
     "description": "Find moments by what is SPOKEN - the words in the audio. Use for 'find where they "
                    "say / mention / talk about X'. A name alone does not imply spoken search: "
                    "use find_moment_about for objects, people or landmarks the user wants to SEE. "
                    "Searches the clip's transcript. Returns timecodes + the quote.",
     "parameters": {"type": "object", "properties": {
         "query": {"type": "string"}, "n": {"type": "integer"},
         "clip": {"type": "string", "description": "clip name/path if the user names one; otherwise omit to use the selected/open clip"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "find_all_to_timeline",
     "description": "Find EVERY segment matching a thing across the whole clip and put them, trimmed to "
                    "when it's visible, BACK-TO-BACK on a new editable Resolve timeline. Use for 'find "
                    "every/all clips with X and put them on a timeline', 'make a supercut of X', 'find all "
                    "the robot moments'. THE DEFAULT for any 'find X' / 'find all the clips/moments/segments with "
                    "X' - an editor's 'clips' means moments INSIDE the one video they have selected, and a find "
                    "with no number means ALL the matches in it (never just a few). Only switch to "
                    "find_all_across_bin when the user explicitly says bin / library / 'these videos' / "
                    "'all my footage' / 'across the videos'. Use a number only if the user gives one "
                    "('find 3 moments with X' -> find_moment_about). Pass place=false when the user only wants "
                    "to SEE the matches and did not ask for a timeline: it lists them, and 'put them on a "
                    "timeline' places those afterwards. Say 'every/all' -> broad (all of them); a "
                    "specific name -> just that. If the user names the timeline ('make a new timeline called "
                    "X'), pass it as timeline_name. This is ONE step - do NOT also call find/make_reel "
                    "separately. Searches the clip the user NAMES (pass `clip`), else the clip selected/open "
                    "in Resolve; if none is resolvable or it isn't prepped, it tells the user - it never "
                    "guesses a default clip.",
     "parameters": {"type": "object", "properties": {
         "query": {"type": "string", "description": "the thing to find, e.g. 'robots' or 'the reachy robot'"},
         "timeline_name": {"type": "string", "description": "name for the new timeline if the user gave one"},
         "clip": {"type": "string", "description": "clip name to search IF the user names one (e.g. 'CESvideoplayback'); omit to use the selected/open clip"},
         "ratio": {"type": "string", "description": "only if the user asks to crop; else omit"},
         "reframe": {"type": "boolean", "description": "true ONLY if the user asks to crop/reframe in this request"},
         "place": {"type": "boolean", "description": "FALSE when the user only wants to see the matches and did "
                   "not ask for a timeline (plain 'find X'): lists them instead of building a timeline. Default true."}},
         "required": ["query"]}}},
    {"type": "function", "function": {"name": "find_all_across_bin",
     "description": "Search for a thing across the PREPPED videos in the open bin (a whole LIBRARY) and put "
                    "all the matches on ONE new timeline. ONLY when the user EXPLICITLY refers to many videos: "
                    "'across these videos', 'go through these videos and find every X', 'search the whole "
                    "bin / library for X', 'look through my PREPPED footage for X', 'search whatever's READY / "
                    "already prepped', 'all my footage'. NOT for 'find all the clips with X' when a clip is "
                    "selected and no bin/library/videos is mentioned - that is find_all_to_timeline (ONE long "
                    "video vs MANY videos are two different jobs). It naturally "
                    "searches only prepped clips (skipping + reporting the rest), so it's the right tool to "
                    "work with ready footage WHILE the rest is still prepping.",
     "parameters": {"type": "object", "properties": {
         "query": {"type": "string", "description": "the thing to find across the videos, e.g. 'robots'"},
         "timeline_name": {"type": "string", "description": "name for the new timeline if the user gave one"},
         "quick": {"type": "boolean", "description": "TRUE for a fast/rough pass - set it when the user says "
                   "'quick', 'fast', 'rough', 'instant', 'just which clips have X', or 'I don't need exact "
                   "timing'. Skips the precise VLM confirm (approximate in/out, near-instant). Default false = precise."},
         "fresh": {"type": "boolean", "description": "TRUE when the user wants a FRESH search - says 'fresh', "
                   "'from scratch', 'don't use cached results', 'no cache', 'clear the cache', 're-run it "
                   "properly', or is timing/benchmarking. Ignores the result cache and re-searches every clip. "
                   "THIS is how to clear/bypass the cache - never delete files to do it. Default false = reuse "
                   "cached per-clip results (instant repeats)."},
         "place": {"type": "boolean", "description": "FALSE when the user only wants to see the matches and did "
                   "not ask for a timeline (plain 'find X'): lists them instead of building a timeline. Default "
                   "true = build the timeline."}},
         "required": ["query"]}}},
    {"type": "function", "function": {"name": "add_title_endcard",
     "description": "Put an NVIDIA-branded TITLE card (and/or an END card) on a clip - a consistent, reusable "
                    "open/close without hand-building it. Use for 'add a title card', 'put a title on this / on "
                    "the reframe', 'add an end card / outro / call-to-action', 'brand this clip', 'add an intro'. "
                    "Cards the clip you name (path/filename), or the MOST RECENT produced clip if none. Matches "
                    "the clip's shape (vertical/landscape) and keeps its audio.",
     "parameters": {"type": "object", "properties": {
         "clip": {"type": "string", "description": "clip file name/path to card; omit to use the most recent produced clip"},
         "title": {"type": "string", "description": "the big title line for the opening card (omit if only an end card)"},
         "subtitle": {"type": "string", "description": "optional smaller line under the title"},
         "eyebrow": {"type": "string", "description": "optional small uppercase label above the title (default 'Video Producer')"},
         "endcard": {"type": "string", "description": "the big line for a closing/outro card (omit if only a title)"},
         "end_sub": {"type": "string", "description": "optional smaller line under the end card"}}}}},
    {"type": "function", "function": {"name": "remove_fillers",
     "description": "Tighten a TALKING clip by cutting filler words ('um / uh / er / ah / hmm') and long "
                    "dead-air pauses, then rejoining what's left (ripple edit). Use for 'cut the ums', "
                    "'remove filler words', 'remove the ums and uhs', 'tighten this / tighten the audio', "
                    "'cut the dead air / long pauses / silences', 'clean up my narration', 'make it snappier'. "
                    "Works on the clip you name, or the MOST RECENT produced clip. The original is never "
                    "changed (undo = keep the original). For 'show me what you'd cut' set preview=true first.",
     "parameters": {"type": "object", "properties": {
         "clip": {"type": "string", "description": "clip file name/path to tighten; omit to use the most recent produced clip"},
         "dead_air": {"type": "boolean", "description": "also cut long silent pauses (default true); set false to remove ONLY filler words and keep the pauses ('just the ums, leave the pauses')"},
         "aggressive": {"type": "boolean", "description": "also cut risky discourse-marker fillers (like/so/actually/'you know'/'i mean') that can be real words - only when the user asks to 'also cut likes / you-knows' or 'be aggressive'. Default false = safe disfluencies only."},
         "preview": {"type": "boolean", "description": "true = report what WOULD be cut (counts + seconds) WITHOUT making the file, for 'show me what you'd cut / preview first'. Default false = do the cut."}}}}},
    {"type": "function", "function": {"name": "tutorial",
     "description": "Enter/leave the guided TUTORIAL - a hands-on tour that TEACHES the user the real commands "
                    "(ingest → organize → chop → find → reframe/track → export). It COACHES one command at a "
                    "time; the USER types that command and the normal tool runs it, then the tour advances on "
                    "its own. Call this ONLY to start/stop/reset/status - NOT to run the steps (the user runs "
                    "those by typing the real commands). action='start' for 'give me a tutorial', 'show me what "
                    "you can do', 'walk me through it', 'start/begin the tutorial'. action='stop' for 'stop/exit "
                    "the tutorial'. action='reset' for 'reset/restart the tutorial' (clears the tour's bins). "
                    "action='status' for 'where are we in the tutorial'. Do NOT call this for 'next'/'continue' - "
                    "there is no 'next'. Relay the reply verbatim (it's the coaching script).",
     "parameters": {"type": "object", "properties": {
         "action": {"type": "string", "description": "start | stop | reset | status"}}}}},
    {"type": "function", "function": {"name": "ingest",
     "description": "Unzip an archive (.zip/.7z) or a folder of footage and import the videos into a Media "
                    "Pool bin (default 'Inbox'). Use for 'unzip and ingest it', 'import my footage', "
                    "'ingest the zip in my downloads', 'load the tutorial footage', 'bring in these clips'. "
                    "If no archive is named, grabs the most recent .zip/.7z in Downloads.",
     "parameters": {"type": "object", "properties": {
         "archive": {"type": "string", "description": "path or filename of a .zip/.7z or a folder; omit to use the newest archive in Downloads"},
         "bin_name": {"type": "string", "description": "the Media Pool bin to import into (default 'Inbox')"}}}}},
    {"type": "function", "function": {"name": "sort_clips",
     "description": "Sort the clips in a Media Pool bin into sub-bins. by='duration' -> **Long/Medium/Short "
                    "Format** by length (Resolve metadata, no footage touched). by='perspective' -> the GAMING "
                    "clips into **Gaming - First Person** / **Gaming - Third Person** by camera view (vision "
                    "model). by='content' -> GAMING clips into **Gaming - Fast / Slow** by measured motion. "
                    "Non-gaming clips are left in place. Use for 'sort these clips by length' (duration); 'sort "
                    "the gaming clips into first-person and third-person', 'split the gameplay by camera view / "
                    "perspective', 'first person vs third person', 'split by camera angle' (perspective); 'sort "
                    "the gaming clips into fast and slow', 'by pace', 'by speed/motion' (content). If the "
                    "phrasing doesn't clearly name one, infer: mentions of 'view'/'angle'/'person' -> "
                    "perspective; 'pace'/'speed'/'motion'/'fast-slow' -> content; otherwise default 'duration' "
                    "- do not ask unless truly ambiguous. MOVES clips into new sub-bins; acts on the named bin "
                    "else the open one - never ask which bin unless none is open/named.",
     "parameters": {"type": "object", "properties": {
         "by": {"type": "string", "description": "'duration' (length), 'perspective' (gaming -> first/third person by camera view), or 'content' (gaming -> fast/slow by motion). Default 'duration'."},
         "source_bin": {"type": "string", "description": "name of the bin to sort; omit to use the current/open Media Pool bin"}}}}},
    {"type": "function", "function": {"name": "where_is_it",
     "description": "Tell the user WHERE their deliverables were saved - the latest renders, packages, cuts, "
                    "extracts, reframes, highlights, with folders + sizes + how long ago. Use for 'where did "
                    "it go', 'where did you save that', 'where are my clips / renders / exports / packages', "
                    "'where's the file', 'find my outputs', 'show me my deliverables', 'what did you make'. "
                    "Relay the exact reply (the folder paths matter).",
     "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "open_output_folder",
     "description": "Open an output folder in Windows Explorer so the user can see their files directly. "
                    "Use for 'open my clips', 'show me the files', 'open the folder', 'open that in Explorer', "
                    "'show me where they are', 'open the publish folder', 'open my renders', 'open highlights'. "
                    "Defaults to whichever output folder has the most recently modified file. "
                    "Optional folder hint: 'publish' = data/publish_for_media, 'render' = data/resolve_render, "
                    "'highlights' = data/highlights, 'packages' = data/media_packages.",
     "parameters": {"type": "object", "properties": {
         "folder": {"type": "string", "description": "Optional: which folder to open - 'publish', 'render', "
                    "'highlights', 'packages', or a relative path. Omit to open the most recently active output folder."}}}}},
    {"type": "function", "function": {"name": "show_prep_status_window",
     "description": "Open a live-updating prep status page in the default browser - for when you can't see an "
                    "inline progress bar (e.g. in Hermes/chat harnesses) and don't want to keep asking 'is it "
                    "done'. The page auto-refreshes while prep is running, so open it once and check back "
                    "whenever. Use for 'show me prep status', 'pop up a prep window', 'let me watch prep "
                    "progress', 'open a prep status page'.",
     "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "open_clip_library",
     "description": "Open a browsable library of every prepped clip in the default browser - see all of "
                    "them at a glance, play any one back frame-accurately, and edit both its transcript "
                    "text and its visual (VLM) frame descriptions, with saves persisted for real (visual "
                    "edits automatically re-embed so search stays accurate to the edited text). Starts a "
                    "small local server if one isn't already running. Use for 'show me all my prepped "
                    "clips', 'let me look at the transcripts', 'open the clip library', 'let me edit the "
                    "visual descriptions', 'I want to fix a transcript'.",
     "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "push_prep_colors",
     "description": "Color every clip in the Resolve media pool by prep status so you can see at a glance "
                    "what has been indexed. Green = fully prepped (visual + transcript), Violet = visual index "
                    "only, Navy = transcript only, Teal = Resolve AI analysis only, no color = not prepped. "
                    "Use for 'show prep status', 'color the clips by prep', 'mark which clips are prepped', "
                    "'which clips are ready', 'show me what's been prepped', 'color code the bin'. "
                    "Takes NO arguments. Call and relay the reply.",
     "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "run_ai_clip_analysis",
     "description": "Run Resolve Studio's own native Neural-Engine transcription (speaker-detecting, "
                    "frame-accurate) on up to 5 selected clips or the open bin - an alternative source to "
                    "the Whisper+Gemma prep pipeline, not a replacement for it. Stores results in "
                    "data/resolve_ai/ and they become searchable the same way as any other transcript "
                    "(e.g. find_moment_said) once cached. Clips with only this data appear Teal in the "
                    "media pool. Use for 'run AI analysis', 'analyze with Resolve AI', 'run Resolve's AI "
                    "on these clips', 'use Resolve AI analysis', 'run AI clip analysis', 'analyze clips "
                    "with native AI', 'transcribe natively', 'use Resolve's own transcription'. Takes "
                    "optional source (defaults to selected clips or open bin); more than 5 clips at once "
                    "asks you to narrow the selection - each clip is a real ~10-20s blocking call.",
     "parameters": {"type": "object", "properties": {
         "source": {"type": "string", "description": "clips to analyze: 'resolve_bin' (default) or 'selected'"}
     }}}},
    {"type": "function", "function": {"name": "analyze_slate_and_rename",
     "description": "Detect the clapperboard/slate in a clip (Resolve's native AnalyzeForSlate), read the "
                    "title text off it with the vision model (Resolve's own analysis only detects WHERE the "
                    "slate is, never what's written on it - confirmed live), then rename the clip to match, "
                    "with the clip's duration appended (e.g. 'WESTERN HORIZON_00m12s'). If no slate is "
                    "detected, falls back to a 3-5 word description of the overall shot read off frames "
                    "sampled across the whole clip, same duration suffix. Use for 'analyze the slate and "
                    "rename', 'run slate analysis on this clip', 'rename this based on the slate', 'read the "
                    "slate and rename the clip'. Works on ONE clip - name it, or have exactly one clip "
                    "selected in Resolve's Media Pool. If the title/description can't be read clearly, says "
                    "so honestly and leaves the clip name unchanged.",
     "parameters": {"type": "object", "properties": {
         "name": {"type": "string", "description": "optional clip name - omit to use the single selected clip"}
     }}}},
    {"type": "function", "function": {"name": "setup_workspace",
     "description": "Create this project's standard top-level Media Pool bins - default Inbox, Edited, "
                    "Templates, Audio, Effects, Social Cuts - reusing any bin that already exists by that "
                    "exact name (never creates a duplicate, safe to run again on the same project). Use for "
                    "'set up my workspace', 'set up my project bins', 'create my usual folders', 'organize a "
                    "new project the way I always do'.",
     "parameters": {"type": "object", "properties": {
         "bins": {"type": "array", "items": {"type": "string"},
                  "description": "optional list of bin names to create instead of the default six"}
     }}}},
    {"type": "function", "function": {"name": "set_prep_quality",
     "description": "Set the visual analysis frame density for future prep runs using a named preset. "
                    "Use for 'set prep to fast', 'use slow prep', 'prep with high accuracy', 'change prep quality', "
                    "'how accurate is prep', 'what prep settings am I using', 'make prep faster', 'more accurate prep'. "
                    "Presets: fast (1 frame/8s — quick, coarser search), medium (1 frame/2s — default), "
                    "accurate (1 frame/1s — densest, slowest). Call with no args to show current setting.",
     "parameters": {"type": "object", "properties": {
         "quality": {"type": "string", "description": "fast / medium / accurate (or slow/high/low as aliases). Omit to show current setting."}
     }}}},
    {"type": "function", "function": {"name": "push_descriptions_to_resolve",
     "description": "Write our prepped VLM descriptions + keywords onto the open bin's clips as Resolve "
                    "clip METADATA, so the artist can search the footage in Resolve's OWN Media Pool search "
                    "and build Smart Bins on it - natively, from our prep index. Use for 'make these "
                    "searchable in Resolve', 'push the descriptions/keywords to Resolve', 'write our index to "
                    "the clip metadata', 'make my footage searchable in the media pool', 'tag the clips in "
                    "Resolve', 'write the descriptions and keywords back onto the clips', 'sync our index to "
                    "Resolve'. Takes NO arguments - it always uses the already-prepped index for whatever's "
                    "open. Do NOT ask which clips or which descriptions/keywords to use; just call it and "
                    "relay the exact reply (how many clips were written, which were skipped as unprepped).",
     "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "open_project",
     "description": "Open/load a DaVinci Resolve PROJECT by name (Resolve's own Project Manager, not a "
                    "clip/timeline). Use for 'open the X project', 'load the X project', 'switch to project X'. "
                    "Different from ingest/reframe/etc. which act on clips within the currently open project.",
     "parameters": {"type": "object", "properties": {
         "name": {"type": "string", "description": "exact project name as it appears in Resolve's Project Manager"}},
         "required": ["name"]}}},
    {"type": "function", "function": {"name": "close_project",
     "description": "Close the CURRENTLY OPEN Resolve project (Project Manager level, not a clip/timeline). "
                    "Does NOT save first - use for 'close this project', 'close the project'. Warn the user "
                    "this discards unsaved changes if they haven't exported/saved what they needed.",
     "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "export_project_archive",
     "description": "Archive a Resolve PROJECT to a portable .dra file (project structure only, NO media - "
                    "the with-media path crashed Resolve live and is disabled pending investigation). Open "
                    "directly on another machine via File > Restore Project Archive, then relink media "
                    "separately. Use for 'archive this project', 'export the project archive', 'back up this "
                    "project's structure'. Different from export_drt (a single TIMELINE) - this is the whole "
                    "PROJECT. Defaults to the CURRENTLY OPEN project if none named.",
     "parameters": {"type": "object", "properties": {
         "name": {"type": "string", "description": "project name; omit to use the currently open project"},
         "path": {"type": "string", "description": "output file path; omit for the default data/archives/ location"}}}}},
    {"type": "function", "function": {"name": "save_edit_recipe",
     "description": "Save the LAST timeline edit as a portable, resolution-independent 'edit recipe' (timecodes "
                    "+ crop intent) so it can be applied to full-res footage on another machine. Use for "
                    "'save that as an edit recipe', 'save these cuts to apply to the full-res footage', "
                    "'save the edit so I can conform it on my workstation'.",
     "parameters": {"type": "object", "properties": {
         "name": {"type": "string", "description": "name for the recipe (defaults to the timeline name)"}}}}},
    {"type": "function", "function": {"name": "apply_edit_recipe",
     "description": "Replay a PREVIOUSLY SAVED edit recipe (made via save_edit_recipe) onto footage - the "
                    "'edit small on a proxy, apply big on the master' workflow. backend='resolve' rebuilds the "
                    "timeline against the target master reel (conform on a workstation); backend='ffmpeg' cuts a "
                    "quick preview from any file. Use for 'apply recipe X to <clip/reel>', 'conform the edit to "
                    "the full-res footage', 'apply the saved edit'. DO NOT use this for a fresh bulk split of raw "
                    "footage with no saved recipe involved - that's batch_cut.",
     "parameters": {"type": "object", "properties": {
         "name": {"type": "string", "description": "Required saved recipe name, as returned by save_edit_recipe."},
         "target_clip": {"type": "string", "description": "the master reel/clip name (Resolve) or file (ffmpeg)"},
         "backend": {"type": "string", "description": "'resolve' (default) or 'ffmpeg' for a no-suite preview"}},
         "required": ["name"]}}},
    {"type": "function", "function": {"name": "export_fcpxml",
     "description": "Export the edit for a DIFFERENT, non-Resolve editor - Premiere or Final Cut. Use ONLY when "
                    "the user names another app/editor: 'export for Premiere', 'for Final Cut', 'my editor uses "
                    "Premiere', 'give me an XML for another app'. NOT for moving between Resolve machines (that's "
                    "apply_edit_recipe / conform). Writes FCPXML (cuts + source in-points; relink to full-res).",
     "parameters": {"type": "object", "properties": {"name": {"type": "string"},
         "master_path": {"type": "string", "description": "optional path to the master file for the media link"}},
         "required": ["name"]}}},
    {"type": "function", "function": {"name": "export_edl",
     "description": "Export the saved edit as an EDL - use ONLY when the user specifically says 'EDL', 'cut list', "
                    "or 'for Avid'. For a generic 'export the edit / for another editor' use export_fcpxml instead.",
     "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}}},
    {"type": "function", "function": {"name": "export_drt",
     "description": "Export the current timeline as a Resolve-native .drt file — the clean Resolve→Resolve "
                    "handoff (open it directly in Resolve on a workstation, no relink dance). Use for 'export "
                    "this as a Resolve timeline', 'give me a Resolve file / .drt', 'export the timeline for the "
                    "workstation', 'a file to open in Resolve'. Prefer this over FCPXML/EDL for Resolve→Resolve.",
     "parameters": {"type": "object", "properties": {
         "name": {"type": "string", "description": "optional file name (defaults to resolve_timeline)"}}}}},
    {"type": "function", "function": {"name": "map_reel",
     "description": "Map a PROXY reel name to its MASTER reel name so a recipe made on proxy conforms onto the "
                    "differently-named full-res reel. Use for 'the proxy X maps to master Y', 'map reel X to Y'.",
     "parameters": {"type": "object", "properties": {
         "proxy": {"type": "string"}, "master": {"type": "string"}}, "required": ["proxy", "master"]}}},
    {"type": "function", "function": {"name": "batch_cut",
     "description": "Cut videos into smaller segments IN BULK (a whole folder or the current Resolve bin - it "
                    "reads the bin automatically). Modes: 'time' (value=seconds, e.g. 60 for 1-min clips), "
                    "'size' (value=MB), 'scene' (shot boundaries), 'frames' (value=frame count, e.g. 300 for "
                    "300-frame segments - a CONSTANT frame count even across mixed fps; exact via resolve backend "
                    "or accurate=true). BACKENDS: 'ffmpeg' = fast, writes segment "
                    "FILES directly (data/cuts/<video>/). 'resolve' = runs the Resolve pipeline: a timeline of "
                    "adjustable clips in a sub-bin per video; if the user wants FILES too, set export=true and it "
                    "ALSO renders each segment out (data/cuts/<video>/, GPU, slower). ROUTING: if the project is "
                    "open in Resolve / the source is a Resolve bin, or the user says 'in Resolve' / 'the resolve "
                    "pipeline' / 'adjustable' -> backend='resolve'; if they ALSO want the clips saved/exported "
                    "('export them out', 'save the clips', 'render them') -> export=true. Only plain 'just give me "
                    "the files fast' with no Resolve context -> backend='ffmpeg'. name_with_timecode -> "
                    "files/clips named by their <clip>_HH-MM-SS timestamp. DO NOT use this to replay a "
                    "PREVIOUSLY SAVED edit recipe (that's apply_edit_recipe) - this tool always makes a fresh "
                    "bulk split, it has no concept of a saved recipe.",
     "parameters": {"type": "object", "properties": {
         "folder": {"type": "string", "description": "folder of videos, a single file, or a Resolve bin"},
         "mode": {"type": "string", "description": "time | size | scene | frames"},
         "value": {"type": "number", "description": "seconds (time), MB (size), MIN segment seconds for scene (default 2), or FRAME COUNT for frames (default 300)"},
         "backend": {"type": "string", "description": "'ffmpeg' (fast files) or 'resolve' (Resolve pipeline; use when a Resolve project is open / bin source / 'in resolve')"},
         "export": {"type": "boolean", "description": "resolve backend only: also RENDER each segment out to a file (for 'export them out', 'save the clips', 'render them'). Slower (GPU render)."},
         "accurate": {"type": "boolean", "description": "true if the user asks for frame-accurate / exact cuts (re-encode, slower); default false = fast stream-copy"},
         "name_with_timecode": {"type": "boolean", "description": "true if the user wants files named by timestamp (e.g. 'same name + timestamp'); names each <clip>_HH-MM-SS"},
         "per_clip_timelines": {"type": "boolean", "description": "resolve backend only. ONLY true when the user "
                    "EXPLICITLY asks for each clip on its OWN/separate timeline ('put each clip in its own "
                    "timeline', 'separate timelines', 'one timeline per clip'). Default (omit) puts a video's "
                    "segments as clips on ONE timeline - which already exports each segment individually, so "
                    "do NOT set this just because the user mentions exporting."}}}}},
    {"type": "function", "function": {"name": "extract_by_content",
     "description": "Go through EVERY video in the open Resolve bin(s) and extract fixed-length clips grouped "
                    "by CONTENT TYPE, building one Resolve BIN per content type (each clip becomes its OWN "
                    "timeline inside that bin) and rendering the clips out. Use for 'go through the footage in "
                    "these bins and pull 300-frame clips of fast gameplay / slow gameplay / podcasts / natural "
                    "fast movement (sports,racing) / natural slow pans / movies, one bin per type, export them, "
                    "named by source + type'. It measures motion (fast vs slow) and uses the vision model for "
                    "content type. `categories` = the content types the user asked for (their words are fine, "
                    "e.g. 'fast paced gameplay'). length+unit = clip size (default 300 frames; unit 'frames' or "
                    "'seconds'). export=true renders the clips out (default true; export=false = build bins/"
                    "timelines only, no render). name_by 'timestamp' (default) or 'frames' -> files named "
                    "<source>_<contenttype>_<stamp>. per_video = how many clips per type per video (default 3; "
                    "raise it for 'all/every').",
     "parameters": {"type": "object", "properties": {
         "categories": {"type": "array", "items": {"type": "string"},
                        "description": "content types to extract, in the user's words (e.g. ['fast paced gameplay','podcasts','natural slow pans'])"},
         "length": {"type": "number", "description": "clip length (default 300)"},
         "unit": {"type": "string", "description": "'frames' (default) or 'seconds'"},
         "per_video": {"type": "number", "description": "clips per type per video (default 3; larger for 'all')"},
         "export": {"type": "boolean", "description": "render the clips out (default true); false = bins/timelines only"},
         "name_by": {"type": "string", "description": "'timestamp' (default) or 'frames' for the filename tag"}},
         "required": ["categories"]}}},
    {"type": "function", "function": {"name": "add_name_alias",
     "description": "Teach BOTH transcript search AND visual (on-screen) search that a NAME the user says "
                    "shows up differently in the data - auto-transcripts garble proper nouns, and vision "
                    "descriptions often name a landmark/object generically instead of by its proper noun. "
                    "Call this whenever the user tells you a name's real/other spelling, corrects one, or "
                    "tells you what something visible actually is - e.g. 'the robot is called Rechi', 'reachy "
                    "is spelled rechi', 'it's written Ritchie', 'that iconic orange suspension bridge is the "
                    "Golden Gate Bridge'. After this, searching that name is exact in whichever modality has it. "
                    "An alias can have SEVERAL canonicals - call it again with another one (e.g. 'jensen' = "
                    "'man in a leather jacket' and also 'man with grey hair') and a search matches any of them; "
                    "it does not replace the earlier one.",
     "parameters": {"type": "object", "properties": {
         "alias": {"type": "string", "description": "what the user says/types, e.g. 'reachy' or 'golden gate bridge'"},
         "canonical": {"type": "string",
                       "description": "how it appears in the transcript or visual description, e.g. 'Rechi' or "
                                      "'iconic orange suspension bridge'"}},
         "required": ["alias", "canonical"]}}},
    {"type": "function", "function": {"name": "remove_name_alias",
     "description": "Undo add_name_alias - stop treating `alias` as a taught name mapping. Use when a "
                    "previously-taught alias was wrong, no longer applies, or needs to be removed for any "
                    "reason. Every add/remove is logged, so this is always traceable afterward.",
     "parameters": {"type": "object", "properties": {
         "alias": {"type": "string", "description": "the alias to remove, e.g. 'reachy' or 'golden gate bridge'"},
         "canonical": {"type": "string",
                       "description": "optional: remove only this one mapping; omit to remove every mapping of the alias"}},
         "required": ["alias"]}}},
    {"type": "function", "function": {"name": "find_loud_moment",
     "description": "Find moments by SOUND - the loudest reaction beats (applause, cheers, reveals, "
                    "emphasis). Use for 'the moment everyone applauds', 'the big reveal', 'the exciting "
                    "/ loud part'. No transcript needed. Uses the clip the user names (`clip`), else the "
                    "selected/open clip.",
     "parameters": {"type": "object", "properties": {"n": {"type": "integer"},
         "clip": {"type": "string", "description": "clip name if named; omit to use the selected/open clip"}}}}},
    {"type": "function", "function": {"name": "find_moment_about",
     "description": "Find moments by CONTENT - what is visible on screen (objects, people, robots, "
                    "products, 3D renders, on-screen text, 'beautiful visuals'). Use WHENEVER the moment "
                    "is described by its appearance/content - 'find the moment with the robot', 'where's "
                    "the car render', 'three key moments with beautiful render visuals', 'shots of X'. "
                    "PREFER THIS over find_key_moments any time the request names what should be on screen. "
                    "Returns timecodes + what's there. Semantic visual search over ONE clip. A find with NO "
                    "number returns EVERY confirmed match, so OMIT n; set n ONLY when the user gives a count "
                    "('find 3 moments with X', 'the best one' -> n=1). Use find_all_across_bin when the whole "
                    "bin / library is meant.",
     "parameters": {"type": "object", "properties": {
         "query": {"type": "string", "description": "what to look for, e.g. 'humanoid robot'"},
         "n": {"type": "integer", "description": "ONLY if the user states a number of moments; otherwise omit it "
               "(omitted = all matches). Never invent a default such as 3."},
         "clip": {"type": "string", "description": "clip name/path if the user names one; otherwise omit to use the selected/open clip"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "save_media_package",
     "description": "Save/export the finished media as a delivery PACKAGE: renders any reframed "
                    "timelines from reframe_all_ratios/_fast that haven't been exported yet (reframing "
                    "no longer auto-exports - this IS the export step), then bundles everything produced "
                    "this session into one dated folder with a browsable index. Use when the user says "
                    "save / export / package / deliver / 'save out all the videos' / 'save the media "
                    "package'. Example: 'save the media package as jensen_demo' -> call with name='jensen_demo'. "
                    "The name is OPTIONAL - if none is given, omit it (a dated name is used).",
     "parameters": {"type": "object", "properties": {
         "name": {"type": "string",
                  "description": "optional package name pulled from the request, e.g. 'as jensen_demo' -> 'jensen_demo'"},
         "path": {"type": "string", "description": "optional destination folder, e.g. 'save the package "
                  "to D:\\\\Delivery' -> pass 'D:\\\\Delivery'. Omit to use the default data/packages/<name>/."}}}}},
    {"type": "function", "function": {"name": "get_setting",
     "description": f"Read a global SETTING, or ALL of them if none is named. Known settings: "
                    f"{_SETTINGS_LIST}. Use for 'what's the frame scale set to' / 'what model is the "
                    f"orchestrator/vision' / 'show me the settings' / 'what's num_ctx'. This is the "
                    f"SAME config the web UI's settings panel reads - either surface sees the other's changes.",
     "parameters": {"type": "object", "properties": {
         "setting": {"type": "string", "enum": list(model_config.SETTINGS),
                  "description": "the setting to read; omit to list every setting"}}}}},
    {"type": "function", "function": {"name": "set_setting",
     "description": f"Change a global SETTING by name. Known settings: {_SETTINGS_LIST}. Use for: 'turn off "
                    f"frame scaling' / 'use full resolution for vision' (setting='frame_max_dim', value=0) / "
                    f"'scale frames more aggressively' (setting='frame_max_dim', a SMALLER number than current) / "
                    f"'cap frames at 512px' / 'switch the vision model to X' (setting='vision', value='X') / "
                    f"'set the orchestrator to X' (setting='orchestrator') / 'set num_ctx to 16384' / 'sample "
                    f"fewer/more frames during prep' (setting='prep_frame_interval_s', bigger=fewer frames) / "
                    f"'increase frame coverage / prep more frames per clip' (setting='prep_max_frames', default 600 — "
                    f"raise for footage longer than 20 min, e.g. 1800 for a 1-hour clip). "
                    f"Persists immediately, effective on the NEXT call - no restart. This is the SAME config "
                    f"the web UI's settings panel writes - either surface changes the other.",
     "parameters": {"type": "object", "properties": {
         "setting": {"type": "string", "enum": list(model_config.SETTINGS), "description": "which setting to change"},
         "value": {"description": "the new value - a number for numeric settings, a model name for "
                  "orchestrator/vision"}}, "required": ["setting", "value"]}}},
]


def _rescue_save_intent(messages, on_tool=None):
    """Deterministic fallback for the DELIVERY step. Some small models (devstral) emit an empty
    completion on 'save the media package as <name>' - they whiff on name extraction. The final
    'save my files' action is too important to lose to that, so when the model returns nothing on
    a clear save/export/package request we do it deterministically (parsing any name ourselves).
    This is the dual-surface thesis in miniature: trusted actions shouldn't depend on the LLM guessing.
    Returns the tool result string, or None if the message isn't a save intent."""
    import re
    txt = ""
    for m in reversed(messages):
        c = str(m.get("content", "") or "")
        if m.get("role") == "user" and not c.startswith("You returned an empty response"):
            txt = c
            break
    t = txt.lower()
    if any(w in t for w in ("save", "export", "package", "deliver")) and \
       any(w in t for w in ("video", "clip", "package", "media", "all", "everything")):
        m = re.search(r"(?:as|call(?:ed)? it|nam(?:e|ed) it)\s+['\"]?([\w\-]+)", t)
        name = m.group(1) if m else None
        if on_tool:
            on_tool("save_media_package", {"name": name})
        return _save_media_package(name=name)
    return None


def new_conversation() -> list:
    return [{"role": "system", "content": SYSTEM}]


def run_turn(messages: list, on_tool=None) -> str:
    """Run one agent turn (may call several tools). on_tool(name, args) is called per tool."""
    LAST_ARTIFACTS.clear()
    LAST_BACKGROUND.clear()
    LAST_CHART.clear()
    # Deterministic navigation: 'show me resolve' / 'I need to color grade|edit|export something' open the
    # page directly (the small orchestrator tends to EXPLAIN instead of calling show_resolve). Also lets the
    # tutorial's navigate step advance reliably.
    _last_user = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")
    _slash_reply, _isslash, _slash_tool = _slash_command(_last_user)  # '/set frame_max_dim 512' etc - no LLM turn
    if _isslash:
        if on_tool and _slash_tool:
            on_tool(_slash_tool, {})
        return _tut_advance(_slash_reply, [_slash_tool] if _slash_tool else [])
    _navpage, _isnav = _nav_intent(_last_user)
    if _isnav:
        if on_tool:
            on_tool("show_resolve", {"page": _navpage or None})
        return _tut_advance(_show_resolve(page=_navpage or None), ["show_resolve"])
    _rfkw, _isrf = _reframe_intent(_last_user)         # 'reframe to 9:16' / 'crop to 1:1 and 9:16' -> route it
    if _isrf:
        _rf_fast = _rfkw.pop("_fast", False)
        _rf_tool = "reframe_all_ratios_fast" if _rf_fast else "reframe_all_ratios"
        _rf_fn = _reframe_all_ratios_fast if _rf_fast else _reframe_all_ratios
        if on_tool:
            on_tool(_rf_tool, _rfkw)
        return _tut_advance(_rf_fn(**_rfkw), [_rf_tool])
    if _export_drt_intent(_last_user):                  # 'export as a Resolve timeline file/.drt' -> route it BEFORE the generic export check (devstral mis-fires export_timeline/renders mp4 instead)
        if on_tool:
            on_tool("export_drt", {})
        return _tut_advance(_export_drt(), ["export_drt"])
    if _export_intent(_last_user):                     # 'render/export the timeline out to a video' -> route it
        if on_tool:
            on_tool("export_timeline", {})
        return _tut_advance(_export_timeline(), ["export_timeline"])
    _tutaction, _istut = _tutorial_intent(_last_user)   # 'start/stop/reset the tutorial' -> route it (devstral narrates instead of calling here)
    if _istut:
        if on_tool:
            on_tool("tutorial", {"action": _tutaction})
        return _tut_advance(_tutorial(action=_tutaction), ["tutorial"])
    _ingarc, _ising = _ingest_intent(_last_user)        # 'ingest' / naming a zip after being asked -> route it (devstral asks instead of calling here)
    if _ising:
        if on_tool:
            on_tool("ingest", {"archive": _ingarc} if _ingarc else {})
        return _tut_advance(_ingest(archive=_ingarc), ["ingest"])
    _fatq, _fatname, _isfat = _find_all_timeline_intent(_last_user)  # 'find every clip with X and put them on a timeline called Y' -> route it (devstral chains the wrong two tools instead of calling find_all_to_timeline here)
    if _isfat:
        if on_tool:
            on_tool("find_all_to_timeline", {"query": _fatq, "timeline_name": _fatname} if _fatname else {"query": _fatq})
        return _tut_advance(_find_all_to_timeline(_fatq, timeline_name=_fatname), ["find_all_to_timeline"])
    _fsq, _isfs = _find_said_intent(_last_user)         # 'find where they say/mention/talk about X' -> route it (devstral picks add_name_alias or retry-loops find_all_across_bin instead of calling find_moment_said here)
    if _isfs:
        if on_tool:
            on_tool("find_moment_said", {"query": _fsq})
        return _tut_advance(_find_moment_said(_fsq), ["find_moment_said"])
    _fbq, _isfb = _find_bin_intent(_last_user)          # 'search the whole bin/library for X' -> route it (devstral picks the single-clip find_moment_about instead of calling find_all_across_bin here)
    if _isfb:
        if on_tool:
            on_tool("find_all_across_bin", {"query": _fbq})
        return _tut_advance(_find_all_across_bin(_fbq), ["find_all_across_bin"])
    _fpq = _find_plain_intent(_last_user)               # plain 'find X' (no number) -> EVERY match in the selected/open clip, listed (the bin only when the user says bin/library/videos, above)
    if _fpq:
        if on_tool:
            on_tool("find_all_to_timeline", {"query": _fpq, "place": False})
        return _tut_advance(_find_all_to_timeline(_fpq, place=False), ["find_all_to_timeline"])
    _tlname, _istl = _timeline_intent(_last_user)       # 'put them on a timeline called X' -> route it (devstral asks a clarifying question instead of calling here)
    if _istl and LAST_BIN_FOUND.get("query"):           # the last find was a whole-bin listing: lay THOSE out (cached, near-instant)
        _bq = LAST_BIN_FOUND["query"]
        if on_tool:
            on_tool("find_all_across_bin", {"query": _bq, "timeline_name": _tlname} if _tlname else {"query": _bq})
        return _tut_advance(_find_all_across_bin(_bq, timeline_name=_tlname), ["find_all_across_bin"])
    if _istl and LAST_CLIP_FOUND.get("spans"):          # the last find was a single-clip listing: place exactly those spans
        if on_tool:
            on_tool("find_all_to_timeline", {"query": LAST_CLIP_FOUND["query"], "timeline_name": _tlname} if _tlname else {"query": LAST_CLIP_FOUND["query"]})
        return _tut_advance(_find_all_to_timeline(LAST_CLIP_FOUND["query"], timeline_name=_tlname,
                                                  clip=LAST_CLIP_FOUND["clip"], _spans=LAST_CLIP_FOUND["spans"]),
                            ["find_all_to_timeline"])
    if _istl:
        if on_tool:
            on_tool("make_reel_from_found", {"timeline_name": _tlname} if _tlname else {})
        return _tut_advance(_make_reel_from_found(timeline_name=_tlname), ["make_reel_from_found"])
    if _help_intent(_last_user):                        # 'help, what can you do' -> route it (devstral narrates a plausible but uncurated answer instead of calling here)
        if on_tool:
            on_tool("help", {})
        return _tut_advance(_help(), ["help"])
    if _fillers_intent(_last_user):                     # 'cut out the ums / filler words' -> route it (devstral narrates a promise instead of calling here)
        if on_tool:
            on_tool("remove_fillers", {})
        return _tut_advance(_remove_fillers(), ["remove_fillers"])
    _tctitle, _istc = _title_card_intent(_last_user)    # 'add a title card that says X' -> route it (devstral hallucinated generic NLE advice instead of calling here)
    if _istc:
        if on_tool:
            on_tool("add_title_endcard", {"title": _tctitle} if _tctitle else {})
        return _tut_advance(_add_title_endcard(title=_tctitle), ["add_title_endcard"])
    if _prep_footage_intent(_last_user):                # 'get this footage ready for searching' -> route it (devstral returns a completely empty completion instead of calling here, ADR-067)
        if on_tool:
            on_tool("prep_media", {})
        return _tut_advance(_prep_media(), ["prep_media"])
    nudged = False
    fired = []                                        # tool names run this turn (for the coaching-tour hook)
    tut_result = None                                 # the tutorial tool's own reply (shown VERBATIM, not paraphrased)
    for _ in range(6):
        # max_tokens is a HARD cap on how long an answer can be, and it is deliberate. On local hardware
        # every generated token is real wait time (~11 tok/s for a 24B here), so a 2000-character reply
        # costs the user 40+ seconds - measured. Asking the model to be brief in the system prompt does
        # NOT hold on a small model (verified: it produced 2118 chars with an explicit 2-3 sentence rule),
        # so the limit is enforced here where it cannot be ignored. Tool CALLS are unaffected - their
        # arguments are far shorter than this - so this only truncates run-on prose, which is the thing
        # we want truncated. Override with LLM_MAX_TOKENS if a surface genuinely needs long answers.
        resp = client.chat.completions.create(model=model_config.orchestrator(), messages=messages,
                                              tools=TOOLS, temperature=0.2,
                                              max_tokens=int(os.environ.get("LLM_MAX_TOKENS", "220")),
                                              extra_body={"keep_alive": "30m",
                                                          "options": {"num_ctx": model_config.num_ctx()}})
        msg = resp.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            # Small models sometimes emit an EMPTY completion, OR NARRATE the action ("I'll reframe...
            # please hold on") instead of calling the tool. Both are non-actions: nudge ONCE to actually
            # call the tool, then degrade gracefully. (Harness repair - accuracy is a harness property.)
            content = (msg.content or "").strip()
            if content and not (_looks_like_promise(content) and not nudged):
                return tut_result if tut_result is not None else _tut_advance(content, fired)
            if not nudged:
                nudged = True
                messages.append({"role": "user", "content":
                                 "You did NOT call a tool. If a tool is needed to do what I asked, CALL IT NOW "
                                 "(extract the arguments from my message) - do not just say you'll do it or ask me "
                                 "to wait; otherwise answer in words."})
                continue
            rescued = _rescue_save_intent(messages, on_tool)   # deterministic delivery-step fallback
            if rescued is not None:
                return tut_result if tut_result is not None else _tut_advance(rescued, fired)
            if content:                                        # nudged already but still only text -> return it
                return tut_result if tut_result is not None else _tut_advance(content, fired)
            return "I couldn't complete that - try rephrasing (e.g. \"export the media package\")."
        for tc in msg.tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except Exception:
                args = {}
            if on_tool:
                on_tool(name, args)
            try:
                result = DISPATCH[name](**args)
            except Exception as e:
                result = f"ERROR: {e}"
            import tutorial as tut
            if tut.tool_succeeded(result):
                fired.append(name)
            if name == "tutorial":                     # coaching script -> show verbatim, don't let the model reword it
                tut_result = str(result)
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": str(result)})
    return tut_result if tut_result is not None else _tut_advance("(stopped: too many tool calls)", fired)
