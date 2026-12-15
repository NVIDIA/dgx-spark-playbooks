"""tutorial.py - the COACHING tutorial engine (state machine + curriculum).

The tutorial TEACHES the user the real commands. It's deterministic (the steps are preplanned) but the
USER drives it: at each step the agent COACHES the exact command to type; the user types it; the normal
agent tool executes it; and the tour ADVANCES when the tool that satisfies the step fires. There is NO
"next" and no button - you learn by doing.

This module holds the curriculum + the persisted position and the pure "did the fired tool satisfy the
current step?" logic. agent_core renders the coaching text and calls advance_if_matched() from run_turn
after each turn's tools run.

State: data/tutorial_state.json = {"active": bool, "step": int}.
"""
from __future__ import annotations
import os
import json

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
STATE = os.path.join(ROOT, "data", "tutorial_state.json")

WELCOME = ("👋 **Welcome to the Video Producer tutorial.** I'll teach you the *actual commands* to drive me — "
           "just type each one as we go (that's how it sticks). Everything runs locally. Here's the first:")

# Each step: the agent shows the coaching (title + `coach`); the user types a command that fires one of
# `tools`; then it advances. `coach` is the body only - the step number/title header is rendered dynamically
# (render()), so adding a step never means renumbering the rest.
STEPS = [
    {"id": "navigate", "title": "Getting around Resolve",
     "tools": ["show_resolve", "take_me_to_reframe"],
     "coach": ("I can jump you to the right Resolve page just by *what you want to do* — no hunting for tabs.\n\n"
               "👉 Try any of these:  **show me resolve**  ·  **I need to color grade something**  ·  "
               "**I need to edit something**  ·  **I need to export something**")},
    {"id": "import", "title": "Get your footage in", "tools": ["ingest"],
     "coach": ("Point me at any folder or zip of clips and I'll import them into an **Inbox** bin.\n\n"
               "👉 Type:  **unzip and ingest my footage**")},
    {"id": "sort_duration", "title": "Tidy the library by length", "tools": ["sort_clips"],
     "coach": ("I'll split the Inbox into **Long / Medium / Short Format** bins (from the clip metadata — "
               "no footage touched).\n\n👉 Type:  **sort the clips by length**")},
    {"id": "sort_content", "title": "Split the gameplay by camera view", "tools": ["sort_clips"],
     "coach": ("The gameplay landed in **Medium Format** — **click that bin to open it**, then I'll *look* "
               "at each clip, keep the gaming ones, and sort them by **camera perspective**: first-person "
               "shooters vs third-person games (a cutscene stays put).\n\n"
               "👉 Type:  **sort the gaming clips into first-person and third-person**")},
    {"id": "chunk", "title": "Chop into 300-frame clips", "tools": ["batch_cut", "extract_by_content"],
     "coach": ("**Click into a gaming bin** (e.g. *Gaming - First Person*) and I'll chop those clips into "
               "consistent **300-frame** chunks, ready to drop on a timeline.\n\n"
               "👉 Type:  **cut these into 300-frame clips**")},
    {"id": "find", "title": "Find a needle in long footage",
     "tools": ["find_all_to_timeline", "find_all_across_bin", "find_moment_about"],
     "coach": ("**Click the CES keynote clip** (it's in *Long Format*) to select it, then I'll gather every "
               "moment about a thing onto its own timeline.\n\n"
               "👉 Type:  **find every GPU moment and put them on a timeline**")},
    {"id": "track", "title": "Reframe & track a subject",
     "tools": ["reframe_video", "reframe_all_ratios", "adjust_framing", "make_resolve_highlights",
               "make_vertical_highlights"],
     "coach": ("**First click a clip in the bin to select it** — the running-cheetah clip is a nice one — "
               "then I'll follow the subject so it stays in frame.\n\n"
               "👉 Type:  **reframe this to 9:16 and track the subject**")},
    {"id": "crops", "title": "Every social ratio at once", "tools": ["reframe_all_ratios"],
     "coach": ("With that clip still selected, every social size in one go, each tracked on the subject.\n\n"
               "👉 Type:  **crop it to 1:1 and 9:16 on the subject**")},
    {"id": "publish", "title": "Render your video out",
     "tools": ["export_timeline", "export_drt", "make_reel_from_found", "save_media_package", "where_is_it"],
     "coach": ("Bake the edit into a finished video file. (Your reframes, crops and chunks already rendered "
               "as you made them — this renders the edited timeline out.)\n\n"
               "👉 Type:  **render the timeline out to a video**")},
]

DONE = ("🎓 **That's the tour — nicely done!** You drove every core capability by *typing the commands* "
        "yourself: get around → import → sort → chop → find → reframe → crop → export. That's exactly how "
        "you'll work for real. Type **reset the tutorial** to run it again, or just start giving me footage.")


def render(step):
    """The coaching message for a step: a dynamic 'Step n/total — Title' header + the body."""
    return f"**Step {step['n']}/{step['total']} — {step['title']}**\n\n{step['coach']}"


def _load():
    try:
        d = json.load(open(STATE, encoding="utf-8"))
        return {"active": bool(d.get("active")), "step": int(d.get("step", 0))}
    except (OSError, ValueError, TypeError):
        return {"active": False, "step": 0}


def _save(active, step):
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    tmp = STATE + ".tmp"
    json.dump({"active": bool(active), "step": int(step)}, open(tmp, "w", encoding="utf-8"))
    os.replace(tmp, STATE)


def active():
    return _load()["active"]


def _step_view(i):
    i = max(0, min(i, len(STEPS) - 1))
    return dict(STEPS[i], n=i + 1, total=len(STEPS))


def start():
    """Activate at step 0. Returns the first step's view."""
    _save(True, 0)
    return _step_view(0)


def current():
    st = _load()
    return dict(_step_view(st["step"]), active=st["active"])


def stop():
    st = _load()
    _save(False, st["step"])


def reset_state():
    _save(False, 0)


def tool_succeeded(result):
    """Gate coaching on completed results from either chat or MCP dispatch."""
    if result is None or result is False:
        return False
    if isinstance(result, dict):
        if not result or result.get("error") or result.get("errors") or result.get("success") is False or result.get("ok") is False:
            return False
        return str(result.get("status", "")).lower() not in ("failed", "error", "cancelled", "stopped")
    if isinstance(result, str):
        text = result.strip()
        if not text:
            return False
        try:
            decoded = json.loads(text)
        except (ValueError, TypeError):
            decoded = None
        if isinstance(decoded, dict):
            return tool_succeeded(decoded)
        text = text.lower()
        if ("nothing selected" in text or "isn't prepped" in text or "can't search" in text
                or text.startswith(("i can't tell", "open the bin", "none of the"))):
            return False
        return not (text.startswith(("error", "failed", "could not", "couldn't", "i couldn't",
                                     "i didn't", "resolve didn't", "no current", "no project"))
                    or " failed:" in text or " failed." in text)
    return True


def advance_if_matched(fired):
    """If the tour is active and one of the CURRENT step's tools is in `fired` (tool names run this turn),
    advance and return the NEXT step's view - or {"done": True} if that was the last step. Returns None if
    inactive or the fired tools don't satisfy the current step (the tour waits for the right command)."""
    st = _load()
    if not st["active"]:
        return None
    i = st["step"]
    if i >= len(STEPS):
        return None
    if any(t in fired for t in STEPS[i]["tools"]):
        nxt = i + 1
        if nxt >= len(STEPS):
            _save(False, len(STEPS) - 1)
            return {"done": True}
        _save(True, nxt)
        return _step_view(nxt)
    return None
