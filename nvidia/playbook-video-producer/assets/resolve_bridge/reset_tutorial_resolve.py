"""reset_tutorial_resolve.py - clear the Tutorial project to an EMPTY start state, so the coaching tour
begins from its first step (the user types "ingest my footage" to rebuild the Inbox). Deletes the tour's
bins (Inbox + the sort/gaming/chunk bins) and its timelines (GPUs / Robots / Chunks / AI_Track_*).
Idempotent. Media files on disk are untouched - only Media Pool references are cleared, so the import
step re-adds them.

  <x64py> resolve_bridge/reset_tutorial_resolve.py

ONE BODY, TWO BACKENDS (2026-09-01, ADR-041/043). This used to be x64-shim-only - `agent_core._tut_reset_
project()` hardcoded a subprocess to X64PY, which crashes outright on any box running MCP-only with no
x64 shim installed (found running the tutorial on the 64 GB box: VP_X64PY unset, no python312-x64, the
subprocess call never starts). `RESET_BODY` is now the one copy; `main()` execs it locally under the x64
shim, `tools/organize`-style callers run it through `resolve_op` on either backend. See resolve_op.py for
the body-writing rules (builtins only - no `import` at any scope inside the body).

Also fixes a real footgun found the same day: project-name matching was case-sensitive
(`VP_TUTORIAL_PROJECT` defaults to "Tutorial", but a real project was named "tutorial" lowercase) -
`_tutorial()`'s self-heal load would look for the wrong-cased name and just silently stay on whatever
project was already open. Matching is now case-insensitive.
"""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

TUTORIAL_PROJECT = os.environ.get("VP_TUTORIAL_PROJECT", "Tutorial")
DELETE_BINS = ["Inbox", "Long Format", "Medium Format", "Short Format",
               "Gaming - Fast", "Gaming - Slow", "Gaming - First Person", "Gaming - Third Person", "Chunks"]
DELETE_TIMELINE_MARKERS = ["GPUs", "Robots", "Chunks", "LTX_2.3_t2v_W13", "AI_Track"]
# The chunk step names its output after the SOURCE VIDEO ("<video>_cuts" timeline in a "<video>" bin),
# so those names are not knowable up front and no fixed list can cover them. Reset used to miss them
# entirely: the tour left four cut bins and four _cuts timelines behind, which then showed up as
# clutter on the next run - and worse, the stale timeline made the chunk step silently skip every video
# (a duplicate CreateEmptyTimeline name returns None). Matched by SUFFIX instead (2026-09-01).
DELETE_TIMELINE_SUFFIXES = ["_cuts"]

# ---- THE operation. Builtins only; `resolve`/`project` injected by both backends; `args`: {project,
# delete_bins, delete_timeline_markers, delete_timeline_suffixes}. Self-heals a drifted/wrong-cased current project via `resolve`.
RESET_BODY = '''
want_project = args.get("project") or ""
delete_bins = args.get("delete_bins") or []
delete_markers = args.get("delete_timeline_markers") or []
delete_suffixes = args.get("delete_timeline_suffixes") or []

def _find(root, name):
    stack = [root]
    while stack:
        f = stack.pop()
        if (f.GetName() or "") == name:
            return f
        stack.extend(f.GetSubFolderList() or [])
    return None

pm = resolve.GetProjectManager()
proj = project
switched = None
if want_project and ((proj.GetName() or "") if proj else "").lower() != want_project.lower():
    loaded = pm.LoadProject(want_project)
    if not loaded:
        for nm in (pm.GetProjectListInCurrentFolder() or []):
            if nm.lower() == want_project.lower():
                loaded = pm.LoadProject(nm)
                break
    if loaded:
        switched = "%s -> %s" % (proj.GetName() if proj else "?", want_project)
        proj = loaded

# Fail closed before even obtaining the media pool: a failed load leaves the user's
# previous project open, and a returned handle alone does not verify its identity.
if not want_project or not proj or (proj.GetName() or "").lower() != want_project.lower():
    raise RuntimeError("Tutorial reset aborted: could not load and verify project %r" % want_project)

mp = proj.GetMediaPool()
root = mp.GetRootFolder()

deleted_tl = []
try:
    n = proj.GetTimelineCount()
    tls = [proj.GetTimelineByIndex(i + 1) for i in range(n)]
    def _is_tour_timeline(nm):
        # The chunk step names its output after the SOURCE VIDEO ("<video>_cuts"), so those names are
        # not knowable up front and no fixed marker list can cover them. Suffix-match as well, or the
        # tour leaves cut timelines behind - and a stale one makes the next chunk run silently skip
        # every video (duplicate CreateEmptyTimeline returns None).
        return (any(m in nm for m in delete_markers)
                or any(nm.endswith(sfx) for sfx in delete_suffixes))
    kill = [t for t in tls if t and _is_tour_timeline(t.GetName() or "")]
    if kill and hasattr(mp, "DeleteTimelines"):
        names = [t.GetName() for t in kill]
        if mp.DeleteTimelines(kill):
            deleted_tl = names
except Exception:
    pass

deleted_bins = []
for name in delete_bins:
    f = _find(root, name)
    if f:
        mp.DeleteFolders([f])
        deleted_bins.append(name)

# ...and the chunk step's per-video bins, whose names come from the footage rather than a fixed list.
# Derived from the "<video>_cuts" timelines just deleted, so we never guess at an unrelated bin.
try:
    cut_bin_names = []
    for nm in deleted_tl:
        if nm.endswith("_cuts"):
            cut_bin_names.append(nm[:-5])
    for f in list(root.GetSubFolderList() or []):
        nm2 = f.GetName() or ""
        if nm2 in cut_bin_names:
            mp.DeleteFolders([f])
            deleted_bins.append(nm2)         # capture BEFORE deleting - a dead handle returns None
except Exception:
    pass

mp.SetCurrentFolder(root)
result = {"deleted_bins": deleted_bins, "deleted_timelines": deleted_tl,
          "project": proj.GetName(), "switched_project": switched,
          "root_bins_left": [f.GetName() for f in (root.GetSubFolderList() or [])]}
'''


def args_for():
    return {"project": TUTORIAL_PROJECT, "delete_bins": DELETE_BINS,
            "delete_timeline_markers": DELETE_TIMELINE_MARKERS,
            "delete_timeline_suffixes": DELETE_TIMELINE_SUFFIXES}


def reset(timeout=180):
    """Run RESET_BODY via resolve_op on whichever backend (VP_RESOLVE_BACKEND) is configured."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import resolve_op
    try:
        r = resolve_op.run(RESET_BODY, args_for(), timeout=timeout)
    except resolve_op.OpError as e:
        return {"error": str(e)}
    return r if isinstance(r, dict) else {"error": "unexpected result: %r" % (r,)}


def main():
    """x64-shim CLI entry point (kept for direct/manual use); execs RESET_BODY locally."""
    import connect
    r = connect.get_resolve()
    if not r:
        print(json.dumps({"error": "could not connect to Resolve"}))
        return
    p = r.GetProjectManager().GetCurrentProject()
    ns = {"resolve": r, "project": p, "args": args_for()}
    exec(RESET_BODY, ns)                    # noqa: S102 - our own body, the same one resolve_op runs
    print(json.dumps(ns["result"]))


if __name__ == "__main__":
    main()
