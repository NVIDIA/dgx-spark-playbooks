"""resolve_state.py - report DaVinci Resolve's live selection context as JSON.

The single source of truth for "what is the user pointing at right now", so every tool resolves scope
the SAME way instead of each hardcoding a default clip. Emits:
  selected     - clips highlighted in the Media Pool (mp.GetSelectedClips)
  bin          - the open Media Pool folder + its video clips
  current_item - the clip under the playhead in the open timeline
  timeline     - the open timeline's name
  all          - every video clip in the project (for matching a name the user typed)

  python312-x64/python.exe resolve_bridge/resolve_state.py

ONE BODY, TWO BACKENDS (2026-09-01, ADR-041). This logic used to exist twice - once as Python for the
x64 shim, once as a source string for the MCP server - and the two had already drifted: the MCP copy did
`import os` inside a helper, which the sandbox blocks at every scope, so it raised PermissionError on the
first clip and the "verified" MCP path never actually worked. Now `STATE_BODY` is the ONLY copy;
`state()` execs it locally under the shim and `state_via_mcp()` ships the identical string to the vendor
server. See resolve_op.py for the pattern and the rules for writing a body.
"""
import os
import sys
import json

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

VIDEO_EXT = (".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi")

# ---- THE operation. Builtins only (the MCP sandbox blocks every import); `project` is injected by both
# backends; `args` carries anything the arm64 caller had to compute. Sets `result`.
STATE_BODY = '''
ext = tuple(args.get("ext") or [])

def _is_video(c):
    # No `import os`: the MCP sandbox blocks imports at EVERY scope, so extension matching is string ops.
    n = (c.GetName() or "").lower()
    return ("." + n.rsplit(".", 1)[-1]) in ext if "." in n else False

def _path(c):
    for prop in ("File Path", "File"):
        try:
            p = c.GetClipProperty(prop)
        except Exception:
            p = None
        if p:
            return p
    return None

def _entry(c):
    return {"name": c.GetName(), "path": _path(c)}

def _walk(f):
    items = list(f.GetClipList() or [])
    for s in (f.GetSubFolderList() or []):
        items += _walk(s)
    return items

mp = project.GetMediaPool()
try:
    selected = [_entry(c) for c in (mp.GetSelectedClips() or []) if _is_video(c)]
except Exception:
    selected = []
folder = mp.GetCurrentFolder()
binclips = [_entry(c) for c in (folder.GetClipList() or []) if _is_video(c)] if folder else []
tl = project.GetCurrentTimeline()
cur = None
if tl:
    try:
        it = tl.GetCurrentVideoItem()
        if it:
            mpi = it.GetMediaPoolItem()
            if mpi and _is_video(mpi):
                cur = _entry(mpi)
    except Exception:
        cur = None
allv = [_entry(c) for c in _walk(mp.GetRootFolder()) if _is_video(c)]
result = {"selected": selected,
          "bin": {"name": folder.GetName() if folder else None, "clips": binclips},
          "current_item": cur,
          "timeline": tl.GetName() if tl else None,
          "all": allv}
'''

ARGS = {"ext": list(VIDEO_EXT)}


def state():
    """Run STATE_BODY in-process under the x64 shim (this file's own entry point)."""
    from connect import get_resolve
    r = get_resolve()
    p = r.GetProjectManager().GetCurrentProject()
    ns = {"resolve": r, "project": p, "args": ARGS}
    exec(STATE_BODY, ns)                    # noqa: S102 - our own body, the same one MCP runs
    return ns["result"]


def state_via_mcp(timeout=30.0):
    """Same shape as state(), via the vendor MCP server (no x64 shim / subprocess). Returns {} on any
    failure - scope.py's contract is that {} means "backend unavailable", and a script-side error must
    NOT reach the caller as a truthy state with no clips ("nothing is selected" would be a wrong answer
    wearing a valid answer's clothes)."""
    import resolve_op
    try:
        r = resolve_op.run(STATE_BODY, ARGS, backend="mcp", timeout=timeout)
    except resolve_op.OpError:
        return {}
    return r if isinstance(r, dict) else {}


if __name__ == "__main__":
    print(json.dumps(state()))
