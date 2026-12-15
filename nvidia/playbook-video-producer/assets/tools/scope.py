"""scope.py - resolve WHICH clip a tool should act on, one consistent way for every tool.

No tool should silently fall back to a hardcoded clip. Precedence (most explicit first):
  1. an explicit callout the user made (a clip name/path the model passed through)
  2. the clips HIGHLIGHTED in the Resolve Media Pool (GetSelectedClips)
  3. the single clip in the OPEN bin
  4. otherwise -> ASK (return a question), never guess
For search tools, also verify the target is PREPPED (indexed); if not, say so instead of searching
the wrong/empty thing.

Reads Resolve's live context via resolve_bridge/resolve_state.py (x64 shim).
"""
from __future__ import annotations
import os
import re
import sys
import json
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
X64PY = os.environ.get("VP_X64PY") or os.path.join(os.path.expanduser("~"), "python312-x64", "python.exe")

_PLACEHOLDERS = {"", "default", "default.mp4", "the default clip", "defaultclip", "sample", "sample.mp4",
                 "clip", "clip.mp4", "video", "video.mp4", "input", "input.mp4", "none", "this", "it",
                 "the video", "this video", "this clip", "selected", "the clip", "current"}


def resolve_state():
    """Resolve's live selection context (see resolve_state.py). {} if Resolve/the backend is unavailable.

    Backend is VP_RESOLVE_BACKEND ('shim', default, or 'mcp' - spike/resolve-arm64-mcp): 'mcp' runs the
    SAME logic in-process via the vendor Resolve MCP server (resolve_bridge/mcp_client.py) instead of
    subprocess-ing the x64 shim. Same return shape either way - callers don't need to know which ran."""
    sys.path.insert(0, os.path.join(ROOT, "resolve_bridge"))
    import resolve_op
    if resolve_op.backend_name() == "mcp":       # env, else auto-detected from ResolveMCP.exe
        import resolve_state as _rs
        return _rs.state_via_mcp()
    try:
        r = subprocess.run([X64PY, os.path.join(ROOT, "resolve_bridge", "resolve_state.py")],
                           capture_output=True, text=True, cwd=ROOT, timeout=60)
        o = r.stdout or ""
        return json.loads(o[o.index("{"):o.rindex("}") + 1])
    except (ValueError, json.JSONDecodeError, OSError):
        return {}


def _is_placeholder(s):
    return str(s).strip().lower() in _PLACEHOLDERS


def _stem(name):
    base = os.path.basename(name or "")
    root, ext = os.path.splitext(base)
    return root if ext.lower() in (".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi") else base


def is_prepped(stem):
    """True if the clip has ANY searchable prep data — our visual index OR Resolve AI analysis."""
    return (os.path.exists(os.path.join(ROOT, "data", "index", stem + ".json")) or
            os.path.exists(os.path.join(ROOT, "data", "resolve_ai", stem + ".json")))


def _match_name(query, clips):
    """Best clip in `clips` matching a name the user typed. Substring either way, else all query tokens
    present in the name. Returns the entry or None."""
    q = query.lower().strip()
    qstem = _stem(q)
    best = None
    for c in clips:
        n = (c.get("name") or "").lower()
        ns = _stem(n)
        if q == ns or q == n or qstem == ns:
            return c                                   # exact stem/name wins immediately
        if q in n or ns in q:
            best = best or c
    if best:
        return best
    toks = [t for t in re.findall(r"[a-z0-9]+", q) if len(t) >= 3]
    for c in clips:
        n = (c.get("name") or "").lower()
        if toks and all(t in n for t in toks):
            return c
    return None


def _disk_clip(name):
    """A clip that exists on disk under data/ (Resolve-independent) matching `name`."""
    stem = _stem(name)
    for ext in (".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"):
        p = os.path.join(ROOT, "data", stem + ext)
        if os.path.exists(p):
            return {"name": stem + ext, "path": p}
    return None


def resolve_target(explicit=None, need_prepped=False, state=None):
    """Pick the target clip. Returns {ok, name, path, stem, source, note, prepped} or {ok:False, ask}."""
    st = state if state is not None else resolve_state()
    picked = source = note = None

    if explicit and not _is_placeholder(explicit):
        e = str(explicit).strip()
        if os.path.isabs(e) and os.path.exists(e):
            picked, source = {"name": os.path.basename(e), "path": e}, "named-path"
        else:
            picked = _match_name(e, st.get("all", []))
            if picked:
                source = "named"
            else:
                picked = _disk_clip(e)
                source = "named-disk" if picked else None

    if not picked:
        sel = st.get("selected") or []
        if sel:
            picked, source = sel[0], "selected"
            note = f"used the first of your {len(sel)} selected clips" if len(sel) > 1 else "your selected clip"

    if not picked:
        binc = (st.get("bin") or {}).get("clips") or []
        binname = (st.get("bin") or {}).get("name")
        if len(binc) == 1:
            picked, source, note = binc[0], "open-bin", f"the only clip in the open bin '{binname}'"
        elif len(binc) > 1:
            return {"ok": False, "ask": (f"There are {len(binc)} clips in the open bin '{binname}' and "
                                         f"nothing selected - highlight the one you mean, or name it.")}

    if not picked:
        return {"ok": False, "ask": ("I can't tell which clip you mean - select a clip in Resolve "
                                     "(or name one), then try again.")}

    stem = _stem(picked.get("name"))
    prepped = is_prepped(stem)
    res = {"ok": True, "name": picked.get("name"), "path": picked.get("path"), "stem": stem,
           "source": source, "note": note, "prepped": prepped}
    if need_prepped and not prepped:
        return {"ok": False, "name": picked.get("name"), "stem": stem, "prepped": False,
                "ask": (f"'{picked.get('name')}' isn't prepped yet, so I can't search inside it. Say "
                        f"\"prep this\" (with it selected) and I'll index it, then run your search.")}
    return res


if __name__ == "__main__":
    import sys
    ex = sys.argv[1] if len(sys.argv) > 1 else None
    print(json.dumps(resolve_target(ex, need_prepped=("--prepped" in sys.argv)), indent=2))
