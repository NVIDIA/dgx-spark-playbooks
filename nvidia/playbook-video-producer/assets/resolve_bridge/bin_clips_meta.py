"""bin_clips_meta.py - list a Resolve bin's clips with name + REAL file path + duration, from Resolve's
own clip METADATA (Frames/FPS - no file is opened/decoded). Feeds arm64 rules that sort a bin (e.g. by
duration for tutorial step 1). Path comes from Resolve (GetClipProperty), never reconstructed.

  <x64py> resolve_bridge/bin_clips_meta.py [--bin "<name>"]   # default: the current Media Pool folder

ONE BODY, TWO BACKENDS (ADR-041): `BIN_META_BODY` is the only copy of this logic. `main()` execs it
locally under the x64 shim; `tools/organize.bin_meta()` runs the same string through resolve_op, so it
works on the shim OR the vendor MCP server. See resolve_op.py for the rules bodies must follow -
notably builtins only, which is why the extension check here is string slicing rather than os.path.
"""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

VIDEO_EXT = (".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi")

# ---- THE operation. Builtins only; `project` injected by both backends; `args`: {bin, ext}.
BIN_META_BODY = '''
want_bin = args.get("bin")
ext = tuple(args.get("ext") or [])

def _find(root, name):
    stack = [root]
    while stack:
        f = stack.pop()
        if (f.GetName() or "") == name:
            return f
        stack.extend(f.GetSubFolderList() or [])
    return None

def _prop(c, *names):
    for p in names:
        try:
            v = c.GetClipProperty(p)
        except Exception:
            v = None
        if v:
            return v
    return None

def _duration_s(c):
    """Seconds from Resolve metadata: Frames / FPS (most reliable); fall back to the Duration timecode."""
    fr, fps = _prop(c, "Frames"), _prop(c, "FPS")
    try:
        if fr and fps:
            return round(float(fr) / float(fps), 3)
    except (ValueError, ZeroDivisionError):
        pass
    tc = _prop(c, "Duration")
    try:
        if tc and fps:
            parts = tc.replace(";", ":").split(":")           # HH:MM:SS:FF (or ; for drop-frame)
            if len(parts) == 4:
                h, m, s, f = (int(x) for x in parts)
                return round(h * 3600 + m * 60 + s + f / float(fps), 3)
    except (ValueError, ZeroDivisionError):
        pass
    return None

def _is_video_path(p):
    # No os.path here - the MCP sandbox blocks every import, so the extension test is string slicing.
    low = (p or "").lower().replace("\\\\", "/")
    tail = low.rsplit("/", 1)[-1]
    return ("." + tail.rsplit(".", 1)[-1]) in ext if "." in tail else False

mp = project.GetMediaPool()
folder = _find(mp.GetRootFolder(), want_bin) if want_bin else mp.GetCurrentFolder()
out = []
if folder:
    for c in (folder.GetClipList() or []):
        p = _prop(c, "File Path", "File")
        if _is_video_path(p):
            out.append({"name": c.GetName(), "path": p, "duration_s": _duration_s(c)})
result = {"bin": folder.GetName() if folder else None, "clips": out}
'''


def args_for(source_bin=None):
    return {"bin": source_bin, "ext": list(VIDEO_EXT)}


def main():
    name = sys.argv[sys.argv.index("--bin") + 1] if "--bin" in sys.argv else None
    from connect import get_resolve
    r = get_resolve()
    p = r.GetProjectManager().GetCurrentProject()
    ns = {"resolve": r, "project": p, "args": args_for(name)}
    exec(BIN_META_BODY, ns)                 # noqa: S102 - our own body, the same one MCP runs
    print(json.dumps(ns["result"]))


if __name__ == "__main__":
    main()
