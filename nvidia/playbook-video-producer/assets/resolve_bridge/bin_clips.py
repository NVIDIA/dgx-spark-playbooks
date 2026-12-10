"""
bin_clips.py - print the current Resolve bin's clip FILE PATHS as JSON (runs under the x64 shim).

Lets the arm64 agent enumerate media the artist has selected in Resolve (a bin) so `prep.py` can
index those exact files. The bridge is only used to LIST the media; prep itself runs native arm64.

  python312-x64/python.exe resolve_bridge/bin_clips.py
"""
import os
import sys
import json

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from connect import get_resolve


VIDEO_EXT = (".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi")

# ---- THE operation. Builtins only; `project` injected by both backends; args: {recursive, ext}.
BIN_CLIPS_BODY = """
ext = tuple(args.get("ext") or [])
recursive = bool(args.get("recursive"))

def _clip_path(c):
    for prop in ("File Path", "File"):            # BMD property names vary by build
        try:
            p = c.GetClipProperty(prop)
        except Exception:
            p = None
        if p:
            return p
    return None

def _is_video_path(p):
    # No os.path - the sandbox blocks imports; match the extension with string ops.
    low = (p or "").lower().replace("\\\\", "/")
    tail = low.rsplit("/", 1)[-1]
    return ("." + tail.rsplit(".", 1)[-1]) in ext if "." in tail else False

def _paths_in(folder):
    paths = []
    for c in (folder.GetClipList() or []):
        p = _clip_path(c)
        if _is_video_path(p):
            paths.append(p)
    if recursive:
        for s in (folder.GetSubFolderList() or []):
            paths += _paths_in(s)
    return paths

mp = project.GetMediaPool()
folder = mp.GetCurrentFolder()
out = []
if folder:
    seen = {}
    for p in _paths_in(folder):                   # de-dupe, preserve order (a clip can sit in many bins)
        if p not in seen:
            seen[p] = 1
            out.append(p)
result = {"bin": folder.GetName() if folder else None, "paths": out}
"""


def bin_clip_paths(recursive=False, timeout=180.0):
    """Video file paths in the current Resolve bin, on EITHER backend (ADR-041). recursive=True also
    walks its sub-bins (for 'go through these bins'). Returns [] if the backend is unavailable - the
    shape every caller has always expected."""
    import resolve_op
    try:
        r = resolve_op.run(BIN_CLIPS_BODY, {"recursive": bool(recursive), "ext": list(VIDEO_EXT)},
                           timeout=timeout)
    except resolve_op.OpError:
        return []
    return (r or {}).get("paths") or []


if __name__ == "__main__":
    print(json.dumps(bin_clip_paths(recursive=("--recursive" in sys.argv))))
