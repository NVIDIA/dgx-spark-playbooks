"""analyze_slate.py - Resolve's native Slate detection (AnalyzeForSlate) + rename-by-slate.

VERIFIED LIVE 2026-09-21 against a real slated clip (user-supplied SlateTest.mp4): AnalyzeForSlate()
does NOT read/OCR the slate's text - checked exhaustively (GetClipProperty() bulk + per-key,
GetMetadata(), GetThirdPartyMetadata(), after a project save, repeated across two separate runs with
different marker colors) and every one of them is empty. All it does is drop a marker (name/note
"Detected Slate") spanning the frames where a slate was detected in frame. So reading the slate's
actual content requires a second step this module also does: extract a frame from within the marker's
span and read it with this project's own vision model (same one prep_media already uses) - confirmed
live, gemma4:12b correctly transcribed a real slate ("WESTERN HORIZON" / "123 13" / a partially cut-off
third line) once called the same way tools/content_classify.py already does (Ollama's native /api/chat
with think:False - the OpenAI-compat client route silently routed the whole answer into a separate
`reasoning` field and got truncated by max_tokens before ever writing to `content`, the exact
"thinking model" trap content_classify.py already has a documented guard for).

ONE BODY PER STEP (ADR-043/044 pattern), rather than one giant body, because step 2 (the VLM read)
happens on the ARM64 caller side, not inside the Resolve sandbox - the sandbox blocks all imports,
so it can't itself call Ollama.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))

# ---- Step 1: run AnalyzeForSlate on ONE clip, read back the marker Resolve drops (there's at most
# one "Detected Slate" marker per analysis - this project overwrites/replaces on re-run, matching the
# live behavior observed: the second test run left exactly one marker, not two).
ANALYZE_BODY = """
def _stem(name):
    n = (name or "").replace("\\\\", "/").rsplit("/", 1)[-1]
    return n.rsplit(".", 1)[0] if "." in n else n

def _duration_s(c, fps):
    # Frames/FPS, same reasoning as resolve_bridge/bin_clips_meta.py's _duration_s.
    try:
        fr = c.GetClipProperty("Frames")
        if fr and fps:
            return round(float(fr) / float(fps), 3)
    except Exception:
        pass
    return None

mp = project.GetMediaPool()
folder = mp.GetCurrentFolder()
clips = (folder.GetClipList() or []) if folder else []
target_name = args.get("name")
clip = None
for c in clips:
    if c.GetName() == target_name or _stem(c.GetName()) == _stem(target_name or ""):
        clip = c
        break
if clip is None:
    result = {"error": "clip not found in the current Media Pool folder: " + str(target_name)}
else:
    fps = clip.GetClipProperty("FPS")
    file_path = clip.GetClipProperty("File Path")
    duration_s = _duration_s(clip, fps)
    ok = clip.AnalyzeForSlate(resolve.MARKER_BLUE)
    if not ok:
        result = {"error": "AnalyzeForSlate returned False", "clip": clip.GetName()}
    else:
        markers = clip.GetMarkers() or {}
        slate_marker = None
        for frame_id, m in markers.items():
            if (m.get("name") or "").lower() == "detected slate" or (m.get("note") or "").lower() == "detected slate":
                slate_marker = {"frame": int(frame_id), "duration": m.get("duration") or 1}
                break
        result = {"clip": clip.GetName(), "fps": fps, "file_path": file_path, "duration_s": duration_s,
                   "slate_detected": slate_marker is not None,
                   "marker_frame": (slate_marker["frame"] if slate_marker else None),
                   "marker_duration": (slate_marker["duration"] if slate_marker else None)}
"""

# ---- Step 3 (after the caller does the VLM read in between): rename the clip.
RENAME_BODY = """
def _stem(name):
    n = (name or "").replace("\\\\", "/").rsplit("/", 1)[-1]
    return n.rsplit(".", 1)[0] if "." in n else n

mp = project.GetMediaPool()
folder = mp.GetCurrentFolder()
clips = (folder.GetClipList() or []) if folder else []
target_name = args.get("name")
new_name = args.get("new_name")
clip = None
for c in clips:
    if c.GetName() == target_name or _stem(c.GetName()) == _stem(target_name or ""):
        clip = c
        break
if clip is None:
    result = {"error": "clip not found in the current Media Pool folder: " + str(target_name)}
else:
    old_name = clip.GetName()
    ok = clip.SetName(new_name)
    result = {"ok": bool(ok), "old_name": old_name, "new_name": clip.GetName()}
"""


def analyze(name, backend=None, timeout=45.0):
    """Run AnalyzeForSlate on ONE clip, return {clip, fps, file_path, duration_s, slate_detected,
    marker_frame, marker_duration} or {error}. slate_detected=False (with marker_frame=None) is a
    normal result, not an error - callers fall back to a full-clip description in that case. One
    clip per call, same reasoning as transcribe_native.py."""
    import resolve_op
    try:
        return resolve_op.run(ANALYZE_BODY, {"name": name}, backend=backend, timeout=timeout)
    except resolve_op.OpError as e:
        return {"error": str(e)}


def rename(name, new_name, backend=None, timeout=20.0):
    """SetName() on ONE clip. Returns {ok, old_name, new_name} or {error}."""
    import resolve_op
    try:
        return resolve_op.run(RENAME_BODY, {"name": name, "new_name": new_name}, backend=backend, timeout=timeout)
    except resolve_op.OpError as e:
        return {"error": str(e)}


if __name__ == "__main__":
    import json
    name = sys.argv[1] if len(sys.argv) > 1 else None
    print(json.dumps(analyze(name)))
