"""
Body string executed inside Resolve to color media pool clips by prep status.

  Green  = visual index + transcript   (fully prepped — our pipeline)
  Violet = visual index only           (our pipeline, no transcript)
  Navy   = transcript only             (our pipeline, no visual index)
  Teal   = Resolve AI analysis only    (native Resolve AI, no our-pipeline data)
  (no change) = not prepped at all

Called via resolve_op after prep completes, or standalone via push_prep_status_colors().
"""

PREP_COLOR_BODY = r"""
import os

ROOT      = r"{root}"
IDX_DIR   = os.path.join(ROOT, "data", "index")
TRANS_DIR = os.path.join(ROOT, "data", "transcripts")
AI_DIR    = os.path.join(ROOT, "data", "resolve_ai")

def _stem(path):
    return os.path.splitext(os.path.basename(path))[0]

def _clip_color(path):
    s = _stem(path)
    has_v = os.path.exists(os.path.join(IDX_DIR, s + "_index.json"))
    has_t = os.path.exists(os.path.join(TRANS_DIR, s + ".json"))
    has_ai = os.path.exists(os.path.join(AI_DIR, s + ".json"))
    if has_v and has_t:        return "Green"
    if has_v:                  return "Violet"
    if has_t:                  return "Navy"
    if has_ai:                 return "Teal"
    return None

def _color_folder(folder):
    colored = 0
    for clip in (folder.GetClipList() or []):
        path = clip.GetClipProperty("File Path") or ""
        if not path:
            continue
        color = _clip_color(path)
        if color:
            clip.SetClipColor(color)
            colored += 1
    for sub in (folder.GetSubFolderList() or []):
        colored += _color_folder(sub)
    return colored

proj   = resolve.GetProjectManager().GetCurrentProject()
pool   = proj.GetMediaPool() if proj else None
root_f = pool.GetRootFolder() if pool else None

if root_f:
    n = _color_folder(root_f)
    result = {{"ok": True, "colored": n,
               "message": f"Colored {{n}} clip(s): Green=fully prepped, Violet=visual only, Navy=transcript only, Teal=Resolve AI only"}}
else:
    result = {{"ok": False, "error": "No open project in Resolve"}}
"""
