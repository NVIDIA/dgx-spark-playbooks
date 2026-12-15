"""content_bins_resolve.py - turn a content-extract plan into Resolve structure + exports.

Plan JSON (from tools/content_extract.py):
  {"length":300,"unit":"frames","categories":[
     {"label":"gaming-fast","clips":[{"video":<stem>,"start_frame":F,"end_frame":F,"name":<file stem>},...]},...]}

Per asset type: a media-pool BIN named after it, holding a TIMELINE (also named after it) of the matching
clips LINKED to their source media across all videos, back-to-back. With --export, each clip renders out
to data/extracts/<label>/<name>.mp4 (name already = <source>_<contenttype>_<stamp>). Run under x64 shim.

  python312-x64/python.exe resolve_bridge/content_bins_resolve.py --plan data/index/content_plan.json --export
"""
import os
import sys
import json
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from connect import get_resolve

EXTRACTS_DIR = os.path.join(os.path.dirname(HERE), "data", "extracts")


def _all_items(folder):
    items = list(folder.GetClipList() or [])
    for s in (folder.GetSubFolderList() or []):
        items += _all_items(s)
    return items


def _fps(item):
    for prop in ("FPS", "Frame rate"):
        try:
            v = float(item.GetClipProperty(prop))
            if v > 0:
                return v
        except (TypeError, ValueError):
            pass
    return 29.97


def _queue_one(r, p, tl, name, out_dir):
    """Queue ONE render job for a single-clip timeline -> out_dir/<name>.mp4. Returns 1 if queued."""
    os.makedirs(out_dir, exist_ok=True)
    p.SetCurrentTimeline(tl)
    r.OpenPage("deliver")
    p.SetCurrentRenderFormatAndCodec("mp4", "H264")
    items = tl.GetItemListInTrack("video", 1) or []
    if not items:
        return 0
    it = items[0]
    p.SetRenderSettings({"TargetDir": out_dir, "CustomName": name,
                         "MarkIn": int(it.GetStart()), "MarkOut": int(it.GetEnd()) - 1,
                         "SelectAllFrames": False})
    return p.AddRenderJob() or None       # the render job id (str), or None if it didn't queue


def _await_jobs(p, job_ids, timeout):
    """Poll each render job to terminal status - robust vs IsRenderingInProgress(), which can stay True
    after the files are done and hang the wait forever. Returns the count that Completed."""
    remaining = set(job_ids)
    done = 0
    t0 = time.time()
    while remaining and time.time() - t0 < timeout:
        for jid in list(remaining):
            st = (p.GetRenderJobStatus(jid) or {}).get("JobStatus")
            if st in ("Complete", "Failed", "Cancelled"):
                remaining.discard(jid)
                if st == "Complete":
                    done += 1
        if remaining:
            time.sleep(2)
    return done


def run(plan, export=False, out_root=None):
    r = get_resolve()
    p = r.GetProjectManager().GetCurrentProject()
    mp = p.GetMediaPool()
    root = mp.GetRootFolder()
    out_root = out_root or EXTRACTS_DIR
    by_name = {(c.GetName() or ""): c for c in _all_items(root)}

    def find(name):
        for n, c in by_name.items():
            if os.path.splitext(n)[0] == name or name in n:
                return c
        return None

    def get_bin(label):
        for s in (root.GetSubFolderList() or []):     # REUSE an existing bin (AddSubFolder can duplicate)
            if (s.GetName() or "") == label:
                return s
        return mp.AddSubFolder(root, label)            # create only if none exists

    def fresh_timeline(label):
        # Resolve refuses a duplicate timeline name -> delete a prior same-named timeline first so
        # re-runs REPLACE cleanly (these are auto-generated asset timelines). Fall back to a suffix.
        dups = [t for i in range(1, p.GetTimelineCount() + 1)
                for t in [p.GetTimelineByIndex(i)] if t and (t.GetName() or "") == label]
        if dups:
            try:
                mp.DeleteTimelines(dups)
            except Exception:
                pass
        tl = mp.CreateEmptyTimeline(label)
        if tl:
            return tl
        for k in range(2, 50):
            tl = mp.CreateEmptyTimeline(f"{label} {k}")
            if tl:
                return tl
        return None

    cats_made = 0
    clips_total = 0
    timelines = 0
    job_ids = []
    for cat in plan.get("categories", []):
        label = cat.get("label")
        clips = cat.get("clips") or []
        if not label or not clips:
            continue
        bin_ = get_bin(label)
        made_here = 0
        for clip in clips:
            item = find(clip.get("video", ""))
            if not item:
                continue
            name = clip.get("name") or f"{clip.get('video', 'clip')}_{label}"
            if bin_:
                mp.SetCurrentFolder(bin_)              # each clip's timeline lands in the asset-type bin
            tl = fresh_timeline(name)                  # ONE timeline per clip, named after the clip
            if not tl:
                continue
            p.SetCurrentTimeline(tl)
            added = mp.AppendToTimeline([{"mediaPoolItem": item, "startFrame": int(clip["start_frame"]),
                                          "endFrame": int(clip["end_frame"])}])
            if not added:
                continue
            made_here += 1
            timelines += 1
            clips_total += 1
            if export:
                jid = _queue_one(r, p, tl, name, os.path.join(out_root, label))
                if jid:
                    job_ids.append(jid)
        if made_here:
            cats_made += 1
        mp.SetCurrentFolder(root)

    rendered = 0
    if export and job_ids:
        p.StartRendering(job_ids, False)   # positional: the pure-Python API takes no kwargs (ADR-044)
        rendered = _await_jobs(p, job_ids, timeout=14400)
    return {"categories": cats_made, "clips": clips_total, "timelines": timelines,
            "queued": len(job_ids), "rendered": rendered, "out_root": out_root if export else None}


if __name__ == "__main__":
    pf = sys.argv[sys.argv.index("--plan") + 1] if "--plan" in sys.argv else None
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    plan = json.load(open(pf, encoding="utf-8")) if pf and os.path.exists(pf) else {}
    print(json.dumps(run(plan, export=("--export" in sys.argv), out_root=out), indent=2))
