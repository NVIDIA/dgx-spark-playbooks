"""batch_cut_resolve.py - cut media-pool clips into ADJUSTABLE segments, organized into a SUB-BIN per
video, in DaVinci Resolve. Reads a plan JSON [{"name","spans":[[in_s,out_s],...]}] the arm64 agent
computed (time/size/scene). For each video: make a sub-bin named after it, and a timeline of the
segments as sequential clips you can trim/roll (adjust the boundaries). Run under the x64 shim.

  python312-x64/python.exe resolve_bridge/batch_cut_resolve.py --plan data/index/cut_plan.json
"""
import os
import sys
import json
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from connect import get_resolve

CUTS_DIR = os.path.join(os.path.dirname(HERE), "data", "cuts")


def _tc_label(sec):
    sec = int(round(float(sec)))
    return f"{sec // 3600:02d}-{sec % 3600 // 60:02d}-{sec % 60:02d}"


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


def _queue_renders(r, p, tl, spans, out_dir, stem):
    """Queue one render job per segment on `tl`, each -> out_dir/<stem>_<tc>.<ext>, named by the
    segment's SOURCE start timecode. Returns the list of render job IDs. Actual render is StartRendering."""
    os.makedirs(out_dir, exist_ok=True)
    p.SetCurrentTimeline(tl)
    r.OpenPage("deliver")
    p.SetCurrentRenderFormatAndCodec("mp4", "H264")
    items = tl.GetItemListInTrack("video", 1) or []
    ids = []
    for idx, it in enumerate(items):
        tc = _tc_label(spans[idx][0]) if idx < len(spans) else f"{idx + 1:03d}"
        p.SetRenderSettings({
            "TargetDir": out_dir,
            "CustomName": f"{stem}_{tc}",
            "MarkIn": int(it.GetStart()),
            "MarkOut": int(it.GetEnd()) - 1,
            "SelectAllFrames": False,
        })
        jid = p.AddRenderJob()
        if jid:
            ids.append(jid)
    return ids


def _await_jobs(p, job_ids, timeout):
    """Poll each render job to terminal status - robust vs IsRenderingInProgress() hanging after files
    are done. Returns the count that Completed."""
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


def run(plan, export=False, out_root=None, timeout=7200.0, poll_s=2.0, per_clip_timelines=False):
    """Cut each planned video into a per-video sub-bin + timeline of segments; optionally render each
    segment out to a file.

    Runs on EITHER backend (ADR-041) via _batch_cut_body. The cut+queue is ONE crossing; StartRendering
    is a second; the poll loop lives here because a body cannot sleep. Output directories are created
    HERE - the sandbox has no filesystem, and the render settings only need the path as a string.
    """
    import resolve_op
    from _batch_cut_body import CUT_BODY, START_JOBS_BODY, POLL_JOBS_BODY

    out_root = out_root or CUTS_DIR
    out_dirs = {}
    if export:
        for entry in plan:
            nm = entry.get("name")
            if nm:
                d = os.path.join(out_root, nm)
                os.makedirs(d, exist_ok=True)
                out_dirs[nm] = d

    try:
        with resolve_op.Session() as sess:
            cut = sess.run(CUT_BODY, {"plan": plan, "export": bool(export), "out_root": out_root,
                                      "out_dirs": out_dirs,
                                      "per_clip_timelines": bool(per_clip_timelines)}, timeout=1800) or {}
            job_ids = cut.get("job_ids") or []
            rendered = 0
            if export and job_ids:
                sess.run(START_JOBS_BODY, {"job_ids": job_ids}, timeout=120)
                t0 = time.time()
                while time.time() - t0 < timeout:
                    time.sleep(poll_s)
                    st = sess.run(POLL_JOBS_BODY, {"job_ids": job_ids}, timeout=120) or {}
                    rendered = st.get("done", 0)
                    if not st.get("pending"):
                        break
            return {"videos": cut.get("videos", 0), "segments": cut.get("segments", 0),
                    "queued": len(job_ids), "rendered": rendered,
                    "skipped": cut.get("skipped") or [],
                    "per_clip_timelines": cut.get("per_clip_timelines", 0),
                    "out_root": out_root if export else None}
    except resolve_op.OpError as e:
        return {"error": str(e)}


if __name__ == "__main__":
    pf = sys.argv[sys.argv.index("--plan") + 1] if "--plan" in sys.argv else None
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    plan = json.load(open(pf, encoding="utf-8")) if pf and os.path.exists(pf) else []
    print(json.dumps(run(plan, export=("--export" in sys.argv), out_root=out), indent=2))
