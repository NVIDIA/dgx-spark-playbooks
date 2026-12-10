"""_batch_cut_body.py - operation bodies behind "cut these videos into segments inside Resolve".

Split into CUT (build a per-video sub-bin + timeline of segments, optionally QUEUE render jobs) and
START (kick the queued jobs off), because the polling loop between them needs to sleep and a body
cannot import time. The caller polls with _reframe/render's poll body.

os.makedirs for the output folder is CALLER-side work - the sandbox has no filesystem, and the render
settings only need the path as a string.

`project`/`resolve` injected by both backends. args:
  {"plan": [{"name": "<video>", "spans": [[a,b], ...]}, ...], "export": bool, "out_root": "<dir>",
   "out_dirs": {"<video>": "<dir>"}, "per_clip_timelines": bool}

per_clip_timelines is OPT-IN: default is ONE timeline per video with the segments as clips on it, which
already exports per segment (each render job carries its own MarkIn/MarkOut). Only when someone asks for
separate timelines - because they want to trim each chunk by hand - is it worth creating N timelines.
"""

CUT_BODY = '''
def _tc_label(sec):
    sec = int(round(float(sec)))
    return "%02d-%02d-%02d" % (sec // 3600, sec % 3600 // 60, sec % 60)

def _stem(n):
    return n.rsplit(".", 1)[0] if "." in n else n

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

mp = project.GetMediaPool()
root = mp.GetRootFolder()
by_name = {}
for c in _all_items(root):
    by_name[c.GetName() or ""] = c

def find(name):
    for n in by_name:
        if _stem(n) == name or name in n:
            return by_name[n]
    return None

export = bool(args.get("export"))
out_dirs = args.get("out_dirs") or {}
videos = 0
segs = 0
per_clip_timelines = 0
job_ids = []
skipped = []

for entry in (args.get("plan") or []):
    name = entry.get("name")
    spans = entry.get("spans") or []
    item = find(name) if name else None
    if not item or not spans:
        skipped.append(name)
        continue
    # Sub-bin named after the video. LOOK UP FIRST, create only if missing: AddSubFolder succeeds even
    # when a bin of that name already exists, so the old "create, and fall back to finding it if that
    # fails" order never found anything and quietly created a DUPLICATE bin on every run. Twenty-one
    # duplicates had accumulated in the tutorial project before this was spotted (2026-09-01).
    bin_ = None
    for s in (root.GetSubFolderList() or []):
        if (s.GetName() or "") == name:
            bin_ = s
            break
    if bin_ is None:
        bin_ = mp.AddSubFolder(root, name)
    if bin_:
        mp.SetCurrentFolder(bin_)
    fps = _fps(item)
    good = []
    for pair in spans:
        a = float(pair[0])
        b = float(pair[1])
        if b > a:
            good.append((a, b))

    # Existing timelines by name, gathered ONCE: every create below has to drop a same-named timeline
    # first or it returns None and the work is silently skipped (the lesson from this morning).
    existing = {}
    for i in range(1, project.GetTimelineCount() + 1):
        t = project.GetTimelineByIndex(i)
        if t:
            existing[t.GetName() or ""] = t

    if args.get("per_clip_timelines"):
        # OPT-IN: one timeline PER SEGMENT, named like the exported files (<video>_HH-MM-SS), so each
        # chunk can be trimmed by hand before rendering. Off by default - the default one-timeline-per-
        # video already exports per segment via MarkIn/MarkOut, so this is only worth the extra
        # timelines when someone actually wants to adjust each clip.
        made = 0
        for a, b in good:
            tlname = name + "_" + _tc_label(a)
            if tlname in existing:
                mp.DeleteTimelines([existing[tlname]])
            t1 = mp.CreateEmptyTimeline(tlname)
            if not t1:
                continue
            project.SetCurrentTimeline(t1)
            if not mp.AppendToTimeline([{"mediaPoolItem": item, "startFrame": int(round(a * fps)),
                                         "endFrame": int(round(b * fps))}]):
                continue
            made += 1
            if export:
                # Render the WHOLE of this one-clip timeline. Without this branch, asking for per-clip
                # timelines AND an export queued nothing and reported success - a silent no-op, which is
                # the failure class this file has already been bitten by twice.
                out_dir = out_dirs.get(name) or args.get("out_root") or ""
                resolve.OpenPage("deliver")
                project.SetCurrentRenderFormatAndCodec("mp4", "H264")
                project.SetRenderSettings({"TargetDir": out_dir, "CustomName": tlname,
                                           "SelectAllFrames": True})
                jid = project.AddRenderJob()
                if jid:
                    job_ids.append(jid)
        videos += 1
        segs += made
        per_clip_timelines += made
        mp.SetCurrentFolder(root)
        continue

    # Drop a prior run's timeline of the same name FIRST. Without this, re-running the cut after a
    # tutorial reset silently skipped every video: reset deletes the tour timelines but not the
    # <video>_cuts ones, so CreateEmptyTimeline hit a duplicate name, returned None, and the video was
    # dropped with no error - surfacing as "no clips found to cut" (found live 2026-09-01).
    tlname = name + "_cuts"
    if tlname in existing:
        mp.DeleteTimelines([existing[tlname]])
    tl = mp.CreateEmptyTimeline(tlname)
    if not tl:
        mp.SetCurrentFolder(root)
        skipped.append(name)
        continue
    project.SetCurrentTimeline(tl)
    infos = []
    for a, b in good:
        infos.append({"mediaPoolItem": item, "startFrame": int(round(a * fps)),
                      "endFrame": int(round(b * fps))})
    added = mp.AppendToTimeline(infos)
    videos += 1
    segs += len(added or [])
    if export and added:
        out_dir = out_dirs.get(name) or args.get("out_root") or ""
        project.SetCurrentTimeline(tl)
        resolve.OpenPage("deliver")
        project.SetCurrentRenderFormatAndCodec("mp4", "H264")
        items = tl.GetItemListInTrack("video", 1) or []
        for idx, it in enumerate(items):
            tc = _tc_label(good[idx][0]) if idx < len(good) else ("%03d" % (idx + 1))
            project.SetRenderSettings({
                "TargetDir": out_dir,
                "CustomName": name + "_" + tc,
                "MarkIn": int(it.GetStart()),
                "MarkOut": int(it.GetEnd()) - 1,
                "SelectAllFrames": False,
            })
            jid = project.AddRenderJob()
            if jid:
                job_ids.append(jid)
    mp.SetCurrentFolder(root)

result = {"videos": videos, "segments": segs, "job_ids": job_ids, "skipped": skipped,
          "per_clip_timelines": per_clip_timelines}
'''

START_JOBS_BODY = '''
ids = args.get("job_ids") or []
# Positional, not isInteractiveMode=False: the pure-Python API's PyFunctionCall takes no kwargs (ADR-044).
started = project.StartRendering(ids, False) if ids else False
result = {"started": bool(started), "count": len(ids)}
'''

POLL_JOBS_BODY = '''
done = 0
pending = 0
for jid in (args.get("job_ids") or []):
    st = (project.GetRenderJobStatus(jid) or {}).get("JobStatus")
    if st == "Complete":
        done += 1
    elif st in ("Failed", "Cancelled"):
        pass
    else:
        pending += 1
result = {"done": done, "pending": pending}
'''
