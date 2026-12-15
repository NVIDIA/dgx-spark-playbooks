"""_reframe_all_body.py - the operation body behind "reframe this to every ratio, subject-tracked".

Split deliberately at ONE RATIO per crossing (ADR-041): the caller loops the ratios, because the two
things between ratios cannot live in a body - the 8s Neural-Engine settle (a body cannot sleep, no
imports) and the render (its own start/poll pair). Keeping the loop outside also means the per-ratio
progress ticks the UI polls stay on the arm64 side where the progress file lives.

Needs smartreframe.REFRAME_SRC as a prelude. `project` is injected by both backends.
args: {ratio, height, name, clip_name?, start_s?, duration_s?, source_timeline_name?}

Source resolution order:
  1. source_timeline_name → iterate all clips from that named timeline (multi-clip reframe)
  2. clip_name → find that clip in the media pool
  3. no name → media-pool selection → sole clip in open bin

NESTED_RATIO_BODY (fast path, ADR-pending 2026-09-21): instead of iterating every clip on the source
timeline and reframing each one, nest the WHOLE source timeline into the new target-ratio timeline as
ONE item (Timeline.GetMediaPoolItem() -> AppendToTimeline), then run set_timeline_resolution +
reframe_item ONCE on that single nested item. scaleToCrop + SmartReframe both operate correctly on a
nested-timeline item exactly as on a raw clip (live-verified). One SmartReframe call per ratio instead
of one per clip - much faster on a multi-clip timeline, at the cost of tracking the WHOLE nest as one
composite rather than re-centering per shot. args: {ratio, height, name, source_timeline_name}
(source_timeline_name is required - the fast path only makes sense from an existing edited timeline).
"""

RATIO_BODY = '''
VIDEO_EXT = (".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi")

def _is_video(c):
    n = (c.GetName() or "").lower()
    return ("." + n.rsplit(".", 1)[-1]) in VIDEO_EXT if "." in n else False

def _walk(f):
    items = list(f.GetClipList() or [])
    for s in (f.GetSubFolderList() or []):
        items += _walk(s)
    return items

def _resolve_clip_target(mp, clip_name):
    """Find a single CLIP target (original logic). Returns (item, note) or (None, reason)."""
    if clip_name:
        for c in _walk(mp.GetRootFolder()):
            if _is_video(c) and clip_name in (c.GetName() or ""):
                return c, None
    try:
        sel = [c for c in (mp.GetSelectedClips() or []) if _is_video(c)]
    except Exception:
        sel = []
    if sel:
        return sel[0], ("used the first of %d selected clips" % len(sel) if len(sel) > 1 else None)
    f = mp.GetCurrentFolder()
    binv = [c for c in (f.GetClipList() or []) if _is_video(c)] if f else []
    if len(binv) == 1:
        return binv[0], "used the only clip in the open bin '%s'" % f.GetName()
    if len(binv) > 1:
        return None, "the open bin '%s' has %d clips - select ONE (or name it)" % (f.GetName(), len(binv))
    return None, "no clip selected or named, and the open bin has no clips - select a clip in Resolve"

def _clip_fps(item):
    """SOURCE fps - clipInfo frames are source frames, NOT timeline frames."""
    for prop in ("FPS", "Frame rate"):
        try:
            v = float(item.GetClipProperty(prop))
            if v > 0:
                return v
        except (TypeError, ValueError):
            pass
    return 29.97

def _timeline_clips_info(tl):
    """Extract AppendToTimeline-compatible dicts from a timeline's video track 1.
    GetLeftOffset() = source frames trimmed from clip head = source in-point.
    GetDuration() is in timeline frames; same as source frames when fps matches."""
    infos = []
    for it in (tl.GetItemListInTrack("video", 1) or []):
        mpi = it.GetMediaPoolItem()
        if not mpi:
            continue
        try:
            left = int(it.GetLeftOffset() or 0)
            dur = int(it.GetDuration() or 0)
            infos.append({"mediaPoolItem": mpi, "startFrame": left, "endFrame": left + dur})
        except Exception:
            infos.append({"mediaPoolItem": mpi})
    return infos

mp = project.GetMediaPool()
ratio = args["ratio"]
name = args["name"]
source_tl_name = args.get("source_timeline_name")

# Drop a prior run's timeline of the same name so re-running is idempotent
for i in range(1, project.GetTimelineCount() + 1):
    t = project.GetTimelineByIndex(i)
    if t and t.GetName() == name:
        mp.DeleteTimelines([t])
        break

if source_tl_name:
    # ── TIMELINE SOURCE: iterate every clip from the named timeline ──────────
    # "current" sentinel = whatever timeline is open right now in Resolve
    if source_tl_name == "current":
        src_tl = project.GetCurrentTimeline()
        if src_tl is None:
            result = {"error": "No timeline is currently open in Resolve — open a timeline first"}
        else:
            source_tl_name = src_tl.GetName()
    else:
        src_tl = None
        for i in range(1, project.GetTimelineCount() + 1):
            t = project.GetTimelineByIndex(i)
            if t and t.GetName() == source_tl_name:
                src_tl = t
                break
        if src_tl is None:
            # Name not matched exactly - fall back to whatever is currently open in Resolve.
            # "the selected timeline" and "the current timeline" mean the same thing to the user;
            # a name mismatch (typo, partial match, case) should not silently reframe the wrong clip.
            src_tl = project.GetCurrentTimeline()
            if src_tl is not None:
                source_tl_name = src_tl.GetName()
            else:
                result = {"error": "Timeline '%s' not found and no timeline is currently open in Resolve" % source_tl_name}

    if src_tl is not None:
        clips_info = _timeline_clips_info(src_tl)
        if not clips_info:
            result = {"error": "Timeline '%s' has no video clips on track 1" % source_tl_name}
        else:
            tl = mp.CreateEmptyTimeline(name)
            if not tl:
                result = {"error": "CreateEmptyTimeline returned None - is a real project open?"}
            else:
                project.SetCurrentTimeline(tl)
                added = mp.AppendToTimeline(clips_info)
                if not added:
                    result = {"error": "AppendToTimeline added nothing from '%s'" % source_tl_name}
                else:
                    backend = None
                    for it in (tl.GetItemListInTrack("video", 1) or []):
                        backend = reframe_item(project, it, target_ratio=ratio,
                                               height=int(args.get("height") or 1080), mode="smart")
                    result = {"backend": backend, "timeline": name,
                              "source_timeline": source_tl_name, "clip_count": len(clips_info)}
else:
    # ── NO EXPLICIT SOURCE: selected clip in media pool → current open timeline ──────────────
    # Priority: if the user has a clip selected in the media pool, use that clip.
    # If nothing is selected, use whatever timeline is currently open in Resolve.
    # Never fall to "sole clip in bin" or any other guess.
    item, note = _resolve_clip_target(mp, args.get("clip_name"))
    if item is None:
        # Nothing selected in media pool - try current open timeline instead
        src_tl = project.GetCurrentTimeline()
        if src_tl is not None:
            source_tl_name = src_tl.GetName()
            # Re-route to timeline path: set source_tl_name and fall through
            clips_info = _timeline_clips_info(src_tl)
            if not clips_info:
                result = {"error": "Current timeline '%s' has no video clips on track 1" % source_tl_name}
            else:
                tl = mp.CreateEmptyTimeline(name)
                if not tl:
                    result = {"error": "CreateEmptyTimeline returned None - is a real project open?"}
                else:
                    project.SetCurrentTimeline(tl)
                    added = mp.AppendToTimeline(clips_info)
                    if not added:
                        result = {"error": "AppendToTimeline added nothing from current timeline '%s'" % source_tl_name}
                    else:
                        backend = None
                        for it in (tl.GetItemListInTrack("video", 1) or []):
                            backend = reframe_item(project, it, target_ratio=ratio,
                                                   height=int(args.get("height") or 1080), mode="smart")
                        result = {"backend": backend, "timeline": name,
                                  "source_timeline": source_tl_name, "clip_count": len(clips_info)}
            item = None  # handled above, skip clip path
        else:
            result = {"error": note}
    if item is None and "result" not in dir():
        result = {"error": "no clip selected and no timeline open — select a clip or open a timeline in Resolve"}
    else:
        tl = mp.CreateEmptyTimeline(name)
        if not tl:
            result = {"error": "CreateEmptyTimeline returned None - is a real project open (not Untitled)?"}
        else:
            project.SetCurrentTimeline(tl)
            fps = _clip_fps(item)
            info = {"mediaPoolItem": item}
            if args.get("start_s") is not None:
                info["startFrame"] = int(float(args["start_s"]) * fps)
                info["endFrame"] = int((float(args["start_s"]) + float(args.get("duration_s") or 8.0)) * fps)
            added = mp.AppendToTimeline([info])
            if not added:
                result = {"error": "AppendToTimeline added nothing"}
            else:
                backend = None
                for it in (tl.GetItemListInTrack("video", 1) or []):
                    backend = reframe_item(project, it, target_ratio=ratio,
                                           height=int(args.get("height") or 1080), mode="smart")
                result = {"backend": backend, "timeline": name, "clip": item.GetName(),
                          "fps": fps, "note": note}
'''

NESTED_RATIO_BODY = '''
mp = project.GetMediaPool()
ratio = args["ratio"]
name = args["name"]
source_tl_name = args["source_timeline_name"]

# Drop a prior run's timeline of the same name so re-running is idempotent
for i in range(1, project.GetTimelineCount() + 1):
    t = project.GetTimelineByIndex(i)
    if t and t.GetName() == name:
        mp.DeleteTimelines([t])
        break

if source_tl_name == "current":
    src_tl = project.GetCurrentTimeline()
    if src_tl is not None:
        source_tl_name = src_tl.GetName()
else:
    src_tl = None
    for i in range(1, project.GetTimelineCount() + 1):
        t = project.GetTimelineByIndex(i)
        if t and t.GetName() == source_tl_name:
            src_tl = t
            break
    if src_tl is None:
        # Name not matched - "the current timeline" means the same thing to the user; a typo/case
        # mismatch should not silently nest the wrong timeline.
        src_tl = project.GetCurrentTimeline()
        if src_tl is not None:
            source_tl_name = src_tl.GetName()

if src_tl is None:
    result = {"error": "Timeline '%s' not found and no timeline is currently open in Resolve" % source_tl_name}
else:
    src_mpi = src_tl.GetMediaPoolItem()
    if src_mpi is None:
        result = {"error": "Timeline '%s' has no corresponding media pool item to nest (unexpected)" % source_tl_name}
    else:
        tl = mp.CreateEmptyTimeline(name)
        if not tl:
            result = {"error": "CreateEmptyTimeline returned None - is a real project open?"}
        else:
            project.SetCurrentTimeline(tl)
            added = mp.AppendToTimeline([{"mediaPoolItem": src_mpi}])
            if not added:
                result = {"error": "AppendToTimeline could not nest '%s' - is it a real timeline with clips?" % source_tl_name}
            else:
                items = tl.GetItemListInTrack("video", 1) or []
                if not items:
                    result = {"error": "Nested '%s' but the new timeline has no video item on track 1" % source_tl_name}
                else:
                    backend = reframe_item(project, items[0], target_ratio=ratio,
                                           height=int(args.get("height") or 1080), mode="smart")
                    result = {"backend": backend, "timeline": name,
                              "source_timeline": source_tl_name, "nested": True}
'''
