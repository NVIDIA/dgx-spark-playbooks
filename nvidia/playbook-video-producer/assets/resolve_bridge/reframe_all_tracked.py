"""
reframe_all_tracked.py - reframe ONE clip/moment to ALL delivery ratios, each SUBJECT-TRACKED.

This is the point of the product: find a moment, then export it to every aspect ratio with
SmartReframe keeping the subject in frame. SmartReframe is ratio-agnostic - for each target ratio we
set a timeline at that resolution, fill, SmartReframe (Neural Engine tracking), and render. Runs under
the x64 shim with Resolve open + External scripting = Local.

  python312-x64/python.exe resolve_bridge/reframe_all_tracked.py --start 3093 --dur 8
"""
from __future__ import annotations
import os
import sys
import json
import time

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from connect import get_resolve
import smartreframe
from resolve_highlights import _find_item
import model_config
try:
    import progress as _progress          # per-ratio ticks into the shared status file (UI polls it)
except Exception:
    _progress = None

import output_paths as _op
RENDER_DIR = os.path.join(os.path.abspath(os.path.join(HERE, "..")), "data", "resolve_render")
PUBLISH_DIR = _op.publish_dir()   # reads data/settings.json "publish_dir" if user has changed it

# (ratio, output height) — portrait ratios render tall, landscape/square render at 1080 tall.
RATIOS = [("9:16", 1920), ("1:1", 1080), ("16:9", 1080), ("4:3", 1080), ("21:9", 1080)]


def SOCIAL_FORMATS():  # noqa: N802 - kept UPPER_CASE, was a module-level constant callers already use
    """[(ratio, height, platform_name), ...] for social=true reframe mode - user-editable at runtime via
    the 'social_formats' setting (model_config.py, ADR-055's get_setting/set_setting/'/set' surface), so
    "add a Pinterest size" doesn't need a code change. Called as SOCIAL_FORMATS() everywhere it's used;
    re-reads model_config's mtime-cache each call, so an edit takes effect on the NEXT reframe."""
    return model_config.social_formats()


VIDEO_EXT = (".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi")


def _is_video(c):
    return os.path.splitext((c.GetName() or "").lower())[1] in VIDEO_EXT


def _walk(f):
    items = list(f.GetClipList() or [])
    for s in (f.GetSubFolderList() or []):
        items += _walk(s)
    return items


def _resolve_target(mp, clip_name=None):
    """Which clip to reframe, in order of intent - NO silent CESvideoplayback fallback:
    1) an explicitly named clip, 2) the highlighted media-pool selection, 3) the only clip in the open
    bin. Returns (item, note) or (None, reason-to-tell-the-user)."""
    if clip_name:
        for c in _walk(mp.GetRootFolder()):
            if _is_video(c) and clip_name in (c.GetName() or ""):
                return c, None
    try:
        sel = [c for c in (mp.GetSelectedClips() or []) if _is_video(c)]
    except Exception:
        sel = []
    if sel:
        return sel[0], (f"used the first of {len(sel)} selected clips" if len(sel) > 1 else None)
    f = mp.GetCurrentFolder()
    binv = [c for c in (f.GetClipList() or []) if _is_video(c)] if f else []
    if len(binv) == 1:
        return binv[0], f"used the only clip in the open bin '{f.GetName()}'"
    if len(binv) > 1:
        return None, f"the open bin '{f.GetName()}' has {len(binv)} clips - select ONE (or name it)"
    return None, "no clip selected or named, and the open bin has no clips - select a clip in Resolve"


def _timeline_fps(tl):
    try:
        return float(tl.GetSetting("timelineFrameRate") or 0) or 24.0
    except Exception:
        return 24.0


def _clip_fps(item):
    """SOURCE clip fps - AppendToTimeline's startFrame/endFrame are in SOURCE frames, NOT timeline
    frames. The clip is 29.97 while the timeline is 24, so using timeline fps put every timecode at
    ~80% of the intended time (missed the robot). Use the media item's own fps."""
    for prop in ("FPS", "Frame rate"):
        try:
            v = float(item.GetClipProperty(prop))
            if v > 0:
                return v
        except (TypeError, ValueError):
            pass
    return 29.97


def _render(p, r, name, ratio):
    os.makedirs(RENDER_DIR, exist_ok=True)
    cust = "tracked_" + ratio.replace(":", "x")
    r.OpenPage("deliver")
    p.SetCurrentRenderFormatAndCodec("mp4", "H264")
    p.SetRenderSettings({"TargetDir": RENDER_DIR, "CustomName": cust, "SelectAllFrames": True})
    try:
        p.DeleteAllRenderJobs()
    except Exception:
        pass
    jid = p.AddRenderJob()
    p.StartRendering([jid], False)   # positional: the pure-Python API takes no kwargs (ADR-044)
    t0 = time.time()
    while p.IsRenderingInProgress() and time.time() - t0 < 120:
        time.sleep(2)
    st = p.GetRenderJobStatus(jid) if jid else None
    return {"status": st.get("JobStatus") if st else None,
            "output": os.path.join(RENDER_DIR, cust + ".mp4")}


def _resolve_source_timeline_name(source_timeline):
    """Resolve a source_timeline arg (the 'current' sentinel, or an explicit name that might not match
    exactly) to the REAL Resolve timeline name, via the same lookup+fallback the operation bodies use.

    LIVE BUG FOUND 2026-09-22: prefix used to be set to the raw `source_timeline` STRING - when the
    caller passed the 'current' sentinel (no explicit name given), every new timeline got named
    'current_9x16' etc instead of the actually-open timeline's real name ('Spark_9x16'). The bodies
    themselves always resolved the sentinel correctly (that's what actually reframes the right thing) -
    only the Python-side NAMING never looked at the resolved result. Costs one small round-trip before
    the ratio loop starts; pays for itself the first time someone doesn't name the timeline explicitly.
    """
    import resolve_op
    body = '''
name = args.get("name")
tl = None
if name and name != "current":
    for i in range(1, project.GetTimelineCount() + 1):
        t = project.GetTimelineByIndex(i)
        if t and t.GetName() == name:
            tl = t
            break
if name == "current":
    tl = project.GetCurrentTimeline()
result = {"name": tl.GetName() if tl else None}
'''
    try:
        with resolve_op.Session() as sess:
            res = sess.run(body, {"name": source_timeline}, timeout=60)
    except resolve_op.OpError:
        raise
    if not (res or {}).get('name'):
        raise resolve_op.OpError(f"Source timeline '{source_timeline}' was not found; nothing was reframed")
    return res['name']


def reframe_all(start_s=None, duration_s=8.0, clip_name=None,
                ratios=RATIOS, render=True,
                source_timeline=None, social=False, output_dir=None) -> dict:
    """Reframe a clip or timeline to delivery ratios, each subject-tracked, and render each.

    source_timeline: name of an existing Resolve timeline whose clips are iterated as source.
                     When set, clip_name / start_s / duration_s are ignored.
    social=True:     use SOCIAL_FORMATS (platform-named timelines) and render to PUBLISH_DIR.
    output_dir:      render destination; defaults to PUBLISH_DIR (social) or RENDER_DIR (standard).

    Runs on EITHER backend (ADR-041). ONE crossing per ratio via _reframe_all_body.RATIO_BODY; the loop,
    the 8s Neural-Engine settle and the render stay out here because a body cannot sleep and the render
    is its own start/poll pair.
    """
    import resolve_op
    from _reframe_all_body import RATIO_BODY
    import resolve_highlights

    if social:
        formats = SOCIAL_FORMATS()   # list of (ratio, height, platform_name)
        render_dir = output_dir or PUBLISH_DIR
    else:
        formats = [(r, h, None) for (r, h) in ratios]
        render_dir = output_dir or RENDER_DIR

    os.makedirs(render_dir, exist_ok=True)

    # Derive a label prefix for timeline names (social AND non-social) - resolve a 'current' sentinel
    # (or a name Resolve will fuzzy-fallback on) to the REAL timeline name (see
    # _resolve_source_timeline_name's docstring for the bug this fixes).
    if source_timeline:
        source_timeline = _resolve_source_timeline_name(source_timeline)
    prefix = (source_timeline if source_timeline else
             (os.path.splitext(os.path.basename(clip_name))[0] if clip_name else "reframe"))

    results = {}
    job = _progress.job("Reframing (subject-tracked)", total=len(formats)) if _progress else None
    try:
        with resolve_op.Session() as sess:
            for idx, (ratio, height, platform) in enumerate(formats):
                tl_name = (f"{prefix}_{platform}" if platform else f"{prefix}_{ratio.replace(':', 'x')}")
                render_name = tl_name  # filename = timeline name
                if job:
                    label = platform or ratio
                    job.update(done=idx, current=label,
                               message=f"Reframing to {label} ({idx + 1}/{len(formats)}) — tracking + rendering...")
                body_args = {"ratio": ratio, "height": height, "name": tl_name,
                             "clip_name": clip_name, "start_s": start_s, "duration_s": duration_s}
                if source_timeline:
                    body_args["source_timeline_name"] = source_timeline
                try:
                    res = sess.run(RATIO_BODY, body_args,
                                   timeout=300, prelude=(smartreframe.REFRAME_SRC,))
                except resolve_op.OpError as e:
                    results[tl_name] = {"error": str(e)}
                    continue
                if not isinstance(res, dict) or res.get("error"):
                    results[tl_name] = res if isinstance(res, dict) else {"error": "unexpected result"}
                    continue
                if "_clip" not in results:
                    results["_clip"] = res.get("clip") or res.get("source_timeline")
                    if res.get("note"):
                        results["_note"] = res["note"]
                time.sleep(8)   # let the Neural Engine finish tracking before render
                out = {"backend": res.get("backend"), "timeline": tl_name, "platform": platform}
                if render:
                    out.update(resolve_highlights.render_current_timeline(
                        custom=render_name, timeout_s=600, output_dir=render_dir))
                results[tl_name] = out
                print(f"[reframe_all] {tl_name}: {out.get('backend')} -> {out.get('status')}", flush=True)
    finally:
        if job:
            n_ok = sum(1 for v in results.values() if isinstance(v, dict) and not v.get("error") and (v.get("status") == "Complete" if render else bool(v.get("timeline"))))
            job.done(f"Reframed to {n_ok} format(s).")
    return results


def reframe_all_nested(source_timeline, ratios=RATIOS, render=True,
                       social=False, output_dir=None) -> dict:
    """FAST PATH (2026-09-21): nest the WHOLE source_timeline into each target-ratio timeline as ONE
    item, then reframe+track it ONCE per ratio - instead of reframe_all()'s one-SmartReframe-per-clip.
    Much faster on a multi-clip timeline (the point of the product's demo), at the cost of tracking the
    whole nest as one composite rather than re-centering per shot. Same ratio/social/render/output_dir
    contract as reframe_all() so callers can switch between the two paths freely.
    """
    import resolve_op
    from _reframe_all_body import NESTED_RATIO_BODY
    import resolve_highlights

    if social:
        formats = SOCIAL_FORMATS()
        render_dir = output_dir or PUBLISH_DIR
    else:
        formats = [(r, h, None) for (r, h) in ratios]
        render_dir = output_dir or RENDER_DIR

    os.makedirs(render_dir, exist_ok=True)
    source_timeline = _resolve_source_timeline_name(source_timeline)
    prefix = source_timeline   # Freeze the source before creating the first output timeline.

    results = {}
    job = _progress.job("Reframing (fast, nested)", total=len(formats)) if _progress else None
    try:
        with resolve_op.Session() as sess:
            for idx, (ratio, height, platform) in enumerate(formats):
                tl_name = (f"{prefix}_{platform}" if platform else f"{prefix}_{ratio.replace(':', 'x')}")
                render_name = tl_name
                if job:
                    label = platform or ratio
                    job.update(done=idx, current=label,
                               message=f"Nesting + reframing to {label} ({idx + 1}/{len(formats)})...")
                body_args = {"ratio": ratio, "height": height, "name": tl_name,
                             "source_timeline_name": source_timeline}
                try:
                    res = sess.run(NESTED_RATIO_BODY, body_args,
                                   timeout=300, prelude=(smartreframe.REFRAME_SRC,))
                except resolve_op.OpError as e:
                    results[tl_name] = {"error": str(e)}
                    continue
                if not isinstance(res, dict) or res.get("error"):
                    results[tl_name] = res if isinstance(res, dict) else {"error": "unexpected result"}
                    continue
                if "_clip" not in results:
                    results["_clip"] = res.get("source_timeline")
                time.sleep(8)   # let the Neural Engine finish tracking before render
                out = {"backend": res.get("backend"), "timeline": tl_name, "platform": platform}
                if render:
                    out.update(resolve_highlights.render_current_timeline(
                        custom=render_name, timeout_s=600, output_dir=render_dir))
                results[tl_name] = out
                print(f"[reframe_all_nested] {tl_name}: {out.get('backend')} -> {out.get('status')}", flush=True)
    finally:
        if job:
            n_ok = sum(1 for v in results.values() if isinstance(v, dict) and not v.get("error") and (v.get("status") == "Complete" if render else bool(v.get("timeline"))))
            job.done(f"Reframed (fast) to {n_ok} format(s).")
    return results


if __name__ == "__main__":
    start = None
    dur = 8.0
    if "--start" in sys.argv:
        start = float(sys.argv[sys.argv.index("--start") + 1])
    if "--dur" in sys.argv:
        dur = float(sys.argv[sys.argv.index("--dur") + 1])
    clip = sys.argv[sys.argv.index("--clip") + 1] if "--clip" in sys.argv else None
    ratios = RATIOS
    if "--ratio" in sys.argv:
        want = sys.argv[sys.argv.index("--ratio") + 1].replace("x", ":")
        ratios = [t for t in RATIOS if t[0] == want] or RATIOS
    print(json.dumps(reframe_all(start_s=start, duration_s=dur, clip_name=clip, ratios=ratios), indent=2))
