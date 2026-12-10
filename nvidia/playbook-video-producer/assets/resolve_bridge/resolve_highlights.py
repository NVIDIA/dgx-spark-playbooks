"""
resolve_highlights.py - the complete story, IN RESOLVE:
  find key moments -> build a real timeline from the subclips -> fill + SmartReframe
  each clip -> render a subject-tracked vertical highlights reel.

Run under the x64 shim python with Resolve open + External scripting = Local.
Reuses data/highlights/highlights.json moments if present (fast); else runs find_moments.
This is the function a chat/button surface or an agent loop calls.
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
import subclips
import smartreframe

_ROOT = os.path.abspath(os.path.join(HERE, ".."))          # relocatable: derive from this file
CLIP = os.path.join(_ROOT, "data", "CESvideoplayback.mp4")   # legacy constant — do not use for new code
RENDER_DIR = os.path.join(_ROOT, "data", "resolve_render")


def load_moments(n: int = 3, clip_len_s: float = 10.0, fps: float = 29.97, clip_path: str = None) -> list[dict]:
    """The n best key moments. NOTE the cache is honoured but still TRIMMED to n - it used to be returned
    whole, so asking for 5 highlights (or 2) silently gave you however many a previous run had cached.
    clip_path: path to the video to analyse when cache is absent. Required — no hardcoded fallback."""
    cache = os.path.join(HERE, "..", "data", "highlights", "highlights.json")
    if os.path.exists(cache):
        m = json.load(open(cache, encoding="utf-8")).get("moments")
        if m and len(m) >= n:
            return m[:n]                      # enough cached - trim to what was actually asked for
    if not clip_path:
        raise ValueError("load_moments: clip_path is required when no highlights cache exists — "
                         "pass the path to the user's actual footage")
    import find_moments
    return find_moments.find(clip_path, n=n, clip_len_s=clip_len_s, fps=fps)["moments"][:n]


def _find_item(mp, name):
    def walk(f):
        it = list(f.GetClipList() or [])
        for s in (f.GetSubFolderList() or []):
            it += walk(s)
        return it
    for c in walk(mp.GetRootFolder()):
        if name in (c.GetName() or ""):
            return c
    raise SystemExit(f"{name} not in media pool")


def make(ratio=None, name=None, render: bool = False, clip_name=None, n: int = 3,
         reframe=None) -> dict:
    """Build an EDITABLE highlights timeline: the n best moments as SEPARATE clips you can trim, reorder
    and delete in Resolve.

    Defaults changed 2026-09-01 after the user pointed out both were wrong:
      * ratio=None / reframe=None -> NATIVE framing. This used to ALWAYS SmartReframe every clip to 9:16
        whether or not anyone asked - the tool violating agent_core's CROPPING RULE from underneath, and
        costing an 8s-per-clip Neural Engine wait nobody wanted. Cropping is now a SEPARATE, composable
        step: build the reel, then ask to reframe it (reframe_all_ratios / adjust_framing) if you want a
        vertical cut. Pass a ratio here only when the user actually names one.
      * render=False -> we STOP baking. It used to render ai_highlights_reel.mp4 immediately, so three
        editable clips arrived as one flattened file and the timeline went unmentioned. The timeline IS
        the deliverable; export is the separate "export it" step (export_current_timeline).
      * n=3 by default, but honoured - ask for 5 or 2 and you get 5 or 2.
    """
    reframe = bool(ratio) if reframe is None else bool(reframe)
    if reframe and not ratio:
        ratio = "9:16"
    if not name:
        name = "AI Highlights" + (" " + ratio.replace(":", "x") if reframe else "")
    # IMPORTANT: use ONE resolve connection for item + mp + CreateTimelineFromClips.
    # Mixing media-pool objects across separate get_resolve() connections -> None.
    r = get_resolve()
    p = r.GetProjectManager().GetCurrentProject()
    mp = p.GetMediaPool()
    if not clip_name:
        raise ValueError("make(): clip_name is required — pass the media pool clip name so we use the user's footage")
    item = _find_item(mp, clip_name)

    # drop a prior run's timeline of the same name (avoid duplicates)
    for i in range(1, p.GetTimelineCount() + 1):
        t = p.GetTimelineByIndex(i)
        if t and t.GetName() == name:
            mp.DeleteTimelines([t])
            break

    clip_path = item.GetClipProperty("File Path") if item else None
    moments = load_moments(n=n, clip_path=clip_path)
    print(f"[highlights] {len(moments)} key moments:",
          ", ".join(m.get("start_tc", "?") for m in moments))

    # CreateTimelineFromClips only places ONE of N same-media subclips; use empty
    # timeline + AppendToTimeline, which places all of them.
    tl = mp.CreateEmptyTimeline(name)
    if not tl:
        raise SystemExit("CreateEmptyTimeline returned None")
    p.SetCurrentTimeline(tl)
    added = mp.AppendToTimeline(subclips._clip_infos(moments, item))
    print(f"[highlights] created timeline '{tl.GetName()}' with {len(added or [])} clips")
    if not added:
        raise SystemExit("AppendToTimeline added nothing")

    items = tl.GetItemListInTrack("video", 1) or []
    backends = []
    if reframe:
        print(f"[highlights] reframing {len(items)} clips to {ratio} (fill + SmartReframe)...")
        for i, it in enumerate(items, 1):
            b = smartreframe.reframe(it, target_ratio=ratio, mode="smart")
            backends.append(b)
            print(f"  clip {i}: {b}")
        # let the Neural Engine finish per-clip analysis before render
        wait = 8 * max(1, len(items))
        print(f"[highlights] waiting {wait}s for SmartReframe analyses...")
        time.sleep(wait)
    else:
        # No reframe asked for -> native framing, and none of the per-clip Neural Engine wait.
        print(f"[highlights] {len(items)} clips at native framing (no reframe requested)")

    result = {"timeline": tl.GetName(), "clips": len(items), "backends": backends,
              "ratio": ratio if reframe else "native", "reframed": bool(reframe),
              "editable": True, "moments": [m.get("start_tc") for m in moments]}

    if render:
        os.makedirs(RENDER_DIR, exist_ok=True)
        r.OpenPage("deliver")
        p.SetCurrentRenderFormatAndCodec("mp4", "H264")
        tl_render_name = (tl.GetName() or "highlights_reel").replace(" ", "_")
        p.SetRenderSettings({"TargetDir": RENDER_DIR, "CustomName": tl_render_name,
                             "SelectAllFrames": True})
        try:
            p.DeleteAllRenderJobs()
        except Exception:
            pass
        jid = p.AddRenderJob()
        p.StartRendering([jid], False)   # positional: the pure-Python API takes no kwargs (ADR-044)
        t0 = time.time()
        while p.IsRenderingInProgress() and time.time() - t0 < 150:
            time.sleep(2)
        st = p.GetRenderJobStatus(jid) if jid else None
        result["render"] = st.get("JobStatus") if st else None
        result["output"] = os.path.join(RENDER_DIR, tl_render_name + ".mp4")
        print("[highlights] render:", result["render"])
    return result


# ---- RENDER, split into START and POLL. A body cannot sleep (no imports), so the wait loop lives on the
# caller side. Splitting it is better anyway: the render job is queued and running in Resolve regardless
# of whether our poller is still watching, so a slow export can no longer take the caller down with it.
RENDER_START_BODY = '''
def _start_render():
    if args.get("project") and project.GetUniqueId() != args["project"]:
        return {"error": "Resolve project changed; reopen the project that owns this delivery", "retry_safe": True}
    if project.IsRenderingInProgress():
        return {"error": "Resolve is already rendering; wait for it to finish", "retry_safe": True}
    target = project.GetCurrentTimeline()
    if args.get("timeline"):
        target = None
        for i in range(1, project.GetTimelineCount() + 1):
            candidate = project.GetTimelineByIndex(i)
            if candidate and candidate.GetName() == args["timeline"]:
                target = candidate
                break
        if target is None:
            return {"error": "Timeline '%s' was not found; nothing was rendered" % args["timeline"], "retry_safe": True}
        if not project.SetCurrentTimeline(target):
            return {"error": "Could not select the requested timeline", "retry_safe": True}
    if target is None:
        return {"error": "No timeline is open", "retry_safe": True}
    project.SetCurrentRenderFormatAndCodec("mp4", "H264")
    project.SetRenderSettings({"TargetDir": args["dir"], "CustomName": args["custom"], "SelectAllFrames": True})
    jid = project.AddRenderJob()
    started = project.StartRendering([jid], False) if jid else False
    return {"job": jid, "started": bool(started), "timeline": target.GetName()}
result = _start_render()
'''

RENDER_POLL_BODY = '''
if args.get("project") and project.GetUniqueId() != args["project"]:
    raise ValueError("Resolve project changed; reopen the project that owns this delivery")
st = project.GetRenderJobStatus(args["job"]) if args.get("job") else None
result = {"in_progress": bool(project.IsRenderingInProgress()),
          "status": (st or {}).get("JobStatus"), "percent": (st or {}).get("CompletionPercentage")}
'''


def render_current_timeline(custom="found_reel", timeout_s=600.0, poll_s=2.0, output_dir=None,
                            timeline=None, project_id=None, job_id=None, on_started=None):
    """ARM64 entry: render a timeline on either backend (ADR-041). Start the job, then poll.

    output_dir: render destination; defaults to RENDER_DIR. Pass PUBLISH_DIR for social exports.
    timeline: name of the timeline to switch to before rendering - omit to render whatever's already
              CURRENT in Resolve (the original behavior). Used by the deferred-export packaging step
              (save_media_package) to render each reframed timeline by name, since reframing itself no
              longer auto-renders (ADR-pending 2026-09-22).

    Returns {status, output} - and on timeout says the job may still be running rather than implying it
    failed, because it usually IS still running (the ADR-041 export bug: a silent inconclusive result is
    worse than a slow one)."""
    import resolve_op
    dest = output_dir or RENDER_DIR
    os.makedirs(dest, exist_ok=True)
    try:
        with resolve_op.Session() as s:
            start = ({'job': job_id, 'started': True, 'timeline': timeline} if job_id else
                     s.run(RENDER_START_BODY, {"dir": dest, "custom": custom, "timeline": timeline,
                                              "project": project_id}, timeout=120))
            if not start or not start.get("started"):
                return {"error": (start or {}).get('error', 'could not queue the render job'),
                        "retry_safe": (start or {}).get('retry_safe', False), "detail": start}
            if on_started and not job_id:
                on_started(start['job'])
            t0 = time.time()
            last = {}
            while time.time() - t0 < timeout_s:
                time.sleep(poll_s)
                last = s.run(RENDER_POLL_BODY, {"job": start.get("job"), "project": project_id}, timeout=60) or {}
                if not last.get("in_progress"):
                    break
            out = os.path.join(dest, custom + ".mp4")
            if last.get("in_progress"):
                return {"status": "still rendering", "timeline": start.get("timeline"),
                        "job": start.get("job"), "note": "the job is still running in Resolve - check the Deliver page"}
            status = last.get("status")
            result = {"status": status, "timeline": start.get("timeline"), "job": start.get("job")}
            if status == 'Complete' and os.path.isfile(out):
                result['output'] = out
            else:
                result['error'] = f"Render did not complete with an output file (status: {status})"
            return result
    except resolve_op.OpError as e:
        return {"error": str(e)}


def export_current_timeline(custom="found_reel", timeout_s=180):
    """Render the CURRENT timeline to an mp4 (the 'export it when I'm ready' step). x64-only entry -
    arm64 callers want render_current_timeline(), which works on either backend."""
    r = get_resolve()
    p = r.GetProjectManager().GetCurrentProject()
    os.makedirs(RENDER_DIR, exist_ok=True)
    r.OpenPage("deliver")
    p.SetCurrentRenderFormatAndCodec("mp4", "H264")
    p.SetRenderSettings({"TargetDir": RENDER_DIR, "CustomName": custom, "SelectAllFrames": True})
    try:
        p.DeleteAllRenderJobs()
    except Exception:
        pass
    jid = p.AddRenderJob()
    p.StartRendering([jid], False)   # positional: the pure-Python API takes no kwargs (ADR-044)
    t0 = time.time()
    while p.IsRenderingInProgress() and time.time() - t0 < timeout_s:
        time.sleep(2)
    st = p.GetRenderJobStatus(jid) if jid else None
    return {"status": st.get("JobStatus") if st else None,
            "output": os.path.join(RENDER_DIR, custom + ".mp4")}


def make_from_moments(moments_s, ratio="9:16", dur=8.0, render=False, reframe=False, name="AI_FoundReel",
                      clip_name=None) -> dict:
    """Build a timeline from FOUND moment seconds as SEPARATE, adjustable clips.
    reframe=False (default): place the moments at their NATIVE framing (no crop) so the artist decides.
    reframe=True: also fill + SmartReframe each clip to `ratio`. render=True also exports an mp4.
    clip_name: required - the media pool clip to source moments from."""
    r = get_resolve()
    p = r.GetProjectManager().GetCurrentProject()
    mp = p.GetMediaPool()
    if not clip_name:
        raise ValueError("clip_name is required for make_from_moments — pass the media pool clip name")
    item = _find_item(mp, clip_name)
    for i in range(1, p.GetTimelineCount() + 1):
        t = p.GetTimelineByIndex(i)
        if t and t.GetName() == name:
            mp.DeleteTimelines([t])
            break
    tl = mp.CreateEmptyTimeline(name)
    if not tl:
        raise SystemExit("CreateEmptyTimeline None")
    p.SetCurrentTimeline(tl)
    # SOURCE clip fps (29.97), NOT timeline fps (24) — clipInfo frames are source frames.
    fps = 29.97
    for prop in ("FPS", "Frame rate"):
        try:
            v = float(item.GetClipProperty(prop))
            if v > 0:
                fps = v; break
        except (TypeError, ValueError):
            pass
    infos = [{"mediaPoolItem": item, "startFrame": int(float(s) * fps),
              "endFrame": int((float(s) + dur) * fps)} for s in moments_s]
    added = mp.AppendToTimeline(infos)
    items = tl.GetItemListInTrack("video", 1) or []
    backends = []
    if reframe:                                     # only crop/track when explicitly asked
        backends = [smartreframe.reframe(it, target_ratio=ratio, mode="smart") for it in items]
        time.sleep(8 * max(1, len(items)))
    res = {"timeline": name, "clips": len(items), "backends": backends,
           "editable": True, "reframed": bool(reframe)}
    if render:
        res.update(export_current_timeline(custom="found_reel_" + ratio.replace(":", "x")))
    return res


def export_timeline_drt(path) -> dict:
    """Export the CURRENT timeline as a Resolve-native .drt (DaVinci Resolve Timeline) file — the clean
    Resolve→Resolve handoff: move the .drt (+ master media) to a workstation and double-click to open the
    timeline in Resolve, no interchange/relink dance. Uses Timeline.Export(path, resolve.EXPORT_DRT)."""
    r = get_resolve()
    p = r.GetProjectManager().GetCurrentProject()
    tl = p.GetCurrentTimeline() if p else None
    if not tl:
        return {"error": "no timeline open in Resolve (build/select one first)"}
    export_type = getattr(r, "EXPORT_DRT", None)
    if export_type is None:
        return {"error": "this Resolve build has no EXPORT_DRT constant"}
    if not str(path).lower().endswith(".drt"):
        path = path + ".drt"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    try:
        ok = tl.Export(path, export_type)
    except Exception as e:
        return {"error": f"Export failed: {e}"}
    return {"ok": bool(ok), "timeline": tl.GetName(), "output": path,
            "exists": os.path.exists(path)}


# ---- THE operation behind "find every X -> put the segments on a timeline called NAME".
# Builtins only; `project` injected by both backends; needs smartreframe.REFRAME_SRC as a prelude when
# args["reframe"] is set. NOTE what is NOT here: the post-reframe sleep (a body cannot import time) and
# the render. Both are caller-side concerns anyway - the body is exactly one crossing that leaves a
# finished timeline behind (rule 2 in resolve_op.py).
SPANS_BODY = '''
def _find_item(mp, name):
    def walk(f):
        it = list(f.GetClipList() or [])
        for s in (f.GetSubFolderList() or []):
            it += walk(s)
        return it
    for c in walk(mp.GetRootFolder()):
        if name in (c.GetName() or ""):
            return c
    return None

mp = project.GetMediaPool()
_clip_name = args.get("clip_name") or ""
item = _find_item(mp, _clip_name) if _clip_name else None
if item is None:
    result = {"error": ("no clip_name specified — pass the media pool clip name explicitly" if not _clip_name
                        else "clip not in media pool: " + _clip_name)}
else:
    name = args["name"]
    # replace a prior timeline of the same name so re-running "make a timeline called X" is idempotent
    for i in range(1, project.GetTimelineCount() + 1):
        t = project.GetTimelineByIndex(i)
        if t and t.GetName() == name:
            mp.DeleteTimelines([t])
            break
    tl = mp.CreateEmptyTimeline(name)
    if not tl:
        result = {"error": "CreateEmptyTimeline returned None - is a real project open (not Untitled)?"}
    else:
        project.SetCurrentTimeline(tl)
        fps = 29.97                                 # SOURCE fps (clipInfo frames are source frames)
        for prop in ("FPS", "Frame rate"):
            try:
                v = float(item.GetClipProperty(prop))
                if v > 0:
                    fps = v
                    break
            except (TypeError, ValueError):
                pass
        infos = []
        total = 0.0
        for pair in args.get("spans") or []:
            s = float(pair[0])
            e = float(pair[1])
            if e <= s:                              # guard: skip zero/negative spans
                continue
            total += e - s
            infos.append({"mediaPoolItem": item, "startFrame": int(s * fps),
                          "endFrame": int(e * fps)})
        mp.AppendToTimeline(infos)
        items = tl.GetItemListInTrack("video", 1) or []
        backends = []
        if args.get("reframe"):
            for it in items:
                backends.append(reframe_item(project, it, target_ratio=args.get("ratio") or "9:16",
                                             mode="smart"))
        result = {"timeline": name, "clips": len(items), "spans": len(infos), "backends": backends,
                  "editable": True, "reframed": bool(args.get("reframe")), "fps": fps,
                  "total_s": round(total, 1)}
'''


def spans_args(spans, name="Supercut", ratio="9:16", reframe=False, clip_name=None):
    return {"spans": [[float(s), float(e)] for s, e in spans], "name": name, "ratio": ratio,
            "reframe": bool(reframe), "clip_name": clip_name}


def spans_to_timeline(spans, name="Supercut", ratio="9:16", reframe=False, render=False,
                      clip_name=None, timeout=600.0):
    """ARM64 entry: same SPANS_BODY, run on whichever backend VP_RESOLVE_BACKEND selects (ADR-041).
    Callers get the same dict make_from_spans returns, or {"error": ...} - never an exception, because
    every existing call site treats this as data.

    The Neural-Engine settle and the render deliberately happen HERE, not in the body: a body cannot
    sleep (no imports), and keeping the render separate means the timeline is already safe on disk if
    the export is slow or a dialog blocks it."""
    import resolve_op
    prelude = (smartreframe.REFRAME_SRC,) if reframe else ()
    try:
        res = resolve_op.run(SPANS_BODY, spans_args(spans, name, ratio, reframe, clip_name),
                             timeout=timeout, prelude=prelude)
    except resolve_op.OpError as e:
        return {"error": str(e)}
    if not isinstance(res, dict) or res.get("error"):
        return res if isinstance(res, dict) else {"error": "unexpected result: %r" % (res,)}
    if res.get("reframed"):
        time.sleep(8 * max(1, res.get("clips") or 1))
    if render:
        r = render_current_timeline(custom=name.replace(" ", "_"))
        if r.get("error"):
            res["render_error"] = r["error"]         # the timeline still exists - say so, don't lose it
        else:
            res.update(r)
    return res


def make_from_spans(spans, name="Supercut", ratio="9:16", reframe=False, render=False, clip_name=None) -> dict:
    """Build a NEW named timeline from explicit (start_s, end_s) SPANS as back-to-back editable clips.
    This is the 'find every clip with X -> put the exact visible segments on a timeline called NAME'
    step. Each span is trimmed to its own in/out; clips stay separate + adjustable. reframe=False by
    default (native framing - only crop when asked).
    clip_name = the media-pool reel to conform against (the 'mirror reel' / master on a workstation);
    defaults to CESvideoplayback. This is what lets an edit recipe from proxy re-apply to full-res.

    Runs SPANS_BODY in-process under the x64 shim (this file's CLI entry). Arm64 callers should use
    spans_to_timeline() instead, which runs the identical body on either backend."""
    import connect
    r = connect.get_resolve()
    p = r.GetProjectManager().GetCurrentProject()
    ns = {"resolve": r, "project": p, "args": spans_args(spans, name, ratio, reframe, clip_name)}
    exec(smartreframe.REFRAME_SRC + "\n" + SPANS_BODY, ns)   # noqa: S102 - our own body + fragment
    res = ns["result"]
    if res.get("error"):
        return res
    if res.get("reframed"):
        time.sleep(8 * max(1, res.get("clips") or 1))        # let the Neural Engine finish analysing
    print(f"[spans] timeline '{name}': {res['clips']} clips, {res['total_s']}s total", flush=True)
    if render:
        res.update(export_current_timeline(custom=name.replace(" ", "_")))
    return res


if __name__ == "__main__":
    import sys
    if "--spans" in sys.argv:  # --spans "1360.0:1375.5,1948.2:1961.0"  --name "Robot moments"  [--ratio 9:16] [--reframe] [--render]
        raw = sys.argv[sys.argv.index("--spans") + 1]
        spans = [tuple(float(x) for x in pair.split(":")) for pair in raw.split(",") if ":" in pair]
        name = sys.argv[sys.argv.index("--name") + 1] if "--name" in sys.argv else "Supercut"
        ratio = sys.argv[sys.argv.index("--ratio") + 1] if "--ratio" in sys.argv else "9:16"
        clip = sys.argv[sys.argv.index("--clip") + 1] if "--clip" in sys.argv else None
        print(json.dumps(make_from_spans(spans, name=name, ratio=ratio, clip_name=clip,
                                         reframe="--reframe" in sys.argv, render="--render" in sys.argv), indent=2))
    elif "--from" in sys.argv:  # --from 114,2864,3781  (comma seconds)  [--clip NAME] [--ratio 9:16] [--name X] [--render]
        secs = [float(x) for x in sys.argv[sys.argv.index("--from") + 1].split(",")]
        ratio = sys.argv[sys.argv.index("--ratio") + 1] if "--ratio" in sys.argv else "9:16"
        clip = sys.argv[sys.argv.index("--clip") + 1] if "--clip" in sys.argv else None
        kw = {}
        if "--name" in sys.argv:
            kw["name"] = sys.argv[sys.argv.index("--name") + 1]
        if clip:
            kw["clip_name"] = clip
        print(json.dumps(make_from_moments(secs, ratio=ratio, render="--render" in sys.argv,
                                            reframe="--reframe" in sys.argv, **kw), indent=2))
    elif "--export-drt" in sys.argv:   # --export-drt <path.drt>  (Resolve-native timeline handoff file)
        print(json.dumps(export_timeline_drt(sys.argv[sys.argv.index("--export-drt") + 1]), indent=2))
    elif "--export" in sys.argv:
        print(json.dumps(export_current_timeline(), indent=2))
    else:   # [--clip NAME] [--n 3] [--ratio 9:16 -> reframes] [--render]  (no --ratio = native framing)
        clip = sys.argv[sys.argv.index("--clip") + 1] if "--clip" in sys.argv else None
        ratio = sys.argv[sys.argv.index("--ratio") + 1] if "--ratio" in sys.argv else None
        n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 3
        print(json.dumps(make(ratio=ratio, clip_name=clip, n=n, render="--render" in sys.argv), indent=2))
