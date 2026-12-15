"""export_selected.py - render EACH selected Media Pool clip as its OWN file, not joined onto one
timeline. Built 2026-09-22 by request: "export"/"export it" used to always render whatever timeline
happened to be open, completely ignoring a multi-clip Media Pool selection - selecting 3 clips and
saying "export" produced ONE file (whatever was already on the current timeline), not 3.

One small body counts the selection (cheap, no side effects - so export_timeline can decide which path
to take without creating anything first); a second body builds one throwaway single-clip timeline per
selected clip (needed because Resolve renders TIMELINES, not raw MediaPoolItems).
"""
from __future__ import annotations
import os
import sys

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))

VIDEO_EXT = (".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi")

_PRELUDE = "VIDEO_EXT = %r\ndef _is_video(c):\n    n = (c.GetName() or '').lower()\n    return ('.' + n.rsplit('.', 1)[-1]) in VIDEO_EXT if '.' in n else False\n" % (VIDEO_EXT,)

COUNT_BODY = '''
mp = project.GetMediaPool()
sel = [c for c in (mp.GetSelectedClips() or []) if _is_video(c)]
result = {"selected_count": len(sel)}
'''

MAKE_TIMELINES_BODY = '''
mp = project.GetMediaPool()
sel = [c for c in (mp.GetSelectedClips() or []) if _is_video(c)]
made = []
seen_names = set()
for idx, c in enumerate(sel):
    base = "export_" + c.GetName().rsplit(".", 1)[0]
    # LIVE BUG FOUND 2026-09-22: two clips with the SAME filename (different source paths, different
    # bins - a real, unremarkable scenario) used to get the SAME timeline name here, and the
    # idempotent "drop a prior run's timeline of this name" line below would then silently DELETE the
    # first clip's timeline while building the second's - only 1 of N selected clips ever got
    # exported, with no error. Disambiguate on collision instead of trusting the name to be unique.
    nm = base
    if nm in seen_names:
        nm = "%s_%d" % (base, idx + 1)
    seen_names.add(nm)
    for i in range(1, project.GetTimelineCount() + 1):
        t = project.GetTimelineByIndex(i)
        if t and t.GetName() == nm:
            mp.DeleteTimelines([t])
            break
    tl = mp.CreateEmptyTimeline(nm)
    if not tl:
        continue
    project.SetCurrentTimeline(tl)
    added = mp.AppendToTimeline([{"mediaPoolItem": c}])
    if added:
        made.append({"timeline": nm, "clip": c.GetName()})
result = {"made": made, "selected_count": len(sel)}
'''


def count_selected_video_clips() -> int:
    """How many video clips are selected in the Media Pool right now - cheap, no side effects, so a
    caller can decide "separate exports" vs "render the current timeline" before doing any work."""
    import resolve_op
    try:
        with resolve_op.Session() as sess:
            res = sess.run(COUNT_BODY, {}, timeout=30, prelude=(_PRELUDE,))
    except resolve_op.OpError:
        return 0
    return (res or {}).get("selected_count", 0)


def export_selected(output_dir=None) -> dict:
    """Render every currently-selected Media Pool clip as its OWN mp4 (not joined onto one timeline).
    Returns {results: [{clip, status, output, error?}], selected_count}."""
    import resolve_op
    import resolve_highlights
    dest = output_dir or resolve_highlights.RENDER_DIR
    os.makedirs(dest, exist_ok=True)
    with resolve_op.Session() as sess:
        res = sess.run(MAKE_TIMELINES_BODY, {}, timeout=60, prelude=(_PRELUDE,))
    made = (res or {}).get("made") or []
    results = []
    for m in made:
        out = resolve_highlights.render_current_timeline(
            custom=m["clip"].rsplit(".", 1)[0], timeout_s=300, output_dir=dest, timeline=m["timeline"])
        out["clip"] = m["clip"]
        results.append(out)
    return {"results": results, "selected_count": (res or {}).get("selected_count", 0)}
