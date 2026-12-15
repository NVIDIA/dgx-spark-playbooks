"""find_across_resolve.py - place matches from MANY videos onto ONE timeline (cross-library find).

Given a plan of {video -> spans} (the agent found X in each of several prepped clips), build a single
named Resolve timeline with every matching segment from every video, back-to-back and editable. This is
the multi-source cousin of resolve_highlights.make_from_spans (which is one clip). Runs under x64 shim.

  plan = {"name":"Robots across the library","entries":[{"video":"clipA","spans":[[10,14],...]},...]}
"""
import os
import sys
import json

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from connect import get_resolve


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


# One operation body for resolve_op (runs on mcp/shim/native). BUILTINS ONLY - the MCP sandbox blocks
# imports at every scope, so os.path.splitext is done by hand. `args` is the plan dict.
FIND_ACROSS_BODY = '''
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

def _stem(n):
    return n.rsplit(".", 1)[0] if "." in n else n

mp = project.GetMediaPool()
by = _all_items(mp.GetRootFolder())

def find(name):
    for c in by:
        n = c.GetName() or ""
        if _stem(n) == name or name in n:
            return c
    return None

name = (args.get("name") or "Cross-library find")[:40]
dups = [t for i in range(1, project.GetTimelineCount() + 1)
        for t in [project.GetTimelineByIndex(i)] if t and (t.GetName() or "") == name]
if dups:
    try:
        mp.DeleteTimelines(dups)
    except Exception:
        pass
tl = mp.CreateEmptyTimeline(name)
if not tl:
    result = {"error": "CreateEmptyTimeline returned None (is the project saved, not 'Untitled Project'?)"}
else:
    project.SetCurrentTimeline(tl)
    infos = []
    videos = 0
    for entry in args.get("entries", []):
        item = find(entry.get("video", ""))
        spans = entry.get("spans") or []
        if not item or not spans:
            continue
        fps = _fps(item)
        added = False
        for a, b in spans:
            if float(b) > float(a):
                infos.append({"mediaPoolItem": item, "startFrame": int(round(float(a) * fps)),
                              "endFrame": int(round(float(b) * fps))})
                added = True
        if added:
            videos += 1
    placed = mp.AppendToTimeline(infos) if infos else []
    result = {"timeline": name, "clips": len(placed or []), "videos": videos}
'''


def run_op(plan, timeout=300.0):
    """ARM64 entry: FIND_ACROSS_BODY on whichever backend VP_RESOLVE_BACKEND selects. Returns a dict or
    {"error": ...}, never raises (callers treat it as data)."""
    sys.path.insert(0, HERE)
    import resolve_op
    try:
        res = resolve_op.run(FIND_ACROSS_BODY, plan, timeout=timeout)
    except resolve_op.OpError as e:
        return {"error": str(e)}
    return res if isinstance(res, dict) else {"error": "unexpected result: %r" % (res,)}


def run(plan):
    r = get_resolve()
    p = r.GetProjectManager().GetCurrentProject()
    mp = p.GetMediaPool()
    root = mp.GetRootFolder()
    by = _all_items(root)

    def find(name):
        for c in by:
            n = c.GetName() or ""
            if os.path.splitext(n)[0] == name or name in n:
                return c
        return None

    name = (plan.get("name") or "Cross-library find")[:40]
    # drop a prior timeline of the same name so re-runs replace cleanly
    dups = [t for i in range(1, p.GetTimelineCount() + 1)
            for t in [p.GetTimelineByIndex(i)] if t and (t.GetName() or "") == name]
    if dups:
        try:
            mp.DeleteTimelines(dups)
        except Exception:
            pass
    tl = mp.CreateEmptyTimeline(name)
    if not tl:
        return {"error": "CreateEmptyTimeline returned None"}
    p.SetCurrentTimeline(tl)

    infos = []
    videos = 0
    for entry in plan.get("entries", []):
        item = find(entry.get("video", ""))
        spans = entry.get("spans") or []
        if not item or not spans:
            continue
        fps = _fps(item)
        added_any = False
        for a, b in spans:
            if float(b) > float(a):
                infos.append({"mediaPoolItem": item,
                              "startFrame": int(round(float(a) * fps)),
                              "endFrame": int(round(float(b) * fps))})
                added_any = True
        if added_any:
            videos += 1
    placed = mp.AppendToTimeline(infos) if infos else []
    return {"timeline": name, "clips": len(placed or []), "videos": videos}


if __name__ == "__main__":
    pf = sys.argv[sys.argv.index("--plan") + 1] if "--plan" in sys.argv else None
    plan = json.load(open(pf, encoding="utf-8")) if pf and os.path.exists(pf) else {}
    print(json.dumps(run(plan), indent=2))
