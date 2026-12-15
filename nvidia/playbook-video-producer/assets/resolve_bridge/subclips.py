"""
subclips.py — turn key-moment windows into real DaVinci Resolve subclips / a new timeline.

Windows-native bridge (fusionscript). Takes the frame-accurate moments produced by
tools/keymoments.py and materializes them in Resolve. VALIDATE the BMD method names on
the first live run (the API has a couple of documented ambiguities — especially whether
`endFrame` is inclusive; that's the END_FRAME_INCLUSIVE calibration in timecode.py).
"""
from __future__ import annotations
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
from connect import get_resolve
from timecode import END_FRAME_INCLUSIVE


def _project_and_pool():
    resolve = get_resolve()
    project = resolve.GetProjectManager().GetCurrentProject()
    if not project:
        raise SystemExit("No project open in Resolve.")
    return resolve, project, project.GetMediaPool()


def find_media_pool_item(name: str | None = None, mp=None):
    """Return a MediaPoolItem by (partial) name, or the first clip if name is None.
    Pass `mp` to reuse a single connection (mixing objects across get_resolve()
    connections makes Resolve return None)."""
    if mp is None:
        _, _, mp = _project_and_pool()

    def walk(folder):
        items = list(folder.GetClipList() or [])
        for sub in (folder.GetSubFolderList() or []):
            items += walk(sub)
        return items

    items = walk(mp.GetRootFolder())
    if not items:
        raise SystemExit("Media pool is empty — import a clip first.")
    if name is None:
        return items[0]
    for it in items:
        if name.lower() in (it.GetName() or "").lower():
            return it
    raise SystemExit(f"No media pool item matching {name!r}")


def _clip_infos(moments: list[dict], item) -> list[dict]:
    infos = []
    for m in moments:
        end = m["end_frame"] if END_FRAME_INCLUSIVE else m["end_frame"] - 1
        infos.append({"mediaPoolItem": item,
                      "startFrame": int(m["start_frame"]),
                      "endFrame": int(end)})
    return infos


def create_timeline_from_moments(moments: list[dict], item=None, name: str = "AI_KeyMoments"):
    """Create a NEW timeline whose clips are the key-moment subclips.

    Uses one connection throughout, and CreateEmptyTimeline + AppendToTimeline:
    CreateTimelineFromClips places only ONE of N same-media subclips.
    """
    _, project, mp = _project_and_pool()
    item = item or find_media_pool_item(mp=mp)
    # Remove any existing timeline with the same name — Resolve returns None if the
    # name is already taken, which would crash the None check below.
    for i in range(1, project.GetTimelineCount() + 1):
        t = project.GetTimelineByIndex(i)
        if t and t.GetName() == name:
            mp.DeleteTimelines([t])
            break
    tl = mp.CreateEmptyTimeline(name)
    if not tl:
        raise SystemExit("CreateEmptyTimeline returned None.")
    project.SetCurrentTimeline(tl)
    added = mp.AppendToTimeline(_clip_infos(moments, item))
    if not added:
        raise SystemExit("AppendToTimeline added nothing — check clip infos / fps.")
    print(f"[subclips] created timeline '{name}' with {len(added)} moments")
    return tl


def append_moments_to_current_timeline(moments: list[dict], item=None):
    """Append the key-moment subclips to the CURRENT timeline."""
    _, _, mp = _project_and_pool()
    item = item or find_media_pool_item()
    added = mp.AppendToTimeline(_clip_infos(moments, item))
    print(f"[subclips] appended {len(moments)} moments to the current timeline")
    return added


if __name__ == "__main__":
    import json
    if len(sys.argv) < 2:
        print("usage: python resolve_bridge/subclips.py <moments.json> [clip_name]")
        raise SystemExit(2)
    with open(sys.argv[1], encoding="utf-8") as fh:
        moments = json.load(fh)
    clip_name = sys.argv[2] if len(sys.argv) > 2 else None
    create_timeline_from_moments(moments, item=find_media_pool_item(clip_name))
