"""
selected_clip.py — return the clip currently selected/highlighted in Resolve.

Uses MediaPool.GetSelectedClips() (21.0.4+, non-Studio) and, on Studio builds,
Timeline.GetSelectedClips() as a fallback for timeline-level selection.

Call get_selected_clip() from any tool that needs "the clip the user has selected"
instead of requiring the user to name it explicitly.
"""
from __future__ import annotations
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from connect import get_resolve


def get_selected_clip(prefer: str = "media_pool") -> dict | None:
    """Return info about the currently selected clip, or None if nothing is selected.

    prefer='media_pool'  → check MediaPool.GetSelectedClips() first (non-Studio)
    prefer='timeline'    → check Timeline.GetSelectedClips() first (Studio-only)

    Returns a dict with keys:
      name        clip filename / title
      source      'media_pool' | 'timeline'
      item        the raw MediaPoolItem or TimelineItem object
    """
    resolve = get_resolve()
    pm = resolve.GetProjectManager()
    project = pm.GetCurrentProject()
    if not project:
        return None

    mp = project.GetMediaPool()

    if prefer == "media_pool":
        item = _from_media_pool(mp)
        if item:
            return item
        return _from_timeline(project)
    else:
        item = _from_timeline(project)
        if item:
            return item
        return _from_media_pool(mp)


def _from_media_pool(mp) -> dict | None:
    selected = mp.GetSelectedClips() or []
    if not selected:
        return None
    clip = selected[0]
    return {"name": clip.GetName(), "source": "media_pool", "item": clip}


def _from_timeline(project) -> dict | None:
    tl = project.GetCurrentTimeline()
    if not tl:
        return None
    # GetSelectedClips is Studio-only; guard against AttributeError on Free builds.
    get_fn = getattr(tl, "GetSelectedClips", None)
    if not get_fn:
        return None
    selected = get_fn() or []
    if not selected:
        return None
    item = selected[0]
    return {"name": item.GetName(), "source": "timeline", "item": item}


if __name__ == "__main__":
    result = get_selected_clip()
    if result:
        print(f"Selected clip: {result['name']} (from {result['source']})")
    else:
        print("No clip currently selected in Resolve.")
