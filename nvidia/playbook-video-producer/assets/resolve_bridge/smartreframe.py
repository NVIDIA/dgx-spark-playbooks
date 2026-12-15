"""smartreframe.py - reframe a timeline item to a target aspect: deterministic fill, then (tier 1)
subject-tracked SmartReframe on top of it.

CRITICAL (validated live 2026-07-13): Smart Reframe needs the frame already FILLED, not letterboxed - it
repositions the subject *within* the fill. So we always deterministic-fill first (removing the letterbox),
THEN, in smart mode, run SmartReframe to track the subject. SmartReframe's reposition lives in an internal
reframe channel (Pan/Tilt stay 0) but it renders. If SmartReframe fails, the fill remains a clean fallback.

ONE SOURCE, THREE CONSUMERS (ADR-041). `REFRAME_SRC` below is an import-free source FRAGMENT. It is:
  * exec'd into this module at import time, so `smartreframe.reframe(item, ...)` works as it always has
    for x64 callers;
  * passed as a `prelude` to resolve_op.run() by operations that need to reframe inside a body, on either
    backend - because a body cannot `import` anything in the MCP sandbox.
That keeps ONE copy of the reframe logic instead of a shim version and an MCP version drifting apart.
The fragment takes `project` as an explicit parameter (a body has it injected; this module passes the one
from get_resolve()), and uses builtins only.
"""
from __future__ import annotations
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ---- THE shared fragment. Import-free; `project` is a parameter, not a global.
REFRAME_SRC = '''
def parse_ratio(r):
    w, h = r.split(":")
    return int(w), int(h)


def set_timeline_resolution(project, target_ratio="9:16", height=1920):
    """Set the current timeline's output resolution to the target aspect and force fill mode."""
    tl = project.GetCurrentTimeline()
    w, h = parse_ratio(target_ratio)
    width = int(round(height * w / h))
    tl.SetSetting("useCustomSettings", "1")
    tl.SetSetting("timelineResolutionWidth", str(width))
    tl.SetSetting("timelineResolutionHeight", str(height))
    # scaleToCrop = fill/crop mode: clips fill the frame instead of letterboxing
    tl.SetSetting("timelineInputResMismatchBehavior", "scaleToCrop")
    tl.SetSetting("timelineOutputResMismatchBehavior", "scaleToCrop")
    print("[reframe] timeline -> %dx%d (%s) [fill mode]" % (width, height, target_ratio))
    return width, height


def smart_reframe_item(item):
    """Tier 1: subject-tracked SmartReframe (Studio + Neural Engine)."""
    if hasattr(item, "SmartReframe"):
        ok = item.SmartReframe()
        print("[reframe] SmartReframe -> %s" % (ok,))
        return bool(ok)
    print("[reframe] SmartReframe unavailable (needs Resolve Studio + Neural Engine)")
    return False


def deterministic_crop_item(item, **_ignored_legacy_kwargs):
    """Tier 2: static centered fill-crop (no tracking).

    LIVE-VERIFIED 2026-09-21: the TIMELINE's scaleToCrop setting (set by set_timeline_resolution,
    called just before this) already scales+crops the item to fill the frame on its longest edge,
    computed from the clip's REAL pixel resolution - GetProperty("ZoomX") reads back exactly 1.0
    after scaleToCrop is applied, regardless of append/resize order. A prior version of this
    function additionally multiplied ZoomX/ZoomY by an aspect-ratio-only factor (hardcoded
    src_ratio="16:9" default) ON TOP of that already-filled frame, which double-scaled and produced
    the "way too zoomed in" bug reported live - most visible on non-16:9 or high-res source. Reset
    to 1.0 explicitly so a stale manual zoom from an older run can't linger on a reused item.
    """
    item.SetProperty("ZoomX", 1.0)
    item.SetProperty("ZoomY", 1.0)
    print("[reframe] fill-to-crop via timeline scaleToCrop (no manual zoom)")
    return True


def reframe_item(project, item, target_ratio="9:16", mode="smart", height=1920, **_ignored_legacy_kwargs):
    """Reframe one timeline item. Returns the backend actually used: 'smartreframe' or 'deterministic'.
    Fill FIRST, then track on top - SmartReframe repositions the subject within a filled frame."""
    set_timeline_resolution(project, target_ratio, height)
    deterministic_crop_item(item)
    if mode == "smart" and smart_reframe_item(item):
        return "smartreframe"
    return "deterministic"
'''

# Make the fragment's functions real module attributes, so x64 callers keep working unchanged.
exec(REFRAME_SRC, globals())            # noqa: S102 - our own fragment, the single source of this logic


def reframe(item, target_ratio: str = "9:16", src_ratio: str = "16:9",
            mode: str = "smart", height: int = 1920) -> str:
    """Module-level wrapper for x64 callers: resolves the current project, then runs the shared
    fragment. Bodies call reframe_item(project, ...) directly with their injected `project`."""
    from connect import get_resolve
    project = get_resolve().GetProjectManager().GetCurrentProject()
    return reframe_item(project, item, target_ratio=target_ratio, src_ratio=src_ratio,
                        mode=mode, height=height)
