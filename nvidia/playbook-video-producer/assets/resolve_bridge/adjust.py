"""
adjust.py - artist-in-the-loop framing tweaks on the CURRENT Resolve timeline clip (via the x64 shim).

The agent proposes a reframe; the artist keeps control. "reframe tighter", "pan left", "recenter" ->
nudge the Transform (Zoom/Pan/Tilt) of the clip under the playhead, live in the timeline. This is
non-destructive (adjustable again by hand in the Inspector) and complements dragging the edges for
more footage. Runs under the x64 shim python (fusionscript is x64).

  python resolve_bridge/adjust.py tighter          # zoom in ~12%
  python resolve_bridge/adjust.py left 2           # pan left, stronger
"""
import os
import sys
import json

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# NOTE: ZOOM_STEP / SHIFT_PX / ALIASES live INSIDE the body below, not at module level. They were
# duplicated in both places for a moment during the port - which is precisely the drift this pattern
# exists to prevent, so the module-level copies are gone rather than kept "for reference".

# ---- THE operation. Builtins only; `project` injected by both backends; args: {direction, amount}.
ADJUST_BODY = """
ZOOM_STEP = 0.12        # multiplicative per unit amount
SHIFT_PX = 90.0         # Pan/Tilt are in pixels at timeline res; ~90px reads clearly on 1080
ALIASES = {
    "in": "tighter", "closer": "tighter", "zoom in": "tighter",
    "out": "wider", "looser": "wider", "zoom out": "wider",
    "center": "recenter", "reset": "recenter", "middle": "recenter",
}

def _f(item, prop, default):
    try:
        return float(item.GetProperty(prop))
    except (TypeError, ValueError):
        return default

direction = str(args.get("direction") or "").strip().lower()
d = ALIASES.get(direction, direction)
a = float(args.get("amount") or 1.0)

tl = project.GetCurrentTimeline() if project else None
item = tl.GetCurrentVideoItem() if tl else None
if not tl:
    result = {"error": "no timeline open in Resolve"}
elif not item:
    result = {"error": "no clip under the playhead - click a clip / move the playhead onto one, then retry"}
else:
    zx, zy = _f(item, "ZoomX", 1.0), _f(item, "ZoomY", 1.0)
    pan, tilt = _f(item, "Pan", 0.0), _f(item, "Tilt", 0.0)
    bad = False
    if d == "tighter":
        zx *= (1 + ZOOM_STEP * a); zy *= (1 + ZOOM_STEP * a)
    elif d == "wider":
        zx /= (1 + ZOOM_STEP * a); zy /= (1 + ZOOM_STEP * a)
    elif d == "left":
        pan -= SHIFT_PX * a
    elif d == "right":
        pan += SHIFT_PX * a
    elif d == "up":
        tilt += SHIFT_PX * a
    elif d == "down":
        tilt -= SHIFT_PX * a
    elif d == "recenter":
        pan, tilt = 0.0, 0.0
    else:
        bad = True
        result = {"error": "unknown direction '" + direction + "' (use tighter/wider/left/right/up/down/recenter)"}
    if not bad:
        for prop, val in (("ZoomX", zx), ("ZoomY", zy), ("Pan", pan), ("Tilt", tilt)):
            item.SetProperty(prop, val)
        # report the timeline resolution too, so a surface can normalize pan/tilt (px) into a
        # resolution-INDEPENDENT edit recipe (edit small on proxy -> apply big on the master)
        try:
            tw = int(float(tl.GetSetting("timelineResolutionWidth") or 1920))
            th = int(float(tl.GetSetting("timelineResolutionHeight") or 1080))
        except (TypeError, ValueError):
            tw, th = 1920, 1080
        result = {"ok": True, "direction": d, "clip": item.GetName(),
                  "zoom": round(zx, 3), "pan": round(pan, 1), "tilt": round(tilt, 1), "res": [tw, th]}
"""


def adjust(direction, amount=1.0):
    """ARM64/x64 entry: runs ADJUST_BODY on whichever backend VP_RESOLVE_BACKEND selects (ADR-041).
    Returns a dict either way - callers have always treated a failure as data, not an exception."""
    import resolve_op
    try:
        return resolve_op.run(ADJUST_BODY, {"direction": direction, "amount": float(amount)}, timeout=60)
    except resolve_op.OpError as e:
        return {"error": str(e)}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: adjust.py <tighter|wider|left|right|up|down|recenter> [amount]")
        raise SystemExit(2)
    amt = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    print(json.dumps(adjust(sys.argv[1], amt), indent=2))
