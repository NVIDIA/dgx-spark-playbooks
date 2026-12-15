"""
transcribe_resolve.py - the WORDS modality using DaVinci Resolve's OWN Transcribe Audio.

Sidesteps Whisper/CTranslate2-on-ARM entirely: Resolve Studio transcribes natively on the Spark,
and the scripting API exposes it (`Timeline:CreateSubtitlesFromAudio`, 18.5+). We trigger it, then
read the subtitle items back as timed text -> feeds embed_rank for "find where they SAY X". Runs
under the x64 shim. Keeps the transcript living in Resolve (on-thesis).

  python resolve_bridge/transcribe_resolve.py            # transcribe the CURRENT timeline, dump JSON
"""
import os
import sys
import json

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from connect import get_resolve


def _tc(frames, fps):
    if not fps:
        return str(frames)
    t = float(frames) / fps
    h = int(t // 3600); m = int(t % 3600 // 60); s = t % 60
    return f"{h:02d}:{m:02d}:{s:05.2f}"


def transcribe_current(create=True) -> dict:
    r = get_resolve()
    proj = r.GetProjectManager().GetCurrentProject()
    tl = proj.GetCurrentTimeline() if proj else None
    if not tl:
        return {"error": "no timeline open in Resolve"}
    try:
        fps = float(tl.GetSetting("timelineFrameRate") or 0) or 24.0
    except Exception:
        fps = 24.0
    created = None
    if create:
        try:
            created = tl.CreateSubtitlesFromAudio({})   # Resolve runs its transcription (may take a bit)
        except TypeError:
            created = tl.CreateSubtitlesFromAudio()      # older signature: no args

    subs = []
    try:
        n = int(tl.GetTrackCount("subtitle") or 0)
    except Exception:
        n = 0
    for ti in range(1, n + 1):
        for it in (tl.GetItemListInTrack("subtitle", ti) or []):
            try:
                subs.append({"start_tc": _tc(it.GetStart(), fps), "end_tc": _tc(it.GetEnd(), fps),
                             "text": (it.GetName() or "").strip()})
            except Exception:
                pass
    return {"ok": bool(created) if create else None, "created": created,
            "fps": fps, "subtitle_tracks": n, "count": len(subs), "subs": subs}


if __name__ == "__main__":
    res = transcribe_current(create="--no-create" not in sys.argv)
    # keep the console readable: summary + first lines
    summary = {k: v for k, v in res.items() if k != "subs"}
    print(json.dumps(summary, indent=2))
    for s in res.get("subs", [])[:12]:
        print(f"  {s['start_tc']}-{s['end_tc']}  {s['text'][:70]}")
