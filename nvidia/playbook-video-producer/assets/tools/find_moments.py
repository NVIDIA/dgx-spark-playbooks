"""
find_moments.py — cheap-signal key-moment finder over a real clip (no Resolve, no GPU).

Runs audio active-window detection, then ranks into N key moments as clip_len windows with
drop-frame-aware timecodes. If PySceneDetect is installed it fuses shot boundaries too;
otherwise it falls back to audio-only (graceful degradation). Writes data/moments.json,
which resolve_bridge/subclips.py turns into a real timeline.
"""
from __future__ import annotations
import os
import sys
import json

sys.path.insert(0, os.path.dirname(__file__))
import audio_signals
import keymoments
from media_safety import assert_distinct_output


def find(video_path: str, n: int = 3, clip_len_s: float = 10.0, fps: float = 29.97) -> dict:
    dur = audio_signals.media_duration(video_path)
    active = audio_signals.active_windows(video_path, duration_s=dur)
    try:
        import scene_detect  # ffmpeg backend on ARM64; opencv/scenedetect on x64
        shots = scene_detect.detect_scenes(video_path)
    except Exception as e:
        moments = keymoments.moments_from_active_windows(active, n=n,
                                                        clip_len_s=clip_len_s, duration_s=dur, fps=fps)
        method = f"audio-only (scene detect unavailable: {type(e).__name__})"
    else:
        # Selection failures must remain visible after scene detection succeeds.
        if shots:
            spread = max(clip_len_s * 2, dur / (n * 3)) if dur else clip_len_s
            moments = keymoments.select_top_moments(shots, active, n=n, clip_len_s=clip_len_s,
                                                    duration_s=dur, fps=fps, min_gap_s=spread)
            method = f"fused (shots+audio, {len(shots)} shots)"
        else:
            moments = keymoments.moments_from_active_windows(active, n=n,
                                                            clip_len_s=clip_len_s, duration_s=dur, fps=fps)
            method = "audio-only (no shots detected)"
    return {"video": video_path, "duration_s": round(dur, 1), "fps": fps,
            "method": method, "moments": moments}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python tools/find_moments.py <video> [n] [clip_len_s] [fps]")
        raise SystemExit(2)
    v = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    clip_len = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0
    fps = float(sys.argv[4]) if len(sys.argv) > 4 else 29.97
    out = os.path.join("data", "moments.json")
    assert_distinct_output(v, out)
    res = find(v, n, clip_len, fps)
    print(f"[find_moments] {res['method']}  duration={res['duration_s']}s  fps={fps}")
    print(json.dumps(res["moments"], indent=2))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res["moments"], fh, indent=2)
    print(f"[find_moments] wrote {out}")
