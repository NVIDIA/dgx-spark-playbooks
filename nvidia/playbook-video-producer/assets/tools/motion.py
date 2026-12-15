"""motion.py - MEASURED motion energy for a video (or a span within it).

"Fast paced vs slow paced" is a TEMPORAL property - a single frame can't tell you, so the VLM can't
either. We measure it: decode the span at low resolution + low fps as grayscale, and average the
mean-absolute-difference between consecutive frames. High = lots of change frame-to-frame (fast
action, racing, whip pans); low = static talking head, slow landscape pan.

Cheap (downscaled, few fps, stream to stdout - no files), so it scales to a big library and is the
cheap half of the coarse-to-fine content pass (motion first, VLM only where it matters).

  python tools/motion.py data/clip.mp4                # whole clip
  python tools/motion.py data/clip.mp4 30 45          # the 30-45s span
"""
from __future__ import annotations
import os
import sys
import subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))

_W, _H = 64, 36            # fixed tiny frame (squish is fine - we only compare frame-to-frame)
_FPS = 4                   # 4 samples/sec is plenty to sense pace, and cheap
_FRAME = _W * _H

# MAD (0..255 gray units) bands, calibrated on real footage. Tunable via env.
SLOW_MAX = float(os.environ.get("VP_MOTION_SLOW_MAX", "6.0"))   # <= this = slow/static
FAST_MIN = float(os.environ.get("VP_MOTION_FAST_MIN", "14.0"))  # >= this = fast


def motion_score(video, start=None, end=None, fps=_FPS):
    """Mean absolute inter-frame difference (0..~255) over the span. 0 = frozen; larger = more motion.
    Returns 0.0 if a successful decode is too short to have two frames; raises on decode failure."""
    args = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if start is not None:
        args += ["-ss", f"{float(start):.3f}"]
    if start is not None and end is not None and float(end) > float(start):
        args += ["-t", f"{float(end) - float(start):.3f}"]
    args += ["-i", video, "-an", "-vf", f"fps={fps},scale={_W}:{_H},format=gray",
             "-f", "rawvideo", "-"]
    result = subprocess.run(args, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"ffmpeg motion decode failed: {result.stderr}")
    raw = result.stdout
    n = len(raw) // _FRAME
    if n == 0:
        raise RuntimeError("ffmpeg motion decode produced no complete video frames")
    if n < 2:
        return 0.0
    frames = np.frombuffer(raw[:n * _FRAME], dtype=np.uint8).reshape(n, _FRAME).astype(np.int16)
    diffs = np.abs(np.diff(frames, axis=0)).mean(axis=1)   # MAD per consecutive pair
    return round(float(diffs.mean()), 2)


def band(score):
    """'static'/'slow'/'medium'/'fast' from a MAD score."""
    if score < 1.5:
        return "static"
    if score <= SLOW_MAX:
        return "slow"
    if score >= FAST_MIN:
        return "fast"
    return "medium"


def is_fast(score):
    """Coarse two-way split (fast vs slow) for the fast/slow content categories."""
    return score >= FAST_MIN or (score > SLOW_MAX and score >= (SLOW_MAX + FAST_MIN) / 2)


def profile(video, spans, fps=_FPS):
    """Motion score for each (start, end) span. Returns [{start, end, score, band}, ...]."""
    out = []
    for a, b in spans:
        s = motion_score(video, a, b, fps=fps)
        out.append({"start": round(float(a), 3), "end": round(float(b), 3), "score": s, "band": band(s)})
    return out


def motion_series(video, fps=_FPS):
    """ONE low-res decode of the WHOLE video -> per-step MAD array. Score any window by slicing the
    array (window_score) instead of re-decoding per window - one ffmpeg pass for a video with hundreds
    of candidate windows. Returns (fps, np.ndarray length=frames-1). Empty array if too short."""
    args = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", video, "-an",
            "-vf", f"fps={fps},scale={_W}:{_H},format=gray", "-f", "rawvideo", "-"]
    result = subprocess.run(args, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"ffmpeg motion decode failed: {result.stderr}")
    raw = result.stdout
    n = len(raw) // _FRAME
    if n == 0:
        raise RuntimeError("ffmpeg motion decode produced no complete video frames")
    if n < 2:
        return fps, np.zeros(0, dtype=float)
    frames = np.frombuffer(raw[:n * _FRAME], dtype=np.uint8).reshape(n, _FRAME).astype(np.int16)
    return fps, np.abs(np.diff(frames, axis=0)).mean(axis=1)


def window_score(series, fps, start_s, end_s):
    """Mean motion over [start_s, end_s) from a precomputed motion_series. 0.0 if out of range."""
    if series is None or len(series) == 0:
        return 0.0
    i0 = max(0, int(round(float(start_s) * fps)))
    i1 = min(len(series), int(round(float(end_s) * fps)))
    if i1 <= i0:
        return 0.0
    return round(float(series[i0:i1].mean()), 2)


if __name__ == "__main__":
    vid = sys.argv[1] if len(sys.argv) > 1 else None
    if not vid:
        print("usage: motion.py <video> [start end]")
        raise SystemExit(2)
    a = float(sys.argv[2]) if len(sys.argv) > 2 else None
    b = float(sys.argv[3]) if len(sys.argv) > 3 else None
    sc = motion_score(vid, a, b)
    print(f"{os.path.basename(vid)}  span={a}..{b}  MAD={sc}  -> {band(sc)}")
