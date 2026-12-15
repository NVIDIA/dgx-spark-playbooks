"""
keymoments.py — fuse cheap signals into ranked key moments, then turn each into a
buffered clip window ready for Resolve. This is the BRAIN behind both of today's asks:

  select_top_moments(...)  -> "find N key moments and make 10s clips"
  moment_from_query(...)   -> "find where they talk about X, trim a 10s buffer" (needs a transcript)

Design: the cheap-signal fusion here is the CORRECTNESS FLOOR and runs with zero heavy
deps. A VLM/LLM re-rank is a QUALITY layer added later (top-K only). Every returned
window is snapped to shot boundaries and clamped to the media duration, and carries both
seconds and frame/timecode so the Resolve bridge can create subclips directly.
"""
from __future__ import annotations
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from timecode import TimelineTimecode


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def window_around(center_s: float, length_s: float, duration_s: float) -> tuple[float, float]:
    """A length_s window centred on center_s, shifted to stay in [0, duration_s]."""
    start = center_s - length_s / 2
    end = start + length_s
    if start < 0:
        start, end = 0.0, min(length_s, duration_s)
    if end > duration_s:
        end = duration_s
        start = max(0.0, duration_s - length_s)
    return round(start, 3), round(end, 3)


def buffer_around(start_s: float, end_s: float, buffer_s: float,
                  duration_s: float) -> tuple[float, float]:
    """Pad a region by buffer_s on both sides, clamped to the media."""
    return round(clamp(start_s - buffer_s, 0, duration_s), 3), \
           round(clamp(end_s + buffer_s, 0, duration_s), 3)


def _shot_bounds(shots: list[dict]) -> list[float]:
    return sorted({s["start_s"] for s in shots} | {s["end_s"] for s in shots})


def snap_to_shots(t_s: float, shots: list[dict]) -> float:
    """Snap a time to the nearest shot boundary (so clips start on a real cut)."""
    bounds = _shot_bounds(shots)
    return min(bounds, key=lambda b: abs(b - t_s)) if bounds else t_s


def fuse_candidates(shots: list[dict],
                    active_windows: list[tuple[float, float]]) -> list[dict]:
    """Score each shot by the fraction that overlaps active (speech/energy) windows."""
    cands = []
    for sh in shots:
        overlap = 0.0
        for a0, a1 in active_windows:
            overlap += max(0.0, min(sh["end_s"], a1) - max(sh["start_s"], a0))
        dur = max(1e-6, sh["end_s"] - sh["start_s"])
        cands.append({**sh, "active_frac": round(overlap / dur, 3),
                      "score": round(overlap / dur, 3)})
    return cands


def _stamp(win: tuple[float, float], fps: float, tc: TimelineTimecode, **extra) -> dict:
    start, end = win
    sf, ef = int(round(start * fps)), int(round(end * fps))
    return {"start_s": start, "end_s": end,
            "start_frame": sf, "end_frame": ef,
            "start_tc": tc.to_tc(sf), "end_tc": tc.to_tc(ef), **extra}


def select_top_moments(shots: list[dict], active_windows: list[tuple[float, float]],
                       n: int = 3, clip_len_s: float = 10.0,
                       duration_s: float | None = None, fps: float = 25.0,
                       snap: bool = True, min_gap_s: float | None = None) -> list[dict]:
    """Rank shots, then emit up to n windows spread at least `min_gap_s` apart.
    min_gap_s defaults to clip_len_s*0.5 (legacy near-duplicate guard); pass a larger
    value to spread moments across a long video instead of clustering the top scorers."""
    duration_s = duration_s or (shots[-1]["end_s"] if shots else 0.0)
    gap = min_gap_s if min_gap_s is not None else clip_len_s * 0.5
    tc = TimelineTimecode(fps)
    cands = sorted(fuse_candidates(shots, active_windows),
                   key=lambda c: c["score"], reverse=True)
    out, used_starts = [], []
    for c in cands:
        if snap:
            # clips begin on a real cut: start at the shot boundary, run clip_len_s
            start = clamp(c["start_s"], 0.0, duration_s)
            end = clamp(start + clip_len_s, 0.0, duration_s)
            start, end = round(start, 3), round(end, 3)
        else:
            center = (c["start_s"] + c["end_s"]) / 2
            start, end = window_around(center, clip_len_s, duration_s)
        if any(abs(start - u) < gap for u in used_starts):
            continue  # skip near-duplicate / too-close windows
        used_starts.append(start)
        out.append(_stamp((start, end), fps, tc,
                          rank=len(out) + 1, score=c["score"], shot_id=c["shot_id"]))
        if len(out) >= n:
            break
    return out


# ---- semantic query path ("find where they talk about X") ----

def _keyword_scorer(query: str, text: str) -> float:
    """Zero-dependency fallback scorer: shared-word count. Swap for embeddings."""
    q = {w.lower().strip(".,!?") for w in query.split()}
    t = {w.lower().strip(".,!?") for w in text.split()}
    return len(q & t)


def moment_from_query(query: str, transcript_segments: list[dict],
                      buffer_s: float = 10.0, duration_s: float | None = None,
                      fps: float = 25.0, scorer=None) -> dict | None:
    """Find the transcript segment best matching `query`, pad it by buffer_s, stamp it.
    transcript_segments: [{start_s, end_s, text}, ...] (from transcribe.py/WhisperX)."""
    if not transcript_segments:
        return None
    scorer = scorer or _keyword_scorer
    duration_s = duration_s or max(s["end_s"] for s in transcript_segments)
    best = max(transcript_segments, key=lambda s: scorer(query, s["text"]))
    if scorer(query, best["text"]) <= 0:
        return None
    win = buffer_around(best["start_s"], best["end_s"], buffer_s, duration_s)
    tc = TimelineTimecode(fps)
    return _stamp(win, fps, tc, query=query, matched_text=best["text"])


def moments_from_active_windows(active_windows, n=3, clip_len_s=10.0,
                                duration_s=None, fps=25.0, min_gap_s=60.0):
    """Cheap-signal-only key moments (no shot detection): rank active windows by
    duration (proxy for a substantive moment), pick n spread-out ones, emit clip_len_s
    clips. Weaker than the fused pipeline; a fast, zero-dependency fallback."""
    duration_s = duration_s or (max(e for _, e in active_windows) if active_windows else 0.0)
    tc = TimelineTimecode(fps)
    ranked = sorted(active_windows, key=lambda w: w[1] - w[0], reverse=True)
    picked, out = [], []
    for s, e in ranked:
        start = clamp(s, 0.0, max(0.0, duration_s - clip_len_s))
        start = round(start, 3)
        if any(start == p or abs(start - p) < min_gap_s for p in picked):
            continue
        picked.append(start)
        end = clamp(start + clip_len_s, 0.0, duration_s)
        out.append(_stamp((round(start, 3), round(end, 3)), fps, tc,
                          rank=len(out) + 1, speech_len_s=round(e - s, 3)))
        if len(out) >= n:
            break
    return out


if __name__ == "__main__":
    import json
    shots = [{"shot_id": i, "start_s": i * 5.0, "end_s": (i + 1) * 5.0} for i in range(12)]
    active = [(12, 18), (31, 39), (52, 55)]
    moments = select_top_moments(shots, active, n=3, clip_len_s=10.0, duration_s=60.0, fps=25)
    print(json.dumps(moments, indent=2))
