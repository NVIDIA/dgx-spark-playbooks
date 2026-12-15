"""
audio_events.py - find "areas of interest" by SOUND, no transcription needed.

Loudness is the cheapest highlight signal: applause, cheers, a big reveal, or emphatic delivery
all spike the momentary loudness. This runs ffmpeg's ebur128 meter once, parses the loudness
envelope, and returns the loudest non-overlapping moments (+ a rough kind). Pairs with
audio_signals.py (silence/speech) for the audio half of the multi-modal moment index.

Fully local, pure ffmpeg + stdlib (works on ARM64 today; no ASR / no GPU).

  python tools/audio_events.py <video>            # top loud moments
"""
from __future__ import annotations
import re
import shutil
import subprocess

try:
    from audio_signals import silence_segments, media_duration
except Exception:                                    # allow running from repo root
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from audio_signals import silence_segments, media_duration


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not on PATH")
    return exe


def loudness_series(video_path: str) -> list[tuple[float, float]]:
    """(t_seconds, momentary_LUFS) envelope via ffmpeg ebur128. Louder = closer to 0.

    -vn: this only needs the audio stream, but without it ffmpeg decodes video too (discarded via
    -f null, but still fully decoded first) - real cost on a large source. Verified live 2026-09-29:
    120s+ -> ~2s on a 17-min 2.7K clip, identical 8 moments returned."""
    cmd = [_ffmpeg(), "-hide_banner", "-nostats", "-i", video_path, "-vn", "-af", "ebur128", "-f", "null", "-"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"ffmpeg loudness analysis failed: {result.stderr}")
    log = result.stderr
    out = []
    for m in re.finditer(r"t:\s*([\d.]+).*?M:\s*(-?[\d.]+)", log):
        t, lufs = float(m.group(1)), float(m.group(2))
        if lufs > -120:                              # drop the -inf silence sentinel
            out.append((t, lufs))
    return out


def _tc(t: float) -> str:
    h = int(t // 3600); m = int(t % 3600 // 60); s = t % 60
    return f"{h:02d}:{m:02d}:{s:05.2f}"


def loud_moments(video_path: str, n: int = 5, min_gap_s: float = 25.0,
                 win_s: float = 4.0) -> list[dict]:
    """Top-n loudest non-overlapping moments. Each: {t, tc, lufs, kind}. `kind` is a rough
    guess: a loud stretch with little internal silence reads as applause/cheer; otherwise emphasis."""
    series = loudness_series(video_path)
    if not series:
        return []
    # bin the 0.1s loudness envelope into win_s buckets and average (O(n), not O(n^2))
    buckets: dict[int, list[float]] = {}
    for t, lufs in series:
        buckets.setdefault(int(t // win_s), []).append(lufs)
    dur = media_duration(video_path)
    if dur <= 0:
        raise RuntimeError(f"could not determine media duration: {video_path}")
    sm = [(min(dur, round(b * win_s + win_s / 2, 2)), sum(v) / len(v)) for b, v in buckets.items()]
    sm.sort(key=lambda x: -x[1])                      # loudest bucket first
    sil = silence_segments(video_path)

    def near_silence(t):                              # applause tends to be gap-free & sustained
        return any(s - 1.0 <= t <= e + 1.0 for s, e in sil)

    picked: list[dict] = []
    for t, lufs in sm:
        if len(picked) >= n:
            break
        if any(abs(t - p["t"]) < min_gap_s for p in picked):
            continue
        kind = "applause/cheer" if (not near_silence(t) and lufs > -18) else "emphasis/reveal"
        picked.append({"t": min(dur, round(t, 2)), "tc": _tc(t), "lufs": round(lufs, 1), "kind": kind})
    picked.sort(key=lambda p: p["t"])
    return picked


if __name__ == "__main__":
    import sys
    import json
    if len(sys.argv) < 2:
        print("usage: python audio_events.py <video> [n]")
        raise SystemExit(2)
    v = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    moments = loud_moments(v, n=n)
    print(f"[audio_events] top {len(moments)} loud moments:")
    print(json.dumps(moments, indent=2))
