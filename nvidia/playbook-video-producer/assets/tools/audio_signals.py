"""
audio_signals.py — cheap audio cues (stage 3 of the key-moments pipeline).

Pure ffmpeg + stdlib, ZERO heavy dependencies (works today on ARM64). Silence
and loudness are the cheapest highlight signals: speech regions and loud peaks
are where interesting moments cluster, and they cost almost nothing to compute
before we spend GPU time on transcription or a VLM re-rank.
"""
from __future__ import annotations
import re
import shutil
import subprocess


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not on PATH — install it (see checklist).")
    return exe


def silence_segments(video_path: str, noise_db: float = -30.0,
                     min_silence_s: float = 0.5,
                     duration_s: float | None = None) -> list[tuple[float, float]]:
    """List of (start_s, end_s) silent regions via ffmpeg silencedetect.

    -vn: audio-only analysis, but without it ffmpeg decodes the video stream too before discarding
    it via -f null - real cost on a large source. Same fix/evidence as audio_events.loudness_series."""
    cmd = [_ffmpeg(), "-hide_banner", "-nostats", "-i", video_path, "-vn",
           "-af", f"silencedetect=noise={noise_db}dB:d={min_silence_s}",
           "-f", "null", "-"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"ffmpeg silence analysis failed: {result.stderr}")
    log = result.stderr
    starts = [float(x) for x in re.findall(r"silence_start:\s*([\d.]+)", log)]
    ends = [float(x) for x in re.findall(r"silence_end:\s*([\d.]+)", log)]
    if len(starts) > len(ends):
        duration_s = media_duration(video_path) if duration_s is None else duration_s
        if duration_s <= 0:
            raise RuntimeError(f"could not determine duration to close trailing silence: {video_path}")
        ends.append(duration_s)
    return [(max(0.0, s), e) for s, e in zip(starts, ends) if e > max(0.0, s)]


def active_windows(video_path: str, duration_s: float | None = None,
                   **kw) -> list[tuple[float, float]]:
    """Invert silence -> candidate active/speech windows (start_s, end_s)."""
    duration_s = media_duration(video_path) if duration_s is None else duration_s
    if duration_s <= 0:
        raise RuntimeError(f"could not determine media duration: {video_path}")
    windows: list[tuple[float, float]] = []
    cursor = 0.0
    for s, e in silence_segments(video_path, duration_s=duration_s, **kw):
        s, e = min(s, duration_s), min(e, duration_s)
        if s > cursor:
            windows.append((round(cursor, 3), round(s, 3)))
        cursor = max(cursor, e)
    if duration_s and cursor < duration_s:
        windows.append((round(cursor, 3), round(duration_s, 3)))
    return windows


def media_duration(video_path: str) -> float:
    """Seconds, via ffprobe if available (best-effort)."""
    exe = shutil.which("ffprobe")
    if not exe:
        return 0.0
    out = subprocess.run(
        [exe, "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", video_path],
        capture_output=True, text=True).stdout.strip()
    try:
        return float(out)
    except ValueError:
        return 0.0


if __name__ == "__main__":
    import sys
    import json
    if len(sys.argv) < 2:
        print("usage: python audio_signals.py <video>")
        raise SystemExit(2)
    v = sys.argv[1]
    dur = media_duration(v)
    sil = silence_segments(v)
    act = active_windows(v, duration_s=dur or None)
    print(f"[audio_signals] duration={dur:.2f}s  silent_regions={len(sil)}  active_windows={len(act)}")
    print(json.dumps({"silence": sil, "active": act}, indent=2))
