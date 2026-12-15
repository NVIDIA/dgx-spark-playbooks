"""remove_spans.py - the shared RIPPLE-REMOVE primitive: cut a set of time spans out of a clip and
concatenate what's left, video + audio staying in sync, via FFmpeg. Headless (no Resolve).

This is the reusable editor primitive that filler/dead-air removal is built on, and that entity/topic
removal (backlog c) will reuse - both just supply a different list of spans to drop.

Design notes:
  * The ORIGINAL is never touched - we always write a NEW file, so "undo" is inherent (use the original).
  * Cuts are frame-accurate: each KEPT segment is re-encoded with an accurate seek (`-ss` before `-i`,
    then `-t`), reusing cards.py's normalize filter so every segment shares codec/res/fps/audio params and
    the final `concat -c copy` is clean.
  * `keep_segments()` is pure (no FFmpeg) so it's unit-testable and reused by preview.

  .venv/Scripts/python.exe tools/remove_spans.py <clip> 1.2-1.8 4.0-4.6   # remove those two spans
"""
from __future__ import annotations
import os
import sys
import shutil
import tempfile
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import cards          # reuse _probe / _vf (normalize filter) - DRY with the title/end-card path
import output_paths
from media_safety import assert_distinct_output


def normalized_spans(duration, remove):
    """Clip both endpoints to the media, discard empty spans, then merge overlaps."""
    rem = sorted((max(0.0, min(float(duration), float(s))),
                  max(0.0, min(float(duration), float(e)))) for s, e in remove)
    merged = []
    for s, e in rem:
        if e <= s:
            continue
        if merged and s <= merged[-1][1] + 1e-6:                 # overlapping/adjacent -> merge
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def keep_segments(duration, remove, min_len=0.04):
    """Complement of `remove` within [0, duration], dropping slivers shorter than min_len.
    remove = iterable of (start, end). Returns [(start, end), ...] of the KEPT ranges, in order. Pure."""
    merged = normalized_spans(duration, remove)
    keep = []
    cur = 0.0
    for s, e in merged:
        if s - cur >= min_len:
            keep.append((round(cur, 3), round(s, 3)))
        cur = max(cur, e)
    if duration - cur >= min_len:
        keep.append((round(cur, 3), round(duration, 3)))
    return keep


def _duration(clip):
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                              "-of", "csv=p=0", clip], capture_output=True, text=True, timeout=30).stdout.strip()
        return float(out)
    except (ValueError, OSError):
        return 0.0


def _cut(clip, start, end, out, w, h, fps, has_audio):
    """Re-encode one accurate [start, end] segment, normalized to match every other segment."""
    cmd = ["ffmpeg", "-y", "-ss", f"{start:.3f}", "-i", clip, "-t", f"{max(0.0, end - start):.3f}"]
    if has_audio:
        cmd += ["-map", "0:v:0", "-map", "0:a:0"]
    else:
        cmd += ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
                "-map", "0:v:0", "-map", "1:a", "-shortest"]
    cmd += ["-vf", cards._vf(w, h, fps), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "48000", "-ac", "2", out]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def remove(clip, spans, out=None, name=None, note="ripple-removed spans"):
    """Ripple-remove `spans` (iterable of (start, end) seconds) from `clip`; concat the kept ranges.
    Returns {output, orig_s, out_s, removed_s, kept_segments, n_spans} or {error}. Original untouched."""
    clip = clip if os.path.isabs(clip) else os.path.join(ROOT, clip)
    if not os.path.exists(clip):
        return {"error": f"clip not found: {clip}"}
    name = name or (os.path.splitext(os.path.basename(clip))[0] + "_tightened")
    out = out or output_paths.deliverable("edits", name, ext="mp4")
    try:
        assert_distinct_output(clip, out)
    except ValueError as e:
        return {"error": str(e)}
    dur = _duration(clip)
    if dur <= 0:
        return {"error": f"could not read duration of {clip}"}
    spans = normalized_spans(dur, spans)
    keep = keep_segments(dur, spans)
    removed_s = round(sum(e - s for s, e in spans), 3)
    if not spans or removed_s <= 0:
        return {"error": "no spans to remove"}
    if not keep:
        return {"error": "removal would delete the entire clip"}
    w, h, fps, has_audio = cards._probe(clip)
    tmp = tempfile.mkdtemp(prefix="removespans_")
    try:
        segs = []
        for i, (s, e) in enumerate(keep):
            seg = os.path.join(tmp, f"k{i:04d}.mp4")
            _cut(clip, s, e, seg, w, h, fps, has_audio)
            segs.append(seg)
        listf = os.path.join(tmp, "list.txt")
        open(listf, "w").write("".join(f"file '{s.replace(os.sep, '/')}'\n" for s in segs))
        subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", listf, "-c", "copy", out],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        out_s = _duration(out)
        output_paths.register(out, "edits", note=note)
        return {"output": out, "orig_s": round(dur, 2), "out_s": round(out_s, 2),
                "removed_s": removed_s, "kept_segments": len(keep), "n_spans": len(spans),
                "w": w, "h": h, "fps": fps}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    import json
    if len(sys.argv) < 3:
        print("usage: python tools/remove_spans.py <clip> <start-end> [<start-end> ...]")
        raise SystemExit(2)
    spans = []
    for a in sys.argv[2:]:
        s, e = a.split("-")
        spans.append((float(s), float(e)))
    print(json.dumps(remove(sys.argv[1], spans), indent=2))
