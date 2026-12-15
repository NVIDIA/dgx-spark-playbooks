"""batch_cut.py - cut videos into smaller segments, in BULK. Four modes:

  time   fixed length      -- "1-minute clips": a 20-min video -> 20 segments
  size   target file size  -- "~500 MB each": segment length derived from the video's bitrate
  scene  variable          -- cut at detected shot boundaries (what makes sense for a scene)
  frames fixed frame count -- "300-frame segments": CONSTANT frame count even across mixed fps
                              (300 frames = 10s @30fps, 5s @60fps). Exact via Resolve or accurate=True.

FFmpeg backend: STREAM-COPY (`-c copy`, no re-encode) so it rips through 50x20-min fast. Trade-off:
segment cuts land on the nearest KEYFRAME, so time/size cuts are +/- a second (frame-accurate would
need re-encoding, much slower). Each video's segments go into a subfolder named after the video.
(A Resolve backend places the same cut points as adjustable clips in a sub-bin per video.)

  python tools/batch_cut.py data/batch_in time 60
  python tools/batch_cut.py data/batch_in size 500      # ~500 MB per clip
  python tools/batch_cut.py data/clip.mp4 scene
"""
from __future__ import annotations
import os
import sys
import shutil
import subprocess
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from media_safety import assert_distinct_output, assert_unique_outputs

VIDEO_EXT = (".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi")


def _ffprobe(path, entries):
    exe = shutil.which("ffprobe")
    if not exe:
        return ""
    return subprocess.run([exe, "-v", "error", "-show_entries", entries,
                           "-of", "default=nk=1:nw=1", path], capture_output=True, text=True).stdout.strip()


def duration_s(path):
    try:
        return float(_ffprobe(path, "format=duration"))
    except ValueError:
        return 0.0


def bitrate_bps(path):
    """Bits/sec. Prefer the container bit_rate; fall back to filesize*8/duration."""
    try:
        b = float(_ffprobe(path, "format=bit_rate"))
        if b > 0:
            return b
    except ValueError:
        pass
    d = duration_s(path)
    return (os.path.getsize(path) * 8 / d) if d else 0.0


def seconds_for_size(path, target_mb):
    """Segment length (s) so each stream-copied chunk is ~target_mb. Approximate (VBR varies)."""
    br = bitrate_bps(path)
    if br <= 0:
        return 60.0
    return max(1.0, float(target_mb) * 8_000_000.0 / br)


def fps_of(path):
    """Video frame rate (e.g. 29.97 from '30000/1001'). 0.0 if unknown. Frame-count cutting needs this
    to turn 'N frames' into seconds - the whole point of frame mode is a CONSTANT frame count even when
    clips arrive at different fps (300 frames = 10s @30 but 5s @60)."""
    exe = shutil.which("ffprobe")
    if not exe:
        return 0.0
    out = subprocess.run([exe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=r_frame_rate", "-of", "default=nk=1:nw=1", path],
                         capture_output=True, text=True).stdout.strip().splitlines()
    r = out[0] if out else ""
    try:
        if "/" in r:
            n, d = r.split("/")
            return round(float(n) / float(d), 4) if float(d) else 0.0
        return float(r) if r else 0.0
    except (ValueError, ZeroDivisionError):
        return 0.0


def scene_spans(video, min_dur=2.0):
    """Shot-boundary spans with a MIN-DURATION floor: consecutive shots are grouped until each
    segment is >= min_dur, so rapid cuts don't spray tiny 0.x-second clips. Returns [(in_s,out_s),...]."""
    import scene_detect
    shots = sorted((round(s["start_s"], 3), round(s["end_s"], 3))
                   for s in scene_detect.detect_scenes(video) if s.get("end_s", 0) > s.get("start_s", 0))
    if not shots:
        d = duration_s(video)
        return [(0.0, round(d, 3))] if d > 0 else []
    merged = []
    cs, ce = shots[0]
    for s, e in shots[1:]:
        if (ce - cs) < min_dur:              # current group still too short -> absorb this shot
            ce = e
        else:
            merged.append((cs, ce))
            cs, ce = s, e
    merged.append((cs, ce))
    if len(merged) >= 2 and (merged[-1][1] - merged[-1][0]) < min_dur:   # fold a short tail back
        last = merged.pop()
        merged[-1] = (merged[-1][0], last[1])
    return [(round(a, 3), round(b, 3)) for a, b in merged]


def _run_segment(video, out_pattern, *, segment_time=None, segment_times=None):
    """ffmpeg segment muxer, STREAM-COPY (fast; cuts land on the nearest keyframe, +/- ~1s). Provide
    either a fixed segment_time or explicit segment_times. (Frame-accurate cutting uses _cut_precise.)"""
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not on PATH")
    cmd = [exe, "-hide_banner", "-loglevel", "error", "-i", video, "-c", "copy", "-map", "0",
           "-f", "segment", "-reset_timestamps", "1", "-segment_start_number", "1"]
    if segment_times:
        cmd += ["-segment_times", ",".join(f"{t:.3f}" for t in segment_times)]
    else:
        cmd += ["-segment_time", f"{segment_time:.3f}"]
    cmd += [out_pattern]
    subprocess.run(cmd, check=True)


def _tc_label(sec):
    """00-01-30 style timecode label for a filename (HH-MM-SS)."""
    sec = int(round(float(sec)))
    return f"{sec // 3600:02d}-{sec % 3600 // 60:02d}-{sec % 60:02d}"


def _cut_segments(video, spans, out_dir, stem, ext, precise=False, stamp=False, frames=None):
    """Cut each span individually. precise=True re-encodes (frame-accurate; slower); else stream-copy.
    stamp=True names files <stem>_HH-MM-SS by segment start; else <stem>_001. frames=N (with precise)
    caps each segment at EXACTLY N video frames (`-frames:v`, for frame mode). Returns count."""
    spans = list(spans)
    # Validate the entire plan before encoding its first segment.
    for i, (a, b) in enumerate(spans, 1):
        label = _tc_label(a) if stamp else f"{i:03d}"
        assert_distinct_output(video, os.path.join(out_dir, f"{stem}_{label}{ext}"))
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not on PATH")
    n = 0
    for i, (a, b) in enumerate(spans, 1):
        dur = float(b) - float(a)
        if dur <= 0.02:
            continue
        label = _tc_label(a) if stamp else f"{i:03d}"
        out = os.path.join(out_dir, f"{stem}_{label}{ext}")
        if precise:
            enc = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac"]
            # frame mode: cap at exactly N frames (constant count regardless of fps); else cap by time
            limit = ["-frames:v", str(int(frames))] if frames else ["-t", f"{dur:.3f}"]
        else:
            enc = ["-c", "copy"]
            limit = ["-t", f"{dur:.3f}"]
        subprocess.run([exe, "-hide_banner", "-loglevel", "error", "-ss", f"{a:.3f}", "-i", video]
                       + limit + enc + ["-y", out], check=True)
        n += 1
    return n


def _output_directory(video, out_root):
    stem = os.path.splitext(os.path.basename(video))[0]
    return os.path.join(out_root or os.path.join(ROOT, "data", "cuts"), stem)


def _plan_cut(video, mode, value, out_root, min_scene_s, precise, stamp):
    """Read-only cut plan, including every existing destination the muxer could overwrite."""
    video = video if os.path.isabs(video) else os.path.join(ROOT, video)
    stem = os.path.splitext(os.path.basename(video))[0]
    ext = os.path.splitext(video)[1] or ".mp4"
    out_dir = _output_directory(video, out_root)
    pattern = os.path.join(out_dir, f"{stem}_%03d{ext}")
    plan = dict(video=video, stem=stem, ext=ext, out_dir=out_dir, pattern=pattern,
                mode=mode, value=value, precise=precise, stamp=stamp, destinations=[])
    if precise or stamp:
        spans = plan_spans(video, mode=mode, value=value, min_scene_s=min_scene_s)
        plan["spans"] = spans
        plan["destinations"] = [os.path.join(out_dir, f"{stem}_{_tc_label(a) if stamp else f'{i:03d}'}{ext}")
                                for i, (a, _) in enumerate(spans, 1)]
    elif mode == "scene":
        spans = scene_spans(video, min_dur=min_scene_s)
        cuts = [a for a, _ in spans[1:]]
        if cuts:
            plan["segment_times"] = cuts
        else:
            plan["segment_time"] = max(duration_s(video), 1.0)
    else:
        if mode == "frames":
            secs = float(value) / (fps_of(video) or 30.0)
        elif mode == "time":
            secs = float(value)
        else:
            secs = seconds_for_size(video, float(value))
        plan["segment_time"] = secs

    if not (precise or stamp) and os.path.isdir(out_dir):
        # Keyframes/timestamps control the muxer's actual count. Inspect every
        # existing numbered destination rather than trusting a duration estimate.
        # A destination aliasing a protected existing source must already exist.
        numbered = re.compile(re.escape(stem) + r"_[0-9]{3,}" + re.escape(ext),
                              re.IGNORECASE if os.name == "nt" else 0)
        plan["destinations"] = [os.path.join(out_dir, f) for f in os.listdir(out_dir)
                                if numbered.fullmatch(f)]
    return plan


def _execute_cut(plan):
    video, stem, ext, out_dir = (plan[k] for k in ("video", "stem", "ext", "out_dir"))
    os.makedirs(out_dir, exist_ok=True)
    if plan["precise"] or plan["stamp"]:
        _cut_segments(video, plan["spans"], out_dir, stem, ext,
                      precise=plan["precise"], stamp=plan["stamp"],
                      frames=int(float(plan["value"])) if plan["mode"] == "frames" else None)
    else:
        _run_segment(video, plan["pattern"], segment_time=plan.get("segment_time"),
                     segment_times=plan.get("segment_times"))

    made = sorted(f for f in os.listdir(out_dir) if f.startswith(stem + "_"))
    return {"video": stem, "mode": plan["mode"], "segments": len(made), "out_dir": out_dir, "files": made}


def _validate_output_conflicts(plans):
    """Reject shared output namespaces and aliased filenames before any writes."""
    plans = [plan for plan in plans if plan is not None]
    assert_unique_outputs((plan["out_dir"] for plan in plans), "directories")
    destinations = []
    for plan in plans:
        for destination in plan["destinations"]:
            # A muxer may create an unlisted target later. A dangling numbered
            # link can alias that target even when neither output exists yet.
            if os.path.islink(destination) and not os.path.exists(destination):
                raise ValueError(f"conflicting dangling output symlink: {destination}")
            destinations.append(destination)
    assert_unique_outputs(destinations)


def cut_one(video, mode="time", value=60.0, out_root=None, min_scene_s=2.0, precise=False, stamp=False):
    """Cut ONE video into segments; returns {video, mode, segments, out_dir}. Segments land in
    out_root/<video-stem>/. stamp=True names them <stem>_HH-MM-SS by start time (else <stem>_001).
    In scene mode, no segment is shorter than min_scene_s. precise=True -> frame-accurate (re-encode)."""
    plan = _plan_cut(video, mode, value, out_root, min_scene_s, precise, stamp)
    for destination in plan["destinations"]:
        assert_distinct_output(plan["video"], destination)
    _validate_output_conflicts([plan])
    return _execute_cut(plan)


def plan_spans(video, mode="time", value=60.0, min_scene_s=2.0):
    """Return the cut points as [(in_s, out_s), ...] WITHOUT writing files - for the Resolve backend
    (which places these as adjustable clips) or a preview. Scene mode is min-duration-filtered."""
    video = video if os.path.isabs(video) else os.path.join(ROOT, video)
    dur = duration_s(video)
    if dur <= 0:
        return []
    if mode == "scene":
        return scene_spans(video, min_dur=min_scene_s)
    if mode == "frames":
        secs = float(value) / (fps_of(video) or 30.0)          # N frames at this clip's fps
    elif mode == "time":
        secs = float(value)
    else:
        secs = seconds_for_size(video, float(value))
    spans, t = [], 0.0
    while t < dur - 0.05:
        spans.append((round(t, 3), round(min(t + secs, dur), 3)))
        t += secs
    return spans


def batch(folder=None, mode="time", value=60.0, out_root=None, progress=None, min_scene_s=2.0,
          precise=False, stamp=False, paths=None):
    """Cut every video in `folder` (or a single file), or an explicit `paths` list. Returns per-video
    results. precise=True -> frame-accurate; stamp=True -> timecode filenames."""
    if paths is not None:
        vids = list(paths)
    else:
        folder = folder if os.path.isabs(folder) else os.path.join(ROOT, folder)
        vids = [folder] if os.path.isfile(folder) else \
            [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.lower().endswith(VIDEO_EXT)]
    # Directory conflicts are known without media analysis. Reject them before
    # scene detection can launch FFmpeg; timestamp collisions need the cut plan.
    try:
        assert_unique_outputs((_output_directory(v, out_root) for v in vids), "directories")
    except ValueError as e:
        return [{"video": os.path.basename(v), "error": str(e)} for v in vids]
    plans, errors = [], []
    for v in vids:
        try:
            plans.append(_plan_cut(v, mode, value, out_root, min_scene_s, precise, stamp))
            errors.append(None)
        except Exception as e:
            plans.append(None)
            errors.append(str(e))
    try:
        # Validate the whole request before its first mkdir/encode: an output for
        # an earlier video must not overwrite any later protected input.
        for plan in plans:
            if plan:
                for destination in plan["destinations"]:
                    for source in vids:
                        source = source if os.path.isabs(source) else os.path.join(ROOT, source)
                        assert_distinct_output(source, destination)
        _validate_output_conflicts(plans)
    except ValueError as e:
        return [{"video": os.path.basename(v), "error": str(e)} for v in vids]
    results = []
    for i, v in enumerate(vids):
        if progress:
            progress(i, len(vids), os.path.basename(v))
        try:
            if errors[i]:
                raise RuntimeError(errors[i])
            results.append(_execute_cut(plans[i]))
        except Exception as e:
            results.append({"video": os.path.basename(v), "error": str(e)})
    if progress:
        progress(len(vids), len(vids), "done")
    return results


if __name__ == "__main__":
    pos = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(pos) < 2:
        print("usage: batch_cut.py <folder|file> <time|size|scene> [value] [--precise]")
        raise SystemExit(2)
    src, mode = pos[0], pos[1]
    val = float(pos[2]) if len(pos) > 2 else (60.0 if mode == "time" else 500.0)
    res = batch(src, mode=mode, value=val, precise=("--precise" in sys.argv),
                progress=lambda i, n, name: print(f"  [{i}/{n}] {name}", flush=True))
    import json
    print(json.dumps(res, indent=2))
