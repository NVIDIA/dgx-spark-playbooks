"""content_extract.py - extract fixed-length clips per CONTENT TYPE across a whole library.

The compound capability: "go through the footage in these bins, pull 300-frame clips highlighting
fast gameplay / slow gameplay / podcasts / natural-fast (sports,racing) / natural-slow (pans) / movies,
one asset-type bin each, export named <source>_<contenttype>_<stamp>."

Coarse-to-fine, cost-aware (the VLM is the expensive resource):
  1. scene-segment each video (content type changes at cuts).
  2. classify ONE frame per scene with the VLM  -> content type (gaming/podcast/realworld/movie).
  3. ONE motion decode per video; slide fixed-length windows, score each from the array (cheap).
  4. category = scene content type x window motion band; rank & pick the key windows per category.

Emits a plan the Resolve bridge turns into a bin + linked timeline per asset type (+ optional export).

  python tools/content_extract.py "C:/clips/a.mp4" "C:/clips/b.mp4" --cats "fast gameplay,podcasts"
"""
from __future__ import annotations
import os
import re
import sys
import json

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import batch_cut
import motion
import content_classify

# ---- category taxonomy: free-text request phrase -> (label, content_type, motion band) --------------
_FAST = ("fast", "action", "intense", "quick", "racing", "sport", "sports", "high energy", "hectic")
_SLOW = ("slow", "pan", "pans", "calm", "static", "relaxed", "gentle", "landscape")


def parse_category(phrase):
    """Map a requested category phrase to a spec {label, ctype, motion, phrase}. ctype is what the VLM
    labels; motion ('fast'/'slow'/None) is measured. e.g. 'slow paced gameplay' -> gaming/slow."""
    p = " " + phrase.lower().strip() + " "
    motion_band = ("fast" if any(w in p for w in _FAST) else
                   "slow" if any(w in p for w in _SLOW) else None)
    if any(w in p for w in ("podcast", "interview", "talking head", "vlog")):
        ctype, motion_band = "podcast", None
    elif any(w in p for w in ("movie", "cinema", "cinematic", "film", "cutscene")):
        ctype, motion_band = "movie", None
    elif any(w in p for w in ("game", "gaming", "gameplay")):
        ctype = "gaming"
    elif any(w in p for w in ("nature", "natural", "outdoor", "landscape", "sport", "racing", "real")):
        ctype = "realworld"
    else:
        ctype = "other"
    label = {
        ("gaming", "fast"): "gaming-fast", ("gaming", "slow"): "gaming-slow", ("gaming", None): "gaming",
        ("realworld", "fast"): "nature-fast", ("realworld", "slow"): "nature-slow", ("realworld", None): "nature",
        ("podcast", None): "podcast", ("movie", None): "movie", ("other", None): "other",
    }.get((ctype, motion_band), ctype)
    return {"label": label, "ctype": ctype, "motion": motion_band, "phrase": phrase.strip()}


def _win_seconds(length, unit, fps):
    return float(length) / (fps or 30.0) if unit == "frames" else float(length)


def analyze_video(video, length=300, unit="frames", classify=True, max_classify=10, log=None):
    """Return candidate windows [{start_s,end_s,start_frame,end_frame,ctype,mad,band,fps}] tiling the
    WHOLE video with fixed-length windows. Motion: one decode (cheap, per window). Content type: a few
    VLM calls at a coarse stride (content type is stable within a video), each window taking the nearest
    anchor - so VLM cost is capped (~max_classify/video), NOT tied to cut density (a cutscene can have
    dozens of cuts but is 'movie' throughout)."""
    fps = batch_cut.fps_of(video) or 30.0
    dur = batch_cut.duration_s(video)
    win_s = _win_seconds(length, unit, fps)
    frames = int(round(win_s * fps))
    if dur < win_s * 0.6:                                # too short for even one clip
        return []
    mfps, series = motion.motion_series(video)
    # content-type anchors at a coarse stride (~1 per 45s, capped)
    anchors = []
    if classify:
        n = max(1, min(int(max_classify), int(dur // 45) + 1))
        for i in range(n):
            ct = dur * (i + 0.5) / n
            lab = content_classify.classify_frame(video, ct)["label"]
            anchors.append((ct, lab))
            if log:
                log(f"    ~{ct:.0f}s -> {lab}")

    def ctype_at(t):
        return min(anchors, key=lambda a: abs(a[0] - t))[1] if anchors else "other"

    out = []
    t = 0.0
    while t + win_s <= dur + 0.05:
        mad = motion.window_score(series, mfps, t, t + win_s)
        sf = int(round(t * fps))
        out.append({"start_s": round(t, 3), "end_s": round(t + win_s, 3),
                    "start_frame": sf, "end_frame": sf + frames,
                    "ctype": ctype_at(t + win_s / 2), "mad": mad, "band": motion.band(mad), "fps": fps})
        t += win_s
    return out


def _matches(w, spec):
    if w["ctype"] != spec["ctype"]:
        return False
    if spec["motion"] is None:
        return True
    return motion.is_fast(w["mad"]) if spec["motion"] == "fast" else not motion.is_fast(w["mad"])


def _rank(matches, spec):
    if spec["motion"] == "fast":
        return sorted(matches, key=lambda w: -w["mad"])          # most motion first
    if spec["motion"] == "slow" or spec["ctype"] == "podcast":
        return sorted(matches, key=lambda w: w["mad"])           # calmest first
    return sorted(matches, key=lambda w: w["start_s"])           # movie/other: chronological


def _spread(ranked, k, min_gap_s):
    """Take up to k, preferring time-separated picks (avoid k adjacent windows); backfill if needed."""
    picked = []
    for w in ranked:
        if len(picked) >= k:
            break
        if all(abs(w["start_s"] - p["start_s"]) >= min_gap_s for p in picked):
            picked.append(w)
    if len(picked) < k:
        for w in ranked:
            if len(picked) >= k:
                break
            if w not in picked:
                picked.append(w)
    return picked


def _name(stem, label, w, name_by):
    if name_by == "frames":
        tag = f"f{w['start_frame']:06d}-{w['end_frame']:06d}"
    else:
        tag = batch_cut._tc_label(w["start_s"])
    return f"{stem}_{label}_{tag}"


def extract(paths, categories, length=300, unit="frames", per_video=3, name_by="timestamp",
            classify=True, log=None):
    """Build the plan {label: [clips]} across all videos. `categories` = list of request phrases or
    parsed specs. Each clip = {video, start_frame, end_frame, start_s, end_s, mad, name}."""
    specs = [c if isinstance(c, dict) and "label" in c else parse_category(c) for c in categories]
    plan = {s["label"]: [] for s in specs}
    if classify:
        import model_config
        model_config.enter_vision_phase()   # 64 GB sequencing: evict a warm orchestrator before the vision model loads
    try:
        for vi, video in enumerate(paths):
            stem = os.path.splitext(os.path.basename(video))[0]
            if log:
                log(f"  [{vi + 1}/{len(paths)}] {stem}")
            wins = analyze_video(video, length=length, unit=unit, classify=classify, log=log)
            fps = wins[0]["fps"] if wins else (batch_cut.fps_of(video) or 30.0)
            gap = _win_seconds(length, unit, fps) * 1.5
            for spec in specs:
                ranked = _rank([w for w in wins if _matches(w, spec)], spec)
                for w in _spread(ranked, per_video, gap):
                    plan[spec["label"]].append({
                        "video": stem, "start_frame": w["start_frame"], "end_frame": w["end_frame"],
                        "start_s": w["start_s"], "end_s": w["end_s"], "mad": w["mad"],
                        "name": _name(stem, spec["label"], w, name_by)})
    finally:
        if classify:
            import model_config
            model_config.unload(model_config.vision())   # 64 GB sequencing: free the 17 GB VLM once the classify passes are done
    return {"length": length, "unit": unit, "categories": [
        {"label": s["label"], "phrase": s["phrase"], "clips": plan[s["label"]]} for s in specs]}


if __name__ == "__main__":
    _argv = sys.argv[1:]
    _flagval = {"--cats", "--length", "--unit"}     # flags that consume the next token
    args, _i = [], 0
    while _i < len(_argv):
        a = _argv[_i]
        if a in _flagval:
            _i += 2
        elif a.startswith("--"):
            _i += 1
        else:
            args.append(a)
            _i += 1
    cats = "fast gameplay,slow gameplay,podcast,natural fast,natural slow pans"
    if "--cats" in sys.argv:
        cats = sys.argv[sys.argv.index("--cats") + 1]
    length = int(sys.argv[sys.argv.index("--length") + 1]) if "--length" in sys.argv else 300
    unit = sys.argv[sys.argv.index("--unit") + 1] if "--unit" in sys.argv else "frames"
    classify = "--no-classify" not in sys.argv
    plan = extract(args, [c.strip() for c in cats.split(",") if c.strip()],
                   length=length, unit=unit, classify=classify, log=lambda m: print(m, flush=True))
    print(json.dumps(plan, indent=2))
