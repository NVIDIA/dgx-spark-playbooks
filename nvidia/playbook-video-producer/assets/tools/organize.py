"""organize.py - arm64 side of the ORGANIZE PRIMITIVE: build a sort plan and execute it via the x64 shim
(resolve_bridge/sort_clips_resolve.py), which creates the target sub-bins and moves/copies the clips.

Rule-agnostic on purpose: the RULES live in the callers - step 1 sorts by DURATION, step 2 by CONTENT -
each just produces a list of (clip -> bin) assignments and calls sort_into_bins(). This is the shared
primitive the tutorial's library-organization steps are built on.

CopyClips is inert on this build (ADR-031); mode 'copy' re-imports the file (a 2nd reference). Default is
'move' (a clip lives in one bin - the right default for sorting).
"""
from __future__ import annotations
import os
import sys
import json
import tempfile
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
X64PY = os.environ.get("VP_X64PY") or os.path.join(os.path.expanduser("~"), "python312-x64", "python.exe")
BRIDGE = os.path.join(ROOT, "resolve_bridge", "sort_clips_resolve.py")


def build_plan(assignments, source_bin=None, parent=None, mode="move"):
    """assignments = iterable of {clip, bin[, mode]} dicts OR (clip, bin) tuples. Pure - returns the plan
    dict the bridge consumes. source_bin=None -> the current Media Pool folder; parent=None -> new
    sub-bins go under the source bin."""
    norm = []
    for a in assignments:
        if isinstance(a, (list, tuple)):
            norm.append({"clip": a[0], "bin": a[1]})
        else:
            norm.append({k: a[k] for k in ("clip", "bin", "mode") if k in a})
    return {"source_bin": source_bin, "parent": parent, "mode": mode, "assignments": norm}


def execute(plan, timeout=600):
    """Run a plan against Resolve. Returns the summary dict (or {error}).

    Runs on EITHER backend (VP_RESOLVE_BACKEND) via resolve_op - the same operation body goes to the x64
    shim or the vendor MCP server (ADR-041). The whole sort is ONE crossing: bins, moves and copies all
    happen inside the body. The plan file is still written (a useful artifact, and the x64 CLI entry
    still accepts --plan), but it is no longer how the plan reaches Resolve."""
    pf = os.path.join(ROOT, "data", "index", "sort_plan.json")
    os.makedirs(os.path.dirname(pf), exist_ok=True)
    json.dump(plan, open(pf, "w", encoding="utf-8"))
    sys.path.insert(0, os.path.join(ROOT, "resolve_bridge"))
    import resolve_op
    import sort_clips_resolve
    try:
        r = resolve_op.run(sort_clips_resolve.SORT_BODY, plan, timeout=timeout)
    except resolve_op.OpError as e:
        return {"error": str(e)}
    return r if isinstance(r, dict) else {"error": "unexpected result: %r" % (r,)}


def sort_into_bins(assignments, source_bin=None, parent=None, mode="move"):
    """Convenience: build + execute in one call. Returns {source, parent, created, moved, copied,
    missing, errors} from the bridge."""
    if not assignments:
        return {"error": "no assignments - nothing to sort"}
    return execute(build_plan(assignments, source_bin=source_bin, parent=parent, mode=mode))


def bin_meta(source_bin=None, timeout=120):
    """[{name, path, duration_s}] for the clips in a bin, from Resolve metadata (no file read). The path
    is Resolve's real File Path - never reconstructed. source_bin=None -> current Media Pool folder.

    Runs on EITHER backend (VP_RESOLVE_BACKEND): the same operation body goes to the x64 shim or to the
    vendor MCP server via resolve_op (ADR-041). Errors come back as {"error": ...} - the shape this
    function has always returned - so callers are unchanged."""
    sys.path.insert(0, os.path.join(ROOT, "resolve_bridge"))
    import resolve_op
    import bin_clips_meta
    try:
        r = resolve_op.run(bin_clips_meta.BIN_META_BODY, bin_clips_meta.args_for(source_bin),
                           timeout=timeout)
    except resolve_op.OpError as e:
        return {"error": str(e)}
    return r if isinstance(r, dict) else {"error": "unexpected result: %r" % (r,)}


# ---- built-in RULE: sort by duration (tutorial step 1) -----------------------------------------------
DURATION_BINS = ("Long Format", "Medium Format", "Short Format")


def duration_bucket(d, long_s=3600, short_s=60, names=DURATION_BINS):
    """Pure: which bin a clip of `d` seconds belongs in. >=long_s -> long, <short_s -> short, else medium.
    None (unknown duration) -> None (caller skips it, never guesses)."""
    if d is None:
        return None
    if d >= long_s:
        return names[0]                            # Long
    if d < short_s:
        return names[2]                            # Short
    return names[1]                                # Medium


def sort_by_duration(source_bin=None, long_s=3600, short_s=60, names=DURATION_BINS):
    """Tutorial step 1: sort a bin's clips into Long/Medium/Short by duration. Reads NO footage - durations
    come from Resolve metadata; a clip with an unknown duration is SKIPPED (never guessed into a bin)."""
    meta = bin_meta(source_bin)
    if meta.get("error"):
        return meta
    assignments, skipped, buckets = [], [], {n: 0 for n in names}
    for c in meta.get("clips", []):
        b = duration_bucket(c.get("duration_s"), long_s=long_s, short_s=short_s, names=names)
        if b is None:
            skipped.append(c["name"])
            continue
        assignments.append({"clip": c["name"], "bin": b})
        buckets[b] += 1
    if not assignments:
        return {"error": "no clips with a readable duration to sort", "skipped_no_duration": skipped}
    res = sort_into_bins(assignments, source_bin=source_bin)
    res["buckets"] = buckets
    res["skipped_no_duration"] = skipped
    return res


# ---- built-in RULE: sort gaming clips by motion (tutorial step 2) ------------------------------------
GAMING_BINS = ("Gaming - Fast", "Gaming - Slow")


def _motion_sample_span(dur):
    """A representative, cost-bounded motion window: the clip's middle, capped at 90s of decode."""
    if not dur or dur <= 0:
        return None, None
    start = dur * 0.25
    end = min(dur * 0.75, start + 90.0)
    return round(start, 1), round(end, 1)


PERSPECTIVE_BINS = ("Gaming - First Person", "Gaming - Third Person")


def sort_by_content(source_bin=None, split="motion", samples=3):
    """Sort a bin's GAMING clips into two sub-bins; non-gaming clips (e.g. a cutscene) are left in place.
    split='motion' -> Gaming-Fast/Slow by MEASURED motion; split='perspective' -> Gaming-First/Third Person
    by the VLM camera view. Uses each clip's REAL path (from Resolve metadata) for the classify + measure -
    never a reconstructed path; a bad path fails loud."""
    import content_classify as cc
    import model_config
    import motion
    meta = bin_meta(source_bin)
    if meta.get("error"):
        return meta
    perspective = (str(split).lower() == "perspective")
    bins = PERSPECTIVE_BINS if perspective else GAMING_BINS
    assignments, non_gaming, unresolved, detail = [], [], [], {}
    model_config.enter_vision_phase()   # 64 GB sequencing: evict a warm orchestrator before the vision model loads
    try:
        for c in meta.get("clips", []):
            path = c["path"]
            cl = cc.classify_clip(path, samples=samples)
            if cl.get("error"):                          # loud-fail: unreachable path, don't guess
                unresolved.append(c["name"])
                continue
            if cl["label"] != "gaming":
                non_gaming.append({"clip": c["name"], "type": cl["label"]})
                continue
            if perspective:
                pv = cc.classify_perspective(path, samples=samples)
                if not pv.get("label"):
                    unresolved.append(c["name"])
                    continue
                b = bins[0] if pv["label"] == "first-person" else bins[1]
                detail[c["name"]] = {"perspective": pv["label"], "bin": b}
            else:
                s, e = _motion_sample_span(c.get("duration_s"))
                try:
                    score = motion.motion_score(path, s, e)
                except (RuntimeError, OSError, subprocess.SubprocessError):
                    unresolved.append(c["name"])
                    continue
                b = bins[0] if motion.is_fast(score) else bins[1]
                detail[c["name"]] = {"score": score, "bin": b}
            assignments.append({"clip": c["name"], "bin": b})
    finally:
        model_config.unload(model_config.vision())    # 64 GB sequencing: classify phase is done, free the 17 GB VLM
    if not assignments:
        return {"error": "no gaming clips to sort", "non_gaming": non_gaming, "unresolved": unresolved,
                "source": meta.get("bin")}
    res = sort_into_bins(assignments, source_bin=source_bin)
    res["split"] = "perspective" if perspective else "motion"
    res["non_gaming_left"] = non_gaming
    res["unresolved"] = unresolved
    res["detail"] = detail
    res["counts"] = {bins[0]: sum(1 for a in assignments if a["bin"] == bins[0]),
                     bins[1]: sum(1 for a in assignments if a["bin"] == bins[1])}
    return res


if __name__ == "__main__":
    import sys
    # tiny CLI for manual runs: organize.py <bin> <clip>=<target> [<clip>=<target> ...]
    if len(sys.argv) < 3:
        print("usage: organize.py <source_bin|-> clip=bin [clip=bin ...]")
        raise SystemExit(2)
    sb = None if sys.argv[1] == "-" else sys.argv[1]
    ass = [{"clip": kv.split("=", 1)[0], "bin": kv.split("=", 1)[1]} for kv in sys.argv[2:] if "=" in kv]
    print(json.dumps(sort_into_bins(ass, source_bin=sb), indent=2))
