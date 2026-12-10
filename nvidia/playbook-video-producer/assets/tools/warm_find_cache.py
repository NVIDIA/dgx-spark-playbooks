"""warm_find_cache.py - pre-populate the find results cache for a query over prepped clips, HEADLESS
(no Resolve), so a live demo find is instant. Mirrors agent_core._find_all_across_bin's per-clip loop
(find_object_spans -> refine_spans -> find_cache.put) using the SAME modules, so the running app gets
cache hits for the exact (query, refine) key.

  .venv/Scripts/python.exe tools/warm_find_cache.py "cheetahs"                 # all prepped LTX clips
  .venv/Scripts/python.exe tools/warm_find_cache.py "cheetahs" --glob "LTX_*"  # a subset by index glob
  .venv/Scripts/python.exe tools/warm_find_cache.py "cheetahs" --coarse        # skip the VLM refine (fast, less precise)
"""
from __future__ import annotations
import os
import sys
import glob
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import segment_finder
import find_cache


def _is_clip_index(p):
    """A real visual-clip index has a 'frames' list. Distinguishes clip JSONs from the system JSONs in
    data/index (find_cache, prep_status, _binpaths, *_plan, intellisearch_probe, ...) regardless of name."""
    try:
        import json
        d = json.load(open(p, encoding="utf-8"))
        return isinstance(d, dict) and isinstance(d.get("frames"), list)
    except (OSError, ValueError):
        return False


def _stems(pattern):
    """pattern None/'*' -> every real clip index (any name); else a filename glob like 'LTX_*'."""
    glb = "*" if pattern in (None, "*") else pattern
    out = []
    for p in sorted(glob.glob(os.path.join(ROOT, "data", "index", glb + ".json"))):
        stem = os.path.basename(p)[:-5]
        if stem.endswith("_audio"):            # audio-event index, not a visual clip
            continue
        if pattern in (None, "*") and not _is_clip_index(p):
            continue                           # skip system JSONs when scanning everything
        out.append(stem)
    return out


def warm(query, pattern=None, refine=True):
    stems = _stems(pattern)
    if not stems:
        print(f"no prepped indexes match data/index/{pattern}.json")
        return {"error": "No prepped indexes available; prepare the requested clips first."}
    cache = find_cache.load()
    total = len(stems)
    hits = searched = matched = 0
    failures = []
    t0 = time.time()
    print(f"warming '{query}' (refine={refine}) over {total} clips...", flush=True)
    for i, stem in enumerate(stems):
        cached = find_cache.get(cache, query, refine, stem)
        if cached is not None:                 # already cached for this (query, refine) + index signature
            hits += 1
            spans = cached
        else:
            res = segment_finder.find_object_spans(query, clip=stem)
            error = res.get("error")
            spans = res.get("spans") or []
            if not error and refine and spans:
                spans, stats = segment_finder.refine_spans(query, spans, clip=stem)
                error = (stats.get("error") or
                         ("Source video unavailable; relink it and retry." if stats.get("unresolved_video") else None) or
                         (stats.get("vision_error") or "Vision verification failed." if stats.get("vision_errors") else None))
            if error:
                failures.append(f"{stem}: {error}")
                print(f"FAILED {stem}: {error}; not cached, correct the cause and retry.", flush=True)
            else:
                find_cache.put(cache, query, refine, stem, spans)
                searched += 1
            if error:
                spans = []
        if spans:
            matched += 1
        if (i + 1) % 5 == 0 or i + 1 == total:
            find_cache.save(cache)             # periodic flush so a kill loses at most 5 clips
            el = time.time() - t0
            eta = (el / (i + 1)) * (total - (i + 1))
            print(f"[{i+1}/{total}] matched={matched} searched={searched} cached={hits} "
                  f"elapsed={el:.0f}s eta={eta:.0f}s  ({stem})", flush=True)
    find_cache.save(cache)
    if failures:
        return {"error": "; ".join(failures), "failed": len(failures)}
    print(f"DONE '{query}': {total} clips | {matched} matched | {searched} freshly searched | "
          f"{hits} already cached | {time.time() - t0:.0f}s total", flush=True)


if __name__ == "__main__":
    argv = sys.argv[1:]
    pos = [a for a in argv if not a.startswith("--")]
    query = pos[0] if pos else "cheetahs"
    pattern = argv[argv.index("--glob") + 1] if "--glob" in argv else None
    result = warm(query, pattern, refine="--coarse" not in argv)
    raise SystemExit(1 if isinstance(result, dict) and result.get("error") else 0)
