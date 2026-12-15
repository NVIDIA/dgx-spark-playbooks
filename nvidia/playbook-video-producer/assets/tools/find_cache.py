"""find_cache.py - memoize cross-video object-find results so a repeat search is instant.

The expensive part of a library find is, PER CLIP, the coarse embed-rank plus the VLM refine
('is <obj> visible?' on sampled frames, ~7s each on the GPU). The per-clip visual INDEX is
already cached at prep time; what was NOT cached is the QUERY -> matched-spans result. This does
that: keyed by normalized query (+ whether refine ran), storing each clip's spans - INCLUDING
[] for 'searched, no match' (those no-match clips are the bulk of the cost) - alongside a
signature of that clip's index file. On the next find:

  - clip in cache with a matching index signature   -> reuse spans, skip find+refine (instant)
  - clip absent (e.g. newly prepped) or index changed -> search it, then store

So re-running 'cheetahs' is instant, and adding new footage only searches the NEW clips. A clip
that gets re-prepped changes signature, so its cached result is dropped automatically (no stale hits).
"""
from __future__ import annotations
import os
import re
import json

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
CACHE_PATH = os.path.join(ROOT, "data", "index", "find_cache.json")
# Bump when the find/refine LOGIC changes so results computed by the OLD logic auto-invalidate
# (per-clip index signatures don't change on a code change, so the key must carry the version).
VERSION = "5"   # v2: refine resolves footage via the visual index + drops unverifiable spans
#                 v3: an older, stricter build (its entries are deliberately ignored; do not reuse this number)
#                 v4: precision - a hit that matches on meaning alone must pass the vision check, text-search moments
#                     from frame descriptions need a 0.30 floor, a vision-only span needs several agreeing frames, and
#                     unrelated clips are pruned even when another clip in the bin has a transcript. Cached results
#                     from the older logic include look-alikes (a tower for a bridge), so they must not be served.
#                 v5: retain exact source-safe bounds; failed preparation/refinement is never a negative hit.


def norm_query(q):
    """Normalize a query so trivial wording differences hit the same cache key."""
    return re.sub(r"\s+", " ", (q or "").strip().lower()).strip(" .,!?")


def clip_sig(stem):
    """Signature of a clip's visual index - changes if the clip is re-prepped, so the cache invalidates."""
    p = os.path.join(ROOT, "data", "index", stem + ".json")
    try:
        s = os.stat(p)
        return f"{s.st_mtime_ns}:{s.st_size}"
    except OSError:
        return ""


def _key(query, refine):
    return f"{norm_query(query)}|{VERSION}|" + ("r" if refine else "c")


def load():
    try:
        return json.load(open(CACHE_PATH, encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save(cache):
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    tmp = CACHE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False)
    os.replace(tmp, CACHE_PATH)   # atomic - never leaves a half-written cache


def get(cache, query, refine, stem):
    """Cached spans [(s, e), ...] for (query, refine, stem) if the clip's index is unchanged, else None.
    Returns [] (not None) for a clip that was searched and had no match - a real 'skip me' hit."""
    ent = cache.get(_key(query, refine))
    if not ent:
        return None
    rec = ent.get("clips", {}).get(stem)
    if rec is not None and rec.get("sig") == clip_sig(stem):
        # An EMPTY result is only trusted if it was written by logic that knows a failed vision check is not
        # "no match" (it sets "ok"). Older code cached [] after Ollama failed to run the vision model (found
        # live 2026-10-02), and that empty answer would otherwise outlive the fault. Positive results are
        # always kept: a failed check can only ever remove matches, never invent them.
        if not rec.get("spans") and not rec.get("ok"):
            return None
        try:
            return [(s, e) for s, e in rec.get("spans", [])]
        except (ValueError, TypeError):
            return None                      # corrupt/hand-edited row -> treat as a miss (re-search), don't crash the find
    return None


def put(cache, query, refine, stem, spans):
    """Store this clip's final spans (post-refine) under (query, refine) with its current index signature."""
    ent = cache.setdefault(_key(query, refine),
                           {"query": norm_query(query), "refine": bool(refine), "clips": {}})
    ent["clips"][stem] = {"sig": clip_sig(stem), "ok": True,
                          "spans": [[float(s), float(e)] for s, e in spans]}


def clear(query=None):
    """Drop the whole cache, or just the entries for one query (both refine + coarse variants)."""
    if query is None:
        try:
            os.remove(CACHE_PATH)
        except OSError:
            pass
        return
    cache = load()
    for k in (_key(query, True), _key(query, False)):
        cache.pop(k, None)
    save(cache)
