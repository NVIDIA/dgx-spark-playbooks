"""clip_metadata.py - turn a clip's visual index into Resolve-searchable metadata (Description + Keywords).

Projects our PORTABLE VLM frame-descriptions (data/index/<stem>.json) into Resolve's NATIVE clip
metadata so the artist can search them in Resolve's own Media Pool search + build Smart Bins on them
(ADR-026: IntelliSearch's query API isn't scriptable, but metadata write IS). No GPU - reads the cache.
"""
from __future__ import annotations
import os
import re
import json
import collections

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))

# words that carry no search value in a frame description (VLM boilerplate + generic English)
_STOP = set((
    "the a an and or of to in on at is are was were be been being with without for from by as it its "
    "this that these those they them their there here he she his her him you your we our us over under "
    "into onto up down out off no not very more most some any all each every also which while when where "
    "scene shot video image frame view single depicts shows showing appears featuring foreground "
    "background camera angle likely appear across near behind front side left right center middle around "
    "small large tall short light dark color colored bright "
    # VLM description boilerplate that carries no search value
    "text object objects visible visual style realistic rendered render cinematic photograph photo "
    "footage depict depicts depicting seen showing shows show feature features featuring quality high "
    "resolution image frames overall composition detailed close closeup blurry sharp"
).split())


def index_path(stem):
    return os.path.join(ROOT, "data", "index", stem + ".json")


def summarize_index(stem, max_desc=480, max_keywords=14):
    """{stem, description, keywords} from the clip's visual index, or None if not prepped / empty.
    description = a few representative (deduped) frame captions; keywords = the frequent content nouns."""
    p = index_path(stem)
    if not os.path.exists(p):
        return None
    try:
        idx = json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError):
        return None
    descs = [f.get("desc", "").strip() for f in (idx.get("frames") or []) if f.get("desc")]
    if not descs:
        return None

    # Description: dedupe near-identical captions (same opening), join, truncate on a word boundary.
    seen, picked = set(), []
    for d in descs:
        k = d[:40].lower()
        if k in seen:
            continue
        seen.add(k)
        picked.append(d)
    description = " | ".join(picked)
    if len(description) > max_desc:
        description = description[:max_desc - 1].rsplit(" ", 1)[0].rstrip(" ,;|") + "…"

    # Keywords: most frequent content words across ALL captions (search + Smart-Bin friendly).
    counts = collections.Counter()
    for d in descs:
        for w in re.findall(r"[a-z][a-z]{2,}", d.lower()):
            if w not in _STOP:
                counts[w] += 1
    keywords = [w for w, _ in counts.most_common(max_keywords)]
    return {"stem": stem, "description": description, "keywords": ", ".join(keywords)}


if __name__ == "__main__":
    import sys
    stem = sys.argv[1] if len(sys.argv) > 1 else None
    print(json.dumps(summarize_index(stem), indent=2) if stem else "usage: clip_metadata.py <stem>")
