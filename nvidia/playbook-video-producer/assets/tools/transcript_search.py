"""
transcript_search.py - the WORDS modality: "find where they SAY X".

Two jobs:
  1. get_transcript(clip) - the SOURCE-SELECTION decision: pick the best available transcript
     (human export > cached Resolve-native analysis > Whisper cache/fallback).
  2. search(query, clip) - semantic/keyword search over the transcript -> timecodes.

Sources, in preference order:
  A. **Human Resolve export** data/transcripts/<clip>.srt or .txt.
  B. **Resolve-native cache** data/resolve_ai/<clip>.json from explicit run_ai_clip_analysis.
  C. **Whisper cache**        data/transcripts/<clip>.json.
  D. **local Whisper**        transcribe + cache, only when allow_whisper=True.
     (Resolve's *scripting* subtitle API is unreliable in this build - returns true, creates nothing -
     so we do NOT rely on it; the human-exported SRT is the Resolve path we trust.)

  python tools/transcript_search.py "hugging face reachy robot"
"""
from __future__ import annotations
import os
import re
import sys
import json
import math
import difflib
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

TDIR = os.path.join(ROOT, "data", "transcripts")
DEFAULT_CLIP = "CESvideoplayback"


_VEXT = (".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi")


def _stem(clip):
    # strip ONLY a real video extension - dotted names like 'LTX_2.3_t2v_00001_' have no extension and a
    # naive splitext would mangle them to 'LTX_2'.
    if not clip:
        return DEFAULT_CLIP
    base = os.path.basename(clip)
    root, ext = os.path.splitext(base)
    return root if ext.lower() in _VEXT else base


def _srt_time(t):
    # "00:01:23,456" -> seconds
    m = re.match(r"(\d+):(\d+):(\d+)[,.](\d+)", t.strip())
    if not m:
        return 0.0
    h, mi, s, ms = (int(x) for x in m.groups())
    return h * 3600 + mi * 60 + s + ms / 1000.0


def _tc(t):
    h = int(t // 3600); m = int(t % 3600 // 60); s = t % 60
    return f"{h:02d}:{m:02d}:{s:05.2f}"


def parse_srt(path):
    """SRT -> [{start_s, end_s, tc, text}]."""
    segs, cur = [], {}
    for line in open(path, encoding="utf-8-sig").read().splitlines():
        line = line.strip()
        if "-->" in line:
            a, b = line.split("-->")
            cur = {"start_s": _srt_time(a), "end_s": _srt_time(b), "text": ""}
        elif line and not line.isdigit() and cur:
            cur["text"] = (cur["text"] + " " + line).strip()
        elif not line and cur.get("text"):
            cur["tc"] = _tc(cur["start_s"])
            segs.append(cur); cur = {}
    if cur.get("text"):
        cur["tc"] = _tc(cur["start_s"]); segs.append(cur)
    return segs


def _clip_duration(stem):
    import subprocess
    for ext in (".mp4", ".mov", ".mkv", ".webm"):
        p = os.path.join(ROOT, "data", stem + ext)
        if os.path.exists(p):
            out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                  "-of", "default=nk=1:nw=1", p], capture_output=True, text=True).stdout.strip()
            try:
                return float(out)
            except ValueError:
                pass
    return 0.0


def parse_txt(path, stem, fps=30.0):
    """Text transcript from Resolve. If it carries `[HH:MM:SS:FF - HH:MM:SS:FF]` timecode markers
    (Resolve's transcription export), parse those EXACT times. Otherwise fall back to proportional
    estimation (char position * clip duration ~ a minute off). Real timecodes >> estimate."""
    import re
    text = open(path, encoding="utf-8-sig").read()
    # Resolve timecode blocks: [HH:MM:SS:FF - HH:MM:SS:FF]  then the spoken text until the next marker.
    # Capture BOTH ends of the marker so a long block can be split across its true span.
    tc = re.compile(r"\[(\d{2}):(\d{2}):(\d{2})[:;](\d{2})\s*-\s*(\d{2}):(\d{2}):(\d{2})[:;](\d{2})\]")
    marks = list(tc.finditer(text))
    def seconds(parts):
        h, minute, sec, frame = (int(x) for x in parts)
        if not math.isfinite(fps) or fps <= 0 or minute >= 60 or sec >= 60 or frame >= fps:
            return None
        return h * 3600 + minute * 60 + sec + frame / fps

    starts = [seconds(m.groups()[:4]) for m in marks]
    if any(start is not None for start in starts):         # even a one-block export has exact times
        segs = []
        for i, m in enumerate(marks):
            start = starts[i]
            if start is None:
                continue
            end = seconds(m.groups()[4:])
            if end is None or end <= start:
                end = next((s for s in starts[i + 1:] if s is not None and s > start), None)
                if end is None:
                    end = _clip_duration(stem)
                if not end or end <= start:
                    continue                             # no timestamp/source bound; do not invent a span
            body = text[m.end():(marks[i + 1].start() if i + 1 < len(marks) else len(text))].strip()
            if not body:
                continue
            # Split the block into sentences and spread them proportionally across [start, end], so a
            # long 9-minute block doesn't collapse into ONE giant segment (which would dominate search
            # and swamp a short, precise line like "...Rechi Mini Robot").
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body) if s.strip()]
            if len(sents) <= 1:
                segs.append({"start_s": round(start, 2), "end_s": round(end, 2),
                             "tc": _tc(start), "text": body})
                continue
            span = end - start
            chars = sum(len(s) for s in sents) or 1
            acc = 0
            for s in sents:
                t0 = start + span * (acc / chars)
                acc += len(s)
                t1 = start + span * (acc / chars)
                segs.append({"start_s": round(t0, 2), "end_s": round(t1, 2),
                             "tc": _tc(t0), "text": s})
        return segs
    # fallback: no timecodes -> proportional
    dur = _clip_duration(stem)
    total = max(1, len(text))
    segs, cur = [], 0
    for sent in re.split(r"(?<=[.!?])\s+", text):
        sent = sent.strip()
        if not sent:
            continue
        pos = text.find(sent[:30], cur)
        if pos < 0:
            pos = cur
        cur = pos + len(sent)
        start = pos / total * dur if dur else 0.0
        segs.append({"start_s": round(start, 1), "end_s": round(start, 1),
                     "tc": _tc(start), "text": sent})
    return segs


def _write_cache(path, data, *, directory=None):
    """Publish a transcript without following an existing cache symlink/hardlink on write."""
    directory = os.fspath(directory) if directory is not None else os.path.dirname(path)
    root = os.path.normcase(os.path.realpath(directory))
    target = os.path.normcase(os.path.realpath(path))
    if os.path.commonpath([root, target]) != root:
        raise ValueError("Transcript cache path escapes its intended directory")
    os.makedirs(directory, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory,
                                         prefix="transcript-", suffix=".tmp", delete=False) as f:
            tmp = f.name
            json.dump(data, f, indent=2)
        os.replace(tmp, path)
    finally:
        if tmp and os.path.exists(tmp):
            os.remove(tmp)


def get_transcript(clip=None, allow_whisper=False, read_only=False):
    """SOURCE-SELECTION decision. Returns {source, segments} or {error,...}.
    Lazy + cached: transcribes at most once per clip."""
    stem = _stem(clip)
    if not read_only:
        os.makedirs(TDIR, exist_ok=True)
    cache = os.path.join(TDIR, stem + ".json")
    srt = os.path.join(TDIR, stem + ".srt")
    txt = os.path.join(TDIR, stem + ".txt")
    resolve_ai = os.path.join(ROOT, "data", "resolve_ai", stem + ".json")

    # PRIORITY: a HUMAN Resolve export (.srt/.txt) ALWAYS wins over an auto-generated Whisper
    # cache. Whisper garbles proper nouns (it spelled the "Rechi" robot as "Ritchie"); the human
    # export is authoritative and carries exact timecodes. Parsing them is cheap (no re-transcription),
    # so we re-read them each call rather than let a stale .json cache shadow them. The .json cache is
    # reserved for the Whisper fallback only. (Fixes: "it can't find Rechi" — it was searching Whisper.)

    # A. Resolve-exported SRT — precise timecodes, highest quality
    if os.path.exists(srt):
        segs = parse_srt(srt)
        if not read_only:
            _write_cache(cache, {"source": "resolve_srt", "segments": segs}, directory=TDIR)
        return {"source": "resolve_srt", "segments": segs}

    # B. Resolve-exported TXT (may carry [HH:MM:SS:FF] markers → exact; else proportional estimate)
    if os.path.exists(txt):
        segs = parse_txt(txt, stem)
        if not read_only:
            _write_cache(cache, {"source": "resolve_txt", "segments": segs}, directory=TDIR)
        return {"source": "resolve_txt", "segments": segs}

    # B2. Resolve's OWN native transcription (run_ai_clip_analysis -> resolve_bridge/transcribe_native.py,
    # ADR-026 re-verified 2026-09-21). Ranked below the human SRT/TXT export (still a human-verified
    # transcript is authoritative over any automated one) but ABOVE the generic Whisper cache - it's
    # frame-accurate off the real clip timeline and can carry speaker labels Whisper's base model doesn't
    # produce. Opt-in only: it exists here only if the user explicitly ran run_ai_clip_analysis - never
    # triggered automatically, unlike Whisper's own automated fallback below.
    if os.path.exists(resolve_ai):
        d = json.load(open(resolve_ai, encoding="utf-8"))
        return {"source": "resolve_native", "segments": d.get("segments", [])}

    # C. cache — only reached when no human export exists (i.e. a prior Whisper run)
    if os.path.exists(cache):
        d = json.load(open(cache, encoding="utf-8"))
        if d.get("segments"):
            return {"source": "cache", "segments": d["segments"]}

    # D. local Whisper (only if asked - it's the slow automated fallback)
    if allow_whisper and not read_only:
        try:
            import transcribe  # tools/transcribe.py (whisper backend)
            src_clip = clip if (clip and os.path.isabs(clip)) else os.path.join(ROOT, "data", stem + ".mp4")
            segs, _info = transcribe.transcribe(src_clip)
            if segs and not _info.get("no_audio"):
                _write_cache(cache, {"source": "whisper", "segments": segs}, directory=TDIR)
                return {"source": "whisper", "segments": segs}
        except Exception as e:
            return {"error": f"whisper failed: {e}", "segments": []}

    # E. VISUAL-DESCRIPTION transcript - no audio transcript, but the clip is prepped, so use the vision
    #    model's timecoded frame descriptions AS a transcript (what's SEEN, in lieu of what's said). This
    #    makes word-search work on speechless footage (AI clips, b-roll). NOT cached (a real audio
    #    transcript later should still win).
    vpath = os.path.join(ROOT, "data", "index", stem + ".json")
    if os.path.exists(vpath):
        try:
            frames = json.load(open(vpath, encoding="utf-8")).get("frames", [])
            segs = [{"start_s": float(f["t"]), "end_s": round(float(f["t"]) + 2.0, 2),
                     "text": f.get("desc", "")} for f in frames if f.get("desc")]
            if segs:
                return {"source": "visual", "segments": segs}
        except (OSError, ValueError, KeyError):
            pass

    # nothing available yet
    return {"error": f"no transcript for '{stem}'. Export Resolve's subtitles to {os.path.relpath(srt, ROOT)}, "
                     f"or call with allow_whisper=True to transcribe locally.", "segments": []}


_FUZZY_STOP = {"the", "and", "with", "that", "this", "find", "where", "when", "show",
               "clip", "moment", "part", "them", "they", "about", "into", "from", "video"}

# ---------- name aliases (bulletproof proper-noun search) ----------
# Auto-transcripts garble names (Reachy -> "Rechi"/"Ritchie"). Fuzzy matching helps but can't beat
# a near-collision like reachy~reach. The robust fix: let the user (or agent) TEACH the mapping once
# -> "reachy" is stored as an alias of the transcript's actual token "rechi", and every future query
# containing "reachy" is rewritten to "rechi" AND gets a strong exact-match bonus = #1, deterministic.
# Project-wide + persistent (survives footage changes; just add new aliases for new clips).
ALIAS_PATH = os.path.join(ROOT, "data", "name_aliases.json")
# data/ is entirely gitignored, so ALIAS_PATH itself has NO version history - an edit just silently
# overwrites it, with no trail of who wrote what when. This log exists specifically so a bad entry
# (whatever wrote it, however it got in) can be traced and stripped precisely, instead of the
# forensic dead-end this was before it existed (2026-09-28: a planted-looking alias was found with
# no record of which session/tool-call wrote it). Append-only JSONL,
# one line per add/remove, never rewritten - a log that could itself be silently edited defeats the
# point.
ALIAS_LOG_PATH = os.path.join(ROOT, "data", "name_aliases.log")


def _as_list(v):
    """One alias may map to several canonicals ('jensen' -> 'man in a leather jacket', 'man with grey
    hair'). Older files store a single string; both shapes load as a list of non-empty strings."""
    items = v if isinstance(v, (list, tuple)) else [v]
    out = []
    for x in items:
        s = str(x).strip()
        if s and s.lower() not in (o.lower() for o in out):
            out.append(s)
    return out


def load_aliases():
    """{alias: [canonical, ...]} - always lists, whatever shape the file has."""
    try:
        d = json.load(open(ALIAS_PATH, encoding="utf-8"))
        al = {str(k).lower().strip(): _as_list(v) for k, v in d.items() if k}
        return {k: v for k, v in al.items() if k and v}
    except (OSError, ValueError, AttributeError):
        return {}


def _save_aliases(al):
    os.makedirs(os.path.dirname(ALIAS_PATH), exist_ok=True)
    json.dump(al, open(ALIAS_PATH, "w", encoding="utf-8"), indent=2)


def _log_alias_event(action, alias, canonical):
    import time
    entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "action": action,
              "alias": str(alias), "canonical": str(canonical)}
    try:
        os.makedirs(os.path.dirname(ALIAS_LOG_PATH), exist_ok=True)
        with open(ALIAS_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError:
        pass    # logging failure shouldn't block the actual add/remove


def add_alias(alias, canonical):
    """Register alias -> canonical (the spelling that's actually IN the transcript). An alias can have
    several canonicals: adding another ADDS it (a repeat of one already there is ignored); use
    remove_alias to drop one or all. Returns the map {alias: [canonical, ...]}.
    Logged (see ALIAS_LOG_PATH) so a bad entry can always be traced back to when it was added."""
    al = load_aliases()
    key = str(alias).lower().strip()
    al[key] = _as_list(al.get(key, []) + [str(canonical)])
    _save_aliases(al)
    _log_alias_event("add", alias, canonical)
    return al


def remove_alias(alias, canonical=None):
    """Un-register `alias` (all of its canonicals), or only `canonical` when given. Returns
    (True, removed) where removed is the canonical text (several are joined with ' | '), or
    (False, None) if nothing matched. Logged with the value removed, so removal is auditable too."""
    al = load_aliases()
    key = str(alias).lower().strip()
    if key not in al:
        return False, None
    if canonical is None or not str(canonical).strip():
        removed = al.pop(key)
    else:
        want = str(canonical).strip().lower()
        removed = [c for c in al[key] if c.lower() == want]
        if not removed:
            return False, None
        al[key] = [c for c in al[key] if c.lower() != want]
        if not al[key]:
            del al[key]
    _save_aliases(al)
    text = " | ".join(removed)
    _log_alias_event("remove", alias, text)
    return True, text


def _apply_aliases(query, aliases):
    """Rewrite alias terms in the query to their canonical transcript spelling. Returns
    (expanded_query, [canonical terms injected]). Longest aliases first so multi-word wins. An alias
    with several canonicals is replaced by all of them (for keyword scoring); semantic scoring uses
    alias_variants instead so the meanings are not blended into one muddy query."""
    q, canon = query, []
    for a in sorted(aliases, key=len, reverse=True):
        pat = re.compile(r"\b" + re.escape(a) + r"\b", re.IGNORECASE)
        if pat.search(q):
            cs = _as_list(aliases[a])
            q = pat.sub(lambda _m, joined=" ".join(cs): joined, q)
            canon.extend(cs)
    return q, canon


def alias_variants(query, aliases, cap=8):
    """The query once per way of choosing ONE canonical for each alias it contains
    ('find jensen' -> 'find man in a leather jacket', 'find man with grey hair', ...). Capped so
    several multi-meaning aliases in one query cannot multiply out of control. No alias -> [query]."""
    variants = [query]
    for a in sorted(aliases, key=len, reverse=True):
        pat = re.compile(r"\b" + re.escape(a) + r"\b", re.IGNORECASE)
        if not pat.search(query):
            continue
        variants = [pat.sub(lambda _m, c=c: c, v) for v in variants for c in _as_list(aliases[a])][:cap]
    return variants


def rank_variants(variants, texts):
    """embed_rank.rank for each query variant; per-text best score, so a moment matching ANY of the
    canonicals ranks as high as it would for that canonical alone."""
    import embed_rank
    best = None
    for v in variants:
        s = embed_rank.rank(v, texts)
        best = list(s) if best is None else [max(a, b) for a, b in zip(best, s)]
    return best


def _fuzzy_corpus_scores(query, texts):
    """Per-segment NEAR-MISS score, IDF-weighted so a DISTINCTIVE garbled name dominates.

    Why IDF: auto-transcripts garble proper nouns (Reachy -> "Rechi" in Resolve, "Ritchie" in
    Whisper). A plain fuzzy match also fires on common words — "robot" is a near-miss of
    "robotic/robotics", which lights up an entire robotics keynote and buries the one name that
    actually disambiguates. So we weight each query token's near-miss by how RARE it is:
      idf = log((N+1)/(df+1))  — df = # segments it near-matches.
    A name that matches ~8 of 200 segments gets a big weight; "robot" (matches ~everything) gets
    almost none. Result: 'reachie' pins the Rechi/Ritchie moment regardless of which transcript is
    active. Only near-misses (0.70..<1.0) count; exact hits are the keyword pass's job. Tokens < 4
    chars and common filler are skipped."""
    N = len(texts)
    scores = [0.0] * N
    qtok = [w for w in re.findall(r"[a-z0-9']+", query.lower())
            if len(w) >= 4 and w not in _FUZZY_STOP]
    if not qtok or N == 0:
        return scores
    from collections import Counter
    seg_tokens = [set(re.findall(r"[a-z0-9']+", t.lower())) for t in texts]
    doc_df = Counter()                     # how many segments each corpus token appears in
    for toks in seg_tokens:
        for t in toks:
            doc_df[t] += 1
    # Only fuzzy-match query words that are NOT already in the transcript. If the word IS present
    # (e.g. "robot" in a robotics keynote), the exact keyword/semantic passes handle it — fuzzing it
    # would just near-match "robots/robotic" everywhere and bury the name. A word that's ABSENT is
    # almost certainly the misspelling we need to bridge ("reachy"/"reachie" -> "rechi"/"ritchie").
    qtok = [q for q in qtok if q not in doc_df]
    for q in qtok:
        for i, toks in enumerate(seg_tokens):
            best, best_t = 0.0, None
            for t in toks:
                # A garbled proper noun keeps its initial letter and rough length
                # (reachy/reachie -> "rechi"/"ritchie", all 'r', ~5-7 chars). This gate kills the
                # nastiest false positive: 'reachy'~'each' (0.80) — 'each' starts 'e', so it's out.
                if t[0] != q[0] or abs(len(t) - len(q)) > 2:
                    continue
                r = difflib.SequenceMatcher(None, q, t).ratio()
                if r > best:
                    best, best_t = r, t
            if not best_t or not (0.70 <= best < 0.999):
                continue
            # Weight by rarity of the ACTUAL matched word, not the query word. 'reachy' is close to
            # BOTH the rare name "rechi" (~8 segs, big idf) AND the common word "reach/reached"
            # (many segs, tiny idf) — so a segment matching the NAME scores high while one matching
            # the common word barely moves. This is what makes a garbled name win regardless of how
            # the query is phrased ("find the reachy robot" vs just "reachy").
            idf = math.log((N + 1) / (doc_df[best_t] + 1))
            scores[i] += best * idf
    return scores


def search(query, clip=None, n=3, allow_whisper=False, read_only=False):
    t = get_transcript(clip, allow_whisper=allow_whisper, read_only=read_only)
    if t.get("error"):
        return {"error": t["error"], "moments": []}
    segs = t["segments"]
    if not segs:
        return {"error": "transcript empty", "moments": []}
    import embed_rank
    from keymoments import _keyword_scorer as kw
    texts = [s["text"] for s in segs]
    # Rewrite any known alias to the transcript's real spelling FIRST (reachy -> rechi), and note the
    # canonical terms so we can give segments that actually contain them a decisive exact-match bonus.
    eq, canon = _apply_aliases(query, load_aliases())
    canon_pats = [re.compile(r"\b" + re.escape(c.lower()) + r"\b") for c in canon]
    sem = rank_variants(alias_variants(query, load_aliases()), texts)   # cached corpus, one query encode each
    fz = _fuzzy_corpus_scores(eq, texts)                      # idf-weighted near-miss (garbled names)

    def _canon_hits(txt):
        tl = txt.lower()
        return sum(1 for p in canon_pats if p.search(tl))

    # hybrid = semantic + exact-keyword + rare-near-miss + STRONG bonus for an aliased-name exact hit.
    # The alias bonus (3.0/hit) makes a taught name deterministic #1; fuzzy still covers untaught
    # spellings, and works regardless of transcript ('reachie'~Resolve "Rechi" / Whisper "Ritchie").
    combined = [sem[i] + 0.15 * kw(eq, texts[i]) + 1.0 * fz[i] + 3.0 * _canon_hits(texts[i])
                for i in range(len(segs))]
    order = sorted(range(len(segs)), key=lambda i: combined[i], reverse=True)[:n]
    top = [{"tc": segs[i].get("tc") or _tc(segs[i].get("start_s") or 0),
            "start_s": segs[i].get("start_s") or 0, "score": round(combined[i], 3),
            "text": segs[i]["text"][:120]} for i in order]
    method = "alias+hybrid+fuzzy" if canon else "hybrid+fuzzy"
    return {"query": query, "expanded": eq, "source": t["source"], "method": method, "moments": top}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: transcript_search.py <query> [--whisper]")
        raise SystemExit(2)
    q = " ".join(a for a in sys.argv[1:] if not a.startswith("--"))
    res = search(q, allow_whisper="--whisper" in sys.argv)
    print(json.dumps(res, indent=2))
