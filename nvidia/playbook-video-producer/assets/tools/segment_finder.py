"""segment_finder.py - "find EVERY segment with X" as trimmed spans (not top-3 points).

The coarse-to-fine idea (user, 2026-07-21): spend the CHEAP signal first to decide WHERE to look,
then the EXPENSIVE one only there. So:
  1. TRANSCRIPT (cheap) - where is X said? (alias/fuzzy aware) -> target regions.
  2. VISUAL INDEX (already built) - which sampled frames actually SHOW X? -> confirm/locate.
  3. Merge into spans, each windowed to ~when it's visible (fast/approximate).
  4. (optional, targeted) vision_refine: densify frames INSIDE the target regions only, to tighten
     the in/out points - the time-intensive resource, aimed by steps 1-2. Scales to long recordings.

Returns spans [(start_s, end_s), ...] ready to drop on a Resolve timeline back-to-back.

  python tools/segment_finder.py "robots"
  python tools/segment_finder.py "reachy robot" --refine
"""
from __future__ import annotations
import os
import re
import sys
import json
import statistics
import math

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import visual_index
import transcript_search
import model_config           # runtime-swappable model names
from media_safety import same_path

DEFAULT_CLIP = "CESvideoplayback"
_STOP = {"the", "a", "an", "every", "all", "clip", "clips", "segment", "segments", "moment",
         "moments", "find", "with", "show", "me", "of", "that", "where", "put", "them", "into",
         "timeline", "and", "back", "to", "cropped", "visible", "when", "they", "are"}


_VEXT = (".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi")


def _stem(clip):
    # strip ONLY a real video extension - names like 'LTX_2.3_t2v_00001_' have dots but no extension,
    # and a naive splitext would mangle them to 'LTX_2' (then the index lookup misses).
    if not clip:
        return DEFAULT_CLIP
    base = os.path.basename(clip)
    root, ext = os.path.splitext(base)
    return root if ext.lower() in _VEXT else base


def _probe_duration(video):
    try:
        duration = visual_index._duration(video)
        return duration if duration and math.isfinite(duration) and duration > 0 else 0.0
    except (OSError, ValueError, TypeError):
        return 0.0


def _duration(stem, source=None):
    for ext in _VEXT:
        p = os.path.join(ROOT, "data", stem + ext)
        if os.path.exists(p) and (source is None or same_path(source, p)):
            duration = _probe_duration(p)
            if duration:
                return duration
    # off-project footage (e.g. C:\Downloads): prep recorded the real duration (and path) in the index.
    # WITHOUT this, _duration returns 0 -> callers use 1e9 -> spans are NOT clamped to the clip and can
    # run past its end. So this is what keeps every span inside [0, real_duration].
    for kind in ("index", "resolve_ai"):
        ipath = os.path.join(ROOT, "data", kind, stem + ".json")
        try:
            with open(ipath, encoding="utf-8") as f:
                idx = json.load(f)
        except (OSError, ValueError):
            idx = {}
        v = idx.get("video")
        v = v if isinstance(v, str) else None
        if v:
            v = v if os.path.isabs(v) else os.path.join(ROOT, v)
        if source is not None and (not v or not same_path(source, v)):
            continue
        d = idx.get("duration")
        if isinstance(d, (int, float)) and math.isfinite(d) and d > 0:
            return float(d)
        if v and os.path.exists(v):
            duration = _probe_duration(v)
            if duration:
                return duration
    return 0.0


def _source_duration(clip, stem):
    explicit = clip and (os.path.dirname(clip) or os.path.splitext(clip)[1].lower() in _VEXT)
    source = os.path.abspath(clip) if explicit else None
    if clip and os.path.isfile(source or clip):
        duration = _probe_duration(source or clip)
        if duration and math.isfinite(duration) and duration > 0:
            return duration
    duration = _duration(stem, source=source) if explicit else _duration(stem)
    return duration if duration and math.isfinite(duration) and duration > 0 else 0.0


def _duration_error(stem):
    return (f"Cannot determine source duration for '{stem}'. Reconnect the source footage and prep it "
            "again, or refresh Resolve AI analysis with the clip duration before searching.")


def _video_from_index(stem):
    """The real footage path recorded in the visual index at prep time. Footage often lives OFF the
    project (e.g. C:\\Users\\...\\Downloads), so a stem alone can't locate the file - but prep saved
    the absolute path, and refine needs the actual frames. Returns it only if it still exists on disk."""
    ipath = os.path.join(ROOT, "data", "index", stem + ".json")
    if os.path.exists(ipath):
        try:
            v = json.load(open(ipath, encoding="utf-8")).get("video")
            if v and os.path.exists(v):
                return v
        except (OSError, ValueError):
            pass
    return None


def _object_terms(query):
    """Meaningful object words from the query (drop filler/verbs) - e.g. 'find every clip with
    robots' -> ['robots']. Used to keyword-confirm a frame actually depicts the thing."""
    return [w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) >= 3 and w not in _STOP]


def _merge(spans, gap=2.5):
    """Merge overlapping / near-adjacent (< gap seconds apart) spans."""
    out = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1] + gap:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append([s, e])
    return [(round(s, 2), round(e, 2)) for s, e in out]


def _semantic(query, idx, index_json, descs):
    """Semantic score per frame. FAST PATH: if the vector index (<stem>.emb.npy) exists and its row count
    matches the frame count, load it and dot-product the query (no corpus re-encode). Else fall back to
    embed_rank.rank (re-encodes the corpus) so un-migrated / no-sentence-transformers setups still work."""
    import embed_rank
    ep = visual_index.emb_path(index_json)
    if os.path.exists(ep):
        try:
            import numpy as np
            emb = np.load(ep)
            if emb.shape[0] == len(descs):
                scores = embed_rank.rank_with(query, emb)
                if scores is not None:
                    return scores
        except Exception:
            pass
    return embed_rank.rank(query, descs)


SEMANTIC_FLOOR = 0.30   # same calibration as triage_candidates: real matches ~0.5-0.7, non-matches ~0.0-0.3


def _visual_hits(query, stem, detail=False):
    """Frames from the cached visual index that actually SHOW the object. Uses semantic score with an
    adaptive threshold + a keyword confirm on the object noun (so 'a small white robot' beats a frame
    that merely says 'no robots'). Returns [(t, score), ...], or [(t, score, keyword_supported), ...] with
    detail=True. `keyword_supported` is True only when the description NAMES the thing (enough of the query's
    words), as opposed to matching purely on meaning: refine_spans lets only keyword-supported hits skip the
    vision check, because a lattice tower scores well against "golden gate bridge" on meaning alone (found
    live 2026-10-02: a communications tower came back for a bridge query).

    BUG FOUND LIVE 2026-09-28: the adaptive threshold alone (mean + 0.5*std of THIS CLIP's OWN frames)
    has no absolute floor, so it always flags roughly the top third of ANY clip's frames as "hits" -
    even a clip with nothing to do with the query. Reproduced: searching "the golden gate bridge"
    across a bin flagged a lynx clip (scores 0.11-0.45) and a small-cat clip (scores 0.076-0.078) as
    hits, both squarely in the non-match range triage_candidates already documents (~0.0-0.3). Fix:
    the same absolute floor triage_candidates uses, as a hard minimum alongside the adaptive bar -
    whichever is stricter wins, so a clip that's uniformly irrelevant can no longer slip through just
    because a few of its frames are relatively less-irrelevant than its other frames."""
    path = visual_index.index_path(os.path.join(ROOT, "data", stem + ".mp4"))
    if not os.path.exists(path):
        return []
    idx = json.load(open(path, encoding="utf-8"))
    frames = idx.get("frames", [])
    if not frames:
        return []
    import embed_rank
    descs = [f["desc"] for f in frames]
    sem = _semantic(query, idx, path, descs)   # persisted vectors if valid, else re-encode
    terms = _object_terms(query)

    # A description "names the object" when it contains enough of the query's distinct words, not just one of
    # them: "golden" alone (golden hour, golden light) must not count for "golden gate bridge".
    need = max(1, -(-len(terms) * 3 // 5))                 # ceil(60%): 1 of 1, 2 of 2, 2 of 3, 3 of 4 ...

    def has_term(desc):
        d = desc.lower()
        return sum(bool(re.search(r"\b" + re.escape(t) + r"s?\b", d)) for t in set(terms)) >= need

    # adaptive threshold (relative to THIS clip's own frames), floored by an ABSOLUTE calibrated
    # minimum so a uniformly-irrelevant clip can't pass just by having some frames less-irrelevant
    # than its others - see SEMANTIC_FLOOR / the docstring above for the live failure this fixes.
    thr = max(SEMANTIC_FLOOR, statistics.mean(sem) + 0.5 * (statistics.pstdev(sem) or 0))
    hits = []
    for i, f in enumerate(frames):
        kwhit = has_term(f["desc"])
        # a frame qualifies if it names the object, OR is a strong semantic match
        if kwhit or sem[i] >= thr:
            # negations sometimes creep into VLM text ("no robot"); drop obvious ones
            if kwhit and re.search(r"\bno (?:" + "|".join(_object_terms(query)) + r")s?\b", f["desc"].lower()):
                continue
            hits.append((f["t"], round(sem[i] + (0.3 if kwhit else 0), 3), bool(kwhit)) if detail
                        else (f["t"], round(sem[i] + (0.3 if kwhit else 0), 3)))
    return hits


def _resolve_ai_hits(query, stem, win=7.0):
    """Scene-level hits from Resolve's native AI analysis (data/resolve_ai/{stem}.json).
    Falls back to this when our visual index doesn't exist. Returns [(t_mid, score), ...]."""
    ai_path = os.path.join(ROOT, "data", "resolve_ai", stem + ".json")
    if not os.path.exists(ai_path):
        return []
    try:
        data = json.load(open(ai_path, encoding="utf-8"))
    except (OSError, ValueError):
        return []
    scenes = data.get("scenes") or []
    if not scenes:
        # flat clip-level tags only — treat whole clip as one hit if any tag matches
        tags = " ".join(data.get("clip_tags") or []).lower()
        q = query.lower()
        if any(w in tags for w in re.findall(r"[a-z0-9]+", q) if len(w) >= 3):
            dur = data.get("duration") or 0
            return [(dur / 2, 0.5)] if dur else []
        return []
    q_words = set(re.findall(r"[a-z0-9]+", query.lower()))
    hits = []
    for scene in scenes:
        tags = set(re.findall(r"[a-z0-9]+", " ".join(scene.get("tags") or []).lower()))
        desc = (scene.get("description") or "").lower()
        overlap = q_words & tags
        in_desc = any(w in desc for w in q_words if len(w) >= 3)
        if overlap or in_desc:
            t_mid = ((scene.get("start") or 0) + (scene.get("end") or 0)) / 2
            score = 0.4 + 0.1 * min(len(overlap), 5)
            hits.append((t_mid, round(score, 3)))
    return hits


def _is_broad(query):
    """'find EVERY / ALL clips with robots' = breadth (union everything). A named thing = tight."""
    return bool(re.search(r"\b(every|all|each|any|throughout|entire|everything)\b", query.lower()))


def triage_scores(query, stems):
    """Best-frame cosine similarity per clip from the persisted vector index (encode the query ONCE):
    {stem: score}. Clips without a .emb.npy are omitted. Empty {} if sentence-transformers is absent."""
    import numpy as np
    import embed_rank
    m = embed_rank._model()
    if m is None:
        return {}
    qv = np.asarray(m.encode([query], normalize_embeddings=True, show_progress_bar=False), dtype="float32")[0]
    out = {}
    for stem in stems:
        ep = visual_index.emb_path(os.path.join(ROOT, "data", "index", stem + ".json"))
        if not os.path.exists(ep):
            continue
        try:
            out[stem] = float((np.load(ep) @ qv).max())
        except Exception:
            pass
    return out


def triage_candidates(query, stems, top_k=25, floor=0.30):
    """Which clips are worth the EXPENSIVE VLM refine: best-frame-similarity outliers above an absolute
    floor, capped at top_k (a fast clip-level pre-filter over the persisted vectors, so we don't refine
    every clip). Returns (candidates_sorted, scores, floor), or (None, {}, None) when there are no vectors -
    in which case the caller searches every clip.
    An ABSOLUTE floor (calibrated: real matches sit ~0.5-0.7, non-matches ~0.0-0.3 for this model), NOT a
    mean+std gate - a mean/std over ALL scores is inflated by the hits themselves on a small or hit-heavy
    bin, which would raise the threshold ABOVE the real matches and drop them. top_k bounds the refine cost."""
    scores = triage_scores(query, stems)
    if not scores:
        return None, {}, None
    cands = sorted([s for s in scores if scores[s] >= floor], key=lambda s: scores[s], reverse=True)[:top_k]
    return cands, scores, floor


def find_object_spans(query, clip=None, pre_said=3.0, post_said=22.0, vis_win=7.0,
                      max_spans=25, region_pad=15.0, n_said=14, broad=None, read_only=False):
    """Return {spans, ...}. COARSE-TO-FINE by default: the transcript decides WHERE to look and the
    visual index only counts INSIDE those target regions, so a NAMED query ('reachy robot') stays
    tight. A BROAD query ('every clip with robots') unions all spoken + seen hits across the clip.
    Auto-detected from wording, overridable via broad=."""
    stem = _stem(clip)
    dur = _source_duration(clip, stem)
    if not dur:
        return {"error": _duration_error(stem), "query": query, "spans": [], "n_spans": 0,
                "total_s": 0, "said_hits": 0, "signals": []}
    broad = _is_broad(query) if broad is None else broad
    tr = transcript_search.search(query, clip=clip, n=n_said, **({"read_only": True} if read_only else {}))
    moms = [m for m in tr.get("moments", []) if m.get("start_s") is not None]
    top = max((m.get("score", 0) for m in moms), default=0)
    # broad -> loose (keep the whole cluster); tight -> only strong hits (drop weak stragglers)
    # Moments from the VISUAL-description fallback (a clip with no real transcript) are semantic scores on the
    # same scale as the clip triage: real matches ~0.5-0.7, non-matches ~0.0-0.3. Give them that absolute floor.
    # Found live 2026-10-02: a communications tower scored 0.25-0.27 for "golden gate bridge", every frame beat
    # the 0.2 minimum meant for real transcript text, and the whole clip became a candidate span.
    floor = SEMANTIC_FLOOR if tr.get("source") == "visual" else 0.2
    keep = max((0.25 if broad else 0.45) * top, floor)
    said = [float(m["start_s"]) for m in moms if m.get("score", 0) >= keep]
    visual = _visual_hits(query, stem)                     # [(t, score)]
    if not visual:                                         # no our-index → try Resolve AI scenes
        visual = _resolve_ai_hits(query, stem, win=vis_win)
    spans, sources = [], []

    if broad:
        # union: every spoken mention region + every visual hit across the whole clip
        for t in said:
            spans.append((max(0.0, t - pre_said), min(dur, t + post_said)))
            sources.append(("said", round(t, 1)))
        for t, sc in visual:
            spans.append((max(0.0, t - vis_win), min(dur, t + vis_win)))
            sources.append(("seen", round(t, 1)))
    elif said:
        # targeted: spoken regions gate which visual hits count (tight for a named thing)
        for rs, re_ in _merge([(max(0.0, t - pre_said), min(dur, t + post_said)) for t in said], gap=region_pad):
            spans.append((rs, re_))
            sources.append(("said_region", round(rs, 1), round(re_, 1)))
            for t, sc in visual:
                if rs - region_pad <= t <= re_ + region_pad:
                    spans.append((max(0.0, t - vis_win), min(dur, t + vis_win)))
                    sources.append(("seen_in_region", round(t, 1)))
    else:
        for t, sc in visual:                               # nothing said -> purely visual object
            spans.append((max(0.0, t - vis_win), min(dur, t + vis_win)))
            sources.append(("seen", round(t, 1)))

    merged = _merge([(max(0.0, s), min(dur, e)) for s, e in spans
                     if math.isfinite(s) and math.isfinite(e) and min(dur, e) > max(0.0, s)])
    merged = [(s, min(dur, e)) for s, e in merged if min(dur, e) > s]
    if len(merged) > max_spans:
        merged = sorted(sorted(merged, key=lambda se: se[1] - se[0], reverse=True)[:max_spans])
    total = round(sum(e - s for s, e in merged), 1)
    return {"query": query, "source": tr.get("source"), "broad": broad, "targeted": bool(said),
            "spans": merged, "n_spans": len(merged), "total_s": total,
            "said_hits": len(said), "signals": sources}


def _sees(video, t, obj, model, timeout=60):
    """Fast yes/no vision check: is `obj` (or something clearly related to it) visible in the frame
    at time t? Uses a tiny num_predict so it's much cheaper than a full description - we only need
    presence, not prose.

    The question asks about the SUBJECT, not a literal noun match - found live 2026-09-29: a strict
    "is a <literal noun> visible?" check wrongly rejected real matches on a technicality. Query
    "NVIDIA Spark laptop" against a frame the index itself described as "NVIDIA RTX Spark computer
    hardware" got a correct-but-useless "no", because the NVIDIA Spark product is a small desktop
    unit, not literally a laptop - a strict model quite reasonably refused to call it one. For a vague/
    colloquial search to work the way people actually search ("find the Spark thing", "laptop shots"),
    the check needs to accept "same subject/product/device, even if not the exact literal word",
    not just an exact noun match - while still rejecting genuinely unrelated content.

    Returns (answer, error). `answer` is True/False only when the model gave a real yes/no. It is None
    when the check could not be run at all, and `error` says why. A failed check must NEVER be read as
    "not visible": found live 2026-10-02, the old version returned False for every failure, so when Ollama
    could not start the model for image input (HTTP 500: out of memory, or llama-server exiting with
    0xc0000409) every unconfirmed match was silently dropped and the search reported "none contained X"
    for footage that clearly showed it."""
    import requests
    tmp = None
    try:
        b64, tmp = visual_index._frame_b64(video, round(float(t), 2))
        if not b64:
            return None, "could not extract a frame (ffmpeg missing, or the footage is unreadable)"
        resp = requests.post(f"{visual_index.OLLAMA}/api/chat", json={
            "model": model, "think": False,
            "messages": [{"role": "user",
                          "content": (f"Does this image show '{obj}', or something clearly the same "
                                      f"subject/product/device even if not an exact literal match "
                                      f"(e.g. a related shot, render, or close variant of it)? "
                                      f"Answer only yes or no."),
                          "images": [b64]}],
            # Same context cap preparation uses: without it Ollama loads the model at its full default
            # context (262144 for gemma4), wasting memory and forcing a reload when prep's 8192 differs.
            "stream": False, "options": {"num_predict": 4, "temperature": 0,
                                         "num_ctx": getattr(visual_index, "CAPTION_NUM_CTX", 8192)}},
            timeout=timeout)
        status = getattr(resp, "status_code", 200)
        try:
            r = resp.json()
        except ValueError:
            return None, f"{model}: HTTP {status}, not JSON: {str(getattr(resp, 'text', ''))[:120]}"
        if status != 200 or r.get("error"):
            return None, f"{model}: {str(r.get('error') or ('HTTP ' + str(status)))[:200]}"
        ans = ((r.get("message") or {}).get("content") or "").strip().lower()
        if not ans:
            return None, f"{model}: empty answer (the model may not accept images)"
        return ans.startswith("y"), None
    except Exception as e:                                   # noqa: BLE001 - report, never read as "no"
        return None, f"{model}: {type(e).__name__}: {str(e)[:160]}"
    finally:
        if tmp:
            try:
                os.remove(tmp)
            except OSError:
                pass


def refine_spans(query, spans, clip=None, step=4.0, margin=2.0, pad=5.0,
                 model=None, max_frames=60, progress=None):
    """VISION-TIGHTEN coarse spans to the exact on-screen in/out. Within each span (+pad) we sample
    frames every `step`s and ask the vision model 'is <obj> visible?'; the span becomes
    [first_yes - margin, last_yes + margin]. A span with NO yes is dropped (kills transcript-only
    false positives). Budget-bounded: `step` widens so total samples <= max_frames, so it stays fast
    even on a broad query. Returns (refined_spans, stats).

    Seeded from the ALREADY-COMPUTED visual index first (found live 2026-09-29, user question: "we
    already extracted the frames, why is it doing that again?" - fair point, it was pure waste). A
    span that find_object_spans already corroborated with a real "seen_in_region" hit (index
    description + embedding match, already paid for at prep time, zero new cost to reuse) doesn't
    need a fresh ffmpeg-extract + vision-call round trip to re-prove what's already known - it's
    seeded straight into `yes` and the plan below only spends fresh extraction on the frames that
    still need it: WIDENING the seeded window's confirmed bounds, and fully-checking spans with NO
    prior visual corroboration at all (said_region-only - these are exactly the ones refine exists
    to catch, since a spoken mention with no matching visual description could be a false positive)."""
    stem = _stem(clip)
    video = None
    if clip and os.path.isabs(clip) and os.path.exists(clip):   # footage anywhere on disk (e.g. C:\Downloads)
        video = clip
    else:
        for ext in (".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"):
            p = os.path.join(ROOT, "data", stem + ext)
            if os.path.exists(p):
                video = p
                break
    if not video:                                               # last resort: the path stored in the visual index
        video = _video_from_index(stem)                         # (footage lives off-project, e.g. C:\Downloads)
    if not spans:
        return spans, {"sampled": 0, "kept": 0, "refined": False}
    if not video:
        # Refine was requested but we can't reach the footage to verify -> DROP the (unverified) spans
        # rather than pass coarse false positives through as confirmed matches. Loud stat so it's visible.
        return [], {"sampled": 0, "kept": 0, "dropped": len(spans), "refined": False,
                    "unresolved_video": True}
    # Models to ask, in order. The dedicated vision model comes first: preparation already uses it to read
    # frames reliably, whereas the chat model (the old default here, to avoid a vision-model reload) can fail
    # to start in image mode (see _sees). A model that fails twice in a row is skipped for the rest of this
    # call; if every model fails the checks are reported as FAILED in the stats, never counted as "not visible".
    chain = [m for m in dict.fromkeys([model, model_config.vision(), model_config.orchestrator()]) if m]
    terms = _object_terms(query)
    obj = re.sub(r"s$", "", " ".join(terms)) if terms else query   # full phrase, e.g. "golden gate bridge"
    dur = _source_duration(clip, stem)
    if not dur:
        return [], {"sampled": 0, "kept": 0, "refined": False, "error": _duration_error(stem)}
    windows = [(max(0.0, s - pad), min(dur, e + pad)) for s, e in spans]

    # Seed from the visual index's OWN already-matched hits - free (already computed at prep time),
    # no ffmpeg/vision round trip needed. A span with a seed skips the expensive fresh-sample loop
    # entirely; only seedless (said_region-only) spans still pay for it.
    # Only KEYWORD-supported hits (the description names the thing) count as already confirmed. A frame that
    # matches on meaning alone is exactly what a look-alike produces (a tower for "golden gate bridge"), so a
    # span resting on such hits is still sent to the vision check.
    try:
        seen_hits = [(t, sc) for t, sc, kw in _visual_hits(query, stem, detail=True) if kw]
    except TypeError:                                       # a caller/mocked function without the detail view
        seen_hits = _visual_hits(query, stem)
    yes = {}
    for si, (a, b) in enumerate(windows):
        for t, _sc in seen_hits:
            if a <= t <= b:
                yes.setdefault(si, []).append(t)
    seeded = set(yes)                                       # confirmed by the index itself, not by sampling

    span_dur = sum((e - s) for si, (s, e) in enumerate(windows) if si not in yes) or 1.0
    if span_dur / step > max_frames:                       # widen step to respect the frame budget
        step = span_dur / max_frames
    plan = []
    for si, (a, b) in enumerate(windows):
        if si in yes:
            continue                                        # already confirmed by the existing index - skip
        t = a
        while t <= b:
            plan.append((si, round(t, 2)))
            t += step

    # Ask about the FULL descriptive phrase ("golden gate bridge", not just "bridge"). Used to fall
    # back to the bare head noun on total failure (on the theory an obscure/garbled proper name like
    # "reachy" wouldn't be visually recognized by name) - REMOVED 2026-09-28, found live: that
    # fallback is unsound. "Zero confirmations anywhere" looks identical whether the model can't
    # recognize the name OR the object genuinely isn't in this clip, and for an irrelevant clip the
    # fallback's generic term (e.g. "bridge") then wrongly confirms unrelated content (reproduced:
    # matched a cityscape, a different bridge, and Overwatch gameplay footage on "golden gate
    # bridge"). The full phrase alone was verified live to correctly judge all 3 real matches AND
    # correctly reject the false positives - no fallback needed for the case this was built to fix.
    fails = {m: 0 for m in chain}          # consecutive failures per model; 2 = give up on that model
    errors, first_error, err_spans, gave_up = 0, None, set(), False
    asked = {}                                              # span -> how many frames got a real yes/no
    for k, (si, t) in enumerate(plan):
        ans, err = None, None
        for m in chain:
            if fails[m] >= 2:
                continue
            ans, err = _sees(video, t, obj, m)
            if ans is not None:
                fails[m] = 0
                break
            fails[m] += 1
        if ans is None:                     # no model could answer: this is a FAILED check, not a "no"
            errors += 1
            first_error = first_error or err
            err_spans.add(si)
            if all(fails[m] >= 2 for m in chain):
                gave_up = True              # stop instead of grinding through every remaining frame
                err_spans.update(s2 for s2, _t2 in plan[k + 1:])
        else:
            asked[si] = asked.get(si, 0) + 1
            if ans:
                yes.setdefault(si, []).append(t)
        if progress:
            progress(k + 1, len(plan), si, len(spans), t)
        if gave_up:
            break
    # A span confirmed ONLY by sampling needs more than one lucky "yes": a look-alike (a tower for a bridge) draws
    # an occasional "yes" from a lenient model on one frame of several (found live 2026-10-02: no, yes, no).
    # Require about 30% of the sampled frames (at least 2) to agree, unless the window was sampled at most twice.
    def _needed_yes(n):
        return 1 if n <= 2 else max(2, -(-n * 3 // 10))
    for si in [s for s in list(yes) if s not in seeded and len(yes[s]) < _needed_yes(asked.get(s, 0))]:
        del yes[si]
    refined = []
    for si in range(len(spans)):
        ts = yes.get(si)
        if ts:
            refined.append((max(0.0, ts[0] - margin), min(dur, ts[-1] + margin)))
    merged = [(s, min(dur, e)) for s, e in _merge(refined) if min(dur, e) > s]
    unverified = len([si for si in err_spans if si not in yes])
    stats = {"sampled": len(plan), "kept": len(merged), "dropped": max(0, len(spans) - len(merged) - unverified),
             "step": round(step, 1), "refined": True}
    if errors:
        # Spans that could not be checked are NOT "dropped as not visible"; callers must say the check failed
        # and must not cache the empty result as "searched, nothing there".
        stats.update(vision_errors=errors, vision_error=first_error, unverified=unverified,
                     vision_models_failed=[m for m in chain if fails[m] >= 2])
    return merged, stats


if __name__ == "__main__":
    q = " ".join(a for a in sys.argv[1:] if not a.startswith("--"))
    res = find_object_spans(q or "robots")
    if "--refine" in sys.argv:
        ref, stats = refine_spans(q or "robots", res["spans"],
                                  progress=lambda k, n, si, ns, t: print(f"  frame {k}/{n} @ {t:.0f}s", flush=True))
        res["refined_spans"] = ref
        res["refine_stats"] = stats
    print(json.dumps(res, indent=2))
