"""filler_removal.py - detect filler words ("um / uh / er ...") and dead-air pauses in a clip, and turn
them into a list of spans to ripple-remove. The core span-building is pure (word list + silence list ->
spans), so it's unit-testable; the actual cut is done by the shared remove_spans primitive.

Two independent signals (deliberately separate):
  * FILLERS come from the word-level transcript (whisper.cpp per-word tokens). By DEFAULT only the safe
    disfluencies (um/uh/er/ah/mm/hmm + spellings) that are never real content. `aggressive=True` adds the
    risky discourse markers (like/so/actually/.../"you know"/"i mean") that CAN be real words - opt-in.
  * DEAD-AIR comes from FFmpeg `silencedetect` (audio energy), NOT word gaps - whisper.cpp packs word
    timestamps back-to-back (each word's end == the next word's start), so pauses live *inside* word
    durations and are invisible to a gap check. Audio silence is the correct, ASR-independent signal.

  .venv/Scripts/python.exe tools/filler_removal.py <clip> [--aggressive] [--dead-air 0.6] [--noise -30]
"""
from __future__ import annotations
import os
import re
import sys
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

# Single-token disfluencies that are NEVER real content -> safe to cut by default.
SAFE_FILLERS = {"um", "umm", "ummm", "uh", "uhh", "uhhh", "er", "err", "erm", "ah", "ahh",
                "mm", "mmm", "hmm", "hmmm", "mhm", "uhhuh", "uh-huh", "eh"}
# Discourse markers that are often filler but CAN be meaningful -> only with aggressive=True.
AGGRESSIVE_FILLERS = {"like", "so", "actually", "basically", "literally", "right", "okay", "well"}
# Multi-word filler phrases (matched on a sliding window) - aggressive only.
AGGRESSIVE_PHRASES = [("you", "know"), ("i", "mean"), ("sort", "of"), ("kind", "of")]


def _norm(word):
    """Lowercase, strip surrounding punctuation/space so 'Um,' == 'um'."""
    return re.sub(r"^[^\w]+|[^\w]+$", "", (word or "").strip().lower())


def find_fillers(words, aggressive=False, filler_pad=0.06):
    """[{word,start,end}] -> ([(s,e)...] spans, [{word,start,end}...] hits). Pure."""
    fillers = set(SAFE_FILLERS)
    phrases = []
    if aggressive:
        fillers |= AGGRESSIVE_FILLERS
        phrases = list(AGGRESSIVE_PHRASES)
    words = [w for w in (words or []) if w.get("end", 0) >= w.get("start", 0)]
    norms = [_norm(w["word"]) for w in words]
    spans, hits, consumed = [], [], set()

    def padded(i, j):
        start = max(0.0, words[i]["start"] - filler_pad)
        end = words[j - 1]["end"] + filler_pad
        if i:
            start = max(start, words[i - 1]["end"])
        if j < len(words):
            end = min(end, words[j]["start"])
        return start, max(start, end)

    for i in range(len(words)):                                   # multi-word phrases first (aggressive)
        for ph in phrases:
            j = i + len(ph)
            if j <= len(words) and tuple(norms[i:j]) == ph and not (consumed & set(range(i, j))):
                spans.append(padded(i, j))
                hits.append({"word": " ".join(ph), "start": words[i]["start"], "end": words[j - 1]["end"]})
                consumed |= set(range(i, j))

    for i, w in enumerate(words):                                 # single-token fillers
        if i not in consumed and norms[i] in fillers:
            spans.append(padded(i, i + 1))
            hits.append({"word": w["word"].strip(), "start": w["start"], "end": w["end"]})
    return spans, hits


def silence_to_spans(silences, dead_air=0.6, keep_pad=0.15):
    """silences = [(start,end)] audio-silence intervals (ffmpeg silencedetect). For each longer than
    dead_air, remove the MIDDLE, keeping keep_pad of silence on each side (natural breath survives).
    Returns ([(s,e)...] spans, [{start,end,gap}...] gaps). Pure."""
    spans, gaps = [], []
    for s, e in silences:
        if e - s > dead_air:
            rs, re_ = s + keep_pad, e - keep_pad
            if re_ > rs:
                spans.append((rs, re_))
                gaps.append({"start": round(s, 3), "end": round(e, 3), "gap": round(e - s, 3)})
    return spans, gaps


def build_spans(words, silences, aggressive=False, dead_air=0.6, keep_pad=0.15, filler_pad=0.06):
    """Combine filler spans (from words) + dead-air spans (from silences) -> merged remove list. Pure."""
    fs, hits = find_fillers(words, aggressive=aggressive, filler_pad=filler_pad)
    ds, gaps = silence_to_spans(silences, dead_air=dead_air, keep_pad=keep_pad)
    spans = _merge(fs + ds)
    return {"spans": spans, "fillers": hits, "gaps": gaps,
            "removed_s": round(sum(e - s for s, e in spans), 3)}


def _merge(spans, gap=0.02):
    spans = sorted((max(0.0, s), e) for s, e in spans if e > s)
    out = []
    for s, e in spans:
        if out and s <= out[-1][1] + gap:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return [(round(s, 3), round(e, 3)) for s, e in out]


def detect_silence(clip, noise_db=-30.0, min_d=0.35):
    """ffmpeg silencedetect -> [(start, end)] silence intervals (seconds). A trailing silence that runs to
    EOF has no silence_end line; we close it at the clip duration."""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", clip, "-af",
                        f"silencedetect=noise={noise_db}dB:d={min_d}", "-f", "null", "-"],
                       capture_output=True, text=True, timeout=900)
    log = r.stderr or ""
    if r.returncode:
        raise RuntimeError(f"ffmpeg silence scan failed: {log}")
    starts = [float(m) for m in re.findall(r"silence_start:\s*(-?[0-9.]+)", log)]
    ends = [float(m) for m in re.findall(r"silence_end:\s*([0-9.]+)", log)]
    sil = []
    for i, s in enumerate(starts):
        e = ends[i] if i < len(ends) else None
        if e is None:                                            # ran to EOF -> close at duration
            dur = _duration(clip)
            e = dur if dur > s else s
        sil.append((max(0.0, s), e))
    return sil


def _duration(clip):
    try:
        return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                     "-of", "csv=p=0", clip], capture_output=True, text=True,
                                    timeout=30).stdout.strip())
    except (ValueError, OSError):
        return 0.0


def analyze(clip, aggressive=False, dead_air=0.6, noise_db=-30.0, keep_pad=0.15, model_size="base"):
    """Full pipeline (needs GPU/STT + ffmpeg): word timestamps -> fillers; silencedetect -> dead-air.
    Returns build_spans dict + {words, clip}. Does NOT cut - caller passes spans to remove_spans.remove()."""
    import transcribe
    words = transcribe.word_timestamps(clip, model_size=model_size)
    silences = detect_silence(clip, noise_db=noise_db, min_d=min(dead_air, 0.35))
    r = build_spans(words, silences, aggressive=aggressive, dead_air=dead_air, keep_pad=keep_pad)
    r["words"] = len(words)
    r["clip"] = clip
    return r


if __name__ == "__main__":
    import json
    if len(sys.argv) < 2:
        print("usage: python tools/filler_removal.py <clip> [--aggressive] [--dead-air 0.6] [--noise -30]")
        raise SystemExit(2)

    def opt(name, default):
        return float(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default
    r = analyze(sys.argv[1], aggressive="--aggressive" in sys.argv,
                dead_air=opt("--dead-air", 0.6), noise_db=opt("--noise", -30.0))
    print(json.dumps({k: v for k, v in r.items() if k != "spans"} | {"spans": r["spans"][:40]},
                     indent=2, default=str))
