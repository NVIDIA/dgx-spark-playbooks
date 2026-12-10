"""
visual_index.py - a VLM visual index for semantic "find the moment about X".

Per-frame VLM description is slow (~12-27s/frame), so we do it ONCE: sample frames across a
clip, have the local vision model describe each, and cache {t, tc, desc} to JSON. Then a query
("the huggingface reachy mini robot", "beautiful render visuals") is matched against the cached
descriptions instantly (semantic embed if available, else keyword). Fully local; uses the same
Ollama vision model as the agent.

GOTCHA baked in: devstral/gemma4 are `thinking` models - with think=ON, message.content is EMPTY
(text goes to message.thinking). We pass think=false to get the description. (see log 2026-07-15)

  python tools/visual_index.py build --frames 30            # one-time index of the default clip
  python tools/visual_index.py search "reachy mini robot"   # query the cached index
"""
from __future__ import annotations
import os
import sys
import json
import base64
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import requests

import model_config           # runtime-swappable model names
OLLAMA = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:11434/v1").replace("/v1", "")
DEFAULT_CLIP = os.path.join(ROOT, "data", "CESvideoplayback.mp4")
VLM = os.environ.get("VLM_MODEL", "gemma4:26b")
FAST_VLM = os.environ.get("LLM_MODEL", "devstral-small-2:latest")  # faster scorer for many frames
CAPTION_NUM_CTX = 8192  # One image + a short caption; do not inherit a server's huge chat context.

# Cap the long edge of every frame handed to the vision model (downscale-only, never upscale). Measured
# on a synthetic 4K frame: 8.30s -> 1.88s per VLM call (~4.4x) at equivalent description quality, plus a
# 4x smaller base64 payload - the VLM's own resize cost dominates on raw/4K sources, ffmpeg's extract
# time barely moves. Matters most on the "4K, raw, really long" footage this guards against (ADR-053).
# The live value is model_config.frame_max_dim() (ADR-054) - user-controllable (chat command + UI panel),
# same override-file/precedence pattern as the model dropdowns, 0 = bypass (full native resolution).

DESCRIBE_PROMPT = (
    "Describe this single video frame in one detailed sentence. Name any objects, people, robots, "
    "products, animals, and vehicles, INCLUDING THEIR COLORS AND SIZE (e.g. 'a small white humanoid "
    "robot', 'a green dragon'), plus any TEXT visible on screen, and the visual style (live stage, "
    "slide, product render, terminal, demo). Be concrete and specific about colors.")


def _tc(t: float) -> str:
    h = int(t // 3600); m = int(t % 3600 // 60); s = t % 60
    return f"{h:02d}:{m:02d}:{s:05.2f}"


def _duration(video: str) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=nk=1:nw=1", video], capture_output=True, text=True).stdout.strip()
    return float(out) if out else 0.0


def _frame_b64(video: str, t: float, max_dim: int = None):
    """Extract one frame and downscale it to `max_dim` on the long edge (never upscale - the
    scale expr is a no-op on sources already smaller) before handing it to the VLM. Cuts VLM
    latency ~4x on 4K/raw sources with no quality loss to the description (measured 2026-09-09).
    max_dim=None resolves the live, user-controllable setting (model_config.frame_max_dim());
    <=0 BYPASSES scaling entirely - full native resolution, no -vf filter added at all."""
    max_dim = model_config.frame_max_dim() if max_dim is None else max_dim
    tmpdir = os.path.join(ROOT, "data", "index", "_frames")
    os.makedirs(tmpdir, exist_ok=True)
    tmp = os.path.join(tmpdir, f"f_{os.getpid()}_{int(t*100)}_{os.urandom(3).hex()}.jpg")   # unique: prep + find can extract concurrently
    args = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{t}", "-i", video, "-frames:v", "1"]
    if max_dim and max_dim > 0:
        # fit within a max_dim x max_dim box, preserving aspect, on WHICHEVER edge is long (handles
        # portrait sources too) - never upscales, since the target box is itself clamped to min(source, max_dim)
        args += ["-vf", f"scale='min(iw,{max_dim})':'min(ih,{max_dim})':force_original_aspect_ratio=decrease"]
    args += ["-q:v", "4", "-y", tmp]
    subprocess.run(args, check=False)
    if not os.path.exists(tmp):
        return None, None
    return base64.b64encode(open(tmp, "rb").read()).decode(), tmp


_DESCRIBE_ERROR_PREFIX = "\x00DESCRIBE_ERROR\x00"   # unprintable sentinel - can't collide with real VLM text


def _describe(b64: str, model: str) -> str:
    """Returns the real description, or a string starting with _DESCRIBE_ERROR_PREFIX on failure -
    callers MUST check for that prefix and skip/retry rather than write it as a caption. Added
    2026-09-29 after a real incident: Ollama's own {"error": "model not found"} response has no
    "message" key, so `(r.get("message") or {}).get("content") or ""` silently returned an EMPTY
    STRING - indistinguishable from a real (if useless) caption - and a real prep run wrote 73 blank
    descriptions over a real index before this was caught. Empty string is no longer a valid "it
    worked" result; only real caption text or this sentinel come back."""
    try:
        r = requests.post(f"{OLLAMA}/api/chat", json={
            "model": model, "think": False,   # <-- essential: else content is empty on thinking models
            "messages": [{"role": "user", "content": DESCRIBE_PROMPT, "images": [b64]}],
            "stream": False, "options": {"num_ctx": CAPTION_NUM_CTX, "num_predict": 90}}, timeout=180).json()
        if "error" in r:
            return f"{_DESCRIBE_ERROR_PREFIX}{r['error']}"
        content = ((r.get("message") or {}).get("content") or "").strip()
        return content if content else f"{_DESCRIBE_ERROR_PREFIX}empty response, no error given"
    except Exception as e:
        return f"{_DESCRIBE_ERROR_PREFIX}{e}"


def index_path(video: str) -> str:
    return os.path.join(ROOT, "data", "index",
                        os.path.splitext(os.path.basename(video))[0] + ".json")


def _sample_times(duration, frames):
    if duration <= 0 or frames <= 0:
        raise ValueError("Visual indexing requires a positive duration and frame count")
    return sorted({round(duration * (i + 0.5) / frames, 1) for i in range(frames)})


def _valid_caption(frame):
    description = frame.get("desc")
    return (isinstance(description, str) and bool(description.strip())
            and not description.startswith((_DESCRIBE_ERROR_PREFIX, "(describe failed:")))


def is_complete(path, frames=None):
    """Check coverage, including legacy indexes that have no completion metadata."""
    try:
        with open(path, encoding="utf-8") as source:
            idx = json.load(source)
        duration = idx.get("duration", 0)
        if frames is None and idx.get("target_times"):
            targets = set(idx["target_times"])
        else:
            if frames is None:
                frames = max(4, min(model_config.prep_max_frames(),
                                    round(duration / model_config.prep_frame_interval_s())))
            targets = set(_sample_times(duration, frames))
        done = {round(f["t"], 1) for f in idx.get("frames", []) if _valid_caption(f)}
        return idx.get("complete", True) and targets <= done
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


def _extract_and_describe(video, t, model):
    """One frame, start to finish: extract + caption. Runs inside a worker thread - the whole point
    of splitting this out is so extraction of frame N+1 overlaps with captioning of frame N, not just
    running captions concurrently while extraction stays serial.

    Returns (t, None) on ANY failure (extraction OR captioning) - build_index() treats None as "skip,
    don't checkpoint, will retry on the next run" (same as an extraction failure always has). A
    _describe() error is printed LOUDLY here rather than silently discarded - see _describe's own
    docstring for the real incident (73 blank descriptions written to a real index) this guards
    against."""
    b64, tmp = _frame_b64(video, t)
    if not b64:
        return t, None
    desc = _describe(b64, model)
    try:
        os.remove(tmp)
    except OSError:
        pass
    if desc.startswith(_DESCRIBE_ERROR_PREFIX):
        print(f"  [FAILED, not written] {t:7.1f}s: {desc[len(_DESCRIBE_ERROR_PREFIX):]}", flush=True)
        return t, None
    return t, desc


def build_index(video=None, frames=30, model=None, out=None, verbose=True):
    """Sample `frames` frames evenly across the clip, VLM-describe each, cache to JSON.
    Resumable: re-running skips frames already described (checkpoints after each completion).

    model defaults to model_config.vision() (a dedicated model separate from the chat orchestrator),
    not for raw speed (measured live: devstral and gemma4:12b cost nearly the SAME per frame - 6.4 vs
    6.5s/frame sequential, the bottleneck is per-request overhead, not model compute) but so prep
    doesn't fight Hermes chat for the same loaded model instance.

    Concurrency defaults to one frame at a time so prep can share memory with
    Devstral chat and Resolve. Higher client concurrency is opt-in; it does not
    reconfigure or restart the shared Ollama server."""
    import concurrent.futures
    video = video or DEFAULT_CLIP
    model = model or model_config.vision()
    out = out or index_path(video)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    dur = _duration(video)
    try:
        relv = os.path.relpath(video, ROOT).replace("\\", "/")
    except ValueError:                      # footage on a DIFFERENT drive (e.g. C:\ vs the project on D:\)
        relv = video.replace("\\", "/")
    idx = json.load(open(out, encoding="utf-8")) if os.path.exists(out) else \
        {"video": relv, "duration": dur, "model": model, "frames": []}
    # Preserve real captions, including old checkpoints, and retry only missing or
    # previously failed frames. File existence alone does not establish completion.
    idx["frames"] = [f for f in idx["frames"] if _valid_caption(f)]
    done = {round(f["t"], 1) for f in idx["frames"]}
    planned = _sample_times(dur, frames)
    targets = [t for t in planned if t not in done]
    idx.update(duration=dur, target_times=planned, complete=False)

    def checkpoint():
        # Do not create a searchable index when no frame has ever succeeded.
        if idx["frames"]:
            with open(out, "w", encoding="utf-8") as destination:
                json.dump(idx, destination, indent=2)

    checkpoint()
    concurrency = max(1, model_config.prep_concurrency())
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futures = [ex.submit(_extract_and_describe, video, t, model) for t in targets]
        # Checkpoint after EVERY completion (not just at the end) - same resumability guarantee the
        # old sequential loop had, just driven by completion order instead of submission order. Only
        # the main thread touches idx/the file, so no locking needed despite the worker concurrency.
        for fut in concurrent.futures.as_completed(futures):
            t, desc = fut.result()
            if desc is None:
                continue
            idx["frames"].append({"t": t, "tc": _tc(t), "desc": desc})
            idx["frames"].sort(key=lambda f: f["t"])
            checkpoint()
            if verbose:
                print(f"  {t:7.1f}s [{_tc(t)}]  {desc[:88]}", flush=True)
    done = {round(f["t"], 1) for f in idx["frames"]}
    missing = set(planned) - done
    idx["complete"] = not missing
    checkpoint()
    save_embeddings(idx, out)          # persist the frame-desc vectors so find can skip re-encoding
    if missing:
        raise RuntimeError(f"Visual indexing incomplete: {len(planned) - len(missing)}/{len(planned)} "
                           "frames captioned. Successful captions are saved; rerun prep to retry the missing frames.")
    return out, idx


def emb_path(index_json):
    """Sidecar vector file for an index JSON: data/index/<stem>.emb.npy."""
    return os.path.splitext(index_json)[0] + ".emb.npy"


def save_embeddings(idx, index_json):
    """Persist L2-normalized frame-description embeddings next to the index as <stem>.emb.npy, so find
    can dot-product instead of re-encoding the corpus. IMPORTANT: does NOT modify the index JSON - the
    find cache keys off the JSON's mtime/size, so touching it would silently invalidate cached searches.
    Validity is derived from the .npy row-count vs the frame count. No-op if sentence-transformers absent."""
    try:
        import numpy as np
        import embed_rank
    except ImportError:
        return
    descs = [f.get("desc", "") for f in idx.get("frames", [])]
    if not descs:
        return
    emb = embed_rank.encode(descs)
    if emb is None:
        return
    np.save(emb_path(index_json), emb)   # sidecar only; the JSON is left untouched


def search(query, video=None, n=3, out=None):
    """Rank the cached frame descriptions against `query`; return the top n moments.

    Shares the SAME name-alias registry as transcript_search.py (data/name_aliases.json,
    add_name_alias tool) rather than a separate visual-only one - a VLM frame description often
    names a landmark/object generically ("an iconic orange suspension bridge") without the proper
    noun a person would actually search for ("the Golden Gate Bridge"). Teaching the alias once
    (add_name_alias("golden gate bridge", "iconic orange suspension bridge")) fixes both spoken-word
    AND visual search from one call, matching how a user actually thinks about "teach it a name" -
    they don't distinguish which modality needs the fix."""
    out = out or index_path(video or DEFAULT_CLIP)
    if not os.path.exists(out):
        return {"error": f"no visual index at {os.path.relpath(out, ROOT)} - run build first", "moments": []}
    idx = json.load(open(out, encoding="utf-8"))
    frames = idx.get("frames", [])
    if not frames:
        return {"error": "index empty", "moments": []}
    import re as _re
    import embed_rank
    from keymoments import _keyword_scorer as kw
    import transcript_search
    descs = [f["desc"] for f in frames]
    # Rewrite any known alias to its taught canonical phrasing FIRST (same pattern as
    # transcript_search.search: "golden gate bridge" -> "iconic orange suspension bridge"), and give
    # descriptions containing that canonical phrase a decisive exact-match bonus.
    eq, canon = transcript_search._apply_aliases(query, transcript_search.load_aliases())
    canon_pats = [_re.compile(r"\b" + _re.escape(c.lower()) + r"\b") for c in canon]

    def _canon_hits(txt):
        tl = txt.lower()
        return sum(1 for p in canon_pats if p.search(tl))
    # HYBRID: batched semantic similarity (corpus encoded ONCE, cached) + a keyword boost for the
    # literal object noun ("robot") so an adjective ("white") can't outrank it, + the alias bonus.
    # Fast on repeat queries.
    sem = transcript_search.rank_variants(transcript_search.alias_variants(query, transcript_search.load_aliases()), descs)
    combined = [sem[i] + 0.15 * kw(eq, descs[i]) + 3.0 * _canon_hits(descs[i]) for i in range(len(frames))]
    order = sorted(range(len(frames)), key=lambda i: combined[i], reverse=True)[:n]
    top = [{"tc": frames[i]["tc"], "t": frames[i]["t"], "score": round(combined[i], 3),
            "desc": frames[i]["desc"]} for i in order]
    return {"query": query, "method": "hybrid", "moments": top}


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    if not argv:
        print("usage: visual_index.py build [--frames N] [--model M]  |  search <query>")
        return 2
    if argv[0] == "build":
        frames = 30
        model = None
        if "--frames" in argv:
            frames = int(argv[argv.index("--frames") + 1])
        if "--model" in argv:
            model = argv[argv.index("--model") + 1]
        out, idx = build_index(frames=frames, model=model)
        print(f"\nindexed {len(idx['frames'])} frames -> {os.path.relpath(out, ROOT)}")
        return 0
    if argv[0] == "search":
        res = search(" ".join(argv[1:]))
        print(json.dumps(res, indent=2))
        return 0
    print("unknown command:", argv[0])
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
