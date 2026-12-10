"""
prep.py - "prep these videos": the two-step pipeline's Step 1.

Build ALL the indexes a content piece needs, ONCE, and cache them, so every later find is instant +
accurate: visual index (VLM frame descriptions), audio events (loudness peaks), transcript (Whisper).
Idempotent - re-running skips what's already cached. Slow (minutes/clip) -> run in the background.

  python tools/prep.py data/batch_in                 # prep every video in a folder
  python tools/prep.py data/clip.mp4 --fast          # one clip, coarse+fast (tiny whisper, 24 frames)
"""
from __future__ import annotations
import os
import sys
import json
import time
import threading
import tempfile
import copy

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import visual_index
import model_config

VIDEO_EXT = (".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi")

# Live progress: prep runs in the background (minutes/clip), so it writes this file after every step.
# The web UI polls it (GET /api/prep_status) and renders an updating progress bar in the chat, so a
# long prep never looks frozen. 3 steps/clip; pct = (clips_done + step_fraction) / total.
STATUS_PATH = os.path.join(ROOT, "data", "index", "prep_status.json")
STATUS_HTML_PATH = os.path.join(ROOT, "data", "index", "prep_status.html")
PAUSE_FLAG = os.path.join(ROOT, "data", "index", "prep_pause.flag")
STOP_FLAG = os.path.join(ROOT, "data", "index", "prep_stop.flag")
_STEPS = ("visual", "audio", "transcript")
_STATUS_LOCK = threading.RLock()


def _atomic_write(path, content):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=os.path.dirname(path),
                                         prefix=os.path.basename(path) + ".", delete=False) as f:
            tmp = f.name
            f.write(content)
        os.replace(tmp, path)
    finally:
        if tmp and os.path.exists(tmp):
            os.remove(tmp)


def write_status(d):
    with _STATUS_LOCK:
        snapshot = copy.deepcopy(d)
        try:
            _atomic_write(STATUS_PATH, json.dumps(snapshot, indent=2))
        except OSError:
            pass
        _write_status_html(snapshot)


def _esc(s):
    return (str(s or "")).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _donut_svg(transcribed, prepped_only, not_prepped):
    """Render preparation progress as a static SVG ring chart.

    Uses R=52, C=2*pi*R, cx=cy=64 and three colored status segments.
    The status page refreshes automatically, so hover interaction is unnecessary.
    """
    import math
    total = transcribed + prepped_only + not_prepped
    segs = [("Transcribed", transcribed, "#76b900"), ("Prepped, no transcript", prepped_only, "#e0a400"),
            ("Not prepped yet", not_prepped, "#586074")]
    R, cx, cy = 52, 64, 64
    C = 2 * math.pi * R
    off, arcs = 0.0, ""
    for _k, n, c in segs:
        length = (n / total * C) if total else 0
        arcs += (f'<circle cx="{cx}" cy="{cy}" r="{R}" fill="none" stroke="{c}" stroke-width="20" '
                 f'stroke-dasharray="{length} {C - length}" stroke-dashoffset="{-off}" '
                 f'transform="rotate(-90 {cx} {cy})"/>')
        off += length
    legend = "".join(
        f'<div style="display:flex;align-items:center;gap:7px;padding:1px 0">'
        f'<span style="width:11px;height:11px;border-radius:2px;background:{c};display:inline-block"></span>'
        f'<span>{k}: <b>{n}</b> <span style="color:#9aa3b2">({round(n / total * 100) if total else 0}%)</span></span></div>'
        for k, n, c in segs)
    return (f'<div style="display:flex;gap:18px;align-items:center;flex-wrap:wrap">'
            f'<svg width="128" height="128" viewBox="0 0 128 128">{arcs}'
            f'<text x="64" y="60" text-anchor="middle" fill="#e9ecf1" font-size="24" font-weight="700">{total}</text>'
            f'<text x="64" y="79" text-anchor="middle" fill="#9aa3b2" font-size="11">clips</text></svg>'
            f'<div style="display:flex;flex-direction:column;gap:5px">{legend}</div></div>')


def _write_status_html(d):
    """Render the SAME status dict as a static, self-refreshing HTML page, so a harness that can't
    render inline charts (Hermes - no attachment channel, plain-text CLI) has something to physically
    open instead. Rewritten on every write_status() call (every step + every 5s heartbeat), so a
    <meta refresh> reload always shows current data - no JS/fetch/CORS needed, unlike polling a JSON
    endpoint from a file:// page (browsers block that). show_prep_status_window (agent_core.py) opens
    this file directly in the default browser."""
    state = d.get("state", "idle")
    pct = d.get("pct", 0)
    done, total = d.get("done_clips", 0), d.get("total", 0)
    refresh = 3 if state in ("running", "starting", "paused") else 0
    color = {"done": "#22c55e", "stopped": "#eab308", "paused": "#eab308",
             "running": "#76b900", "starting": "#76b900"}.get(state, "#5b6270")
    rows = []
    for r in d.get("results", []):
        if r.get("error"):
            rows.append(f'<tr><td>{_esc(r.get("clip"))}</td>'
                        f'<td colspan="3" style="color:#f87171">{_esc(r["error"])}</td></tr>')
        else:
            rows.append(f'<tr><td>{_esc(r.get("clip"))}</td><td>{_esc(r.get("visual"))}</td>'
                        f'<td>{_esc(r.get("audio"))}</td><td>{_esc(r.get("transcript"))}</td></tr>')
    table = ("<table><tr><th>Clip</th><th>Visual</th><th>Audio</th><th>Transcript</th></tr>"
             + "".join(rows) + "</table>") if rows else "<p style='color:#9aa3b2'>No clips finished yet.</p>"
    current = (f'<p>Current: <b>{_esc(d.get("current"))}</b> - {_esc(d.get("step"))} step</p>'
               if d.get("current") else "")
    eta = d.get("eta_s")
    etastr = f' - ~{round(eta / 60)} min left' if eta and eta >= 90 else (f' - ~{round(eta)}s left' if eta else '')
    # Donut segments from the SAME results this page already has - no extra Resolve/filesystem scan
    # needed (unlike /api/prep_stats, which has to enumerate a bin when no prep is active).
    transcribed = prepped_only = 0
    for r in d.get("results", []):
        if r.get("error"):
            continue
        tx = r.get("transcript") or ""
        if tx.startswith(("built", "cached")):
            transcribed += 1
        else:
            prepped_only += 1
    not_prepped = max(total - transcribed - prepped_only, 0)
    donut = _donut_svg(transcribed, prepped_only, not_prepped)
    html = f"""<!doctype html><meta charset=utf-8>
{f'<meta http-equiv="refresh" content="{refresh}">' if refresh else ''}
<title>Prep status</title>
<body style="margin:0;background:#0c0d10;color:#e9ecf1;font:15px -apple-system,Segoe UI,Roboto,sans-serif">
<div style="max-width:700px;margin:0 auto;padding:28px">
<h2 style="margin:0 0 4px">Prep status <span style="color:{color}">&#9679; {_esc(state)}</span></h2>
<p style="color:#9aa3b2">{_esc(d.get("message"))}</p>
{donut}
<div style="background:#1c2027;border-radius:8px;overflow:hidden;height:22px;margin:16px 0 0">
  <div style="background:{color};height:100%;width:{pct}%;transition:width .3s"></div>
</div>
<p>{done}/{total} clips done ({pct}%){etastr}</p>
{current}
{table}
<style>table{{border-collapse:collapse;width:100%;margin-top:16px}}
td,th{{padding:6px 10px;border-top:1px solid #282b33;text-align:left;font-size:13px}}
th{{color:#9aa3b2}}</style>
</div>"""
    try:
        _atomic_write(STATUS_HTML_PATH, html)
    except OSError:
        pass


def _stem(p):
    return os.path.splitext(os.path.basename(p))[0]


def _abs(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def prep_clip(clip_path, frames=None, transcripts=True, whisper_model="base", verbose=True, progress=None):
    """Build+cache the indexes for one clip. Returns a per-step status dict.
    frames=None auto-scales the visual sampling to clip LENGTH (~1 frame per model_config.prep_frame_
    interval_s(), default 8s, clamped 4..40) so a 5s clip isn't oversampled with 40 frames. The interval
    is user-controllable (ADR-055: 'prep_frame_interval_s' setting) - bigger = fewer frames = faster
    prep, coarser find coverage. transcripts=False skips Whisper (much faster; use when you only
    need to find by sight/sound, e.g. footage with no meaningful speech).
    progress(step_name) is called before each step so callers can report live progress."""
    clip_path = _abs(clip_path)
    stem = _stem(clip_path)
    status = {"clip": stem}
    if frames is None:                        # right-size sampling to duration (short AI clips vs a keynote)
        dur = visual_index._duration(clip_path)
        interval = model_config.prep_frame_interval_s()   # user-controllable: bigger = fewer frames
        max_f = model_config.prep_max_frames()             # user-controllable: ceiling per clip (default 150)
        frames = max(4, min(max_f, round(dur / interval))) if dur else 12

    # 1. VISUAL index (VLM frame descriptions)
    if progress:
        progress("visual")
    vpath = visual_index.index_path(clip_path)
    if visual_index.is_complete(vpath, frames):
        status["visual"] = "cached"
    else:
        if verbose:
            print(f"[prep] {stem}: building visual index ({frames} frames)...", flush=True)
        visual_index.build_index(video=clip_path, frames=frames, verbose=verbose)
        status["visual"] = "built"

    # 2. AUDIO events (loudness peaks)
    if progress:
        progress("audio")
    import transcribe
    has_audio = transcribe.has_audio_stream(clip_path)
    apath = os.path.join(ROOT, "data", "index", stem + "_audio.json")
    if not has_audio:
        status["audio"] = "skipped (no audio track)"
    elif os.path.exists(apath):
        status["audio"] = "cached"
    else:
        import audio_events
        if verbose:
            print(f"[prep] {stem}: audio events...", flush=True)
        moments = audio_events.loud_moments(clip_path, n=8)
        json.dump({"moments": moments}, open(apath, "w", encoding="utf-8"), indent=2)
        status["audio"] = f"built ({len(moments)})"

    # 3. TRANSCRIPT (local Whisper) - OPT-OUT: skip for footage with no meaningful speech
    if not transcripts:
        status["transcript"] = "skipped"
    else:
        if progress:
            progress("transcript")
        tpath = os.path.join(ROOT, "data", "transcripts", stem + ".json")
        os.makedirs(os.path.dirname(tpath), exist_ok=True)
        if os.path.exists(tpath):
            status["transcript"] = "cached"
        elif not has_audio:
            status["transcript"] = "skipped (no audio track)"
        else:
            import transcribe
            if verbose:
                print(f"[prep] {stem}: transcript (whisper {whisper_model})...", flush=True)
            segs, _info = transcribe.transcribe(clip_path, model_size=whisper_model)
            if _info.get("no_audio"):
                status["transcript"] = "skipped (no audio track)"
            else:
                if segs:
                    import transcript_search
                    transcript_search._write_cache(tpath, {"source": "whisper", "segments": segs},
                                                   directory=os.path.join(ROOT, "data", "transcripts"))
                    status["transcript"] = f"built ({len(segs)} segs)"
                else:
                    status["transcript"] = "skipped (no speech)"

    if verbose:
        print(f"[prep] {stem}: DONE {status}", flush=True)
    return status


def _heartbeat(st, stop):
    """While prep runs, bump updated_at every 5s so a slow black-box step (VLM index, Whisper on a
    long clip) still PROVES it's alive - the surface can tell 'slow but working' from 'dead'."""
    beats = 0
    while not stop.wait(5.0):
        beats += 1
        with _STATUS_LOCK:
            st["updated_at"] = time.time()
            st["heartbeat"] = beats
            write_status(st)


def prep_paths(paths, **kw):
    """Prep each clip, writing live progress to STATUS_PATH so a surface can show a progress bar."""
    total = len(paths)
    now = time.time()
    # "job":"prep" marks this status as a real prep (vs. a find/extract that reuses the same file) so
    # pause_prep only ever pauses prep. Clear any stale flags so a FRESH prep never starts pre-paused/stopped.
    for _f in (PAUSE_FLAG, STOP_FLAG):
        try:
            if os.path.exists(_f):
                os.remove(_f)
        except OSError:
            pass
    # Ollama is shared with Hermes chat. Never restart it or change server-wide
    # parallelism from a prep job: that interrupts Devstral and multiplies its KV
    # cache allocation. Check the existing vision endpoint without owning its process.
    ollama_ok = True
    if paths:
        try:
            import requests
            response = requests.post(
                f"{visual_index.OLLAMA}/api/generate",
                json={"model": model_config.vision(), "prompt": "hi", "stream": False,
                      "think": False, "options": {"num_ctx": visual_index.CAPTION_NUM_CTX, "num_predict": 4}},
                timeout=180).json()
            ollama_ok = bool(response.get("response")) and "error" not in response
        except Exception:
            ollama_ok = False
    stopped_early = False
    st = {"state": "running", "job": "prep", "total": total, "done_clips": 0, "current": None,
          "step": None, "pct": 0, "started_at": now, "updated_at": now, "heartbeat": 0, "results": [],
          "message": f"Prepping {total} clip(s)..."}
    write_status(st)
    if not ollama_ok:
        msg = ("Ollama isn't responding correctly for the vision model - aborting before wasting the "
               "batch on a server that can't actually caption anything. "
               "Check Ollama's model and memory errors before retrying.")
        st.update({"state": "failed", "current": None, "step": None, "pct": 0, "updated_at": time.time(),
                   "message": msg, "results": [{"clip": "*all*", "error": msg}]})
        write_status(st)
        print(f"[prep] ABORTED: {msg}", flush=True)
        return st["results"]
    stop = threading.Event()
    hb = threading.Thread(target=_heartbeat, args=(st, stop), daemon=True)
    hb.start()
    try:
        for idx, p in enumerate(paths):
            # STOP point: user hit Stop -> halt cleanly (already-prepped clips persist on disk).
            if os.path.exists(STOP_FLAG):
                stopped_early = True
                break
            # PAUSE point: between clips, hold here while the pause flag exists (chat stays responsive)
            if os.path.exists(PAUSE_FLAG):
                st.update({"state": "paused",
                           "message": f"Prep paused at {idx}/{total} - say 'resume prep' or Resume to continue."})
                write_status(st)
                while os.path.exists(PAUSE_FLAG):
                    if os.path.exists(STOP_FLAG):
                        break
                    st["updated_at"] = time.time()
                    write_status(st)
                    time.sleep(1)
                if os.path.exists(STOP_FLAG):
                    stopped_early = True
                    break
                st.update({"state": "running", "message": f"Resumed - prepping {idx + 1}/{total}..."})
                write_status(st)
            stem = _stem(_abs(p))

            def prog(step, i=idx, s=stem):
                frac = _STEPS.index(step) / len(_STEPS)
                st.update({"current": s, "step": step, "done_clips": i, "updated_at": time.time(),
                           "pct": round((i + frac) / max(total, 1) * 100),
                           "message": f"Prepping clip {i + 1}/{total}: {s} ({step})"})
                write_status(st)

            try:
                r = prep_clip(p, progress=prog, **kw)
            except Exception as e:                   # one bad clip shouldn't sink the whole batch
                r = {"clip": stem, "error": str(e)}
                print(f"[prep] {stem}: ERROR {e}", flush=True)
            st["results"].append(r)
            avg = round((time.time() - now) / (idx + 1), 1)   # elapsed / clips done = avg per video
            st.update({"done_clips": idx + 1, "updated_at": time.time(), "avg_s": avg,
                       "eta_s": round(avg * (total - (idx + 1))),
                       "pct": round((idx + 1) / max(total, 1) * 100),
                       "message": f"Prepped {idx + 1}/{total}: {stem}"})
            write_status(st)
    finally:
        stop.set()                                   # stop the heartbeat BEFORE the final write
        hb.join()
    done_n = len(st["results"])
    errs = sum(1 for r in st["results"] if r.get("error"))
    try:
        os.remove(STOP_FLAG)                          # consume the flag so the next prep isn't stopped
    except OSError:
        pass
    _unload_vision_model()  # Release only the vision model; keep chat and the server running.
    if stopped_early:
        st.update({"state": "stopped", "current": None, "step": None, "updated_at": time.time(),
                   "message": (f"Prep stopped - {done_n}/{total} clip(s) prepped (they persist). "
                               f"Say 'prep' again to finish the rest (already-prepped clips are skipped).")})
    else:
        st.update({"state": "failed" if errs else "done", "current": None, "step": None,
                   "pct": 100, "updated_at": time.time(),
                   "message": (f"Prep finished - {done_n - errs}/{total} clip(s) prepared; {errs} failed. "
                               "Review the clip errors and retry preparation." if errs else
                               f"Prep complete - {total} clip(s) ready, finds are now instant.")})
    write_status(st)
    return st["results"]


def _unload_vision_model():
    """Evict the vision model from Ollama's memory (keep_alive=0) once a prep batch finishes - Resolve
    needs that VRAM back, and there's no reason to keep a captioning model warm between prep runs the
    way there is for the chat/orchestrator model (which a live Hermes session may still be using).
    Once per BATCH, not per-clip - reloading between every clip in the same run would be wasteful.
    Best-effort: a failure here shouldn't fail the whole prep job, so errors are swallowed."""
    import requests
    sys.path.insert(0, HERE)
    import model_config
    if model_config.vision() == model_config.orchestrator():
        return  # A single-model configuration also uses this model for chat.
    OLLAMA = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:11434/v1").replace("/v1", "")
    try:
        requests.post(f"{OLLAMA}/api/generate", json={"model": model_config.vision(), "keep_alive": 0},
                     timeout=10)
    except Exception:
        pass


def prep_folder(folder, **kw):
    folder = _abs(folder)
    vids = [os.path.join(folder, f) for f in sorted(os.listdir(folder))
            if f.lower().endswith(VIDEO_EXT)]
    return prep_paths(vids, **kw)


VALUE_FLAGS = ("--frames", "--paths-file")   # flags that CONSUME the next token as their value


def _positionals(argv):
    """Positional args (clip/folder paths) from argv, skipping boolean flags AND the values of
    value-taking flags. Without the value-skip, `--frames 12` leaked `12` in as a clip path and prep
    tried to index a file literally named '12' (bug, 2026-08-25)."""
    out, i = [], 0
    while i < len(argv):
        a = argv[i]
        if a in VALUE_FLAGS:
            i += 2                               # skip the flag AND its value
        elif a.startswith("--"):
            i += 1                               # a boolean flag (--fast, --no-transcript, ...)
        else:
            out.append(a)
            i += 1
    return out


def main():
    args = _positionals(sys.argv[1:])
    fast = "--fast" in sys.argv
    # frames: explicit --frames N > --fast (24) > auto-scale to duration (None)
    frames = None
    if "--frames" in sys.argv:
        frames = int(sys.argv[sys.argv.index("--frames") + 1])
    elif fast:
        frames = 24
    transcripts = "--no-transcript" not in sys.argv and "--no-transcripts" not in sys.argv
    model = "tiny" if fast else "base"
    kw = dict(frames=frames, transcripts=transcripts, whisper_model=model)
    if "--paths-file" in sys.argv:          # a JSON list of clip paths (avoids a giant command line)
        pf = sys.argv[sys.argv.index("--paths-file") + 1]
        paths = json.load(open(pf, encoding="utf-8"))
        res = prep_paths(paths, **kw)
    elif not args:
        print("usage: prep.py <folder | clip...> [--fast] [--frames N] [--no-transcript] [--paths-file f.json]")
        return 2
    elif len(args) == 1 and os.path.isdir(_abs(args[0])):
        res = prep_folder(args[0], **kw)
    else:
        res = prep_paths(args, **kw)
    print("\n=== prep complete ===")
    print(json.dumps(res, indent=2))
    return 1 if any(r.get("error") for r in res) else 0


if __name__ == "__main__":
    raise SystemExit(main())
