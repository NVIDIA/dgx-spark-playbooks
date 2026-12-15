"""content_classify.py - classify a video frame by CONTENT TYPE with the local VLM.

The content-type axis of the library extractor (the motion axis is measured in motion.py). We ask the
vision model to pick ONE label from a fixed, clearly-defined set, then map (content_type x motion_band)
onto the user's request categories. One VLM call per sampled frame - the expensive resource, aimed by
scene segmentation + the cheap motion pass (coarse-to-fine).

  python tools/content_classify.py data/clip.mp4 42.0
"""
from __future__ import annotations
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import requests
import visual_index
import model_config           # runtime-swappable model names

OLLAMA = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:11434/v1").replace("/v1", "")
VLM = os.environ.get("VLM_MODEL", "gemma4:26b")

# The content-TYPE labels (motion is handled separately). Definitions are explicit because the hard
# calls are gaming-vs-movie(cutscene) and realworld-vs-movie.
LABELS = ["gaming", "podcast", "realworld", "movie", "other"]
CLASSIFY_PROMPT = (
    "Classify this single video frame into exactly ONE content type. Reply with ONLY the label word.\n"
    "- gaming: rendered VIDEO GAME footage - game HUD/health/ammo/minimap/score overlays, gameplay view.\n"
    "- podcast: one or more real people talking to camera or at a desk/microphones (interview, vlog, stream cam).\n"
    "- realworld: real (not rendered) footage of the world - live sports, racing, nature, landscapes, streets, real events.\n"
    "- movie: cinematic scripted film OR a game CUTSCENE - dramatic/filmic lighting and composition, no gameplay HUD.\n"
    "- other: none of the above (slides, menus, logos, black).\n"
    "Label:")


def classify_frame(video, t, model=None):
    """Return {'label', 'raw'} for the frame at time t. label is one of LABELS ('other' on failure)."""
    model = model or model_config.vision()      # the dedicated vision model classifies content type
    b64, tmp = visual_index._frame_b64(video, t)
    if not b64:
        return {"label": "other", "raw": "(no frame)"}
    thinking = ""
    err = None
    try:
        r = requests.post(f"{OLLAMA}/api/chat", json={
            "model": model, "think": False, "keep_alive": model_config.VISION_KEEP_ALIVE,
            "messages": [{"role": "user", "content": CLASSIFY_PROMPT, "images": [b64]}],
            "stream": False, "options": {"num_predict": 8, "temperature": 0}}, timeout=180).json()
        err = r.get("error")            # Ollama reports model-not-found / OOM HERE, with no `message`
        msg = r.get("message") or {}
        raw = (msg.get("content") or "").strip()
        thinking = msg.get("thinking") or ""
    except Exception as e:
        raw, err = "", f"{type(e).__name__}: {e}"
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    if err or not (raw or thinking):
        # The MODEL never answered - it isn't pulled, Ollama is down, it OOM'd, or the request failed.
        # This used to fall through to the heuristics below and return 'other', so a missing vision model
        # looked exactly like "this footage isn't gaming" - a wrong answer wearing a correct answer's
        # clothes. It bit us live (2026-09-01, ADR-041): VLM_MODEL unset -> the VRAM contract picked a
        # model that wasn't pulled -> all 6 clips came back 'other' -> "no gaming clips to sort". Same
        # discipline as classify_clip's unresolved_video guard (ADR-025): fail VISIBLY, never silently.
        return {"label": None, "raw": raw, "error": f"vlm_unavailable: {err or 'empty response'}",
                "model": model}
    if not raw and thinking:
        # A "thinking" model (qwen3-vl and friends): `think:false` routes its preamble into a SEPARATE
        # `thinking` field rather than suppressing it, and our tiny num_predict=8 (tuned for direct-
        # answer models like gemma4) gets entirely consumed by that preamble before any real answer -
        # content comes back empty, and would otherwise silently fall through to 'other' below (a wrong
        # answer that looks like a normal classification, not a failure). Loud-fail instead (ADR-025
        # discipline): this model needs a much larger num_predict here, or isn't a fit for this call site.
        return {"label": None, "raw": raw, "error": "empty_content_thinking_model_truncated",
                "thinking_preview": thinking[:200]}
    low = raw.lower()
    label = next((L for L in LABELS if re.search(r"\b" + L + r"\b", low)), None)
    if not label:                                   # loose fallbacks
        label = ("gaming" if "game" in low else "movie" if ("cinema" in low or "cutscene" in low)
                 else "podcast" if ("person" in low or "talk" in low) else "other")
    return {"label": label, "raw": raw}


def classify_span(video, start, end, model=None):
    """Classify the MIDDLE frame of a span (representative)."""
    return classify_frame(video, (float(start) + float(end)) / 2.0, model=model)


PERSPECTIVE_PROMPT = (
    "Look at this video game frame. Is the camera FIRST-PERSON (you see through the player's own eyes: "
    "hands/weapon in front, a center crosshair, NO visible player character body) or THIRD-PERSON (camera "
    "behind/above, you CAN see the player's character/avatar body on screen)? Reply with ONLY: "
    "first-person OR third-person.")


def classify_perspective(video, samples=3, model=None):
    """Majority FIRST-PERSON vs THIRD-PERSON camera view over `samples` frames (for GAMING clips). Returns
    {label:'first-person'|'third-person', votes} or {label:None, error} (loud-fail on a bad path). Verified
    6/6 on the tutorial gameplay with gemma4:26b."""
    from collections import Counter
    if not (os.path.isabs(video) and os.path.exists(video)):
        return {"label": None, "error": "unresolved_video", "video": video}
    dur = visual_index._duration(video)
    times = ([round(dur * (i + 1) / (samples + 1), 1) for i in range(samples)] if dur and dur > 0
             else [5.0 * (i + 1) for i in range(samples)])
    votes = []
    for t in times:
        b64, tmp = visual_index._frame_b64(video, t)
        if not b64:
            continue
        try:
            r = requests.post(f"{OLLAMA}/api/chat", json={
                "model": model or model_config.vision(), "think": False,
                "messages": [{"role": "user", "content": PERSPECTIVE_PROMPT, "images": [b64]}],
                "stream": False, "options": {"num_predict": 8, "temperature": 0}}, timeout=180).json()
            raw = ((r.get("message") or {}).get("content") or "").strip().lower()
            votes.append("third-person" if "third" in raw else ("first-person" if "first" in raw else "?"))
        except Exception:
            votes.append("?")
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass
    votes = [v for v in votes if v != "?"]
    if not votes:
        return {"label": None, "error": "no clear perspective vote"}
    top, _n = Counter(votes).most_common(1)[0]
    return {"label": top, "votes": votes}


def classify_clip(video, samples=3, model=None):
    """Majority content-type over `samples` frames spread across the clip (robust to one odd frame).
    Returns {label, votes}. LOUD-FAIL guard: a missing / non-absolute path returns {label:None,
    error:'unresolved_video'} - NEVER a silent 'other' on a bad path (the ADR-025 discipline: a
    reconstructed/off path fails visibly instead of misclassifying the whole bin)."""
    from collections import Counter
    if not (os.path.isabs(video) and os.path.exists(video)):
        return {"label": None, "error": "unresolved_video", "video": video}
    dur = visual_index._duration(video)
    if dur and dur > 0:
        fracs = [(i + 1) / (samples + 1) for i in range(samples)]     # even spread, skip the very edges
        times = [round(dur * f, 1) for f in fracs]
    else:
        times = [5.0 * (i + 1) for i in range(samples)]               # unknown duration -> fixed offsets
    votes = [classify_frame(video, t, model=model)["label"] for t in times]
    top, _n = Counter(votes).most_common(1)[0]
    if top is None:
        # every sample came back None (e.g. classify_frame's thinking-model truncation guard) - loud-fail
        # like the unresolved_video case above, don't let a None quietly become the "majority" label.
        return {"label": None, "votes": votes, "error": "classify_failed"}
    return {"label": top, "votes": votes}


if __name__ == "__main__":
    vid, t = sys.argv[1], float(sys.argv[2])
    print(classify_frame(vid, t))
