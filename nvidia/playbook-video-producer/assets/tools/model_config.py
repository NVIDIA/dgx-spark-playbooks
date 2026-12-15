"""model_config.py - ONE source of truth for WHICH Ollama models play each role, swappable at RUNTIME.

Two roles (they mirror the two UI dropdowns):
  * ORCHESTRATOR (env LLM_MODEL) - the text / tool-calling brain. It ALSO doubles as the fast frame-
    scorer for prep descriptions + the find refine (they reuse the orchestrator so a second, heavier
    model needn't be resident for everyday find/prep - a deliberate memory/speed choice).
  * VISION (env VLM_MODEL) - the dedicated "look at the frame" model (content-type classification, and
    available for a max-accuracy find refine).

Precedence: runtime override (data/model_config.json, written by the UI) > env (.env LLM_MODEL/VLM_MODEL)
 > code default. The override is re-read on EVERY call (mtime-cached), so a dropdown change takes effect
on the NEXT request - no app restart. Point BOTH roles at the same multimodal model to run the
"one model does everything" setup. NUM_CTX (LLM_NUM_CTX) lives here too so the panel can tune it.

Nothing here loads a model; it just resolves NAMES. Ollama loads/evicts on demand per request.
"""
from __future__ import annotations
import os
import json
import threading
import tempfile
import time
from contextlib import contextmanager

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))


def _load_dotenv(path=os.path.join(ROOT, ".env")):
    """Minimal .env loader: KEY=VALUE lines into os.environ, without adding a dependency.
    Uses setdefault so a real environment variable always wins over .env (env > .env > code default).
    Without this, LLM_MODEL/VLM_MODEL in .env were IGNORED and the agent silently ran the stale
    default model instead of the one ADR-016 selected. (2026-07-15)"""
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    except FileNotFoundError:
        pass


_load_dotenv()
OVERRIDE = os.path.join(ROOT, "data", "model_config.json")
BASE = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:11434/v1").replace("/v1", "")

# code defaults (env wins over these via .env; the override file wins over env)
DEFAULT_ORCH = os.environ.get("LLM_MODEL", "devstral-small-2:latest")
DEFAULT_VISION = os.environ.get("VLM_MODEL")   # None -> resolved per VRAM tier by recommended_vision() below.
DEFAULT_NUM_CTX = int(os.environ.get("LLM_NUM_CTX", "8192"))
# VLM frame cap (ADR-053/054): every sampled frame is scaled to fit inside a max_dim x max_dim box
# before hitting the vision model - downscale-only, ~4.4x faster on 4K sources at equal description
# quality. 0/negative = BYPASS (full native resolution - the escape hatch for footage where every
# pixel matters). A smaller number = MORE aggressive (faster, coarser). One knob covers all three asks.
DEFAULT_FRAME_MAX_DIM = int(os.environ.get("VP_VLM_FRAME_MAX_DIM", "1024"))

# ---- VRAM-to-model CONTRACT (ADR-038/039) --------------------------------------------------------------
# Benchmarked on real hardware (upstream classification benchmarks), not guessed. min_gb = total physical RAM the
# box must report (GlobalMemoryStatusEx) to qualify for that row; first match wins, walked high-to-low.
# Each row is independently overridable - promote a bigger/different model into a row ONLY when a
# benchmark proves it beats gemma4:12b's accuracy at that row's memory budget (never on model name/size:
# gemma4:e4b is a bigger download than 12b and scored worse than the broken e2b tier).
#
#   >=100 GB (the 128 GB Spark, ~94-100 GB visible): gemma4:12b - ADR-039 moved this OFF gemma4:26b.
#     26b's 94% (original 6-clip/18-frame benchmark) vs 12b's 80% (64 GB box, 5-clip/15-frame retest,
#     OW-Lossless missing) is NOT an apples-to-apples gap - different test sets, and 12b's per-frame
#     labels showed the same miss PATTERN as 26b (movie/podcast sampling noise on a 91-min keynote), not
#     a different failure mode. Given that, keeping 26b resident here just to hold a few extra points on
#     an unequal comparison isn't worth 4x the memory - 12b frees real headroom on EVERY tier for future
#     co-resident work (a second model, a bigger orchestrator) instead of spending it on margin that may
#     not be real. Re-verify this call with an EQUAL test set (all 6 clips, OW-Lossless included) before
#     the next hardware refresh - if 26b's edge holds up on a fair comparison, split the tiers again.
#   40-100 GB (the 64 GB box, ~58 GB visible): gemma4:12b - matches 26b's accuracy on re-test (80% vs 80%,
#     same movie/podcast pattern - not a fluke, checked raw per-frame labels) at ~1/3 the real resident
#     memory (~4-5 GB vs ~14-15 GB) and >2x the speed (1.9s vs 4.1s/frame).
#   <40 GB: UNVERIFIED - no full-taxonomy model has been benchmarked at this tier yet (e2b/e4b both failed
#     badly, qwen2.5vl/qwen3-vl both fail movie/podcast regardless of size). Falls back to gemma4:12b (the
#     smallest model actually proven to work) with `verified=False` so a caller can surface that as a
#     warning rather than silently trusting it.
VRAM_TIERS = [
    (100, "gemma4:12b", True,  "128 GB class (the Spark): same accuracy as 26b on an unequal test, 1/4 the memory (ADR-039) - re-verify with an equal test set before trusting the gap is real."),
    (40,  "gemma4:12b", True,  "64 GB class: same accuracy as 26b at ~1/3 the memory, 2x the speed."),
    (0,   "gemma4:12b", False, "< 40 GB: UNVERIFIED tier - no full-taxonomy model benchmarked this small yet."),
]


def recommended_vision(total_gb=None):
    """{'model','tier_min_gb','verified','why'} for the vision role, chosen by measured total physical RAM
    (not nominal spec - a 64 GB box may report ~58 GB; see ADR-037 on why that reservation isn't linear
    across SKUs). Pass total_gb to test a hypothetical tier; None -> measure this machine now."""
    if total_gb is None:
        total_gb, _ = _phys_mem_gb()
    for min_gb, model, verified, why in VRAM_TIERS:
        if total_gb is None or total_gb >= min_gb:
            return {"model": model, "tier_min_gb": min_gb, "verified": verified, "why": why,
                    "measured_total_gb": total_gb}
    return {"model": VRAM_TIERS[-1][1], "tier_min_gb": 0, "verified": False,
            "why": "no tier matched (unexpected)", "measured_total_gb": total_gb}

# 64 GB SEQUENCING (ADR-030/033 follow-through): the vision model (17 GB) is the swing weight - it
# should load for a classify batch, then be EVICTED, not left pinned. A short keep_alive means a stray
# straggler call still frees memory soon after; VISION_KEEP_ALIVE="0" would reload before every single
# frame (slow) so callers that run tight batches (organize.sort_by_content, content_extract.extract,
# the upstream classification benchmark) also call unload() explicitly right after their loop - belt + suspenders.
VISION_KEEP_ALIVE = os.environ.get("VISION_KEEP_ALIVE", "2m")

_cache = {"mtime": None, "data": {}}
_SETTINGS_LOCK = threading.RLock()


@contextmanager
def _settings_transaction():
    """Serialize UI/MCP/CLI updates across threads and processes using a stable lock file."""
    with _SETTINGS_LOCK:
        os.makedirs(os.path.dirname(os.path.abspath(OVERRIDE)), exist_ok=True)
        with open(OVERRIDE + ".lock", "a+b") as lock:
            if os.name == "nt":
                import msvcrt
                if not os.path.getsize(lock.name):
                    lock.write(b"\0")
                    lock.flush()
                deadline = time.monotonic() + 30
                while True:
                    lock.seek(0)
                    try:
                        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError("Settings are busy; retry the update.")
                        time.sleep(.01)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if os.name == "nt":
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _update_settings(updates):
    with _settings_transaction():
        # Always re-read inside the process lock: a cached snapshot can lose another caller's keys.
        try:
            with open(OVERRIDE, encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                data = {}
        except (OSError, ValueError):
            data = {}
        data.update(updates)
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False,
                                             dir=os.path.dirname(os.path.abspath(OVERRIDE)),
                                             prefix="model_config-", suffix=".tmp") as f:
                tmp = f.name
                json.dump(data, f)
            os.replace(tmp, OVERRIDE)
        finally:
            if tmp and os.path.exists(tmp):
                os.remove(tmp)
        _cache["mtime"] = None


def _load():
    """Runtime override dict (mtime-cached). {} if the file is absent/corrupt."""
    with _SETTINGS_LOCK:
        return _load_locked()


def _load_locked():
    try:
        stat = os.stat(OVERRIDE)
        m = (os.path.normcase(os.path.abspath(OVERRIDE)), stat.st_mtime_ns, stat.st_size)
    except OSError:
        _cache["mtime"], _cache["data"] = None, {}
        return _cache["data"]
    if _cache["mtime"] != m:
        try:
            with open(OVERRIDE, encoding="utf-8") as f:
                d = json.load(f)
            _cache["data"] = d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            _cache["data"] = {}
        _cache["mtime"] = m
    return _cache["data"]


def orchestrator():
    return _load().get("orchestrator") or DEFAULT_ORCH


def default_vision():
    """The resolved code default: explicit VLM_MODEL env if set, else the VRAM-tier recommendation for
    THIS machine's measured RAM (recomputed each call - cheap, and lets a hot-plugged/differently-sized
    box pick up the right tier without a restart)."""
    return DEFAULT_VISION or recommended_vision()["model"]


def vision():
    return _load().get("vision") or default_vision()


def num_ctx():
    try:
        return int(_load().get("num_ctx") or DEFAULT_NUM_CTX)
    except (TypeError, ValueError):
        return DEFAULT_NUM_CTX


def frame_max_dim():
    """The VLM frame cap in px (long edge), resolved live (override > env > code default). 0 = bypass
    (send frames at full native resolution). Read fresh on every call - same mtime-cache as the rest of
    this module - so a chat command or a UI change takes effect on the NEXT frame, no restart."""
    v = _load().get("frame_max_dim")
    if v is None:
        return DEFAULT_FRAME_MAX_DIM
    try:
        return int(v)
    except (TypeError, ValueError):
        return DEFAULT_FRAME_MAX_DIM


# ---- prep frame-sampling density (ADR-055) --------------------------------------------------------
# tools/prep.py auto-scales HOW MANY frames it samples per clip to round(duration / interval), clamped
# [4, prep_max_frames]. Two independent knobs:
#   prep_frame_interval_s — seconds of footage between samples (bigger = fewer frames = coarser)
#   prep_max_frames       — hard ceiling on frames per clip (protects VLM from e.g. a 3h clip)
# Old default was 40, which is 1 frame/30s on a 20-min clip — too sparse for keynote-style footage.
# Raised to 150: 20 min @ 8s interval = 150 frames @ 512px ≈ 2-3 min visual index, still one-time.
DEFAULT_PREP_FRAME_INTERVAL_S = float(os.environ.get("VP_PREP_FRAME_INTERVAL_S", "2"))
DEFAULT_PREP_MAX_FRAMES = int(os.environ.get("VP_PREP_MAX_FRAMES", "600"))


def prep_frame_interval_s():
    v = _load().get("prep_frame_interval_s")
    if v is None:
        return DEFAULT_PREP_FRAME_INTERVAL_S
    try:
        return float(v)
    except (TypeError, ValueError):
        return DEFAULT_PREP_FRAME_INTERVAL_S


def prep_max_frames():
    v = _load().get("prep_max_frames")
    if v is None:
        return DEFAULT_PREP_MAX_FRAMES
    try:
        return int(v)
    except (TypeError, ValueError):
        return DEFAULT_PREP_MAX_FRAMES


# Prep shares Ollama and device memory with Hermes/Devstral and Resolve. Keep one
# frame in flight by default. An explicit override changes client workers only;
# prep must not restart the shared server or change OLLAMA_NUM_PARALLEL.
DEFAULT_PREP_CONCURRENCY = int(os.environ.get("VP_PREP_CONCURRENCY", "1"))


def prep_concurrency():
    v = _load().get("prep_concurrency")
    if v is None:
        return DEFAULT_PREP_CONCURRENCY
    try:
        return max(1, int(v))
    except (TypeError, ValueError):
        return DEFAULT_PREP_CONCURRENCY


# ---- social delivery formats (2026-09-22) ----------------------------------------------------------
# The (ratio, height, platform_name) list reframe_all_ratios/_fast use in social=true mode. Used to be
# a hardcoded list in resolve_bridge/reframe_all_tracked.py - moved here so it's runtime-editable via
# the same get_setting/set_setting tool + '/set' command as every other knob, no separate mechanism.
DEFAULT_SOCIAL_FORMATS = [
    ["9:16", 1920, "TikTok_Reels_Vertical"],
    ["1:1", 1080, "Instagram_Square"],
    ["4:5", 1350, "Instagram_LinkedIn_Portrait"],
    ["16:9", 1080, "YouTube_Twitter_Horizontal"],
]


def social_formats():
    """[(ratio, height, platform_name), ...] - runtime override (if set) else the 4 built-in defaults.
    Same mtime-cache as the rest of this module, so an edit takes effect on the NEXT reframe call."""
    v = _load().get("social_formats")
    if isinstance(v, list) and v:
        return [tuple(x) for x in v]
    return [tuple(x) for x in DEFAULT_SOCIAL_FORMATS]


def _validate_social_formats(value):
    """Parse+validate a social_formats value (JSON string or already a list) into
    [[ratio, height, platform_name], ...], or raise ValueError naming exactly what's wrong. This feeds
    an import-free Resolve operation body (parse_ratio + CreateEmptyTimeline use it as-is) - a bad ratio
    string or a platform name with slashes/spaces would otherwise fail deep inside Resolve, not here."""
    import re
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            raise ValueError('must be a JSON list, e.g. [["9:16",1920,"TikTok_Reels_Vertical"],'
                             '["1:1",1080,"Instagram_Square"]]')
    if not isinstance(value, list) or not value:
        raise ValueError("must be a non-empty list of [ratio, height, platform_name] (or [] to reset "
                         "to the 4 defaults)")
    out, seen = [], set()
    for i, item in enumerate(value):
        if not (isinstance(item, (list, tuple)) and len(item) == 3):
            raise ValueError(f"item {i} must be [ratio, height, platform_name], got {item!r}")
        ratio, height, name = item
        if not (isinstance(ratio, str) and re.fullmatch(r"\d{1,2}:\d{1,2}", ratio)):
            raise ValueError(f"item {i}: ratio '{ratio}' must look like '9:16'")
        try:
            height = int(height)
        except (TypeError, ValueError):
            raise ValueError(f"item {i}: height '{height}' must be an integer")
        if not (100 <= height <= 8000):
            raise ValueError(f"item {i}: height {height} must be between 100 and 8000")
        if not (isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_-]+", name)):
            raise ValueError(f"item {i}: platform_name '{name}' must be letters/digits/_/- only "
                             "(it becomes a timeline name and a render filename)")
        if name in seen:
            raise ValueError(f"platform_name '{name}' is used twice - each must be unique")
        seen.add(name)
        out.append([ratio, height, name])
    return out


def set_social_formats(value):
    """Persist a validated social_formats list. Pass [] (or '[]') to reset to the 4 built-in defaults.
    Raises ValueError on anything malformed - set_setting() below turns that into a (None, error) reply
    instead of a crash."""
    parsed = [] if value in ([], "[]", None) else _validate_social_formats(value)
    return _set_scalar("social_formats", parsed)


def _set_scalar(key, value):
    """Generic persist for a scalar setting not covered by set_models (e.g. prep_frame_interval_s).
    Same atomic-write/override-file/cache-invalidate as set_models, for any FUTURE setting that's just
    a bare number - add one SETTINGS entry below, no new plumbing."""
    _update_settings({key: value})
    return value


# ---- generic settings registry (ADR-055) -----------------------------------------------------------
# ONE declarative list every new global scalar knob joins - a single dict entry, not new plumbing per
# setting. Drives the generic get_setting/set_setting agent tool (same tool regardless of how many
# settings exist - avoids tool-count growth, which ADR-049 measured as a real cost on local models),
# the '/set'/'/get'/'/settings' slash commands, and the web UI's settings panel. orchestrator/vision
# stay as their own dedicated functions above (model-name validation, VRAM-tier logic) rather than
# folding in fully - they're still reachable here by NAME for a uniform get/set surface.
SETTINGS = {
    "orchestrator": {"get": lambda: orchestrator(), "set": lambda v: set_models(orchestrator=v),
                     "type": "model", "desc": "text/tool-calling model (also the fast prep/find scorer)"},
    "vision": {"get": lambda: vision(), "set": lambda v: set_models(vision=v),
              "type": "model", "desc": "dedicated vision model (content classify, find-refine)"},
    "num_ctx": {"get": lambda: num_ctx(), "set": lambda v: set_models(num_ctx=int(v)),
               "type": "int", "min": 2048, "max": 65536, "desc": "LLM context window (tokens)"},
    "frame_max_dim": {"get": lambda: frame_max_dim(), "set": lambda v: set_models(frame_max_dim=int(v)),
                      "type": "int", "min": 0, "max": 4096,
                      "desc": "VLM frame cap in px, long edge, before every prep/classify/find-refine "
                              "vision call - 0 = bypass (full native resolution)"},
    "prep_frame_interval_s": {"get": lambda: prep_frame_interval_s(),
                              "set": lambda v: _set_scalar("prep_frame_interval_s", float(v)),
                              "type": "float", "min": 1, "max": 60,
                              "desc": "seconds of footage between sampled frames during prep - "
                                      "default 2s (1 frame per 2 seconds). "
                                      "Bigger = fewer frames = faster prep, coarser visual coverage. "
                                      "Smaller = denser coverage, slower prep. "
                                      "Total frames = min(prep_max_frames, round(duration / interval))"},
    "prep_max_frames": {"get": lambda: prep_max_frames(),
                        "set": lambda v: _set_scalar("prep_max_frames", int(v)),
                        "type": "int", "min": 4, "max": 5000,
                        "desc": "hard ceiling on frames sampled per clip during visual prep - "
                                "default 600 (covers up to 20 min at the default 2s interval without capping). "
                                "Raise for longer footage (e.g. 1800 for a 1-hour clip at 2s). "
                                "Only clips longer than interval × max_frames hit this ceiling."},
    "prep_concurrency": {"get": lambda: prep_concurrency(),
                         "set": lambda v: _set_scalar("prep_concurrency", int(v)),
                         "type": "int", "min": 1, "max": 16,
                         "desc": "how many frames visual_index.build_index() captions at once - "
                                 "default 1 to share memory with Devstral and Resolve. Higher values "
                                 "increase client workers only; prep never restarts Ollama or changes "
                                 "server-wide parallelism. Use higher values only after validating "
                                 "memory headroom with chat and Resolve running."},
    "publish_dir": {"get": lambda: _load().get("publish_dir", os.path.join(ROOT, "data", "publish_for_media")),
                    "set": lambda v: _set_scalar("publish_dir", v),
                    "type": "path",
                    "desc": "folder where social/platform renders land (data/publish_for_media by default). "
                            "Change this if you want renders to go to a different drive or shared folder."},
    "social_formats": {"get": lambda: social_formats(), "set": lambda v: set_social_formats(v),
                       "type": "json_list",
                       "desc": "social delivery formats used by 'reframe for socials' (social=true) - "
                               "list of [ratio, height, platform_name], e.g. "
                               '[["9:16",1920,"TikTok_Reels_Vertical"],["1:1",1080,"Instagram_Square"]]. '
                               "platform_name becomes the timeline name + render filename suffix "
                               "(letters/digits/_/- only, must be unique). Set to [] to reset to the "
                               "4 built-in defaults (TikTok/Reels vertical, Instagram square, "
                               "Instagram/LinkedIn portrait, YouTube/Twitter horizontal)."},
}


def list_settings():
    """{key: {value, desc, type, min, max}} for every registered setting - drives the web panel, the
    generic agent tool's introspection, and '/settings'."""
    out = {}
    for k, spec in SETTINGS.items():
        out[k] = {"value": spec["get"](), "desc": spec["desc"], "type": spec["type"],
                  "min": spec.get("min"), "max": spec.get("max")}
    return out


def get_setting(key):
    """(value, error) for any registered setting - error is None on success, else a message naming
    every known key (so a typo/hallucinated key degrades to a helpful list, not a crash)."""
    spec = SETTINGS.get(key)
    if not spec:
        return None, f"Unknown setting '{key}'. Known: {', '.join(SETTINGS)}."
    return spec["get"](), None


def set_setting(key, value):
    """(new_value, error) - sets any registered setting by name, type-checked + range-checked here so
    every setting gets the same validation regardless of which one it is."""
    spec = SETTINGS.get(key)
    if not spec:
        return None, f"Unknown setting '{key}'. Known: {', '.join(SETTINGS)}."
    if spec["type"] in ("int", "float"):
        try:
            value = int(value) if spec["type"] == "int" else float(value)
        except (TypeError, ValueError):
            return None, f"'{value}' isn't a number for '{key}'."
        lo, hi = spec.get("min"), spec.get("max")
        if lo is not None and value < lo:
            return None, f"{key} must be >= {lo} (got {value})."
        if hi is not None and value > hi:
            return None, f"{key} must be <= {hi} (got {value})."
    elif spec["type"] == "json_list":
        try:
            spec["set"](value)
        except ValueError as e:
            return None, f"{key}: {e}"
        return spec["get"](), None
    spec["set"](value)
    return spec["get"](), None


def enter_vision_phase():
    """Call BEFORE a classify/vision batch starts: evict the orchestrator so it doesn't sit co-resident
    with the vision model. Measured live on the 64 GB machine-2 box (2026-08-31): idle baseline ~19 GB,
    devstral-only ~35 GB, but BOTH resident at once (orchestrator warm from a prior chat turn + vision
    loading for a classify batch) hit 52 GB used / only 6 GB free - the exact co-residency the "evict
    vision after the batch" half of sequencing does NOT prevent, since the orchestrator can already be
    warm (30 min keep_alive from chat) when a classify batch starts. No-op if orchestrator == vision
    (single-model setup - nothing to evict)."""
    o, v = orchestrator(), vision()
    if o != v:
        unload(o)


def unload(model):
    """Evict `model` from Ollama right now (keep_alive=0). Fire-and-forget - a batch caller uses this
    after its classify loop so the 17 GB vision model doesn't linger resident once the phase is done."""
    try:
        import requests
        requests.post(f"{BASE}/api/generate", json={"model": model, "keep_alive": 0}, timeout=10)
    except Exception:
        pass


def current():
    """The active config + the code defaults (for the UI to show 'default' vs overridden)."""
    return {"orchestrator": orchestrator(), "vision": vision(), "num_ctx": num_ctx(),
            "frame_max_dim": frame_max_dim(),
            "defaults": {"orchestrator": DEFAULT_ORCH, "vision": default_vision(), "num_ctx": DEFAULT_NUM_CTX,
                         "frame_max_dim": DEFAULT_FRAME_MAX_DIM}}


def set_models(orchestrator=None, vision=None, num_ctx=None, frame_max_dim=None):
    """Persist a role override (only the keys given). Atomic write; next call re-reads it.
    frame_max_dim: None = leave unchanged; any int (including 0, the bypass value) sets it - unlike the
    other numeric fields, 0 is a meaningful, deliberate setting here, not 'unset'."""
    d = {}
    if orchestrator:
        d["orchestrator"] = str(orchestrator).strip()
    if vision:
        d["vision"] = str(vision).strip()
    if num_ctx:
        try:
            d["num_ctx"] = int(num_ctx)
        except (TypeError, ValueError):
            pass
    if frame_max_dim is not None:
        try:
            d["frame_max_dim"] = int(frame_max_dim)
        except (TypeError, ValueError):
            pass
    _update_settings(d)
    return current()


def available():
    """Installed Ollama models [{name, size_gb}] for the dropdowns; [] on any error (UI falls back to
    a free-text field / the current values)."""
    try:
        import requests
        r = requests.get(f"{BASE}/api/tags", timeout=5).json()
        out = [{"name": m.get("name"), "size_gb": round((m.get("size") or 0) / 1e9, 1)}
               for m in r.get("models", []) if m.get("name")]
        out.sort(key=lambda x: x["name"])
        return out
    except Exception:
        return []


def loaded():
    """Models Ollama has RESIDENT right now [{name, size_gb}] (from /api/ps) - the VRAM/unified footprint
    actually in use. [] if none loaded / Ollama unreachable."""
    try:
        import requests
        r = requests.get(f"{BASE}/api/ps", timeout=5).json()
        return [{"name": m.get("name"),
                 "size_gb": round((m.get("size_vram") or m.get("size") or 0) / 1e9, 1)}
                for m in r.get("models", []) if m.get("name")]
    except Exception:
        return []


def _phys_mem_gb():
    """(total_gb, avail_gb) of physical/unified RAM via GlobalMemoryStatusEx (no dependency). (None, None)
    off-Windows / on error."""
    try:
        import ctypes

        class _MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = _MS()
        m.dwLength = ctypes.sizeof(_MS)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return None, None
        return round(m.ullTotalPhys / 1e9, 1), round(m.ullAvailPhys / 1e9, 1)
    except Exception:
        return None, None


def memory_status():
    """Live memory picture for the header gauge:
      total/used/free_gb  - what Windows sees (unified reserves ~25-30% for the GPU, so total < nominal).
      loaded              - models resident now (+ their combined GB).
      baseline_gb         - non-model usage (OS + Resolve + app) = used - loaded models. The steady floor.
      selected            - {orchestrator, vision} + their on-disk sizes (from /api/tags).
      projected_gb        - baseline + BOTH selected models resident (the peak to keep under the box size).
    The UI can recompute `projected` from baseline + the dropdown's model sizes without a round-trip."""
    total, avail = _phys_mem_gb()
    used = round(total - avail, 1) if (total is not None and avail is not None) else None
    ld = loaded()
    ld_gb = round(sum(m["size_gb"] for m in ld), 1)
    baseline = round(used - ld_gb, 1) if used is not None else None
    sizes = {m["name"]: m["size_gb"] for m in available()}
    orch, vis = orchestrator(), vision()
    o_sz, v_sz = sizes.get(orch), sizes.get(vis)
    projected = round((baseline or 0) + (o_sz or 0) + (v_sz or 0), 1) if baseline is not None else None
    return {"total_gb": total, "used_gb": used, "free_gb": avail, "baseline_gb": baseline,
            "loaded": ld, "loaded_gb": ld_gb, "projected_gb": projected,
            "config_warning": config_warning(),
            "selected": {"orchestrator": orch, "orchestrator_gb": o_sz, "vision": vis, "vision_gb": v_sz}}


def config_warning():
    """A one-line warning if the model config is in a risky/off-default state, else None. The main trap:
    Vision == Orchestrator (one model doing both) - a strong tool-caller is a weak VLM and vice-versa, so
    vision tasks (content classification, find refine) degrade. Also flags an override that moves Vision
    off the recommended default. Drives the header's yellow config bar."""
    orch, vis = orchestrator(), vision()
    dvis = default_vision()
    if orch == vis:
        return (f"⚠ Vision and Orchestrator are both '{vis}' — vision tasks (sorting, find) will be "
                f"unreliable. Set Vision to a vision model (e.g. {dvis}) in the model panel.")
    if os.path.exists(OVERRIDE) and _load().get("vision") and vis != dvis:
        return f"⚠ Model override active — Vision is '{vis}' (recommended for this box: {dvis})."
    return None


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 3 and sys.argv[1] in ("--orchestrator", "--vision", "--num-ctx"):
        key = {"--orchestrator": "orchestrator", "--vision": "vision", "--num-ctx": "num_ctx"}[sys.argv[1]]
        print(json.dumps(set_models(**{key: sys.argv[2]}), indent=2))
    elif len(sys.argv) >= 2 and sys.argv[1] == "--selected":
        print(json.dumps([orchestrator(), vision()]))
    elif len(sys.argv) >= 2 and sys.argv[1] == "--recommend":
        print(json.dumps(recommended_vision(), indent=2))
    else:
        print(json.dumps({"current": current(), "available": available()}, indent=2))
