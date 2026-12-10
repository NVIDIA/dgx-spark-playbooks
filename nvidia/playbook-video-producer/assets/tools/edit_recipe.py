"""edit_recipe.py - portable, resolution-INDEPENDENT edit decisions ("edit small -> apply big").

The idea (user, 2026-07-21): edit fast on lightweight proxy footage (a laptop at 2K), save the
decisions out, then apply them to the full-res "mirror reel" on a workstation. It works cleanly
here because the agent's edits are ALREADY parametric - timecodes + crop INTENT, not baked pixels.

  B (source of truth): a recipe.json = { source(reel/fps), timeline, clips[(in_s,out_s)], reframe intent,
                        normalized framing adjustments }. Resolution-independent by construction.
  Apply it to ANY footage:
    * FFmpeg  -> cut+concat a preview from proxy OR master, no editing suite needed (laptop path).
    * Resolve -> rebuild the timeline against the master reel via resolve_highlights.make_from_spans.
  A (standard conform / hand-off): the SAME recipe exports to an EDL -> relink to full-res in any NLE.

Times are in SECONDS (map to any resolution given matching fps); reframe is carried as INTENT
("9:16, subject-tracked") and re-run on the master (SmartReframe rarely survives an XML round-trip);
framing nudges are NORMALIZED (0-1) so they scale to any resolution.

  python tools/edit_recipe.py build  "Robot Supercut" CESvideoplayback 29.97 1362:1447,1948:1961
  python tools/edit_recipe.py edl    data/recipes/robot_supercut.json
  python tools/edit_recipe.py apply-ffmpeg data/recipes/robot_supercut.json data/CESvideoplayback.mp4 out.mp4
"""
from __future__ import annotations
import os
import re
import sys
import json
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RECIPE_DIR = os.path.join(ROOT, "data", "recipes")
REEL_MAP_PATH = os.path.join(ROOT, "data", "reel_map.json")
RECIPE_VERSION = 1


# ---------- B4: proxy <-> master reel mapping ----------
def load_reel_map():
    """{proxy_reel_lower: master_reel} - so a recipe made on a proxy conforms onto a differently-named master."""
    try:
        d = json.load(open(REEL_MAP_PATH, encoding="utf-8"))
        return {str(k).lower(): str(v) for k, v in d.items()}
    except (OSError, ValueError):
        return {}


def set_reel_map(proxy_reel, master_reel):
    m = load_reel_map()
    m[str(proxy_reel).lower()] = str(master_reel)
    os.makedirs(os.path.dirname(REEL_MAP_PATH), exist_ok=True)
    json.dump(m, open(REEL_MAP_PATH, "w", encoding="utf-8"), indent=2)
    return m


def resolve_target_reel(recipe, explicit=None):
    """Pick the reel to conform against: an explicit one, else the mapped master, else the recipe's own reel."""
    if explicit:
        return explicit
    reel = (recipe.get("source") or {}).get("reel", "")
    return load_reel_map().get(str(reel).lower(), reel)


def _slug(s):
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_") or "recipe"


def _tc(seconds, fps):
    """seconds -> HH:MM:SS:FF timecode (non-drop; FF = frame within the second)."""
    fps_i = int(round(fps)) or 30
    total_f = int(round(float(seconds) * fps_i))
    ff = total_f % fps_i
    s = (total_f // fps_i) % 60
    m = (total_f // (fps_i * 60)) % 60
    h = total_f // (fps_i * 3600)
    return f"{h:02d}:{m:02d}:{s:02d}:{ff:02d}"


def build_recipe(name, spans, source_file, fps, reel=None, ratio=None, reframe=False,
                 adjustments=None, created=None, mode="smart_track"):
    """Assemble a recipe dict. `spans` = [(in_s,out_s), ...] or [{in_s,out_s,label}, ...].
    `reel` = the name/tape used to relink proxy<->master (defaults to the source basename stem)."""
    base = os.path.basename(source_file) if source_file else (reel or "clip") + ".mp4"
    stem = os.path.splitext(base)[0]
    clips = []
    for sp in spans:
        if isinstance(sp, dict):
            i, o, lbl = float(sp["in_s"]), float(sp["out_s"]), sp.get("label")
        else:
            i, o = float(sp[0]), float(sp[1])
            lbl = None
        if o > i:
            clips.append({"in_s": round(i, 3), "out_s": round(o, 3), **({"label": lbl} if lbl else {})})
    rec = {
        "recipe_version": RECIPE_VERSION,
        "created": created,                                # stamp from the caller (kept out of pure logic)
        "source": {"reel": (reel or stem), "proxy_file": base, "fps": float(fps)},
        "timeline": {"name": name},
        "clips": clips,
        "reframe": ({"ratio": ratio or "9:16", "mode": mode, "apply": bool(reframe)}
                    if (ratio or reframe) else None),
        "framing_adjustments": adjustments or [],
    }
    return rec


def save_recipe(recipe, path=None):
    name = recipe.get("timeline", {}).get("name", "recipe")
    path = path or os.path.join(RECIPE_DIR, _slug(name) + ".json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(recipe, fh, indent=2)
    return path


def load_recipe(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def total_duration(recipe):
    return round(sum(c["out_s"] - c["in_s"] for c in recipe.get("clips", [])), 2)


# ---------- A: EDL export (relink to full-res in any NLE) ----------
def to_edl(recipe):
    """CMX3600 EDL. Record TCs accumulate from 00:00:00:00; each event carries a
    `* FROM CLIP NAME:` comment so an NLE can relink to the source (proxy or, on conform, master)."""
    src = recipe["source"]
    fps = src["fps"]
    reel = re.sub(r"[^A-Z0-9]", "", (src.get("reel") or "AX").upper())[:8] or "AX"
    name = recipe.get("timeline", {}).get("name", "TIMELINE")
    lines = [f"TITLE: {name}", "FCM: NON-DROP FRAME", ""]
    rec = 0.0
    for i, c in enumerate(recipe["clips"], 1):
        dur = c["out_s"] - c["in_s"]
        src_in, src_out = _tc(c["in_s"], fps), _tc(c["out_s"], fps)
        rec_in, rec_out = _tc(rec, fps), _tc(rec + dur, fps)
        lines.append(f"{i:03d}  {reel:<8} V     C        {src_in} {src_out} {rec_in} {rec_out}")
        lines.append(f"* FROM CLIP NAME: {src.get('proxy_file')}")
        if c.get("label"):
            lines.append(f"* COMMENT: {c['label']}")
        rec += dur
    if recipe.get("reframe") and recipe["reframe"].get("apply"):
        lines.append(f"* REFRAME INTENT (re-apply on master): {recipe['reframe']['ratio']} {recipe['reframe']['mode']}")
    return "\n".join(lines) + "\n"


# ---------- A: FCPXML export (richer handoff than EDL - Resolve/Premiere) ----------
def _fcp_time(sec, fps):
    """FCPXML rational time. NTSC (29.97/59.94/23.976) -> frames*1001/(base*1000)s; integer -> frames/base s."""
    b = int(round(fps))
    if abs(fps - b) > 0.01:                         # NTSC-style
        frames = int(round(float(sec) * (b * 1000.0 / 1001.0)))
        return f"{frames * 1001}/{b * 1000}s"
    frames = int(round(float(sec) * b))
    return f"{frames}/{b}s"


def _frame_dur(fps):
    b = int(round(fps))
    return f"1001/{b * 1000}s" if abs(fps - b) > 0.01 else f"1/{b}s"


def to_fcpxml(recipe, master_path=None):
    """Minimal, valid FCPXML (v1.9). Carries cuts + source in-points + the reframe-intent note; a finisher
    imports it and relinks to full-res. Richer than EDL (structured clips/format). `master_path` overrides
    the media src (point it at the real master file); else uses the proxy under data/."""
    src = recipe["source"]
    fps = src["fps"]
    fd = _frame_dur(fps)
    clips = recipe["clips"]
    total = max((c["out_s"] for c in clips), default=0) + 1.0        # asset must cover the used range
    seq_dur = sum(c["out_s"] - c["in_s"] for c in clips)
    media = master_path or os.path.join(ROOT, "data", src.get("proxy_file", "clip.mp4"))
    src_url = "file://localhost/" + os.path.abspath(media).replace("\\", "/").lstrip("/")
    name = recipe.get("timeline", {}).get("name", "Timeline")
    reel = src.get("reel", "clip")
    out = ['<?xml version="1.0" encoding="UTF-8"?>', "<!DOCTYPE fcpxml>", '<fcpxml version="1.9">',
           "  <resources>",
           f'    <format id="r1" name="VP_{int(round(fps))}p" frameDuration="{fd}" width="1920" height="1080"/>',
           f'    <asset id="a1" name="{reel}" start="0s" hasVideo="1" hasAudio="1" '
           f'duration="{_fcp_time(total, fps)}" format="r1">',
           f'      <media-rep kind="original-media" src="{src_url}"/>', "    </asset>",
           "  </resources>", "  <library>", '    <event name="Video Producer">',
           f'      <project name="{name}">',
           f'        <sequence format="r1" duration="{_fcp_time(seq_dur, fps)}" tcStart="0s" tcFormat="NDF">',
           "          <spine>"]
    off = 0.0
    for i, c in enumerate(clips, 1):
        dur = c["out_s"] - c["in_s"]
        out.append(f'            <asset-clip ref="a1" name="clip{i}" offset="{_fcp_time(off, fps)}" '
                   f'start="{_fcp_time(c["in_s"], fps)}" duration="{_fcp_time(dur, fps)}" format="r1"/>')
        off += dur
    rf = recipe.get("reframe")
    if rf and rf.get("apply"):
        out.append(f'            <!-- REFRAME INTENT (re-apply on master): {rf["ratio"]} {rf["mode"]} -->')
    out += ["          </spine>", "        </sequence>", "      </project>", "    </event>",
            "  </library>", "</fcpxml>", ""]
    return "\n".join(out)


# ---------- Apply to footage: FFmpeg (any resolution, no suite) ----------
def apply_ffmpeg(recipe, media_file, out_path, progress=None):
    """Cut each clip's span from `media_file` and concat back-to-back -> out_path. Works on the proxy
    OR the full-res master (same recipe) - that's the whole point. Re-encodes segments so concat is safe."""
    if __package__:
        from .media_safety import assert_distinct_output
    else:
        from media_safety import assert_distinct_output
    assert_distinct_output(media_file, out_path)
    ff = shutil.which("ffmpeg")
    if not ff:
        raise RuntimeError("ffmpeg not on PATH")
    clips = recipe.get("clips", [])
    if not clips:
        raise ValueError("recipe has no clips")
    import tempfile
    tmp = tempfile.mkdtemp(prefix="recipe_")
    segs = []
    try:
        for i, c in enumerate(clips):
            seg = os.path.join(tmp, f"seg_{i:03d}.mp4")
            dur = c["out_s"] - c["in_s"]
            subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-ss", str(c["in_s"]),
                            "-i", media_file, "-t", str(dur), "-c:v", "libx264", "-preset", "veryfast",
                            "-pix_fmt", "yuv420p", "-c:a", "aac", "-y", seg], check=True)
            segs.append(seg)
            if progress:
                progress(i + 1, len(clips))
        listf = os.path.join(tmp, "list.txt")
        with open(listf, "w", encoding="utf-8") as fh:
            for s in segs:
                fh.write("file '%s'\n" % s.replace("\\", "/"))
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0",
                        "-i", listf, "-c", "copy", "-y", out_path], check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out_path


# ---------- Apply to footage: Resolve conform (rebuild timeline against a master reel) ----------
def resolve_conform_argv(recipe, x64py, target_reel=None):
    """Build the x64-bridge argv that rebuilds this recipe's timeline in Resolve against a target
    reel (the master). Reuses resolve_highlights.make_from_spans via its --spans/--name/--clip CLI."""
    spans = ",".join(f"{c['in_s']}:{c['out_s']}" for c in recipe["clips"])
    name = recipe.get("timeline", {}).get("name", "Conformed")
    reel = target_reel or recipe["source"].get("reel")
    argv = [x64py, os.path.join(ROOT, "resolve_bridge", "resolve_highlights.py"),
            "--spans", spans, "--name", name, "--clip", reel]
    rf = recipe.get("reframe")
    if rf and rf.get("apply"):
        argv += ["--ratio", rf.get("ratio", "9:16"), "--reframe"]
    return argv


def _main(argv):
    if not argv:
        print(__doc__)
        return 2
    cmd = argv[0]
    if cmd == "build":
        name, source, fps, spanstr = argv[1], argv[2], float(argv[3]), argv[4]
        spans = [tuple(float(x) for x in p.split(":")) for p in spanstr.split(",") if ":" in p]
        rec = build_recipe(name, spans, source_file=source, fps=fps)
        path = save_recipe(rec)
        print("wrote", os.path.relpath(path, ROOT), "-", len(rec["clips"]), "clips,",
              total_duration(rec), "s")
        return 0
    if cmd == "edl":
        print(to_edl(load_recipe(argv[1])), end="")
        return 0
    if cmd == "apply-ffmpeg":
        out = apply_ffmpeg(load_recipe(argv[1]), argv[2], argv[3],
                           progress=lambda k, n: print(f"  clip {k}/{n}", flush=True))
        print("wrote", out)
        return 0
    print("unknown command:", cmd)
    return 2


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
