"""cards.py - drop a reusable NVIDIA-branded TITLE / END card onto any clip.

Renders a card via headless Edge (own profile so it never collides with the user's Edge), sizes it to the
clip's own resolution (so a vertical clip gets a vertical card), normalizes card + clip to matching
video/audio params, and concatenates with FFmpeg. Audio is preserved (silent track added if the clip
has none). Output goes to the documented layout via output_paths.

  .venv/Scripts/python.exe tools/cards.py <clip> --title "My Title" --sub "subtitle" --end "Thanks for watching"
"""
from __future__ import annotations
import os
import sys
import json
import shutil
import tempfile
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from media_safety import assert_distinct_output

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
EDGE_PROFILE = os.path.join(ROOT, "data", "_edgeprofile_cards")
FOOTER = "Video&nbsp;<span style='color:#8fd400'>Producer</span> &middot; fully local on the RTX Spark"


def card_html(w, h, eyebrow, title, sub=""):
    """NVIDIA card (black + green) sized to w x h. Fonts scale with width so text fits any aspect."""
    import html as _html
    eyebrow, title, sub = _html.escape(eyebrow or ""), _html.escape(title or ""), _html.escape(sub or "")
    s = w / 1920.0
    pad = int(w * 0.09)
    sub_html = (f'<div style="font-size:{int(40 * s)}px;color:#b3b3b3;margin-top:{int(28 * s)}px;'
                f'line-height:1.35">{sub}</div>') if sub else ""
    eb_html = (f'<div style="font-size:{int(30 * s)}px;letter-spacing:.2em;text-transform:uppercase;'
               f'color:#8fd400;font-weight:700">{eyebrow}</div>') if eyebrow else ""
    return f"""<!doctype html><meta charset="utf-8"><body style="margin:0;width:{w}px;height:{h}px;
background:#0a0a0a;color:#fff;font-family:'Segoe UI',system-ui,sans-serif;box-sizing:border-box;
display:flex;flex-direction:column;justify-content:center;padding:0 {pad}px;overflow:hidden">
  <div style="width:{int(120 * s)}px;height:{max(4, int(6 * s))}px;background:#76b900;margin-bottom:{int(40 * s)}px"></div>
  {eb_html}
  <div style="font-size:{int(86 * s)}px;font-weight:800;letter-spacing:-.02em;line-height:1.06;margin-top:{int(22 * s)}px">{title}</div>
  {sub_html}
  <div style="position:absolute;bottom:{int(64 * s)}px;left:{pad}px;font-size:{int(24 * s)}px;color:#6e6e6e;font-weight:700">{FOOTER}</div>
</body>"""


def render_card(html, out_png, w, h):
    hp = out_png[:-4] + ".html"
    open(hp, "w", encoding="utf-8").write(html)
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-sandbox", "--no-first-run",
                    "--disable-extensions", "--force-device-scale-factor=1", "--hide-scrollbars",
                    f"--user-data-dir={EDGE_PROFILE}", f"--window-size={w},{h}",
                    "--virtual-time-budget=2500", f"--screenshot={out_png}", "file:///" + hp.replace("\\", "/")],
                   check=True, timeout=60, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        os.remove(hp)
    except OSError:
        pass


def _probe(clip):
    w, h, fps, has_audio = 1920, 1080, 30, False
    try:
        st = json.loads(subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=width,height,r_frame_rate", "-of", "json", clip],
            capture_output=True, text=True, timeout=30).stdout)["streams"][0]
        w, h = int(st["width"]), int(st["height"])
        num, den = st["r_frame_rate"].split("/")
        fps = round(float(num) / float(den)) or 30
    except Exception:
        pass
    try:
        a = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                            "stream=index", "-of", "csv=p=0", clip],
                           capture_output=True, text=True, timeout=30).stdout.strip()
        has_audio = bool(a)
    except Exception:
        pass
    return w, h, fps, has_audio


def _vf(w, h, fps):
    return (f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=0x0a0a0a,setsar=1,fps={fps},format=yuv420p")


def _card_seg(png, dur, out, w, h, fps):
    subprocess.run(["ffmpeg", "-y", "-loop", "1", "-i", png,
                    "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000", "-t", str(dur),
                    "-vf", _vf(w, h, fps), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-shortest", out],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _clip_seg(clip, out, w, h, fps, has_audio):
    cmd = ["ffmpeg", "-y", "-i", clip]
    if has_audio:
        cmd += ["-map", "0:v:0", "-map", "0:a:0"]
    else:
        cmd += ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
                "-map", "0:v:0", "-map", "1:a", "-shortest"]
    cmd += ["-vf", _vf(w, h, fps), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "48000", "-ac", "2", out]   # force stereo so concat -c copy matches the cards
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def add_cards(clip, out=None, title=None, subtitle=None, eyebrow="Video Producer",
              endcard=None, end_sub=None, title_dur=3.0, end_dur=3.0):
    """Prepend a title card and/or append an end card to `clip`. Returns {output, ...} or {error}."""
    import output_paths
    if not clip:
        return {"error": "clip is required"}
    clip = clip if os.path.isabs(clip) else os.path.join(ROOT, clip)
    if not os.path.exists(clip):
        return {"error": f"clip not found: {clip}"}
    if not (title or endcard):
        return {"error": "nothing to add - give a title and/or an end card"}
    name = os.path.splitext(os.path.basename(clip))[0] + "_carded"
    out = out or output_paths.deliverable("renders", name, ext="mp4")
    try:
        assert_distinct_output(clip, out)
    except ValueError as e:
        return {"error": str(e)}
    w, h, fps, has_audio = _probe(clip)
    tmp = tempfile.mkdtemp(prefix="cards_")
    try:
        segs = []
        if title:
            tp = os.path.join(tmp, "title.png")
            render_card(card_html(w, h, eyebrow, title, subtitle or ""), tp, w, h)
            ts = os.path.join(tmp, "t.mp4")
            _card_seg(tp, title_dur, ts, w, h, fps)
            segs.append(ts)
        cs = os.path.join(tmp, "clip.mp4")
        _clip_seg(clip, cs, w, h, fps, has_audio)
        segs.append(cs)
        if endcard:
            ep = os.path.join(tmp, "end.png")
            render_card(card_html(w, h, "", endcard, end_sub or ""), ep, w, h)
            es = os.path.join(tmp, "e.mp4")
            _card_seg(ep, end_dur, es, w, h, fps)
            segs.append(es)
        listf = os.path.join(tmp, "list.txt")
        open(listf, "w").write("".join(f"file '{s.replace(os.sep, '/')}'\n" for s in segs))
        subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", listf, "-c", "copy", out],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        output_paths.register(out, "renders", note="title/end card")
        return {"output": out, "w": w, "h": h, "fps": fps,
                "title": bool(title), "endcard": bool(endcard)}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    a = sys.argv
    clip = a[1] if len(a) > 1 and not a[1].startswith("--") else None

    def opt(name):
        return a[a.index(name) + 1] if name in a else None
    r = add_cards(clip, title=opt("--title"), subtitle=opt("--sub"),
                  endcard=opt("--end"), end_sub=opt("--endsub"))
    print(json.dumps(r, indent=2))
