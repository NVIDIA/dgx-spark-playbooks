"""
batch_review.py - the agent loop: process a folder of clips, validate each, flag for review.

For each clip: find key moments -> reframe the top moment to 9:16 -> run validation checks ->
record OK / FLAGGED (+ reasons). Writes data/review/review.json + review.html, a review queue
the creative approves. Human-in-the-loop: the agent proposes and flags; the human decides.
Callable directly or from the chat agent.
"""
from __future__ import annotations
import os
import re
import sys
import glob
import json
import shutil
import subprocess
from html import escape
from urllib.parse import quote

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
from media_safety import assert_distinct_output
import find_moments
import reframe as reframe_mod


def _duration(video: str) -> float:
    exe = shutil.which("ffprobe")
    if not exe:
        return 0.0
    out = subprocess.run([exe, "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=nw=1:nk=1", video], capture_output=True, text=True).stdout.strip()
    try:
        return float(out)
    except ValueError:
        return 0.0


def black_fraction(video: str) -> float:
    """Fraction of the clip detected as black (blank) frames, via ffmpeg blackdetect."""
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("black-frame validation unavailable: ffmpeg not found")
    result = subprocess.run([exe, "-nostdin", "-i", video, "-vf", "blackdetect=d=0.1:pix_th=0.10",
                             "-an", "-f", "null", "-"], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"black-frame validation failed: {result.stderr}")
    out = result.stderr
    black = sum(float(m) for m in re.findall(r"black_duration:([\d.]+)", out))
    dur = _duration(video)
    if dur <= 0:
        raise RuntimeError("black-frame validation unavailable: could not determine duration")
    return black / dur


def review_clip(path: str, out_dir: str, ratio: str = "9x16") -> dict:
    name = os.path.splitext(os.path.basename(path))[0]
    flags: list[str] = []

    try:
        moments = find_moments.find(path, n=2)["moments"]
    except Exception as e:
        moments = []
        flags.append(f"moment detection failed: {type(e).__name__}")
    if not moments:
        flags.append("no key moments found")

    out = os.path.join(out_dir, f"{name}_{reframe_mod.norm(ratio)}.mp4")
    try:
        m0 = moments[0] if moments else None
        reframe_mod.reframe(path, out, ratio,
                            start=(m0["start_s"] if m0 else 0.0), duration=8)
    except Exception as e:
        flags.append(f"reframe failed: {type(e).__name__}")
        out = None

    if out and os.path.exists(out):
        try:
            bf = black_fraction(out)
            if bf > 0.5:
                flags.append(f"output mostly blank/black ({bf * 100:.0f}%) - needs review")
        except Exception as e:
            flags.append(f"output validation failed: {e}")
    elif out:
        flags.append("output validation unavailable: rendered output was not created")
        out = None

    return {"clip": os.path.basename(path),
            "status": "FLAGGED" if flags else "OK",
            "flags": flags,
            "moments": [m.get("start_tc") for m in moments],
            "output": os.path.relpath(out, out_dir) if out else None}


def run(in_dir: str = "data/batch_in", out_dir: str = "data/review", ratio: str = "9x16") -> dict:
    clips = sorted(glob.glob(os.path.join(in_dir, "*.mp4")))
    planned = [os.path.join(out_dir, f"{os.path.splitext(os.path.basename(c))[0]}_{reframe_mod.norm(ratio)}.mp4")
               for c in clips]
    planned += [os.path.join(out_dir, "review.json"), os.path.join(out_dir, "review.html")]
    for out in planned:
        for clip in clips:
            assert_distinct_output(clip, out)
    os.makedirs(out_dir, exist_ok=True)
    items = []
    for c in clips:
        print(f"[batch] reviewing {os.path.basename(c)} ...")
        r = review_clip(c, out_dir, ratio)
        print(f"        -> {r['status']}" + (f" ({'; '.join(r['flags'])})" if r["flags"] else ""))
        items.append(r)
    report = {"reviewed": len(items),
              "flagged": sum(1 for i in items if i["status"] == "FLAGGED"),
              "items": items}
    json.dump(report, open(os.path.join(out_dir, "review.json"), "w", encoding="utf-8"), indent=2)
    _write_html(report, os.path.join(out_dir, "review.html"))
    print(f"[batch] reviewed {report['reviewed']}, flagged {report['flagged']} -> {out_dir}/review.html")
    return report


def _write_html(report: dict, path: str) -> None:
    rows = []
    for it in report["items"]:
        badge = ("#5bd07a", "OK") if it["status"] == "OK" else ("#ec5a5a", "FLAGGED")
        flags = "<br>".join(f"&#9888; {escape(f)}" for f in it["flags"]) or "&#10003; passed checks"
        vid = (f'<video src="{escape(quote(it["output"].replace(chr(92), "/"), safe="/"))}" controls preload="metadata" muted '
               f'style="width:150px;aspect-ratio:9/16;object-fit:contain;background:#000"></video>'
               if it["output"] else "-")
        rows.append(
            f'<td>{vid}</td><td><b>{escape(it["clip"])}</b></td>'
            f'<td><span style="background:{badge[0]}22;color:{badge[0]};border:1px solid {badge[0]};'
            f'border-radius:999px;padding:2px 10px;font-weight:700;font-size:12px">{badge[1]}</span></td>'
            f'<td style="color:#9aa3b2;font-size:13px">{flags}</td>'
            f'<td style="color:#9aa3b2;font-size:12px">{escape(", ".join(t for t in it["moments"] if t)) or "-"}</td>')
    html = f"""<!doctype html><meta charset=utf-8><title>Review Queue</title>
<body style="margin:0;background:#0c0d10;color:#e9ecf1;font:15px -apple-system,Segoe UI,Roboto,sans-serif">
<div style="max-width:1000px;margin:0 auto;padding:28px">
<h1 style="margin:0 0 4px">Review Queue</h1>
<p style="color:#9aa3b2">Reviewed <b style="color:#e9ecf1">{report['reviewed']}</b> clips &middot;
<b style="color:#ec5a5a">{report['flagged']} flagged</b> for human review.</p>
<table style="width:100%;border-collapse:collapse;background:#16181d;border:1px solid #282b33;border-radius:12px;overflow:hidden">
<thead><tr style="color:#9aa3b2;font-size:12px;text-transform:uppercase">
<th style="text-align:left;padding:10px 14px">Preview</th><th style="text-align:left;padding:10px 14px">Clip</th>
<th style="text-align:left;padding:10px 14px">Status</th><th style="text-align:left;padding:10px 14px">Notes</th>
<th style="text-align:left;padding:10px 14px">Moments</th></tr></thead>
<tbody>{''.join(f'<tr style="border-top:1px solid #282b33">{r}</tr>' for r in rows)}</tbody></table>
</div>
</body>"""
    open(path, "w", encoding="utf-8").write(html)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "data/batch_in")
