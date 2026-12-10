"""run_extract.py - DETACHED runner for extract_by_content (like prep.py).

Content extraction is a multi-minute job (motion decode + vision classify per video, then a GPU render).
Running it inside the web request blocks the HTTP connection until the browser gives up ("failed to
fetch"). So the agent tool seeds the status bar and Popen()s THIS instead, returning immediately; here
we do the slow work under progress.job() (heartbeat + per-video updates), then hand the plan to the x64
Resolve bridge to build the bins/timelines and render the clips out.

  python tools/run_extract.py --job data/index/extract_job.json
"""
from __future__ import annotations
import os
import sys
import json
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import content_extract
import progress


def main():
    jobp = sys.argv[sys.argv.index("--job") + 1] if "--job" in sys.argv else None
    spec = json.load(open(jobp, encoding="utf-8")) if jobp and os.path.exists(jobp) else {}
    paths = spec.get("paths") or []
    cats = spec.get("categories") or []
    length = int(spec.get("length", 300))
    unit = spec.get("unit", "frames")
    per_video = int(spec.get("per_video", 3))
    export = bool(spec.get("export", True))
    name_by = spec.get("name_by", "timestamp")
    classify = bool(spec.get("classify", True))
    x64py = spec.get("x64py") or "python"

    specs = [content_extract.parse_category(c) for c in cats]
    labels = ", ".join(s["label"] for s in specs)

    with progress.job("Extracting clips by content type", total=len(paths),
                      message=f"Analyzing {len(paths)} video(s): motion + vision, for {labels}...") as j:
        seen = {"n": 0}

        def log(msg):
            if msg.strip().startswith("["):
                seen["n"] += 1
                j.update(done=seen["n"], message=msg.strip())

        plan = content_extract.extract(paths, specs, length=length, unit=unit, per_video=per_video,
                                       name_by=name_by, classify=classify, log=log)
        planfile = os.path.join(ROOT, "data", "index", "content_plan.json")
        json.dump(plan, open(planfile, "w", encoding="utf-8"))
        counts = {c["label"]: len(c["clips"]) for c in plan["categories"]}
        found = sum(counts.values())
        if not found:
            j.done(f"Analyzed {len(paths)} video(s) - no clips matched {labels}. "
                   f"(This footage may be all one type.) Nothing built.")
            return 0

        argv = [x64py, os.path.join(ROOT, "resolve_bridge", "content_bins_resolve.py"), "--plan", planfile]
        made = len([k for k in counts if counts[k]])
        if export:
            argv.append("--export")
            j.update(message=f"Building {made} asset-type bin(s) in Resolve, then rendering {found} "
                             f"clip(s) out (GPU render - can take a while)...")
        else:
            j.update(message=f"Building {made} asset-type bin(s) + linked timelines in Resolve...")
        r = subprocess.run(argv, capture_output=True, text=True, cwd=ROOT, timeout=14400)
        out = r.stdout or ""
        try:
            d = json.loads(out[out.index("{"):out.rindex("}") + 1])
        except (ValueError, json.JSONDecodeError):
            d = {}
        if not d.get("categories"):
            j.error(f"Extraction couldn't build in Resolve (open? scripting=Local?). {r.stderr[-160:]}")
            return 1
        per = "; ".join(f"{k}={v}" for k, v in counts.items() if v)
        msg = (f"Extracted {d.get('clips', found)} clip(s) as {d.get('timelines', d.get('clips', found))} "
               f"separate timelines across {d['categories']} asset-type bin(s) ({per}). Each clip is its OWN "
               f"timeline in its asset-type bin, named <source>_<contenttype>_<{name_by}>.")
        if export:
            msg += f" Rendered {d.get('rendered', 0)} out to data/extracts/<type>/."
        else:
            msg += " Say 'export them' to render the clips out."
        j.done(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
