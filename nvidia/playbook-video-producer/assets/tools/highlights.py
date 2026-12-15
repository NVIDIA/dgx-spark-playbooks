"""
highlights.py - the complete story: "make me vertical highlights from this footage."

Chains the two capabilities end-to-end, fully local / native ARM / no Resolve, no GPU:
  1. tools/find_moments  -> rank cheap signals into N key moments (timecoded)
  2. tools/reframe       -> cut + reframe each moment to a target ratio (default 9x16)

Writes the reframed clips + poster thumbnails + a highlights.json manifest that the
demo page reads. This is the agentic pipeline a chat/button surface calls.
"""
from __future__ import annotations
import os
import sys
import json
import shutil
import subprocess
import tempfile

sys.path.insert(0, os.path.dirname(__file__))
import find_moments
import reframe as reframe_mod
from media_safety import assert_distinct_output


def _poster(video_path: str, out_jpg: str, at_s: float = 0.5) -> str | None:
    assert_distinct_output(video_path, out_jpg)
    exe = shutil.which("ffmpeg")
    if not exe:
        return None
    # A fresh temporary destination prevents an old poster from looking successful.
    fd, pending = tempfile.mkstemp(suffix=".jpg", dir=os.path.dirname(os.path.abspath(out_jpg)))
    os.close(fd)
    try:
        result = subprocess.run([exe, "-nostdin", "-ss", str(at_s), "-i", video_path,
                                "-frames:v", "1", "-q:v", "4", "-y", pending], capture_output=True)
        if result.returncode or not os.path.getsize(pending):
            return None
        os.replace(pending, out_jpg)
        return out_jpg
    finally:
        if os.path.exists(pending):
            os.remove(pending)


def make_highlights(video_path: str, out_dir: str = "data/highlights",
                    n: int = 3, clip_len_s: float = 10.0,
                    ratio: str = "9x16", fps: float = 29.97) -> dict:
    assert_distinct_output(video_path, os.path.join(out_dir, "highlights.json"))
    res = find_moments.find(video_path, n=n, clip_len_s=clip_len_s, fps=fps)
    stem = os.path.splitext(os.path.basename(video_path))[0]
    r = reframe_mod.norm(ratio)
    for m in res["moments"]:
        assert_distinct_output(video_path, os.path.join(out_dir, f"{stem}_moment{m['rank']}_{r}.mp4"))
        assert_distinct_output(video_path, os.path.join(out_dir, f"{stem}_moment{m['rank']}.jpg"))
    os.makedirs(out_dir, exist_ok=True)
    for m in res["moments"]:
        clip = os.path.join(out_dir, f"{stem}_moment{m['rank']}_{r}.mp4")
        reframe_mod.reframe(video_path, clip, ratio,
                            start=m["start_s"], duration=clip_len_s)
        m["clip"] = clip.replace("\\", "/")
        m["ratio"] = r
        thumb = os.path.join(out_dir, f"{stem}_moment{m['rank']}.jpg")
        p = _poster(clip, thumb, at_s=min(1.0, clip_len_s / 2))
        m["thumb"] = p.replace("\\", "/") if p else None
        print(f"[highlights] moment {m['rank']}: {m['start_tc']}-{m['end_tc']} -> {clip}")
    manifest = {**res, "ratio": r, "clip_len_s": clip_len_s, "out_dir": out_dir}
    with open(os.path.join(out_dir, "highlights.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"[highlights] {res['method']}  wrote {len(res['moments'])} clips + manifest")
    return manifest


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Find key moments and reframe each into a clip")
    ap.add_argument("input")
    ap.add_argument("--out-dir", default="data/highlights")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--clip-len", type=float, default=10.0)
    ap.add_argument("--ratio", default="9x16")
    ap.add_argument("--fps", type=float, default=29.97)
    args = ap.parse_args()
    make_highlights(args.input, args.out_dir, n=args.n, clip_len_s=args.clip_len,
                    ratio=args.ratio, fps=args.fps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
