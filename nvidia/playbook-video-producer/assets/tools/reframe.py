"""
reframe.py - backend-agnostic aspect-ratio reframe via FFmpeg (native ARM64, fully local).

Deterministic center-crop-to-fill (tier-2): crop the source to the target aspect
(centered), then scale to a canonical delivery resolution. Works for ANY target ratio.
The subject-tracked "smart" crop (tier-1) is a later upgrade (Resolve SmartReframe or a
local detector) that plugs in behind the same interface. No GPU required; runs anywhere
ffmpeg does, so it is the reliable proof surface on the RTX Spark while the Resolve
editor-integration is blocked on a native-ARM build.
"""
from __future__ import annotations
import os
import shutil
import subprocess
if __package__:
    from .media_safety import assert_distinct_output
else:
    from media_safety import assert_distinct_output

# Canonical delivery resolutions per ratio (all even dims -> h264-safe).
RATIOS: dict[str, tuple[int, int]] = {
    "9x16": (1080, 1920),
    "16x9": (1920, 1080),
    "3x4":  (1080, 1440),
    "4x3":  (1440, 1080),
    "1x1":  (1080, 1080),
    "2x1":  (1920, 960),
    "1x2":  (960, 1920),
    "21x9": (2520, 1080),
}


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise SystemExit("ffmpeg not found on PATH")
    return exe


def norm(ratio: str) -> str:
    return ratio.replace(":", "x").strip().lower()


def parse_ratio(ratio: str) -> tuple[int, int]:
    w, h = norm(ratio).split("x")
    return int(w), int(h)


def out_size_for(ratio: str) -> tuple[int, int]:
    key = norm(ratio)
    if key in RATIOS:
        return RATIOS[key]
    tw, th = parse_ratio(ratio)
    h = 1080
    w = int(round(h * tw / th / 2) * 2)  # keep even
    return (w, h)


def probe_size(input_path: str) -> tuple[int, int]:
    """Source (width, height) via ffprobe."""
    exe = shutil.which("ffprobe")
    if not exe:
        return (0, 0)
    out = subprocess.run(
        [exe, "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height", "-of", "csv=p=0:s=x", input_path],
        capture_output=True, text=True).stdout.strip()
    try:
        w, h = out.split("x")
        return (int(w), int(h))
    except ValueError:
        return (0, 0)


def native_crop_size(src_w: int, src_h: int, ratio: str) -> tuple[int, int]:
    """The crop rectangle (in SOURCE pixels) for `ratio`, snapped even. This is the
    'piece of the original' - the max quality achievable without upscaling."""
    tw, th = parse_ratio(ratio)
    if tw / th < src_w / src_h:          # target narrower -> full height, crop width
        cw, ch = round(src_h * tw / th), src_h
    else:                                # target wider -> full width, crop height
        cw, ch = src_w, round(src_w * th / tw)
    return (cw - cw % 2, ch - ch % 2)


def reframe(input_path: str, output_path: str, ratio: str,
            start: float | None = None, duration: float | None = None,
            out_size: tuple[int, int] | None = None, crf: int = 18,
            native: bool = False) -> str:
    """Reframe `input_path` to `ratio`. Reframing is a CROP of the original.

    native=True  -> output the cropped native pixels (no upscaling, no resample).
                    Quality is bounded by the source; best for high-res footage.
    native=False -> scale the crop to a standard delivery size (out_size or the
                    RATIOS default), WARNING if that upscales the native crop.
    """
    assert_distinct_output(input_path, output_path)
    tw, th = parse_ratio(ratio)
    src_w, src_h = probe_size(input_path)
    if native and (src_w <= 0 or src_h <= 0):
        raise ValueError(f"could not determine source dimensions for native crop: {input_path}")
    ncw, nch = native_crop_size(src_w, src_h, ratio) if src_w > 0 and src_h > 0 else (0, 0)
    if native and (ncw <= 0 or nch <= 0):
        raise ValueError(f"source dimensions are too small for native crop: {src_w}x{src_h}")

    if native and ncw:
        # crop only, snapped to even dims -> exact native pixels, no scaling
        vf = (f"crop='trunc(min(iw,ih*{tw}/{th})/2)*2':"
              f"'trunc(min(ih,iw*{th}/{tw})/2)*2',setsar=1")
        print(f"[reframe] {ratio} native crop {ncw}x{nch} from source {src_w}x{src_h} (no upscale)")
    else:
        ow, oh = out_size or out_size_for(ratio)
        if ncw:
            up = max(ow / ncw, oh / nch)
            if up > 1.01:
                print(f"[reframe] WARNING: {ratio} {ow}x{oh} upscales the {ncw}x{nch} "
                      f"native crop by {up:.2f}x (source {src_w}x{src_h}). "
                      f"Use native=True or higher-res footage for full sharpness.")
        vf = (f"crop='min(iw,ih*{tw}/{th})':'min(ih,iw*{th}/{tw})',"
              f"scale={ow}:{oh}:flags=lanczos,setsar=1")

    cmd = [_ffmpeg(), "-y"]
    if start is not None:
        cmd += ["-ss", str(start)]
    cmd += ["-i", input_path]
    if duration is not None:
        cmd += ["-t", str(duration)]
    cmd += ["-vf", vf, "-c:v", "libx264", "-crf", str(crf), "-preset", "medium",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", output_path]
    subprocess.run(cmd, check=True, capture_output=True)
    return output_path


def reframe_all(input_path: str, out_dir: str, ratios: list[str] | None = None,
                start: float | None = None, duration: float | None = None,
                native: bool = False) -> list[str]:
    ratios = ratios or list(RATIOS.keys())
    stem = os.path.splitext(os.path.basename(input_path))[0]
    planned = [(r, os.path.join(out_dir, f"{stem}_{norm(r)}.mp4")) for r in ratios]
    for _, out in planned:
        assert_distinct_output(input_path, out)
    os.makedirs(out_dir, exist_ok=True)
    outputs = []
    for r, out in planned:
        reframe(input_path, out, r, start=start, duration=duration, native=native)
        outputs.append(out)
        print(f"[reframe] {r:>5} -> {out}")
    return outputs


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="FFmpeg aspect-ratio reframe (tier-2 center crop)")
    ap.add_argument("input")
    ap.add_argument("--out-dir", default="data/reframes")
    ap.add_argument("--ratio", help="single ratio e.g. 9x16; omit to render all")
    ap.add_argument("--start", type=float, default=None)
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--native", action="store_true",
                    help="output cropped native pixels, never upscale (best for hi-res sources)")
    args = ap.parse_args()
    if args.ratio:
        out = os.path.join(args.out_dir, f"reframe_{norm(args.ratio)}.mp4")
        os.makedirs(args.out_dir, exist_ok=True)
        reframe(args.input, out, args.ratio, args.start, args.duration, native=args.native)
        print("wrote", out)
    else:
        reframe_all(args.input, args.out_dir, start=args.start, duration=args.duration,
                    native=args.native)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
