"""
scene_detect.py - shot-boundary detection (stage 2 of the key-moments pipeline).

Cheap, fast, deterministic. Finds hard cuts so every auto-generated snippet snaps to a
real shot boundary instead of chopping mid-action. Feeds candidate windows to the
fusion/re-rank stages in keymoments.py.

ARM64 note (learned on the Spark): opencv-python has NO win-arm64 wheel, and PySceneDetect
0.6.x hard-imports cv2 at load - so it cannot run on Windows-on-Arm. The primary backend
here is therefore FFmpeg's native `select=scene` filter: zero extra dependencies, native
ARM64, and the same ffmpeg we already use for audio + reframe. PySceneDetect is used
automatically IFF OpenCV happens to be importable (i.e. on x64/other platforms).
"""
from __future__ import annotations
import os
import re
import sys
import json
import shutil
import subprocess

sys.path.insert(0, os.path.dirname(__file__))


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not on PATH")
    return exe


def _probe_fps(video_path: str) -> float:
    exe = shutil.which("ffprobe")
    if not exe:
        return 29.97
    out = subprocess.run(
        [exe, "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=r_frame_rate", "-of", "default=nw=1:nk=1", video_path],
        capture_output=True, text=True).stdout.strip()
    try:
        num, den = out.split("/")
        return round(float(num) / float(den), 3)
    except Exception:
        return 29.97


def _duration(video_path: str) -> float:
    import audio_signals
    return audio_signals.media_duration(video_path)


def _scenes_ffmpeg(video_path: str, threshold: float = 0.30) -> list[dict]:
    """Native-ARM shot detection via ffmpeg's scene score. threshold in [0,1]."""
    cmd = [_ffmpeg(), "-nostdin", "-hide_banner", "-i", video_path,
           "-filter:v", f"select='gt(scene,{threshold})',showinfo",
           "-an", "-f", "null", "-"]
    log = subprocess.run(cmd, capture_output=True, text=True).stderr
    cuts = sorted(float(t) for t in re.findall(r"pts_time:([\d.]+)", log))
    fps = _probe_fps(video_path)
    dur = _duration(video_path) or (cuts[-1] if cuts else 0.0)
    bounds = sorted({0.0, *[c for c in cuts if 0.0 < c < dur], round(dur, 3)})
    shots = []
    for i in range(len(bounds) - 1):
        s, e = round(bounds[i], 3), round(bounds[i + 1], 3)
        shots.append({"shot_id": i, "start_s": s, "end_s": e,
                      "start_frame": int(round(s * fps)), "end_frame": int(round(e * fps))})
    return shots


def _scenes_scenedetect(video_path: str, threshold: float = 27.0,
                        frame_skip: int = 0) -> list[dict]:
    """PySceneDetect path (only reachable when OpenCV is importable)."""
    from scenedetect import open_video, SceneManager
    from scenedetect.detectors import ContentDetector
    video = open_video(video_path)
    sm = SceneManager()
    sm.add_detector(ContentDetector(threshold=threshold))
    sm.detect_scenes(video, frame_skip=frame_skip)
    return [{"shot_id": i, "start_s": round(s.get_seconds(), 3),
             "end_s": round(e.get_seconds(), 3),
             "start_frame": s.get_frames(), "end_frame": e.get_frames()}
            for i, (s, e) in enumerate(sm.get_scene_list())]


def _has_cv2() -> bool:
    try:
        import cv2  # noqa: F401
        return True
    except Exception:
        return False


def detect_scenes(video_path: str, threshold: float = 27.0,
                  frame_skip: int = 0) -> list[dict]:
    """Return shots: {shot_id, start_s, end_s, start_frame, end_frame}.
    Uses PySceneDetect if OpenCV is available, else the ffmpeg scene backend (ARM64)."""
    if _has_cv2():
        return _scenes_scenedetect(video_path, threshold, frame_skip)
    return _scenes_ffmpeg(video_path)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python scene_detect.py <video> [scene_threshold_0to1]")
        raise SystemExit(2)
    backend = "opencv" if _has_cv2() else "ffmpeg"
    if backend == "ffmpeg":
        thr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.30
        shots = _scenes_ffmpeg(sys.argv[1], thr)
    else:
        shots = detect_scenes(sys.argv[1])
    print(f"[scene_detect] {len(shots)} shots detected (backend: {backend})")
    print(json.dumps(shots[:20], indent=2))
