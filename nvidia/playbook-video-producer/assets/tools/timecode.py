"""
timecode.py — THE single source of truth for seconds <-> frames <-> timecode.

Why this exists:
the LLM must NEVER guess frame math. DaVinci Resolve ships no timecode<->frame
helper, and getting drop-frame / variable-fps wrong = mis-cut subclips. Every
trim/snippet path routes through here.

Open calibration item: whether Resolve's
AppendToTimeline endFrame is inclusive or exclusive must be calibrated against
the SHIPPING build via tests, then encoded in `END_FRAME_INCLUSIVE` below.
"""
from __future__ import annotations
from dataclasses import dataclass

# Set by the endFrame calibration test (tests/test_endframe_calibration.py) once
# hardware is available. Default assumes exclusive; DO NOT trust until calibrated.
END_FRAME_INCLUSIVE = False


def is_drop_frame(fps: float) -> bool:
    """True for the NTSC fractional rates that use drop-frame timecode."""
    return abs(fps - 29.97) < 0.01 or abs(fps - 59.94) < 0.01


def _nominal(fps: float) -> int:
    """Nominal integer rate: 29.97 -> 30, 59.94 -> 60, 23.976 -> 24."""
    return round(fps)


def seconds_to_frames(seconds: float, fps: float) -> int:
    """Wall-clock seconds -> frame count. Round-to-nearest."""
    return round(seconds * fps)


def frames_to_seconds(frames: int, fps: float) -> float:
    return frames / fps


def parse_timecode(tc: str, fps: float, drop_frame: bool | None = None) -> int:
    """'HH:MM:SS:FF' (or ';FF' for drop-frame) -> absolute frame number."""
    if drop_frame is None:
        drop_frame = is_drop_frame(fps)
    sep = ";" if ";" in tc else ":"
    parts = tc.replace(";", ":").split(":")
    if len(parts) != 4:
        raise ValueError(f"Bad timecode {tc!r}; expected HH:MM:SS:FF")
    h, m, s, f = (int(p) for p in parts)
    fr = _nominal(fps)
    if drop_frame:
        drop = round(fps * 0.066666)  # 2 @29.97, 4 @59.94
        total_minutes = 60 * h + m
        return (
            (fr * 60 * 60 * h) + (fr * 60 * m) + (fr * s) + f
            - drop * (total_minutes - total_minutes // 10)
        )
    return ((h * 3600 + m * 60 + s) * fr) + f


def frames_to_timecode(frame: int, fps: float, drop_frame: bool | None = None) -> str:
    """Absolute frame number -> 'HH:MM:SS:FF' (';FF' if drop-frame)."""
    if drop_frame is None:
        drop_frame = is_drop_frame(fps)
    fr = _nominal(fps)
    if drop_frame:
        drop = round(fps * 0.066666)
        frames_per_min = fr * 60 - drop
        frames_per_10min = fr * 60 * 10 - drop * 9
        d, mrem = divmod(frame, frames_per_10min)
        if mrem > drop:
            frame += drop * 9 * d + drop * ((mrem - drop) // frames_per_min)
        else:
            frame += drop * 9 * d
        sep = ";"
    else:
        sep = ":"
    f = frame % fr
    s = (frame // fr) % 60
    m = (frame // (fr * 60)) % 60
    h = frame // (fr * 60 * 60)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{f:02d}"


@dataclass
class TimelineTimecode:
    """Bind fps once so callers can't accidentally mix rates."""
    fps: float

    @property
    def drop_frame(self) -> bool:
        return is_drop_frame(self.fps)

    def to_frames(self, tc: str) -> int:
        return parse_timecode(tc, self.fps, self.drop_frame)

    def to_tc(self, frame: int) -> str:
        return frames_to_timecode(frame, self.fps, self.drop_frame)

    def range_frames(self, in_tc: str, out_tc: str) -> tuple[int, int]:
        """Convert an exclusive-out input interval to the configured backend convention.

        END_FRAME_INCLUSIVE remains uncalibrated by default; this only converts
        the last included frame when a backend is explicitly configured inclusive.
        """
        start = self.to_frames(in_tc)
        end = self.to_frames(out_tc)
        return start, (end - 1 if END_FRAME_INCLUSIVE else end)
