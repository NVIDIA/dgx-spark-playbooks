"""
Unit tests for tools/timecode.py — the piece most likely to mis-cut clips.
Run: python -m pytest tests/test_timecode.py -v   (after `pip install pytest`)
These are pure logic and run TODAY, before any hardware/Resolve dependency.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import timecode as tc


# ---- Non-drop-frame (25 / 24 fps) ----
def test_ndf_25_roundtrip():
    assert tc.parse_timecode("00:00:10:00", 25) == 250
    assert tc.frames_to_timecode(250, 25) == "00:00:10:00"

def test_ndf_24_frame():
    assert tc.parse_timecode("00:00:01:12", 24) == 36
    assert tc.frames_to_timecode(36, 24) == "00:00:01:12"

def test_seconds_to_frames():
    assert tc.seconds_to_frames(10.0, 25) == 250
    assert tc.seconds_to_frames(1.0, 23.976) == 24  # rounds to nominal


# ---- Drop-frame (29.97) — the classic off-by-two trap ----
def test_df_detected():
    assert tc.is_drop_frame(29.97)
    assert tc.is_drop_frame(59.94)
    assert not tc.is_drop_frame(30)

def test_df_first_drop_at_one_minute():
    # 00:00:59;29 is frame 1799; the next frame skips ;00 and ;01 -> 00:01:00;02 = 1800
    assert tc.parse_timecode("00:00:59;29", 29.97) == 1799
    assert tc.parse_timecode("00:01:00;02", 29.97) == 1800
    assert tc.frames_to_timecode(1799, 29.97) == "00:00:59;29"
    assert tc.frames_to_timecode(1800, 29.97) == "00:01:00;02"

def test_df_no_drop_on_tenth_minute():
    # every 10th minute is NOT dropped
    assert tc.parse_timecode("00:10:00;00", 29.97) == 17982
    assert tc.frames_to_timecode(17982, 29.97) == "00:10:00;00"

def test_df_roundtrip_many():
    for frame in (0, 100, 1799, 1800, 17982, 108000, 250000):
        tcs = tc.frames_to_timecode(frame, 29.97)
        assert tc.parse_timecode(tcs, 29.97) == frame, (frame, tcs)


# ---- The fps-bound helper ----
def test_timeline_helper():
    t = tc.TimelineTimecode(25)
    assert t.to_frames("00:00:04:00") == 100
    assert t.to_tc(100) == "00:00:04:00"
    start, end = t.range_frames("00:00:01:00", "00:00:02:00")
    assert (start, end) == (25, 50)
