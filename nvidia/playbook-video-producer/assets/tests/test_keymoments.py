"""Tests for keymoments.py — the ranking + 10s-window + buffer logic (no Resolve/models)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import keymoments as km


def test_window_centered():
    assert km.window_around(50, 10, 100) == (45.0, 55.0)

def test_window_clamps_start():
    assert km.window_around(2, 10, 100) == (0.0, 10.0)

def test_window_clamps_end():
    assert km.window_around(98, 10, 100) == (90.0, 100.0)

def test_buffer_around():
    assert km.buffer_around(20, 25, 10, 100) == (10.0, 35.0)
    assert km.buffer_around(3, 5, 10, 100) == (0.0, 15.0)   # clamps at 0

def test_snap_to_shots():
    shots = [{"start_s": 0, "end_s": 5}, {"start_s": 5, "end_s": 10}]
    assert km.snap_to_shots(4.4, shots) == 5
    assert km.snap_to_shots(1.0, shots) == 0

def test_select_top_moments_count_and_length():
    shots = [{"shot_id": i, "start_s": i * 5.0, "end_s": (i + 1) * 5.0} for i in range(12)]
    active = [(12, 18), (31, 39), (52, 55)]   # activity in shots ~2-3, ~6-7, ~10
    m = km.select_top_moments(shots, active, n=3, clip_len_s=10.0, duration_s=60.0, fps=25)
    assert len(m) == 3
    for w in m:
        assert round(w["end_s"] - w["start_s"], 3) == 10.0     # each clip is 10s
        assert ":" in w["start_tc"]                            # timecode stamped
        assert w["start_frame"] == int(round(w["start_s"] * 25))

def test_top_moment_tracks_activity():
    # the busiest shot (most active overlap) should rank #1
    shots = [{"shot_id": i, "start_s": i * 5.0, "end_s": (i + 1) * 5.0} for i in range(12)]
    active = [(31, 39)]  # shot 6-7 fully active
    m = km.select_top_moments(shots, active, n=1, clip_len_s=10.0, duration_s=60.0, fps=25)
    assert 30 <= m[0]["start_s"] <= 40

def test_moment_from_query_keyword():
    transcript = [
        {"start_s": 0, "end_s": 4, "text": "welcome everyone to the show"},
        {"start_s": 4, "end_s": 9, "text": "today we discuss unicorns and ice cream cones"},
        {"start_s": 9, "end_s": 13, "text": "and now the weather"},
    ]
    r = km.moment_from_query("unicorns and ice cream", transcript,
                             buffer_s=10, duration_s=13, fps=25)
    assert r is not None
    assert r["matched_text"].startswith("today we discuss unicorns")
    # 10s buffer around 4-9, clamped to [0,13]
    assert r["start_s"] == 0.0 and r["end_s"] == 13.0

def test_moment_from_query_no_match():
    transcript = [{"start_s": 0, "end_s": 4, "text": "nothing relevant here"}]
    assert km.moment_from_query("unicorns", transcript, duration_s=4) is None
