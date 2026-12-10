"""Regressions for MR299 media correctness and preservation of source footage."""
import io
import json
import os
from pathlib import Path
import runpy
import sys
import subprocess
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import audio_events
import audio_signals
import batch_review
import cards
import clip_metadata
import codex_mcp_flatten_proxy as proxy
import filler_removal
import find_moments
import highlights
import keymoments
import motion
import reframe
import remove_spans
import save_package
import timecode


def completed(code=0, out="", err=""):
    return SimpleNamespace(returncode=code, stdout=out, stderr=err)


@pytest.mark.parametrize("fn", [audio_events.loudness_series, audio_signals.silence_segments,
                                     filler_removal.detect_silence, motion.motion_score, motion.motion_series])
def test_analysis_failure_is_not_empty_success(monkeypatch, fn):
    monkeypatch.setattr(audio_signals.shutil, "which", lambda _: "ffmpeg")
    monkeypatch.setattr(audio_signals.subprocess, "run", lambda *a, **k: completed(1, b"", "decode failed"))
    with pytest.raises(RuntimeError, match="(?i)ffmpeg|decode|silence"):
        fn("broken.mp4")


def test_trailing_silence_uses_known_duration(monkeypatch):
    monkeypatch.setattr(audio_signals, "_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(audio_signals.subprocess, "run", lambda *a, **k: completed(err="silence_start: 7.5"))
    assert audio_signals.active_windows("clip.mp4", duration_s=10) == [(0.0, 7.5)]


def test_active_windows_derives_omitted_duration(monkeypatch):
    monkeypatch.setattr(audio_signals, "media_duration", lambda _: 10)
    monkeypatch.setattr(audio_signals, "silence_segments", lambda *a, **k: [])
    assert audio_signals.active_windows("clip.mp4") == [(0.0, 10)]


def test_loud_bucket_inside_short_clip(monkeypatch):
    monkeypatch.setattr(audio_events, "loudness_series", lambda _: [(0.1, -10), (0.4, -8)])
    monkeypatch.setattr(audio_events, "silence_segments", lambda _: [])
    monkeypatch.setattr(audio_events, "media_duration", lambda _: 0.5)
    result = audio_events.loud_moments("short.mp4")
    assert 0 <= result[0]["t"] <= 0.5


def test_filler_padding_preserves_adjacent_words():
    words = [{"word": "hello", "start": 0, "end": 1},
             {"word": "um", "start": 1, "end": 1.2},
             {"word": "world", "start": 1.2, "end": 2}]
    assert filler_removal.find_fillers(words)[0] == [(1, 1.2)]


def test_phrase_padding_preserves_adjacent_words():
    words = [{"word": "hello", "start": 0, "end": 1},
             {"word": "you", "start": 1, "end": 1.2},
             {"word": "know", "start": 1.2, "end": 1.4},
             {"word": "world", "start": 1.4, "end": 2}]
    assert filler_removal.find_fillers(words, aggressive=True)[0] == [(1, 1.4)]


def test_removal_outside_clip_does_not_extend_complement():
    assert remove_spans.keep_segments(10, [(-5, -1), (12, 20)]) == [(0, 10)]


def test_removal_reports_clipped_union(monkeypatch, tmp_path):
    clip, out = tmp_path / "source.mp4", tmp_path / "edited.mp4"
    clip.write_bytes(b"source")
    monkeypatch.setattr(remove_spans, "_duration", lambda _: 10)
    monkeypatch.setattr(cards, "_probe", lambda _: (1920, 1080, 30, True))
    monkeypatch.setattr(remove_spans, "_cut", lambda *a: None)
    monkeypatch.setattr(remove_spans.subprocess, "run", lambda *a, **k: completed())
    monkeypatch.setattr(remove_spans.output_paths, "register", lambda *a, **k: None)
    result = remove_spans.remove(str(clip), [(-2, 2), (1, 4), (12, 20)], out=str(out))
    assert result["removed_s"] == 4
    assert result["n_spans"] == 1


def test_snap_preserves_final_shot_boundary():
    result = keymoments.select_top_moments([{"shot_id": 0, "start_s": 8, "end_s": 10}],
                                          [(8, 10)], n=1, clip_len_s=6, duration_s=10)
    assert (result[0]["start_s"], result[0]["end_s"]) == (8, 10)


def test_audio_moments_deduplicate_final_clamped_starts():
    result = keymoments.moments_from_active_windows([(15, 20), (18, 20)], n=2,
                  clip_len_s=10, duration_s=20, min_gap_s=1)
    assert len(result) == 1


def test_native_reframe_requires_source_dimensions(monkeypatch, tmp_path):
    monkeypatch.setattr(reframe, "probe_size", lambda _: (0, 0))
    monkeypatch.setattr(reframe, "_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(reframe.subprocess, "run", lambda *a, **k: pytest.fail("must fail before FFmpeg"))
    with pytest.raises(ValueError, match="(?i)size|dimension"):
        reframe.reframe("source.mp4", str(tmp_path / "out.mp4"), "9x16", native=True)


def test_poster_failure_does_not_return_stale_file(monkeypatch, tmp_path):
    poster = tmp_path / "poster.jpg"
    poster.write_bytes(b"old")
    monkeypatch.setattr(highlights.shutil, "which", lambda _: "ffmpeg")
    monkeypatch.setattr(highlights.subprocess, "run", lambda *a, **k: completed(1))
    assert highlights._poster("clip.mp4", str(poster)) is None


def test_missing_black_validation_flags_clip(monkeypatch, tmp_path):
    monkeypatch.setattr(find_moments, "find", lambda *a, **k: {"moments": [{"start_s": 0}]})
    def render(_input, out, *a, **k):
        Path(out).write_bytes(b"render")
    monkeypatch.setattr(reframe, "reframe", render)
    monkeypatch.setattr(batch_review.shutil, "which", lambda _: None)
    result = batch_review.review_clip("clip.mp4", str(tmp_path))
    assert result["status"] == "FLAGGED"
    assert any("valid" in flag for flag in result["flags"])


@pytest.mark.parametrize("mode", ["decode", "duration"])
def test_black_validation_failure_is_explicit(monkeypatch, mode):
    monkeypatch.setattr(batch_review.shutil, "which", lambda _: "ffmpeg")
    monkeypatch.setattr(batch_review.subprocess, "run", lambda *a, **k: completed(1 if mode == "decode" else 0))
    monkeypatch.setattr(batch_review, "_duration", lambda _: 0)
    with pytest.raises(RuntimeError):
        batch_review.black_fraction("clip.mp4")


def test_selection_failure_does_not_masquerade_as_scene_failure(monkeypatch):
    monkeypatch.setattr(audio_signals, "media_duration", lambda _: 10)
    monkeypatch.setattr(audio_signals, "active_windows", lambda *a, **k: [(0, 10)])
    monkeypatch.setitem(sys.modules, "scene_detect", SimpleNamespace(detect_scenes=lambda _: [
        {"shot_id": 0, "start_s": 0, "end_s": 10}]))
    def fail(*a, **k):
        raise ValueError("bad selection")
    monkeypatch.setattr(keymoments, "select_top_moments", fail)
    with pytest.raises(ValueError, match="bad selection"):
        find_moments.find("clip.mp4")


def test_find_cli_creates_data_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(audio_signals, "media_duration", lambda _: 10)
    monkeypatch.setattr(audio_signals, "active_windows", lambda *a, **k: [(0, 10)])
    monkeypatch.setitem(sys.modules, "scene_detect", SimpleNamespace(detect_scenes=lambda _: []))
    monkeypatch.setattr(sys, "argv", ["find_moments.py", "clip.mp4"])
    runpy.run_path(find_moments.__file__, run_name="__main__")
    moments = json.loads((tmp_path / "data/moments.json").read_text())
    assert [(m["start_s"], m["end_s"]) for m in moments] == [(0, 10)]


def test_cards_missing_clip_returns_error():
    assert "error" in cards.add_cards(None, title="Hello")


def test_keywords_keep_three_letter_content(monkeypatch, tmp_path):
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"frames": [{"desc": "A dog and cat by the GPU"}]}))
    monkeypatch.setattr(clip_metadata, "index_path", lambda _: str(index))
    keywords = clip_metadata.summarize_index("clip")["keywords"]
    assert "dog" in keywords and "cat" in keywords and "gpu" in keywords
    assert "the" not in keywords


@pytest.mark.parametrize("inclusive, expected", [(False, (25, 50)), (True, (25, 49))])
def test_exclusive_out_timecode_converts_backend_end(monkeypatch, inclusive, expected):
    monkeypatch.setattr(timecode, "END_FRAME_INCLUSIVE", inclusive)
    assert timecode.TimelineTimecode(25).range_frames("00:00:01:00", "00:00:02:00") == expected


def test_review_page_encodes_url_and_escapes_text(tmp_path):
    page = tmp_path / "review.html"
    batch_review._write_html({"reviewed": 1, "flagged": 1, "items": [
        {"status": "FLAGGED", "clip": "<clip>", "flags": ["<error>"],
         "output": 'shot #1&".mp4', "moments": ["<tc>"]}]}, str(page))
    markup = page.read_text(encoding="utf-8")
    assert 'src="shot%20%231%26%22.mp4"' in markup
    assert "&lt;clip&gt;" in markup and "&lt;error&gt;" in markup and "&lt;tc&gt;" in markup


def test_package_page_encodes_urls_and_escapes_text(tmp_path):
    save_package._write_index(str(tmp_path), {"package": "<package>", "count": 1,
        "total_size": "1 B", "created": "today", "missing": ["<missing>"],
        "items": [{"file": 'shot #1&".mp4', "size": "1 B"}]})
    markup = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert 'src="shot%20%231%26%22.mp4"' in markup
    assert "&lt;package&gt;" in markup and "&lt;missing&gt;" in markup
    assert 'shot #1&amp;&quot;.mp4' in markup


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_proxy_preserves_upstream_http_error(monkeypatch, method):
    handler = object.__new__(proxy.H)
    handler.path, handler.headers = "/v1/chat", {"Content-Length": "2"}
    handler.rfile, handler.wfile = io.BytesIO(b"{}"), io.BytesIO()
    responses, headers = [], {}
    handler.send_response = responses.append
    handler.send_header = headers.__setitem__
    handler.end_headers = lambda: None
    def rejected(*a, **k):
        raise HTTPError("http://upstream", 429, "Slow down", {"Content-Type": "application/json"}, io.BytesIO(b'{"error":"busy"}'))
    monkeypatch.setattr(proxy.urllib.request, "urlopen", rejected)
    getattr(handler, "do_" + method)()
    assert responses == [429]
    assert handler.wfile.getvalue() == b'{"error":"busy"}'
    assert headers["Content-Type"] == "application/json"


@pytest.mark.parametrize("alias", ["case", "relative", "hardlink", "extended"])
def test_reframe_rejects_source_output_alias_before_probe(monkeypatch, tmp_path, alias):
    source = tmp_path / "Source.mp4"
    source.write_bytes(b"protected source")
    if alias == "case":
        output = str(source).swapcase()
    elif alias == "relative":
        output = str(tmp_path / "sub" / ".." / "Source.mp4")
    elif alias == "extended":
        output = "\\\\?\\" + str(source)
    else:
        output = str(tmp_path / "link.mp4")
        os.link(source, output)
    monkeypatch.setattr(reframe, "probe_size", lambda _: pytest.fail("guard must run before probe"))
    with pytest.raises(ValueError, match="source"):
        reframe.reframe(str(source), output, "9x16")
    assert source.read_bytes() == b"protected source"


@pytest.mark.parametrize("tool", [cards.add_cards, remove_spans.remove])
def test_dict_tools_reject_source_output_before_probe(monkeypatch, tmp_path, tool):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"protected")
    monkeypatch.setattr(cards, "_probe", lambda _: pytest.fail("guard must run before probe"))
    monkeypatch.setattr(remove_spans, "_duration", lambda _: pytest.fail("guard must run before probe"))
    kwargs = {"title": "Hello"} if tool is cards.add_cards else {"spans": [(1, 2)]}
    result = tool(str(source), out=str(source).upper(), **kwargs)
    assert "source" in result["error"]
    assert source.read_bytes() == b"protected"


def test_package_preflights_all_sources_before_copy(tmp_path):
    root = tmp_path / "packages"
    destination = root / "demo"
    destination.mkdir(parents=True)
    first = tmp_path / "source.mp4"
    first.write_bytes(b"first")
    second = destination / "source.mp4"
    second.write_bytes(b"second protected")
    with pytest.raises(ValueError, match="source"):
        save_package.save_package([str(first), str(second)], name="demo", out_root=str(root))
    assert second.read_bytes() == b"second protected"


def test_package_manifest_must_not_overwrite_input(tmp_path):
    destination = tmp_path / "demo"
    destination.mkdir()
    source = destination / "manifest.json"
    source.write_bytes(b"protected")
    with pytest.raises(ValueError, match="source"):
        save_package.save_package([str(source)], name="demo", out_root=str(tmp_path))
    assert source.read_bytes() == b"protected"


def test_reframe_all_preflights_later_output_before_first_render(monkeypatch, tmp_path):
    source = tmp_path / "source.mp4"
    protected = tmp_path / "source_1x1.mp4"
    source.write_bytes(b"protected")
    os.link(source, protected)
    monkeypatch.setattr(reframe, "reframe", lambda *a, **k: pytest.fail("must preflight all outputs"))
    with pytest.raises(ValueError, match="source"):
        reframe.reframe_all(str(source), str(tmp_path), ratios=["9x16", "1x1"])


@pytest.mark.parametrize("artifact", ["highlights.json", "clip_moment1.jpg", "clip_moment1_9x16.mp4"])
def test_highlights_protects_manifest_and_posters(monkeypatch, tmp_path, artifact):
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"protected")
    os.link(source, tmp_path / artifact)
    monkeypatch.setattr(find_moments, "find", lambda *a, **k: {"method": "fake", "moments": [{"rank": 1, "start_s": 0}]})
    monkeypatch.setattr(reframe, "reframe", lambda *a, **k: pytest.fail("must preflight all outputs"))
    with pytest.raises(ValueError, match="source"):
        highlights.make_highlights(str(source), str(tmp_path))
    assert source.read_bytes() == b"protected"


def test_poster_rejects_source_alias_before_write(monkeypatch, tmp_path):
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"protected")
    monkeypatch.setattr(highlights.shutil, "which", lambda _: pytest.fail("must guard before FFmpeg"))
    with pytest.raises(ValueError, match="source"):
        highlights._poster(str(source), str(source).upper())
    assert source.read_bytes() == b"protected"


def test_batch_preflights_other_input_before_render(monkeypatch, tmp_path):
    source = tmp_path / "clip.mp4"
    second = tmp_path / "clip_9x16.mp4"
    source.write_bytes(b"first protected")
    second.write_bytes(b"second protected")
    monkeypatch.setattr(batch_review, "review_clip", lambda *a, **k: pytest.fail("must preflight all outputs"))
    with pytest.raises(ValueError, match="source"):
        batch_review.run(str(tmp_path), str(tmp_path))
    assert second.read_bytes() == b"second protected"


def test_find_cli_rejects_source_sidecar_alias(monkeypatch, tmp_path):
    (tmp_path / "data").mkdir()
    source = tmp_path / "data/moments.json"
    source.write_bytes(b"protected")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["find_moments.py", str(source)])
    monkeypatch.setattr(audio_signals, "media_duration", lambda _: pytest.fail("must guard before analysis"))
    with pytest.raises(ValueError, match="source"):
        runpy.run_path(find_moments.__file__, run_name="__main__")
    assert source.read_bytes() == b"protected"


def test_native_crop_cannot_fall_back_to_scale_for_tiny_source(monkeypatch):
    monkeypatch.setattr(reframe, "probe_size", lambda _: (1, 1))
    monkeypatch.setattr(reframe, "_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(reframe.subprocess, "run", lambda *a, **k: pytest.fail("invalid native size must fail"))
    with pytest.raises(ValueError, match="(?i)size|dimension"):
        reframe.reframe("input.mp4", "out.mp4", "9x16", native=True)


@pytest.mark.parametrize("fn", [motion.motion_score, motion.motion_series])
def test_motion_empty_decode_is_not_static(monkeypatch, fn):
    monkeypatch.setattr(motion.subprocess, "run", lambda *a, **k: completed(out=b""))
    with pytest.raises(RuntimeError, match="(?i)decode|frame"):
        fn("clip.mp4")


def test_loud_timestamps_require_known_duration(monkeypatch):
    monkeypatch.setattr(audio_events, "loudness_series", lambda _: [(0.1, -10)])
    monkeypatch.setattr(audio_events, "silence_segments", lambda _: [])
    monkeypatch.setattr(audio_events, "media_duration", lambda _: 0)
    with pytest.raises(RuntimeError, match="duration"):
        audio_events.loud_moments("clip.mp4")


@pytest.mark.parametrize("module", ["reframe", "save_package", "batch_review"])
def test_package_import_remains_available_in_fresh_interpreter(module):
    result = subprocess.run([sys.executable, "-c", f"import tools.{module}"],
                            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_missing_render_cannot_pass_validation(monkeypatch, tmp_path):
    monkeypatch.setattr(find_moments, "find", lambda *a, **k: {"moments": [{"start_s": 0}]})
    monkeypatch.setattr(reframe, "reframe", lambda *a, **k: None)
    result = batch_review.review_clip("clip.mp4", str(tmp_path))
    assert result["status"] == "FLAGGED"
    assert any("output" in flag for flag in result["flags"])
