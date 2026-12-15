"""Video-only samples remain preparable when audio decode errors are explicit."""
from pathlib import Path
import sys
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import prep
import audio_events
import transcribe
import visual_index


def test_video_only_prep_skips_audio_analysis_and_transcript(monkeypatch, tmp_path):
    monkeypatch.setattr(prep, 'ROOT', str(tmp_path))
    monkeypatch.setattr(visual_index, 'is_complete', lambda *args: True)
    monkeypatch.setattr(transcribe, 'has_audio_stream', lambda path: False)
    analyze = Mock(side_effect=RuntimeError('FFmpeg has no audio output stream'))
    monkeypatch.setattr(audio_events, 'loud_moments', analyze)
    result = prep.prep_clip(str(tmp_path / 'video-only.mp4'), frames=4, verbose=False)
    assert result['visual'] == 'cached'
    assert result['audio'] == 'skipped (no audio track)'
    assert result['transcript'] == 'skipped (no audio track)'
    assert not list((tmp_path / 'data/transcripts').glob('*.json'))
    analyze.assert_not_called()


def test_audio_decode_failure_remains_failure_after_stream_probe(monkeypatch, tmp_path):
    monkeypatch.setattr(prep, 'ROOT', str(tmp_path))
    monkeypatch.setattr(visual_index, 'is_complete', lambda *args: True)
    monkeypatch.setattr(transcribe, 'has_audio_stream', lambda path: True)
    monkeypatch.setattr(audio_events, 'loud_moments', Mock(side_effect=RuntimeError('audio decode failed')))
    with pytest.raises(RuntimeError, match='audio decode failed'):
        prep.prep_clip(str(tmp_path / 'broken.mp4'), frames=4, verbose=False)


def test_video_only_prep_preserves_existing_human_transcript_status(monkeypatch, tmp_path):
    monkeypatch.setattr(prep, 'ROOT', str(tmp_path))
    monkeypatch.setattr(visual_index, 'is_complete', lambda *args: True)
    monkeypatch.setattr(transcribe, 'has_audio_stream', lambda path: False)
    transcript = tmp_path / 'data/transcripts/video-only.json'
    transcript.parent.mkdir(parents=True)
    text = '{"source":"resolve_srt","segments":[{"start_s":0,"end_s":1,"text":"human description"}]}'
    transcript.write_text(text)
    result = prep.prep_clip(str(tmp_path / 'video-only.mp4'), frames=4, verbose=False)
    assert result['transcript'] == 'cached'
    assert transcript.read_text() == text


def test_prepared_video_only_bin_does_not_start_another_job(monkeypatch, tmp_path):
    sys.path.insert(0, str(ROOT / 'surfaces'))
    import agent_core
    import scope
    monkeypatch.setattr(agent_core, 'ROOT', str(tmp_path))
    monkeypatch.setattr(scope, 'resolve_state', lambda: {'bin': {'name': 'Demo Footage', 'clips': [
        {'name': 'video-only.mp4', 'path': str(tmp_path / 'video-only.mp4')}]}})
    monkeypatch.setattr(scope, 'is_prepped', lambda stem: True)
    index = tmp_path / 'index.json'
    index.write_text('{}')
    monkeypatch.setattr(visual_index, 'index_path', lambda path: str(index))
    monkeypatch.setattr(visual_index, 'is_complete', lambda *args: True)
    monkeypatch.setattr(transcribe, 'has_audio_stream', lambda path: False)
    start = Mock(side_effect=AssertionError('must not start a duplicate job'))
    monkeypatch.setattr(agent_core.subprocess, 'Popen', start)
    assert 'Nothing to prep' in agent_core._prep_media(source='resolve_bin')
    start.assert_not_called()
