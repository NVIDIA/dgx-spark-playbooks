"""MR299 preparation, transcript and settings regression cases (no live models/Resolve)."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import find_cache
import model_config
import prep
import scope
import segment_finder
import transcript_search as ts


@pytest.fixture
def batch(tmp_path, monkeypatch):
    for name in ('STATUS_PATH', 'STATUS_HTML_PATH', 'PAUSE_FLAG', 'STOP_FLAG'):
        monkeypatch.setattr(prep, name, str(tmp_path / name))
    monkeypatch.setattr(prep, '_unload_vision_model', lambda: None)
    import requests
    monkeypatch.setattr(requests, 'post', lambda *a, **kw: SimpleNamespace(json=lambda: {'response': 'ready'}))
    return tmp_path


def test_prep_failed_clip_is_failed_and_cli_exits_nonzero(batch, monkeypatch):
    def fail(*a, **kw):
        raise RuntimeError('caption failed')
    monkeypatch.setattr(prep, 'prep_clip', fail)
    monkeypatch.setattr(sys, 'argv', ['prep.py', 'clip.mp4'])
    assert prep.main() == 1
    status = json.loads(Path(prep.STATUS_PATH).read_text())
    assert status['state'] == 'failed'
    assert '0/1' in status['message']
    assert 'ready' not in status['message']


def test_vision_preflight_failure_has_failed_status(batch, monkeypatch):
    import requests
    monkeypatch.setattr(requests, 'post', lambda *a, **kw: SimpleNamespace(json=lambda: {'error': 'offline'}))
    prep.prep_paths(['clip.mp4'])
    status = json.loads(Path(prep.STATUS_PATH).read_text())
    assert status['state'] == 'failed'
    assert status['pct'] == 0


def test_prep_joins_heartbeat_before_terminal_publication(batch, monkeypatch):
    release = threading.Event()
    stopped = threading.Event()
    def heartbeat(st, stop):
        release.set()
        stop.wait()
        time.sleep(.04)
        stopped.set()
    monkeypatch.setattr(prep, '_heartbeat', heartbeat)
    def clip(*a, **kw):
        assert release.wait(1)
        return {'clip': 'clip', 'transcript': 'cached'}
    monkeypatch.setattr(prep, 'prep_clip', clip)
    original = prep.write_status
    def write(status):
        if status['state'] in ('done', 'failed', 'stopped'):
            assert stopped.is_set(), 'terminal status published before heartbeat stopped'
        original(status)
    monkeypatch.setattr(prep, 'write_status', write)
    prep.prep_paths(['clip.mp4'])


def test_status_replaces_complete_json_and_html(batch, monkeypatch):
    prep.write_status({'state': 'running', 'message': 'old'})
    original = os.replace
    seen = []
    def replace(src, dst):
        if str(dst) in (prep.STATUS_PATH, prep.STATUS_HTML_PATH):
            seen.append(str(dst))
            assert Path(dst).read_text(), 'existing snapshot was truncated'
        original(src, dst)
    monkeypatch.setattr(os, 'replace', replace)
    prep.write_status({'state': 'done', 'message': 'new'})
    assert set(seen) == {prep.STATUS_PATH, prep.STATUS_HTML_PATH}
    assert json.loads(Path(prep.STATUS_PATH).read_text())['message'] == 'new'


def test_status_counts_cached_transcripts_and_skipped_separately(batch, monkeypatch):
    counts = []
    monkeypatch.setattr(prep, '_donut_svg', lambda *args: counts.append(args) or '')
    prep.write_status({'state': 'done', 'total': 4, 'results': [
        {'transcript': 'cached'}, {'transcript': 'cached'},
        {'transcript': 'built (2 segs)'}, {'transcript': 'skipped'}]})
    assert counts == [(3, 1, 0)]


def test_same_size_subsecond_reprep_invalidates_find_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(find_cache, 'ROOT', str(tmp_path))
    path = tmp_path / 'data/index/clip.json'
    path.parent.mkdir(parents=True)
    path.write_text('{"v":1}')
    os.utime(path, ns=(1700000000100000000, 1700000000100000000))
    cache = {}
    find_cache.put(cache, 'robot', False, 'clip', [(1, 2)])
    path.write_text('{"v":2}')
    os.utime(path, ns=(1700000000200000000, 1700000000200000000))
    assert find_cache.get(cache, 'robot', False, 'clip') is None


def test_dotted_extensionless_name_resolves_prepared_index(tmp_path, monkeypatch):
    monkeypatch.setattr(scope, 'ROOT', str(tmp_path))
    path = tmp_path / 'data/index/LTX_2.3_t2v.json'
    path.parent.mkdir(parents=True)
    path.write_text('{}')
    result = scope.resolve_target(state={'selected': [{'name': 'LTX_2.3_t2v'}]}, need_prepped=True)
    assert result['ok'] is True
    assert result['stem'] == 'LTX_2.3_t2v'


@pytest.mark.parametrize('blocks,want', [
    ('[00:00:10:00 - 00:00:12:15] Robot.', [(10, 12.5)]),
    ('[00:00:10:00 - 00:00:09:00] Robot.\n[00:00:15:00 - 00:00:16:00] Cat.', [(10, 15), (15, 16)]),
    ('[00:00:10:00 - 00:00:09:00] Unbounded.', []),
    ('[00:00:10:00 - 00:00:09:00] Robot.\n[00:99:01:00 - 00:00:12:00] Invalid.\n'
     '[00:00:15:00 - 00:00:16:00] Cat.', [(10, 15), (15, 16)]),
])
def test_timestamp_exports_use_valid_seconds_bounds(tmp_path, blocks, want):
    path = tmp_path / 'clip.txt'
    path.write_text(blocks)
    segs = ts.parse_txt(path, 'clip')
    assert [(s['start_s'], s['end_s']) for s in segs] == want


@pytest.fixture
def transcripts(tmp_path, monkeypatch):
    monkeypatch.setattr(ts, 'ROOT', str(tmp_path))
    monkeypatch.setattr(ts, 'TDIR', str(tmp_path / 'data/transcripts'))
    (tmp_path / 'data/transcripts').mkdir(parents=True)
    (tmp_path / 'data/index').mkdir()
    (tmp_path / 'data/index/clip.json').write_text('{"frames":[{"t":2,"desc":"A robot"}]}')
    return tmp_path


def test_no_audio_whisper_uses_visual_fallback_without_empty_cache(transcripts, monkeypatch):
    import transcribe
    monkeypatch.setattr(transcribe, 'transcribe', lambda *a, **kw: ([], {'no_audio': True}))
    assert ts.get_transcript('clip', allow_whisper=True)['source'] == 'visual'
    assert not (transcripts / 'data/transcripts/clip.json').exists()


def test_legacy_empty_whisper_cache_does_not_hide_visual_fallback(transcripts):
    (transcripts / 'data/transcripts/clip.json').write_text('{"source":"whisper","segments":[]}')
    assert ts.get_transcript('clip')['source'] == 'visual'


def test_load_only_human_transcript_does_not_materialize_cache(transcripts):
    (transcripts / 'data/transcripts/clip.txt').write_text('[00:00:01:00 - 00:00:03:00] Robot.')
    before = sorted(p.relative_to(transcripts) for p in transcripts.rglob('*'))
    result = ts.get_transcript('clip', read_only=True)
    assert result['source'] == 'resolve_txt'
    assert sorted(p.relative_to(transcripts) for p in transcripts.rglob('*')) == before


def test_human_transcript_still_wins_over_whisper(transcripts):
    (transcripts / 'data/transcripts/clip.json').write_text('{"source":"whisper","segments":[{"text":"wrong"}]}')
    (transcripts / 'data/transcripts/clip.txt').write_text('[00:00:01:00 - 00:00:03:00] Human robot.')
    assert ts.get_transcript('clip')['segments'][0]['text'] == 'Human robot.'


def test_transcript_cache_hardlink_cannot_overwrite_external_file(transcripts):
    external = transcripts / 'protected.json'
    external.write_text('precious')
    link = transcripts / 'data/transcripts/clip.json'
    os.link(external, link)
    (transcripts / 'data/transcripts/clip.txt').write_text('[00:00:01:00 - 00:00:03:00] Human.')
    result = ts.get_transcript('clip')
    assert external.read_text() == 'precious'
    assert result.get('error') or result.get('source') == 'resolve_txt'


@pytest.mark.parametrize('clip', ['../clip.mp4', '..\\clip.MP4', 'C:clip.mp4', 'CLIP.mp4'])
def test_windows_alias_transcript_writes_stay_in_directory(transcripts, clip):
    if os.name != 'nt' and '\\' in clip:
        pytest.skip('Windows path alias')
    (transcripts / 'data/transcripts/clip.txt').write_text('[00:00:01:00 - 00:00:03:00] Human.')
    ts.get_transcript(clip)
    assert not (transcripts / 'clip.json').exists()
    assert (transcripts / 'data/transcripts/clip.json').exists()


def test_cache_writer_rejects_output_outside_requested_directory(tmp_path):
    directory = tmp_path / 'transcripts'
    directory.mkdir()
    protected = tmp_path / 'protected.json'
    protected.write_text('precious')
    with pytest.raises(ValueError, match='directory'):
        ts._write_cache(directory / '../protected.json', {'segments': []}, directory=directory)
    assert protected.read_text() == 'precious'


@pytest.mark.skipif(os.name != 'nt', reason='Windows junction alias')
def test_cache_writer_rejects_junction_parent_escape(tmp_path):
    directory, external = tmp_path / 'transcripts', tmp_path / 'external'
    directory.mkdir()
    external.mkdir()
    protected = external / 'clip.json'
    protected.write_text('precious')
    junction = directory / 'alias'
    command = "New-Item -ItemType Junction -Path '{}' -Target '{}' | Out-Null".format(
        str(junction).replace("'", "''"), str(external).replace("'", "''"))
    result = subprocess.run(['powershell', '-NoProfile', '-NonInteractive', '-Command', command],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    try:
        with pytest.raises(ValueError, match='directory'):
            ts._write_cache(junction / 'clip.json', {'segments': []}, directory=directory)
        assert protected.read_text() == 'precious'
    finally:
        os.rmdir(junction)


def test_cache_writer_accepts_case_and_dot_alias_inside_directory(tmp_path):
    directory = tmp_path / 'transcripts'
    directory.mkdir()
    (directory / 'sub').mkdir()
    ts._write_cache(directory / 'sub/../CLIP.json', {'segments': []}, directory=directory)
    assert json.loads((directory / 'CLIP.json').read_text()) == {'segments': []}


def test_resolve_ai_only_spans_end_at_source_duration(tmp_path, monkeypatch):
    monkeypatch.setattr(segment_finder, 'ROOT', str(tmp_path))
    path = tmp_path / 'data/resolve_ai/clip.json'
    path.parent.mkdir(parents=True)
    path.write_text('{"duration":10,"scenes":[{"start":8,"end":10,"tags":["robot"]}]}')
    monkeypatch.setattr(ts, 'search', lambda *a, **kw: {'moments': []})
    result = segment_finder.find_object_spans('robot', clip='clip')
    assert result['spans'] == [(2, 10)]


def test_span_rounding_does_not_extend_past_fractional_source_end(tmp_path, monkeypatch):
    monkeypatch.setattr(segment_finder, 'ROOT', str(tmp_path))
    path = tmp_path / 'data/resolve_ai/clip.json'
    path.parent.mkdir(parents=True)
    path.write_text('{"duration":10.556,"scenes":[{"start":8,"end":10.556,"tags":["robot"]}]}')
    monkeypatch.setattr(ts, 'search', lambda *a, **kw: {'moments': []})
    result = segment_finder.find_object_spans('robot', clip='clip')
    assert result['spans'] == [(2.28, 10.556)]


def test_unknown_source_duration_returns_actionable_error(tmp_path, monkeypatch):
    monkeypatch.setattr(segment_finder, 'ROOT', str(tmp_path))
    result = segment_finder.find_object_spans('robot', clip='unknown')
    assert result.get('error')
    assert 'duration' in result['error'].lower()
    assert result.get('spans') == []


def test_missing_duration_probe_uses_ai_metadata_instead_of_raising(tmp_path, monkeypatch):
    monkeypatch.setattr(segment_finder, 'ROOT', str(tmp_path))
    path = tmp_path / 'data/resolve_ai/clip.json'
    path.parent.mkdir(parents=True)
    path.write_text('{"video":"data/clip.mp4","duration":10,"scenes":[{"start":8,"end":10,"tags":["robot"]}]}')
    video = tmp_path / 'data/clip.mp4'
    video.touch()
    def missing_probe(*args):
        raise FileNotFoundError('ffprobe')
    monkeypatch.setattr(segment_finder.visual_index, '_duration', missing_probe)
    monkeypatch.setattr(ts, 'search', lambda *a, **kw: {'moments': []})
    result = segment_finder.find_object_spans('robot', clip=str(video))
    assert result['spans'] == [(2, 10)]


def test_settings_thread_updates_preserve_all_keys(tmp_path, monkeypatch):
    path = tmp_path / 'settings.json'
    monkeypatch.setattr(model_config, 'OVERRIDE', str(path))
    monkeypatch.setattr(model_config, '_cache', {'mtime': None, 'data': {}})
    barrier = threading.Barrier(12)
    errors = []
    def update(i):
        try:
            barrier.wait()
            model_config._set_scalar(f'key{i}', i)
        except Exception as exc:
            errors.append(exc)
    threads = [threading.Thread(target=update, args=(i,)) for i in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
    assert json.loads(path.read_text()) == {f'key{i}': i for i in range(12)}


def test_settings_process_updates_preserve_scalar_and_model_keys(tmp_path):
    path = tmp_path / 'settings.json'
    script = '''import sys,time
sys.path.insert(0, sys.argv[1])
import model_config as m
m.OVERRIDE = sys.argv[2]
while time.time() < float(sys.argv[4]): time.sleep(.002)
if sys.argv[3] == 'model': m.set_models(vision='test-vision')
else: m._set_scalar(sys.argv[3], sys.argv[3])
'''
    start = str(time.time() + 1)
    keys = ['model'] + [f'key{i}' for i in range(7)]
    jobs = [subprocess.Popen([sys.executable, '-c', script, str(ROOT / 'tools'), str(path), k, start],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for k in keys]
    for job in jobs:
        out, err = job.communicate(timeout=20)
        assert job.returncode == 0, out + err
    assert json.loads(path.read_text()) == {'vision': 'test-vision', **{k: k for k in keys[1:]}}
