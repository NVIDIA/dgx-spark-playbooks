"""Regression coverage for prep recovery and cached visual search."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'surfaces'))
import model_config
import prep
import segment_finder
import visual_index


@pytest.fixture
def prep_batch(tmp_path, monkeypatch):
    for name in ('STATUS_PATH', 'STATUS_HTML_PATH', 'PAUSE_FLAG', 'STOP_FLAG'):
        monkeypatch.setattr(prep, name, str(tmp_path / name))
    run, launch = Mock(), Mock()
    monkeypatch.setattr(subprocess, 'run', run)
    monkeypatch.setattr(subprocess, 'Popen', launch)
    unload = Mock()
    monkeypatch.setattr(prep, '_unload_vision_model', unload)
    return run, launch, unload


@pytest.mark.parametrize('concurrency', [1, 4])
@pytest.mark.parametrize('clip_fails', [False, True])
def test_prep_keeps_shared_server_running(prep_batch, monkeypatch, concurrency, clip_fails):
    run, launch, unload = prep_batch
    monkeypatch.setattr(model_config, 'prep_concurrency', lambda: concurrency)
    monkeypatch.setattr(visual_index, 'OLLAMA', 'http://localhost:12345')
    request = Mock(return_value=SimpleNamespace(json=lambda: {'response': 'ready'}))
    monkeypatch.setattr(visual_index.requests, 'post', request)
    clip = Mock(side_effect=RuntimeError('caption failed')) if clip_fails else Mock(
        return_value={'clip': 'clip', 'visual': 'built'})
    monkeypatch.setattr(prep, 'prep_clip', clip)
    results = prep.prep_paths(['clip.mp4'], transcripts=False)
    clip.assert_called_once()
    assert bool(results[0].get('error')) == clip_fails
    assert request.call_args.args[0] == 'http://localhost:12345/api/generate'
    assert request.call_args.kwargs['json']['options']['num_ctx'] == 8192
    run.assert_not_called()
    launch.assert_not_called()
    unload.assert_called_once()


@pytest.mark.parametrize('failure', [{'error': 'out of memory'}, {}, ConnectionError('offline')])
def test_unhealthy_vision_aborts_without_restarting_server(prep_batch, monkeypatch, failure):
    run, launch, unload = prep_batch
    request = Mock(side_effect=failure) if isinstance(failure, Exception) else Mock(
        return_value=SimpleNamespace(json=lambda: failure))
    monkeypatch.setattr(visual_index.requests, 'post', request)
    clip = Mock()
    monkeypatch.setattr(prep, 'prep_clip', clip)
    results = prep.prep_paths(['clip.mp4'])
    assert results[0]['error']
    clip.assert_not_called()
    run.assert_not_called()
    launch.assert_not_called()
    unload.assert_not_called()


@pytest.mark.parametrize('vision', ['vision', 'chat'])
def test_cleanup_never_evicts_chat_model(monkeypatch, vision):
    monkeypatch.setattr(model_config, 'orchestrator', lambda: 'chat')
    monkeypatch.setattr(model_config, 'vision', lambda: vision)
    request = Mock()
    monkeypatch.setattr(visual_index.requests, 'post', request)
    prep._unload_vision_model()
    if vision == 'chat':
        request.assert_not_called()
    else:
        request.assert_called_once()
        assert request.call_args.kwargs['json'] == {'model': 'vision', 'keep_alive': 0}


@pytest.fixture
def indexed_video(tmp_path, monkeypatch):
    (tmp_path / 'data/index').mkdir(parents=True)
    video = tmp_path / 'data/clip.mp4'
    video.touch()
    (tmp_path / 'data/index/clip_audio.json').write_text('{"moments": []}')
    monkeypatch.setattr(prep, 'ROOT', str(tmp_path))
    monkeypatch.setattr(visual_index, 'ROOT', str(tmp_path))
    monkeypatch.setattr(segment_finder, 'ROOT', str(tmp_path))
    monkeypatch.setattr(visual_index, '_duration', lambda video: 40)
    monkeypatch.setattr(segment_finder, '_duration', lambda stem: 40)
    monkeypatch.setattr(model_config, 'prep_concurrency', lambda: 4)
    monkeypatch.setattr(visual_index, 'save_embeddings', lambda *args: None)
    monkeypatch.setattr(visual_index, '_frame_b64', lambda video, t: (str(t), str(tmp_path / 'unused.jpg')))
    return video


def test_prep_retries_only_failed_captions_then_uses_cache(indexed_video, monkeypatch):
    def reply(*args, **kwargs):
        assert kwargs['json']['options']['num_ctx'] == 8192
        timestamp = float(kwargs['json']['messages'][0]['images'][0])
        payload = {'message': {'content': 'A robot on screen'}} if timestamp < 10 else {'error': 'model unavailable'}
        return SimpleNamespace(json=lambda: payload)
    monkeypatch.setattr(visual_index.requests, 'post', reply)
    with pytest.raises(RuntimeError, match='1/4 frames captioned'):
        prep.prep_clip(str(indexed_video), frames=4, transcripts=False, verbose=False)
    index_path = Path(visual_index.index_path(str(indexed_video)))
    index = json.loads(index_path.read_text())
    assert index['complete'] is False
    assert len(index['frames']) == 1
    assert not visual_index.is_complete(index_path)
    captions = Mock(return_value='A robot on screen')
    monkeypatch.setattr(visual_index, '_describe', captions)
    result = prep.prep_clip(str(indexed_video), frames=4, transcripts=False, verbose=False)
    assert result['visual'] == 'built'
    assert {float(call.args[0]) for call in captions.call_args_list} == {15, 25, 35}
    assert visual_index.is_complete(index_path, 4)
    captions.reset_mock()
    before = index_path.read_bytes()
    assert prep.prep_clip(str(indexed_video), frames=4, transcripts=False, verbose=False)['visual'] == 'cached'
    captions.assert_not_called()
    assert index_path.read_bytes() == before


def test_complete_caption_failure_does_not_create_searchable_index(indexed_video, monkeypatch):
    monkeypatch.setattr(visual_index, '_describe', lambda *args: visual_index._DESCRIBE_ERROR_PREFIX + 'not found')
    with pytest.raises(RuntimeError, match='0/4 frames captioned'):
        prep.prep_clip(str(indexed_video), frames=4, transcripts=False, verbose=False)
    assert not Path(visual_index.index_path(str(indexed_video))).exists()


def test_legacy_partial_index_keeps_good_captions_and_retries_blanks(indexed_video, monkeypatch):
    path = Path(visual_index.index_path(str(indexed_video)))
    path.write_text(json.dumps({'duration': 40, 'frames': [
        {'t': 5, 'tc': '00:05', 'desc': 'A real robot'},
        {'t': 15, 'tc': '00:15', 'desc': ''}]}))
    captions = Mock(return_value='A recovered caption')
    monkeypatch.setattr(visual_index, '_describe', captions)
    assert not visual_index.is_complete(path, 4)
    prep.prep_clip(str(indexed_video), frames=4, transcripts=False, verbose=False)
    index = json.loads(path.read_text())
    assert index['frames'][0]['desc'] == 'A real robot'
    assert {float(call.args[0]) for call in captions.call_args_list} == {15, 25, 35}


def test_agent_does_not_skip_partial_index_when_restarting_prep(indexed_video, monkeypatch):
    import agent_core
    import scope
    root = indexed_video.parents[1]
    path = Path(visual_index.index_path(str(indexed_video)))
    path.write_text(json.dumps({'duration': 40, 'target_times': [5, 15, 25, 35], 'complete': False,
                               'frames': [{'t': 5, 'desc': 'robot'}]}))
    monkeypatch.setattr(agent_core, 'ROOT', str(root))
    monkeypatch.setattr(agent_core, 'LAST_BACKGROUND', {})
    monkeypatch.setattr(scope, 'resolve_state', lambda: {'selected': [{'path': str(indexed_video)}]})
    monkeypatch.setattr(scope, 'is_prepped', lambda stem: True)
    launch = Mock()
    monkeypatch.setattr(agent_core.subprocess, 'Popen', launch)
    assert 'in the background' in agent_core._prep_media(transcripts=False)
    assert json.loads((root / 'data/index/prep_job_paths.json').read_text()) == [str(indexed_video)]
    launch.assert_called_once()


@pytest.mark.parametrize('query,description', [
    ('golden gate bridge', 'A view of the Golden Gate Bridge'),
    ('NVIDIA Spark laptop', 'NVIDIA RTX Spark computer hardware')])
def test_refine_reuses_cached_subject_matches_without_new_vision_calls(indexed_video, monkeypatch, query, description):
    path = Path(visual_index.index_path(str(indexed_video)))
    path.write_text(json.dumps({'duration': 40, 'frames': [{'t': 10, 'tc': '00:10', 'desc': description}]}))
    monkeypatch.setattr(segment_finder, '_semantic', lambda *args: [0.8])
    verify = Mock(return_value=False)
    monkeypatch.setattr(segment_finder, '_sees', verify)
    spans, stats = segment_finder.refine_spans(query, [(5, 15)], clip=str(indexed_video), model='demo')
    assert spans == [(8.0, 12.0)]
    verify.assert_not_called()
    assert stats['sampled'] == 0


def test_uncached_subject_gets_tolerant_vision_check(indexed_video, monkeypatch):
    reply = Mock(return_value=SimpleNamespace(json=lambda: {'message': {'content': 'yes'}}))
    monkeypatch.setattr(visual_index.requests, 'post', reply)
    spans, _ = segment_finder.refine_spans('Spark laptop', [(5, 15)], clip=str(indexed_video), model='demo')
    assert spans
    assert reply.called
    assert 'same subject/product/device' in reply.call_args.kwargs['json']['messages'][0]['content']


def test_cache_entries_from_older_logic_are_not_served_and_current_ones_round_trip(monkeypatch):
    """Cached results carry the logic version in their key. v2 was valid until the precision change (a hit that
    matches on meaning alone must pass the vision check, 2026-10-02): v2 results include look-alikes, so they must
    not be served. v3 came from an older, stricter build and stays ignored. Current-version results round-trip."""
    import find_cache
    monkeypatch.setattr(find_cache, 'clip_sig', lambda stem: 'unchanged')
    for old in ('2', '3'):
        stale = {f'golden gate bridge|{old}|r': {'clips': {'clip': {'sig': 'unchanged', 'ok': True, 'spans': [[8, 12]]}}}}
        assert find_cache.get(stale, 'golden gate bridge', True, 'clip') is None
    cache = {}
    find_cache.put(cache, 'golden gate bridge', True, 'clip', [(8, 12)])
    assert find_cache.get(cache, 'golden gate bridge', True, 'clip') == [(8, 12)]
    find_cache.put(cache, 'golden gate bridge', True, 'clip', [])
    assert find_cache.get(cache, 'golden gate bridge', True, 'clip') == []
