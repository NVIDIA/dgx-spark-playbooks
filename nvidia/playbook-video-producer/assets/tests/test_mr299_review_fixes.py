"""Regressions for whole-branch review findings through their public callers."""
from contextlib import nullcontext
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
for directory in ('tools', 'resolve_bridge', 'surfaces'):
    sys.path.insert(0, str(ROOT / directory))


@pytest.fixture
def search_bin(monkeypatch, tmp_path):
    import agent_core
    import find_cache
    import progress
    import scope
    import segment_finder
    monkeypatch.setattr(agent_core, 'ROOT', str(tmp_path))
    monkeypatch.setattr(find_cache, 'ROOT', str(tmp_path))
    monkeypatch.setattr(find_cache, 'CACHE_PATH', str(tmp_path / 'data/index/find_cache.json'))
    monkeypatch.setattr(progress, 'job', lambda *a, **k: nullcontext(SimpleNamespace(
        check=lambda: None, update=lambda **kw: None, stopped=lambda *a: None)))
    monkeypatch.setattr(scope, 'resolve_state', lambda: {'bin': {'clips': [
        {'name': 'clip.mp4', 'path': str(tmp_path / 'clip.mp4')}]}})
    monkeypatch.setattr(scope, 'is_prepped', lambda stem: True)
    monkeypatch.setattr(agent_core, '_clip_has_transcript', lambda stem: False)
    monkeypatch.setattr(segment_finder, 'triage_candidates', lambda *a: (None, {}, None))
    return agent_core, find_cache, segment_finder


def test_fractional_bounds_survive_fresh_and_cached_timeline_placement(search_bin, monkeypatch):
    core, cache, finder = search_bin
    import find_across_resolve
    coarse = Mock(return_value={'spans': [(1, 10.556)]})
    monkeypatch.setattr(finder, 'find_object_spans', coarse)
    monkeypatch.setattr(finder, 'refine_spans', lambda *a, **kw: ([(1, 10.556)], {}))
    plans = []
    monkeypatch.setattr(find_across_resolve, 'run_op', lambda plan: plans.append(plan) or
                        {'clips': 1, 'timeline': 'Bridge'})
    core._find_all_across_bin('bridge')
    core._find_all_across_bin('bridge')
    assert coarse.call_count == 1
    assert len(plans) == 2
    for plan in plans:
        assert plan['entries'][0]['spans'][0] == [1, 10.556]


@pytest.mark.parametrize('stats', [{'unresolved_video': True}, {'error': 'cannot establish bounds'},
                                 {'vision_errors': 1, 'vision_error': 'offline'}])
def test_warmer_does_not_cache_failed_refinement(monkeypatch, stats, capsys):
    import warm_find_cache as warmer
    monkeypatch.setattr(warmer, '_stems', lambda pattern: ['clip'])
    monkeypatch.setattr(warmer.find_cache, 'load', lambda: {})
    monkeypatch.setattr(warmer.find_cache, 'get', lambda *a: None)
    monkeypatch.setattr(warmer.find_cache, 'save', lambda *a: None)
    store = Mock()
    monkeypatch.setattr(warmer.find_cache, 'put', store)
    monkeypatch.setattr(warmer.segment_finder, 'find_object_spans', lambda *a, **kw: {'spans': [(1, 2)]})
    monkeypatch.setattr(warmer.segment_finder, 'refine_spans', lambda *a, **kw: ([], stats))
    result = warmer.warm('bridge')
    assert result.get('error')
    assert 'fail' in capsys.readouterr().out.lower()
    store.assert_not_called()


def test_warmer_coarse_failure_can_retry_without_index_change(monkeypatch):
    import warm_find_cache as warmer
    monkeypatch.setattr(warmer, '_stems', lambda pattern: ['clip'])
    cache = {}
    monkeypatch.setattr(warmer.find_cache, 'load', lambda: cache)
    monkeypatch.setattr(warmer.find_cache, 'save', lambda *a: None)
    coarse = Mock(side_effect=[{'error': 'cannot establish source duration', 'spans': []},
                              {'spans': [(1, 2)]}])
    monkeypatch.setattr(warmer.segment_finder, 'find_object_spans', coarse)
    first = warmer.warm('bridge', refine=False)
    assert first.get('error')
    assert warmer.find_cache.get(cache, 'bridge', False, 'clip') is None
    warmer.warm('bridge', refine=False)
    assert warmer.find_cache.get(cache, 'bridge', False, 'clip') == [(1, 2)]


def test_warmer_cli_missing_prepared_indexes_is_nonzero(tmp_path):
    script = tmp_path / 'tools/warm_find_cache.py'
    script.parent.mkdir()
    script.write_text((ROOT / 'tools/warm_find_cache.py').read_text(encoding='utf-8'), encoding='utf-8')
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'tools'))
    result = subprocess.run([sys.executable, str(script), 'bridge', '--coarse'], env=env,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 1
    assert 'no prepped indexes' in result.stdout.lower()


def test_cross_bin_missing_source_does_not_cache_no_match(search_bin, monkeypatch):
    core, cache, finder = search_bin
    monkeypatch.setattr(finder, 'find_object_spans', lambda *a, **kw: {'spans': [(1, 2)]})
    monkeypatch.setattr(finder, 'refine_spans', lambda *a, **kw: ([], {'unresolved_video': True}))
    store = Mock()
    monkeypatch.setattr(cache, 'put', store)
    result = core._find_all_across_bin('bridge', place=False)
    assert 'source' in result.lower() and ('error' in result.lower() or 'failed' in result.lower())
    store.assert_not_called()


def test_sort_failure_reaches_mcp_and_does_not_advance_tutorial(monkeypatch, tmp_path):
    import agent_core
    import mcp_server
    import organize
    import tutorial
    monkeypatch.setattr(tutorial, 'STATE', str(tmp_path / 'tutorial.json'))
    tutorial._save(True, 2)
    monkeypatch.setattr(organize, 'sort_by_duration', lambda **kw: {
        'moved': 0, 'source': 'Inbox', 'created': [], 'buckets': {'Short Format': 1},
        'errors': ['AddSubFolder failed: Short Format']})
    result = mcp_server._call_tool('sort_clips', {'by': 'duration'})
    assert 'AddSubFolder failed' in result
    assert 'error' in result.lower()
    assert tutorial.current()['n'] == 3


def test_metadata_partial_failure_reaches_public_surface(monkeypatch, tmp_path):
    import agent_core
    import clip_metadata
    import resolve_op
    import scope
    monkeypatch.setattr(agent_core, 'ROOT', str(tmp_path))
    monkeypatch.setattr(scope, 'resolve_state', lambda: {'bin': {'clips': [{'name': 'clip.mp4'}]}})
    monkeypatch.setattr(clip_metadata, 'summarize_index', lambda stem: {'stem': stem, 'keywords': 'robot'})
    monkeypatch.setattr(resolve_op, 'run', lambda *a, **kw: {'written': 0, 'matched': 1, 'total_in_bin': 1,
                        'bin': 'Inbox', 'errors': ['SetMetadata failed for Keywords']})
    result = agent_core._push_descriptions_to_resolve()
    assert 'SetMetadata failed for Keywords' in result and result.startswith('ERROR:')
    assert 'footage is searchable natively' not in result


@pytest.mark.parametrize('session', [False, True])
def test_vendor_text_error_is_operror_and_owned_child_is_closed(monkeypatch, session):
    import mcp_client
    import resolve_op
    close = Mock()
    client = SimpleNamespace(close=close, run_script=lambda *a, **kw: {
        'raw': 'Error: DaVinci Resolve is not running'})
    monkeypatch.setattr(mcp_client, 'ResolveMCP', lambda: client)
    with pytest.raises(resolve_op.OpError, match='not running'):
        if session:
            with resolve_op.Session(backend='mcp') as connection:
                connection.run('result = {}')
        else:
            resolve_op.run('result = {}', backend='mcp')
    close.assert_called_once()


@pytest.mark.parametrize('json_text', [True, False])
def test_mcp_script_iserror_cannot_be_successful_result(json_text):
    from mcp_client import MCPError, ResolveMCP
    client = object.__new__(ResolveMCP)
    text = json.dumps({'result': {'message': 'offline'}}) if json_text else 'offline'
    client._call = lambda *a, **kw: {'result': {'isError': True, 'content': [{'text': text}]}}
    with pytest.raises(MCPError, match='offline'):
        client.run_script('result = {}')


def test_explicit_none_script_result_remains_valid(monkeypatch):
    import resolve_op
    client = SimpleNamespace(run_script=lambda *a, **kw: {'result': None})
    assert resolve_op.run('result = None', backend='mcp', mcp=client) is None


@pytest.mark.parametrize('ratio', [None, 'all ratios'])
def test_preparation_search_five_timelines_package_and_job_recovery(search_bin, monkeypatch, tmp_path, ratio):
    """Compose real workflow wrappers; stub only inference and editor/media boundaries."""
    core, cache, finder = search_bin
    import delivery_state
    import find_across_resolve
    import output_paths
    import prep
    import progress
    import reframe_all_tracked as bridge
    import requests
    import resolve_highlights
    import resolve_op
    import save_package
    source = tmp_path / 'clip.mp4'
    source.write_bytes(b'protected source')
    monkeypatch.setattr(prep, 'ROOT', str(tmp_path))
    for name in ('STATUS_PATH', 'STATUS_HTML_PATH', 'PAUSE_FLAG', 'STOP_FLAG'):
        monkeypatch.setattr(prep, name, str(tmp_path / name))
    monkeypatch.setattr(requests, 'post', lambda *a, **kw: SimpleNamespace(json=lambda: {'response': 'ready'}))
    monkeypatch.setattr(prep, '_unload_vision_model', lambda: None)
    attempts = []
    def prepare(path, **kw):
        attempts.append(path)
        if len(attempts) == 1:
            raise RuntimeError('temporary caption failure')
        index = tmp_path / 'data/index/clip.json'
        index.parent.mkdir(parents=True, exist_ok=True)
        index.write_text(json.dumps({'video': str(source), 'duration': 10.556, 'frames': []}))
        return {'clip': 'clip', 'visual': 'built', 'transcript': 'cached'}
    monkeypatch.setattr(prep, 'prep_clip', prepare)
    assert prep.prep_paths([str(source)])[0]['error']
    assert json.loads(Path(prep.STATUS_PATH).read_text())['state'] == 'failed'
    assert prep.prep_paths([str(source)])[0]['transcript'] == 'cached'
    assert json.loads(Path(prep.STATUS_PATH).read_text())['state'] == 'done'

    class Job:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def update(self, **kw): pass
        def done(self, *args): pass
        def check(self): pass
    monkeypatch.setattr(progress, 'job', lambda *a, **kw: Job())
    monkeypatch.setattr(progress, 'seed', lambda *a, **kw: None)
    monkeypatch.setattr(progress, 'finalize', lambda *a, **kw: None)
    monkeypatch.setattr(finder, 'find_object_spans', lambda *a, **kw: {'spans': [(1, 10.556)]})
    monkeypatch.setattr(finder, 'refine_spans', lambda *a, **kw: ([(1, 10.556)], {}))
    monkeypatch.setattr(find_across_resolve, 'run_op', lambda plan: {'clips': 1, 'timeline': 'Bridge'})
    assert 'Bridge' in core._find_all_across_bin('golden gate bridge')

    monkeypatch.setattr(delivery_state, 'ROOT', tmp_path)
    monkeypatch.setattr(delivery_state, 'current_project', lambda: 'Video Producer Test')
    monkeypatch.setattr(bridge, 'RENDER_DIR', str(tmp_path / 'data/resolve_render'))
    monkeypatch.setattr(bridge, '_resolve_source_timeline_name', lambda name: 'Bridge')
    monkeypatch.setattr(bridge, '_progress', None)
    monkeypatch.setattr(bridge.time, 'sleep', lambda n: None)
    ratios = []
    class Session:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def run(self, body, args, **kw):
            ratios.append(args['ratio'])
            return {'source_timeline': 'Bridge', 'timeline': args['name']}
    monkeypatch.setattr(resolve_op, 'Session', Session)
    assert '5 format' in core._reframe_all_ratios_fast(timeline_name='Bridge', ratio=ratio)
    assert set(ratios) == {'9:16', '1:1', '16:9', '4:3', '21:9'}
    assert len(delivery_state.entries('Video Producer Test')) == 5

    monkeypatch.setattr(core, 'SESSION_ARTIFACTS', [])
    monkeypatch.setattr(core, 'LAST_ARTIFACTS', [])
    monkeypatch.setattr(core, '_reveal_in_explorer', lambda path: None)
    monkeypatch.setattr(save_package, 'ROOT', str(tmp_path))
    monkeypatch.setattr(output_paths, 'ROOT', str(tmp_path))
    monkeypatch.setattr(output_paths, 'DATA', str(tmp_path / 'data'))
    monkeypatch.setattr(output_paths, '_LEDGER', str(tmp_path / 'data/index/deliverables.json'))
    calls = {}
    def render(**kw):
        timeline = kw['timeline']
        calls.setdefault(timeline, []).append(kw.get('job_id'))
        if not kw.get('job_id'):
            job = 'existing-job-' + timeline
            kw['on_started'](job)
            return {'status': 'still rendering', 'job': job}
        output = Path(kw['output_dir']) / (timeline + '.mp4')
        output.write_bytes(b'rendered test fixture')
        return {'status': 'Complete', 'job': kw['job_id'], 'output': str(output)}
    monkeypatch.setattr(resolve_highlights, 'render_current_timeline', render)
    assert 'Pending exports are preserved' in core._save_media_package(name='recovery')
    assert len(delivery_state.entries('Video Producer Test')) == 5
    assert '5 clips' in core._save_media_package(name='recovery')
    assert delivery_state.entries('Video Producer Test') == []
    assert len(calls) == 5
    assert all(jobs == [None, 'existing-job-' + name] for name, jobs in calls.items())
    package = tmp_path / 'data/packages/recovery'
    assert len(list(package.glob('*.mp4'))) == 5
    assert (package / 'index.html').is_file()
    assert any(item['name'] == 'recovery' for group in output_paths.recent() for item in group['items'])
    assert source.read_bytes() == b'protected source'
