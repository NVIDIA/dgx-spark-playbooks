"""Review regressions at the transport, Resolve, and delivery boundaries."""
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
for directory in ('tools', 'resolve_bridge', 'surfaces'):
    sys.path.insert(0, str(ROOT / directory))


def test_failed_mcp_initialization_closes_process(monkeypatch):
    import mcp_client
    process = SimpleNamespace(stderr=io.BytesIO(), terminate=Mock(), wait=Mock(),
                              stdin=io.BytesIO(), stdout=io.BytesIO())
    monkeypatch.setattr(mcp_client.subprocess, 'Popen', lambda *a, **k: process)
    monkeypatch.setattr(mcp_client.ResolveMCP, '_initialize', Mock(side_effect=RuntimeError('offline')))
    with pytest.raises(RuntimeError, match='offline'):
        mcp_client.ResolveMCP()
    process.terminate.assert_called_once()
    process.wait.assert_called_once()
    assert process.stdin.closed and process.stdout.closed and process.stderr.closed


def test_session_startup_normalizes_transport_failure(monkeypatch):
    import mcp_client
    import resolve_op
    monkeypatch.setattr(mcp_client, 'ResolveMCP', Mock(side_effect=OSError('missing server')))
    with pytest.raises(resolve_op.OpError, match='missing server') as exc:
        with resolve_op.Session(backend='mcp'):
            pytest.fail('entered failed session')
    assert exc.value.backend == 'mcp'


def test_shim_connection_exit_is_json_error(monkeypatch, capsys):
    import _body_runner
    import connect
    monkeypatch.setattr(sys, 'stdin', io.StringIO('{"body":"result = {}"}'))
    monkeypatch.setattr(connect, 'get_resolve', Mock(side_effect=SystemExit('Resolve unavailable')))
    assert _body_runner.main() == 1
    assert 'Resolve unavailable' in json.loads(capsys.readouterr().out)['error']


def test_workspace_failed_bin_is_not_created():
    from setup_workspace import SETUP_BODY
    folder = SimpleNamespace(GetSubFolderList=lambda: [])
    pool = SimpleNamespace(GetRootFolder=lambda: folder, AddSubFolder=lambda *a: None)
    project = SimpleNamespace(GetMediaPool=lambda: pool, GetName=lambda: 'test')
    ns = {'project': project, 'args': {'bins': ['Inbox']}}
    exec(SETUP_BODY, ns)
    assert ns['result']['created'] == []
    assert ns['result'].get('error')


def test_metadata_partial_failure_is_not_written():
    from write_metadata import WRITE_METADATA_BODY
    clip = SimpleNamespace(GetName=lambda: 'clip.mp4', SetMetadata=lambda k, v: k == 'Description')
    folder = SimpleNamespace(GetClipList=lambda: [clip], GetName=lambda: 'Inbox')
    project = SimpleNamespace(GetMediaPool=lambda: SimpleNamespace(GetCurrentFolder=lambda: folder))
    ns = {'project': project, 'args': {'clips': [{'stem': 'clip', 'description': 'ok', 'keywords': 'fail'}]}}
    exec(WRITE_METADATA_BODY, ns)
    assert ns['result']['written'] == 0
    assert ns['result'].get('errors')


def test_failed_copy_import_is_reported():
    from sort_clips_resolve import SORT_BODY
    clip = SimpleNamespace(GetName=lambda: 'clip.mp4', GetClipProperty=lambda k: 'clip.mp4')
    folder = SimpleNamespace(GetName=lambda: 'Inbox', GetSubFolderList=lambda: [], GetClipList=lambda: [clip])
    pool = SimpleNamespace(GetRootFolder=lambda: folder, GetCurrentFolder=lambda: folder,
                           AddSubFolder=lambda *a: folder, SetCurrentFolder=lambda f: True,
                           ImportMedia=lambda p: [])
    ns = {'project': SimpleNamespace(GetMediaPool=lambda: pool),
          'args': {'assignments': [{'clip': 'clip.mp4', 'bin': 'Copy', 'mode': 'copy'}]}}
    exec(SORT_BODY, ns)
    assert ns['result']['copied'] == 0
    assert ns['result']['errors']


@pytest.mark.parametrize('fast', [False, True])
def test_invalid_explicit_ratio_does_not_connect_or_create(monkeypatch, fast):
    import agent_core
    import delivery_state
    import reframe_all_tracked
    connect = Mock(side_effect=AssertionError('must reject before connection'))
    monkeypatch.setattr(delivery_state, 'current_project', connect)
    monkeypatch.setattr(reframe_all_tracked, 'reframe_all', connect)
    monkeypatch.setattr(reframe_all_tracked, 'reframe_all_nested', connect)
    fn = agent_core._reframe_all_ratios_fast if fast else agent_core._reframe_all_ratios
    assert 'unsupported' in fn(ratio='3:7').lower()
    connect.assert_not_called()


@pytest.mark.parametrize('nested', [False, True])
def test_five_timelines_report_success_without_render(monkeypatch, tmp_path, nested):
    import reframe_all_tracked as bridge
    import resolve_op
    job = SimpleNamespace(update=Mock(), done=Mock())
    monkeypatch.setattr(bridge, '_progress', SimpleNamespace(job=lambda *a, **k: job))
    monkeypatch.setattr(bridge.time, 'sleep', lambda n: None)
    monkeypatch.setattr(bridge, '_resolve_source_timeline_name', lambda n: n)
    class Session:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def run(self, body, args, **kwargs): return {'backend': 'fake', 'clip': 'test'}
    monkeypatch.setattr(resolve_op, 'Session', Session)
    result = (bridge.reframe_all_nested('source', render=False, output_dir=str(tmp_path)) if nested else
              bridge.reframe_all(clip_name='test', render=False, output_dir=str(tmp_path)))
    assert len([v for v in result.values() if isinstance(v, dict) and v.get('timeline')]) == 5
    assert '5 format' in job.done.call_args.args[0]


def test_output_discovery_includes_publish_and_external_ledger_without_duplicates(monkeypatch, tmp_path):
    import output_paths as out
    data = tmp_path / 'data'
    data.mkdir()
    publish = tmp_path / 'publish'
    publish.mkdir()
    video = publish / 'five-ratios.mp4'
    video.write_bytes(b'video')
    external = tmp_path / 'external.mp4'
    external.write_bytes(b'external')
    monkeypatch.setattr(out, 'ROOT', str(tmp_path))
    monkeypatch.setattr(out, 'DATA', str(data))
    monkeypatch.setattr(out, '_LEDGER', str(data / 'ledger.json'))
    monkeypatch.setattr(out, 'publish_dir', lambda: str(publish))
    out.register(str(video), 'renders')
    out.register(str(video).upper(), 'renders')
    out.register(str(external), 'renders')
    items = [item for group in out.recent() for item in group['items']]
    assert len(items) == 2
    assert {Path(item['path']).name for item in items} == {'five-ratios.mp4', 'external.mp4'}


@pytest.mark.parametrize('failure', [{'error': 'offline'}, 'ERROR: offline', 'Reframe failed: offline',
                                    'I didn\'t reframe anything: offline.', {'errors': ['partial']},
                                    {'status': 'Failed'}, None])
def test_mcp_tutorial_does_not_advance_on_returned_failure(monkeypatch, tmp_path, failure):
    import agent_core
    import mcp_server
    import tutorial
    monkeypatch.setattr(tutorial, 'STATE', str(tmp_path / 'tour.json'))
    tutorial.start()
    monkeypatch.setitem(agent_core.DISPATCH, 'show_resolve', lambda **kw: failure)
    mcp_server._call_tool('show_resolve', {})
    assert tutorial.current()['n'] == 1


def test_mcp_and_chat_tutorial_share_success_gate(monkeypatch, tmp_path):
    import agent_core
    import mcp_server
    import tutorial
    monkeypatch.setattr(tutorial, 'STATE', str(tmp_path / 'tour.json'))
    tutorial.start()
    monkeypatch.setitem(agent_core.DISPATCH, 'show_resolve', lambda **kw: 'Opened Resolve')
    assert 'Step 2/' in mcp_server._call_tool('show_resolve', {})
    assert tutorial.current()['n'] == 2
    tutorial.start()
    assert 'Step 2/' in agent_core._tut_advance('Opened Resolve', ['show_resolve'])
    assert tutorial.current()['n'] == 2


def test_chat_tutorial_returned_error_does_not_advance(monkeypatch, tmp_path):
    import agent_core
    import tutorial
    monkeypatch.setattr(tutorial, 'STATE', str(tmp_path / 'tour.json'))
    tutorial.start()
    agent_core._tut_advance('ERROR: offline', ['show_resolve'])
    assert tutorial.current()['n'] == 1


def test_string_content_categories_are_parsed_before_scope_lookup(monkeypatch):
    import agent_core
    import content_extract
    categories = []
    monkeypatch.setattr(content_extract, 'parse_category', lambda value: categories.append(value) or {'label': value})
    monkeypatch.setattr(agent_core, '_bin_paths', lambda **kw: [])
    assert 'No video clips' in agent_core._extract_by_content(categories='podcast;movie')
    assert categories == ['podcast', 'movie']


def test_recipe_rejects_output_alias_before_ffmpeg(monkeypatch, tmp_path):
    import edit_recipe
    source = tmp_path / 'original.mp4'
    source.write_bytes(b'original')
    run = Mock(side_effect=AssertionError('must reject before encoding'))
    monkeypatch.setattr(edit_recipe.subprocess, 'run', run)
    monkeypatch.setattr(edit_recipe.shutil, 'which', lambda name: name)
    with pytest.raises(ValueError, match='overwrite source'):
        edit_recipe.apply_ffmpeg({'clips': [{'in_s': 0, 'out_s': 1}]}, str(source), str(source).upper())
    assert source.read_bytes() == b'original'
    run.assert_not_called()


def test_batch_cut_checks_all_output_aliases_before_any_encode(monkeypatch, tmp_path):
    import batch_cut
    source = tmp_path / 'original.mp4'
    source.write_bytes(b'original')
    alias = tmp_path / 'clip_002.mp4'
    import os
    os.link(source, alias)
    run = Mock(side_effect=AssertionError('must preflight all outputs'))
    monkeypatch.setattr(batch_cut.subprocess, 'run', run)
    monkeypatch.setattr(batch_cut.shutil, 'which', lambda name: name)
    with pytest.raises(ValueError, match='overwrite source'):
        batch_cut._cut_segments(str(source), [(0, 1), (1, 2)], str(tmp_path), 'clip', '.mp4')
    assert source.read_bytes() == b'original'
    run.assert_not_called()


def test_failed_prep_status_is_explicit_and_actionable(monkeypatch, tmp_path):
    import agent_core
    index = tmp_path / 'data' / 'index'
    index.mkdir(parents=True)
    (index / 'prep_status.json').write_text(json.dumps({'state': 'failed', 'error': 'vision offline'}))
    monkeypatch.setattr(agent_core, 'ROOT', str(tmp_path))
    monkeypatch.setattr(agent_core, '_bin_paths', lambda **kw: [])
    result = agent_core._prep_status().lower()
    assert 'failed' in result and 'vision offline' in result and 'retry' in result


@pytest.mark.parametrize('whole_bin', [False, True])
@pytest.mark.parametrize('refine_fails', [False, True])
def test_search_bounds_failure_is_reported_and_never_cached(monkeypatch, whole_bin, refine_fails):
    from contextlib import nullcontext
    import agent_core
    import find_cache
    import progress
    import scope
    import segment_finder
    monkeypatch.setattr(progress, 'job', lambda *a, **k: nullcontext(SimpleNamespace(
        check=lambda: None, update=lambda **kw: None, stopped=lambda *a: None)))
    monkeypatch.setattr(scope, 'resolve_state', lambda: {'bin': {'clips': [{'name': 'clip.mp4', 'path': 'clip'}]}})
    monkeypatch.setattr(scope, 'resolve_target', lambda *a, **k: {'ok': True, 'name': 'clip.mp4', 'stem': 'clip', 'path': 'clip'})
    monkeypatch.setattr(scope, 'is_prepped', lambda stem: True)
    monkeypatch.setattr(segment_finder, 'triage_candidates', lambda *a: (None, {}, None))
    monkeypatch.setattr(segment_finder, 'find_object_spans', lambda *a, **k:
                        {'spans': [(0, 2)]} if refine_fails else {'error': 'cannot establish source duration', 'spans': []})
    monkeypatch.setattr(segment_finder, 'refine_spans', lambda *a, **k: ([], {'error': 'cannot establish source duration'}))
    monkeypatch.setattr(find_cache, 'load', lambda: {})
    monkeypatch.setattr(find_cache, 'save', lambda cache: None)
    cache_write = Mock()
    monkeypatch.setattr(find_cache, 'put', cache_write)
    result = (agent_core._find_all_across_bin('bridge', place=False) if whole_bin else
              agent_core._find_all_to_timeline('bridge', place=False))
    assert 'cannot establish source duration' in result.lower()
    cache_write.assert_not_called()


def test_motion_decode_failure_keeps_clip_unresolved(monkeypatch):
    import organize
    import content_classify
    import model_config
    import motion
    monkeypatch.setattr(organize, 'bin_meta', lambda *a: {'bin': 'Inbox', 'clips': [
        {'name': 'broken.mp4', 'path': 'broken', 'duration_s': 30}]})
    monkeypatch.setattr(content_classify, 'classify_clip', lambda *a, **kw: {'label': 'gaming'})
    monkeypatch.setattr(model_config, 'enter_vision_phase', lambda: None)
    monkeypatch.setattr(model_config, 'unload', lambda *a: None)
    monkeypatch.setattr(motion, 'motion_score', Mock(side_effect=RuntimeError('decode failed')))
    move = Mock(side_effect=AssertionError('must not move unresolved clip'))
    monkeypatch.setattr(organize, 'sort_into_bins', move)
    result = organize.sort_by_content()
    assert result['unresolved'] == ['broken.mp4']
    move.assert_not_called()


@pytest.mark.parametrize('tool,parameters', [('apply_edit_recipe', ['name']),
                                            ('make_vertical_highlights', ['n', 'ratio'])])
def test_reviewed_schema_parameters_explain_their_semantics(tool, parameters):
    import agent_core
    schema = next(t['function'] for t in agent_core.TOOLS if t['function']['name'] == tool)
    for name in parameters:
        assert schema['parameters']['properties'][name].get('description', '').strip()


@pytest.mark.parametrize('reply', ["There are 2 clips in the open bin 'Inbox' and nothing selected - highlight the one you mean, or name it.",
                                   "I can't tell which clip you mean - select a clip in Resolve.",
                                   "Open the bin holding the videos you want to search.",
                                   "None of the 2 videos in this bin are prepped yet, so I can't search inside them.",
                                   "'clip.mp4' isn't prepped yet, so I can't search inside it."])
def test_tutorial_does_not_advance_on_scope_or_preparation_request(monkeypatch, tmp_path, reply):
    import agent_core
    import mcp_server
    import tutorial
    monkeypatch.setattr(tutorial, 'STATE', str(tmp_path / 'tour.json'))
    tutorial._save(True, 5)
    monkeypatch.setitem(agent_core.DISPATCH, 'find_all_to_timeline', lambda **kw: reply)
    mcp_server._call_tool('find_all_to_timeline', {})
    assert tutorial.current()['n'] == 6
