"""Exercise restart, project isolation and failed delivery without a live editor."""
import importlib
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
for directory in ('surfaces', 'tools', 'resolve_bridge'):
    sys.path.insert(0, str(ROOT / directory))


@pytest.fixture
def delivery(tmp_path, monkeypatch):
    import agent_core as core
    import delivery_state as state
    import save_package
    monkeypatch.setattr(state, 'ROOT', tmp_path)
    monkeypatch.setattr(state, 'current_project', lambda: 'project-a')
    monkeypatch.setattr(core, 'SESSION_ARTIFACTS', [])
    monkeypatch.setattr(core, 'LAST_ARTIFACTS', [])
    monkeypatch.setattr(core, '_reveal_in_explorer', lambda path: None)
    monkeypatch.setattr(save_package, 'ROOT', str(tmp_path))
    import output_paths
    monkeypatch.setattr(output_paths, 'register', lambda *a, **k: None)
    import progress
    monkeypatch.setattr(progress, 'STATUS_PATH', str(tmp_path / 'progress.json'))
    monkeypatch.setattr(progress, 'PAUSE_FLAG', str(tmp_path / 'pause.flag'))
    monkeypatch.setattr(progress, 'STOP_FLAG', str(tmp_path / 'stop.flag'))
    return core, state


def test_queue_survives_new_connection_and_separates_projects(delivery, tmp_path):
    _, state = delivery
    state.enqueue('project-a', 'Vertical', tmp_path)
    state.enqueue('project-b', 'Vertical', tmp_path)
    assert state.claim('project-a', 'Vertical')
    assert not state.claim('project-a', 'Vertical')
    assert state.entries('project-a')[0]['state'] == 'starting'
    assert state.entries('project-b')[0]['state'] == 'pending'


def test_failed_render_is_reported_and_retry_survives_new_session(delivery, tmp_path, monkeypatch):
    core, state = delivery
    import resolve_highlights as renderer
    state.enqueue('project-a', 'Vertical', tmp_path)
    def fail(**kwargs):
        kwargs['on_started']('job-1')
        return {'status': 'Failed', 'job': 'job-1'}
    monkeypatch.setattr(renderer, 'render_current_timeline', fail)
    assert 'Vertical: Failed' in core._save_media_package()
    assert state.entries('project-a')[0]['state'] == 'pending'
    video = tmp_path / 'Vertical.mp4'
    video.write_bytes(b'rendered')
    def succeed(**kwargs):
        kwargs['on_started']('job-2')
        return {'status': 'Complete', 'output': str(video), 'job': 'job-2'}
    monkeypatch.setattr(renderer, 'render_current_timeline', succeed)
    core.SESSION_ARTIFACTS.clear()
    assert '1 clips' in core._save_media_package(name='delivery')
    assert state.entries('project-a') == []
    assert (tmp_path / 'data/packages/delivery/Vertical.mp4').read_bytes() == b'rendered'


def test_running_render_is_polled_on_retry_and_partial_file_is_not_packaged(delivery, tmp_path, monkeypatch):
    core, state = delivery
    import resolve_highlights as renderer
    state.enqueue('project-a', 'Vertical', tmp_path)
    partial = tmp_path / 'Vertical.mp4'
    partial.write_bytes(b'partial')
    calls = []
    def running(**kwargs):
        calls.append(kwargs.get('job_id'))
        if not kwargs.get('job_id'):
            kwargs['on_started']('job-1')
        return {'status': 'still rendering', 'output': str(partial), 'job': 'job-1'}
    monkeypatch.setattr(renderer, 'render_current_timeline', running)
    assert 'still rendering' in core._save_media_package()
    assert 'still rendering' in core._save_media_package()
    assert calls == [None, 'job-1']
    assert not core.SESSION_ARTIFACTS


def test_failed_package_preserves_completed_render(delivery, tmp_path, monkeypatch):
    core, state = delivery
    import save_package
    video = tmp_path / 'Vertical.mp4'
    video.write_bytes(b'rendered')
    state.enqueue('project-a', 'Vertical', tmp_path)
    state.update('project-a', 'Vertical', 'complete', output=str(video))
    monkeypatch.setattr(save_package, 'save_package', lambda *a, **k: (_ for _ in ()).throw(OSError('disk full')))
    with pytest.raises(OSError, match='disk full'):
        core._save_media_package()
    assert state.entries('project-a')[0]['state'] == 'complete'


def test_missing_timeline_never_starts_render_or_clears_jobs():
    from resolve_highlights import RENDER_START_BODY
    class Project:
        def IsRenderingInProgress(self): return False
        def GetCurrentTimeline(self): return object()
        def GetTimelineCount(self): return 0
        def SetRenderSettings(self, *args): pytest.fail('must not configure the wrong timeline')
        def AddRenderJob(self): pytest.fail('must not render the wrong timeline')
        def DeleteAllRenderJobs(self): pytest.fail('must preserve existing render jobs')
    ns = {'project': Project(), 'args': {'timeline': 'Missing'}}
    exec(RENDER_START_BODY, ns)
    assert 'not found' in ns['result']['error']
    assert ns['result']['retry_safe']


def test_cross_drive_manifest_paths(tmp_path, monkeypatch):
    import save_package
    source = tmp_path / 'clip.mp4'
    source.write_bytes(b'clip')
    def cross_drive(*args): raise ValueError('path is on another drive')
    monkeypatch.setattr(save_package.os.path, 'relpath', cross_drive)
    _, manifest = save_package.save_package([str(source), str(tmp_path / 'missing.mp4')],
                                            out_root=str(tmp_path / 'packages'))
    assert manifest['count'] == 1
    assert manifest['items'][0]['source'] == source.as_posix()
    assert manifest['missing'] == [(tmp_path / 'missing.mp4').as_posix()]


@pytest.mark.parametrize('fast', [False, True])
def test_all_ratios_keep_original_source_timeline(tmp_path, monkeypatch, fast):
    import reframe_all_tracked as reframe
    import resolve_op
    current = ['Original edit']
    sources = []
    class Session:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def run(self, body, args, **kwargs):
            if 'name' in args and 'ratio' not in args:
                return {'name': current[0]}
            sources.append(args['source_timeline_name'])
            current[0] = args['name']
            return {'timeline': current[0], 'source_timeline': args['source_timeline_name']}
    monkeypatch.setattr(resolve_op, 'Session', Session)
    monkeypatch.setattr(reframe, '_progress', None)
    monkeypatch.setattr(reframe.time, 'sleep', lambda _: None)
    function = reframe.reframe_all_nested if fast else reframe.reframe_all
    function(source_timeline='current', ratios=[('9:16', 1920), ('1:1', 1080)],
             render=False, output_dir=str(tmp_path))
    assert sources == ['Original edit', 'Original edit']


def test_failed_render_does_not_report_old_output_as_success(tmp_path, monkeypatch):
    import resolve_highlights as renderer
    import resolve_op
    (tmp_path / 'old.mp4').write_bytes(b'old file')
    class Session:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def run(self, body, args, **kwargs):
            return {'status': 'Failed', 'in_progress': False}
    monkeypatch.setattr(resolve_op, 'Session', Session)
    result = renderer.render_current_timeline(custom='old', job_id='job', poll_s=0,
                                              output_dir=str(tmp_path))
    assert result['status'] == 'Failed'
    assert 'output' not in result
