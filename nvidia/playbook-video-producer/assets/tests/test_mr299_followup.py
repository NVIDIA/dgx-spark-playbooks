"""Regressions for the approved MR299 follow-up findings."""
import builtins
import json
import os
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
for directory in ('tools', 'resolve_bridge', 'surfaces'):
    sys.path.insert(0, str(ROOT / directory))

from test_mr299_batch_safety import MODES, read_only_processes


@pytest.mark.parametrize('options', MODES)
@pytest.mark.parametrize('names', [('a.mp4', 'a.mov'), ('a.mp4', 'a.mp4')])
def test_batch_output_directory_conflicts_make_zero_writes(monkeypatch, tmp_path, options, names):
    import batch_cut
    paths = []
    for i, name in enumerate(names):
        source = tmp_path / str(i) / name
        source.parent.mkdir()
        source.write_bytes(b'original')
        paths.append(str(source))
    out = tmp_path / 'out'
    out.mkdir()
    sentinel = out / 'keep'
    sentinel.write_bytes(b'existing')
    writes, mkdirs = read_only_processes(monkeypatch)
    result = batch_cut.batch(paths=paths, out_root=str(out), **options)
    assert writes == [] and mkdirs == []
    assert all('conflict' in r.get('error', '').lower() for r in result)
    assert sentinel.read_bytes() == b'existing'
    assert all(Path(p).read_bytes() == b'original' for p in paths)


def test_shared_directories_rejected_before_scene_analysis(monkeypatch, tmp_path):
    import batch_cut
    sources = [tmp_path / 'a' / 'clip.mp4', tmp_path / 'b' / 'clip.mp4']
    for source in sources:
        source.parent.mkdir()
        source.write_bytes(b'original')
    writes, mkdirs = read_only_processes(monkeypatch)
    analyzed = []
    monkeypatch.setattr(batch_cut, 'scene_spans', lambda *a, **kw: analyzed.append(a) or [(0, 5)])
    result = batch_cut.batch(paths=list(map(str, sources)), mode='scene', out_root=str(tmp_path / 'out'))
    assert analyzed == [] and writes == [] and mkdirs == []
    assert all('conflict' in r.get('error', '').lower() for r in result)


def test_timestamp_collisions_rejected_before_directory_creation(monkeypatch, tmp_path):
    import batch_cut
    source = tmp_path / 'a.mp4'
    source.write_bytes(b'original')
    writes, mkdirs = read_only_processes(monkeypatch)
    monkeypatch.setattr(batch_cut, 'scene_spans', lambda *a, **kw: [(0, .2), (.2, .4)])
    result = batch_cut.batch(paths=[str(source)], mode='scene', stamp=True, out_root=str(tmp_path / 'out'))
    assert writes == [] and mkdirs == []
    assert 'conflict' in result[0].get('error', '').lower()
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('alias', ['hardlink', 'case', 'junction'])
def test_batch_rejects_aliased_output_paths(monkeypatch, tmp_path, alias):
    import batch_cut
    import subprocess
    for name in ('a.mp4', 'b.mp4'):
        (tmp_path / name).write_bytes(b'original')
    out = tmp_path / 'out'
    first, second = out / 'a', out / 'b'
    first.mkdir(parents=True)
    if alias == 'junction':
        subprocess.run(['cmd', '/c', 'mklink', '/J', str(second), str(first)],
                       check=True, capture_output=True)
    else:
        second.mkdir()
    if alias == 'hardlink':
        (first / 'a_001.mp4').write_bytes(b'existing')
        os.link(first / 'a_001.mp4', second / 'b_001.mp4')
    writes, mkdirs = read_only_processes(monkeypatch)
    paths = [str(tmp_path / 'a.mp4'), str(tmp_path / 'b.mp4')]
    if alias == 'case':
        paths[1] = paths[0].swapcase()
    result = batch_cut.batch(paths=paths, precise=True, out_root=str(out))
    assert writes == [] and mkdirs == []
    assert all('conflict' in r.get('error', '').lower() for r in result)
    if alias == 'hardlink':
        assert (first / 'a_001.mp4').read_bytes() == b'existing'


def test_single_timestamp_cut_rejects_collisions_before_mkdir(monkeypatch, tmp_path):
    import batch_cut
    source = tmp_path / 'a.mp4'
    source.write_bytes(b'original')
    writes, mkdirs = read_only_processes(monkeypatch)
    monkeypatch.setattr(batch_cut, 'scene_spans', lambda *a, **kw: [(0, .2), (.2, .4)])
    with pytest.raises(ValueError, match='conflict'):
        batch_cut.cut_one(str(source), mode='scene', stamp=True, out_root=str(tmp_path / 'out'))
    assert writes == [] and mkdirs == []


def test_collision_validation_resolves_each_destination_once(monkeypatch, tmp_path):
    import batch_cut
    import media_safety
    canonical = media_safety._canonical
    resolutions = []
    def resolve(path):
        resolutions.append(path)
        return canonical(path)
    monkeypatch.setattr(media_safety, '_canonical', resolve)
    destinations = [str(tmp_path / 'out' / f'a_{i:03d}.mp4') for i in range(40)]
    batch_cut._validate_output_conflicts([{'out_dir': str(tmp_path / 'out'),
                                          'destinations': destinations}])
    assert len(resolutions) <= 82, 'collision preflight must scale linearly with segment count'


def test_fast_batch_rejects_dangling_numbered_output_link_before_writes(monkeypatch, tmp_path):
    import batch_cut
    for name in ('a.mp4', 'b.mp4'):
        (tmp_path / name).write_bytes(b'original')
    out = tmp_path / 'out'
    (out / 'a').mkdir(parents=True)
    (out / 'b').mkdir()
    link = out / 'a' / 'a_001.mp4'
    try:
        link.symlink_to('../b/b_001.mp4')
    except OSError:
        # Windows may deny file symlink creation; model only that filesystem
        # boundary while exercising the real batch planning and rejection.
        link.write_bytes(b'dangling-link placeholder')
        islink, exists = os.path.islink, os.path.exists
        monkeypatch.setattr(os.path, 'islink', lambda path: True if Path(path) == link else islink(path))
        monkeypatch.setattr(os.path, 'exists', lambda path: False if Path(path) == link else exists(path))
    writes, mkdirs = read_only_processes(monkeypatch)
    result = batch_cut.batch(paths=[str(tmp_path / 'a.mp4'), str(tmp_path / 'b.mp4')], out_root=str(out))
    assert writes == [] and mkdirs == []
    assert all('conflict' in r.get('error', '').lower() for r in result)
    assert os.path.islink(link) and not os.path.exists(link)


@pytest.mark.parametrize('shots', [[], [{'shot_id': 0, 'start_s': 5, 'end_s': 15}]])
def test_key_moments_survive_empty_shots(monkeypatch, shots):
    import find_moments
    import scene_detect
    monkeypatch.setattr(find_moments.audio_signals, 'media_duration', lambda p: 60)
    monkeypatch.setattr(find_moments.audio_signals, 'active_windows', lambda *a, **k: [(5, 15)])
    monkeypatch.setattr(scene_detect, 'detect_scenes', lambda p: shots)
    result = find_moments.find('clip.mp4', n=1)
    assert result['moments'][0]['start_s'] == 5
    assert result['method'].startswith('fused' if shots else 'audio-only')


@pytest.mark.parametrize('kind', ['index', 'resolve_ai'])
@pytest.mark.parametrize('recorded', ['other', 'missing', 'match'])
def test_explicit_source_requires_matching_cached_duration(monkeypatch, tmp_path, kind, recorded):
    import segment_finder as finder
    source = tmp_path / 'external' / 'clip.mp4'
    source.parent.mkdir()
    source.write_bytes(b'video')
    index = tmp_path / 'data' / kind / 'clip.json'
    index.parent.mkdir(parents=True)
    data = {'duration': 42}
    if recorded != 'missing':
        data['video'] = 'external/clip.mp4' if recorded == 'match' else 'elsewhere/clip.mp4'
    index.write_text(json.dumps(data))
    monkeypatch.setattr(finder, 'ROOT', str(tmp_path))
    monkeypatch.setattr(finder, '_probe_duration', lambda p: 0)
    assert finder._source_duration(str(source), 'clip') == (42 if recorded == 'match' else 0)
    assert finder._source_duration('clip', 'clip') == 42
    if recorded != 'match':
        result = finder.find_object_spans('robot', clip=str(source))
        assert result['spans'] == []
        assert 'duration' in result['error'] and 'prep' in result['error']


@pytest.mark.parametrize('matching', [True, False])
def test_relative_explicit_source_uses_same_identity_for_probe_and_cache(monkeypatch, tmp_path, matching):
    import segment_finder as finder
    working = tmp_path / 'working'
    working.mkdir()
    source = working / 'clip.mp4'
    source.write_bytes(b'video')
    (tmp_path / 'clip.mp4').write_bytes(b'other video')
    index = tmp_path / 'data' / 'index' / 'clip.json'
    index.parent.mkdir(parents=True)
    index.write_text(json.dumps({'video': 'working/clip.mp4' if matching else 'clip.mp4', 'duration': 42}))
    monkeypatch.chdir(working)
    monkeypatch.setattr(finder, 'ROOT', str(tmp_path))
    monkeypatch.setattr(finder, '_probe_duration', lambda path: 0)
    assert finder._source_duration('clip.mp4', 'clip') == (42 if matching else 0)


@pytest.mark.parametrize('recorded', [123, ['clip.mp4'], {'path': 'clip.mp4'}])
def test_invalid_recorded_source_preserves_stem_duration_and_explicit_error(monkeypatch, tmp_path, recorded):
    import segment_finder as finder
    index = tmp_path / 'data' / 'index' / 'clip.json'
    index.parent.mkdir(parents=True)
    index.write_text(json.dumps({'video': recorded, 'duration': 42}))
    monkeypatch.setattr(finder, 'ROOT', str(tmp_path))
    assert finder._source_duration('clip', 'clip') == 42
    result = finder.find_object_spans('robot', clip=str(tmp_path / 'clip.mp4'))
    assert result['spans'] == [] and 'duration' in result['error']


def test_package_reserves_metadata_names(monkeypatch, tmp_path):
    import save_package
    import output_paths
    monkeypatch.setattr(output_paths, '_LEDGER', str(tmp_path / 'ledger.json'))
    names = ['manifest.json', 'manifest_1.json', 'index.html', 'index_1.html']
    sources = []
    for name in names:
        path = tmp_path / name
        path.write_text('supplied ' + name)
        sources.append(str(path))
    directory, manifest = save_package.save_package(sources, name='delivery', out_root=str(tmp_path / 'out'))
    saved = manifest['items']
    assert len({item['file'] for item in saved} | {'manifest.json', 'index.html'}) == 6
    for item, name in zip(saved, names):
        assert (Path(directory) / item['file']).read_text() == 'supplied ' + name
    assert json.loads((Path(directory) / 'manifest.json').read_text())['count'] == 4


@pytest.mark.parametrize('fast', [False, True])
def test_social_ignores_invalid_ratio(monkeypatch, fast):
    import agent_core
    import delivery_state
    import reframe_all_tracked as bridge
    import progress
    monkeypatch.setattr(delivery_state, 'current_project', lambda: 'project')
    monkeypatch.setattr(delivery_state, 'enqueue', lambda *a: None)
    monkeypatch.setattr(progress, 'seed', lambda *a, **k: None)
    monkeypatch.setattr(progress, 'finalize', lambda *a, **k: None)
    def reframe(*a, **kw):
        assert kw['social'] is True
        assert 'ratios' not in kw
        return {'vertical': {'timeline': 'social_vertical'}}
    monkeypatch.setattr(bridge, 'reframe_all', reframe)
    monkeypatch.setattr(bridge, 'reframe_all_nested', reframe)
    fn = agent_core._reframe_all_ratios_fast if fast else agent_core._reframe_all_ratios
    assert 'social_vertical' in fn(ratio='invalid', social=True)


@pytest.mark.parametrize('boundary', [5, 10])
def test_failed_fifth_clip_still_flushes_successful_cache(monkeypatch, tmp_path, boundary):
    import warm_find_cache as warmer
    cache_path = tmp_path / 'cache.json'
    stems = [str(i) for i in range(1, boundary)] + ['failed', 'next']
    monkeypatch.setattr(warmer, '_stems', lambda p: stems)
    monkeypatch.setattr(warmer.find_cache, 'CACHE_PATH', str(cache_path))
    def search(query, clip):
        if clip == 'next':
            assert cache_path.exists(), 'checkpoint missing after failed fifth clip'
            assert warmer.find_cache.get(warmer.find_cache.load(), query, False, str(boundary - 1)) == [(1, 2)]
            assert warmer.find_cache.get(warmer.find_cache.load(), query, False, 'failed') is None
        return {'error': 'offline'} if clip == 'failed' else {'spans': [(1, 2)]}
    monkeypatch.setattr(warmer.segment_finder, 'find_object_spans', search)
    assert warmer.warm('bridge', refine=False)['failed'] == 1


def test_discovery_sizes_only_returned_directories(monkeypatch, tmp_path):
    import output_paths as out
    data = tmp_path / 'data'
    for category in ('packages', 'renders'):
        for i in range(4):
            path = data / category / str(i)
            path.mkdir(parents=True)
            (path / 'clip.mp4').write_bytes(b'video')
            os.utime(path, (100 + i + (10 if category == 'packages' else 0),) * 2)
    monkeypatch.setattr(out, 'ROOT', str(tmp_path))
    monkeypatch.setattr(out, 'DATA', str(data))
    monkeypatch.setattr(out, 'CATEGORIES', {'packages': ('packages', 'Packages'), 'renders': ('renders', 'Renders')})
    monkeypatch.setattr(out, 'publish_dir', lambda: str(tmp_path / 'absent'))
    monkeypatch.setattr(out, '_LEDGER', str(tmp_path / 'absent.json'))
    sized = []
    size = out._dir_size
    def measure(path):
        sized.append(Path(path))
        return size(path)
    monkeypatch.setattr(out, '_dir_size', measure)
    result = out.recent(per_category=2, max_categories=1)
    assert sized == [data / 'packages' / '3', data / 'packages' / '2']
    assert [item['bytes'] for item in result[0]['items']] == [5, 5]


@pytest.mark.parametrize('session', [False, True])
def test_mcp_import_failure_is_backend_operror(monkeypatch, session):
    import resolve_op
    original = builtins.__import__
    def importing(name, *args, **kwargs):
        if name == 'mcp_client':
            raise ImportError('transport dependency missing')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', importing)
    with pytest.raises(resolve_op.OpError, match='transport dependency missing') as exc:
        if session:
            with resolve_op.Session(backend='mcp'):
                pytest.fail('unavailable session entered')
        else:
            resolve_op.run('result = {}', backend='mcp')
    assert exc.value.backend == 'mcp'
