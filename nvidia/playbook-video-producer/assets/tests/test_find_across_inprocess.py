"""Whole-bin search places its matches on a timeline in-process (no x64 Python).

Found live 2026-10-01: after a successful search the tool launched ~/python312-x64/python.exe, which does not
exist on ARM64 laptops, and failed with "The system cannot find the file specified". The operation body now
runs on whichever Resolve backend is selected. It has not been run against a live Resolve project; these tests
run the body against a simulated Resolve.
"""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'resolve_bridge'))
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'surfaces'))

import find_across_resolve  # noqa: E402


class Item:
    def __init__(self, name, fps='24'):
        self.name, self.fps = name, fps

    def GetName(self):
        return self.name

    def GetClipProperty(self, prop):
        return self.fps if prop == 'FPS' else None


class Folder:
    def __init__(self, items=(), subs=()):
        self.items, self.subs = list(items), list(subs)

    def GetClipList(self):
        return self.items

    def GetSubFolderList(self):
        return self.subs


class Timeline:
    def __init__(self, name):
        self.name = name

    def GetName(self):
        return self.name


class Pool:
    def __init__(self, root, project):
        self.root, self.project = root, project
        self.created, self.deleted, self.appended = [], [], []
        self.fail_create = False

    def GetRootFolder(self):
        return self.root

    def CreateEmptyTimeline(self, name):
        if self.fail_create:
            return None
        tl = Timeline(name)
        self.created.append(name)
        self.project.timelines.append(tl)
        return tl

    def DeleteTimelines(self, tls):
        self.deleted += [t.name for t in tls]
        self.project.timelines = [t for t in self.project.timelines if t not in tls]

    def AppendToTimeline(self, infos):
        self.appended = list(infos)
        return list(infos)


class Project:
    def __init__(self, root):
        self.timelines = []
        self.pool = Pool(root, self)
        self.current = None

    def GetMediaPool(self):
        return self.pool

    def GetTimelineCount(self):
        return len(self.timelines)

    def GetTimelineByIndex(self, i):
        return self.timelines[i - 1]

    def SetCurrentTimeline(self, tl):
        self.current = tl


def run_body(project, plan):
    ns = {'project': project, 'args': plan}
    exec(find_across_resolve.FIND_ACROSS_BODY, ns)     # the same source the MCP sandbox runs: builtins only
    return ns['result']


def test_places_segments_from_every_video_with_frame_math_and_exact_name_matching():
    rtx = Item('RTX_Spark_26CPTX_Announcement_Clip (1).mp4', fps='24')
    other = Item('13431268_3840_2160_60fps.mp4', fps='60')
    sub = Folder([other])
    project = Project(Folder([rtx], [sub]))             # a clip in a sub-folder must be found too
    plan = {'name': 'Spark', 'entries': [
        {'video': 'RTX_Spark_26CPTX_Announcement_Clip (1).mp4', 'spans': [[235.0, 267.0], [289.0, 363.0]]},
        {'video': '13431268_3840_2160_60fps.mp4', 'spans': [[1.5, 2.5]]},
        {'video': 'not_in_the_bin.mp4', 'spans': [[1, 2]]},     # silently skipped, never invented
    ]}
    result = run_body(project, plan)
    assert result == {'timeline': 'Spark', 'clips': 3, 'videos': 2}
    infos = project.pool.appended
    assert [(i['startFrame'], i['endFrame']) for i in infos] == [(5640, 6408), (6936, 8712), (90, 150)]
    assert infos[0]['mediaPoolItem'] is rtx and infos[2]['mediaPoolItem'] is other
    assert project.current.name == 'Spark'


def test_match_by_file_stem_when_the_plan_omits_the_extension():
    item = Item('clipA.mov')
    project = Project(Folder([item]))
    result = run_body(project, {'name': 'T', 'entries': [{'video': 'clipA', 'spans': [[1, 3]]}]})
    assert result['clips'] == 1


def test_an_existing_timeline_with_the_same_name_is_replaced_not_duplicated():
    project = Project(Folder([Item('a.mp4')]))
    project.timelines.append(Timeline('Spark'))
    project.timelines.append(Timeline('Other'))
    run_body(project, {'name': 'Spark', 'entries': [{'video': 'a.mp4', 'spans': [[0, 2]]}]})
    assert project.pool.deleted == ['Spark']
    assert sorted(t.name for t in project.timelines) == ['Other', 'Spark']


def test_empty_or_inverted_spans_place_nothing():
    project = Project(Folder([Item('a.mp4')]))
    result = run_body(project, {'name': 'T', 'entries': [{'video': 'a.mp4', 'spans': [[5, 5], [9, 3]]}]})
    assert result['clips'] == 0 and result['videos'] == 0


def test_a_failed_timeline_creation_is_reported_as_an_error():
    project = Project(Folder([Item('a.mp4')]))
    project.pool.fail_create = True
    result = run_body(project, {'name': 'T', 'entries': [{'video': 'a.mp4', 'spans': [[0, 2]]}]})
    assert 'CreateEmptyTimeline returned None' in result['error']


def test_run_op_returns_errors_as_data_and_never_raises(monkeypatch):
    import resolve_op
    monkeypatch.setattr(resolve_op, 'run', lambda body, args, timeout=0: {'timeline': 'T', 'clips': 2})
    assert find_across_resolve.run_op({'name': 'T', 'entries': []}) == {'timeline': 'T', 'clips': 2}

    def boom(body, args, timeout=0):
        raise resolve_op.OpError('Resolve is not reachable')
    monkeypatch.setattr(resolve_op, 'run', boom)
    assert find_across_resolve.run_op({'name': 'T', 'entries': []}) == {'error': 'Resolve is not reachable'}
    monkeypatch.setattr(resolve_op, 'run', lambda body, args, timeout=0: 'weird')
    assert 'unexpected result' in find_across_resolve.run_op({})['error']


def test_whole_bin_search_places_matches_in_process_without_launching_x64_python(monkeypatch, tmp_path):
    import agent_core
    import find_cache
    import progress
    import scope
    import segment_finder

    class Job:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def check(self): pass
        def update(self, **k): pass
        def stopped(self, *a): pass

    def no_subprocess(*a, **k):
        raise AssertionError('the x64 Python helper must not be launched')

    monkeypatch.setattr(agent_core.subprocess, 'run', no_subprocess)
    monkeypatch.setattr(agent_core, 'ROOT', str(tmp_path))
    monkeypatch.setattr(find_cache, 'CACHE_PATH', str(tmp_path / 'fc.json'))
    monkeypatch.setattr(progress, 'job', lambda *a, **k: Job())
    monkeypatch.setattr(scope, 'resolve_state', lambda: {'bin': {'clips': [{'name': 'a.mp4', 'path': 'C:/a.mp4'}]}})
    monkeypatch.setattr(scope, 'is_prepped', lambda stem: True)
    monkeypatch.setattr(agent_core, '_bin_has_transcripts', lambda stems: False)
    monkeypatch.setattr(segment_finder, 'triage_candidates', lambda q, stems: (None, {}, None))
    monkeypatch.setattr(segment_finder, 'find_object_spans', lambda q, clip=None: {'spans': [(10.0, 40.0)]})
    monkeypatch.setattr(segment_finder, 'refine_spans', lambda q, spans, clip=None, **k: (spans, {}))
    placed = {}
    monkeypatch.setattr(find_across_resolve, 'run_op',
                        lambda plan, timeout=300.0: placed.update(plan) or {'timeline': 'Spark', 'clips': 1})
    out = agent_core._find_all_across_bin('rtx spark laptop', timeline_name='Spark')
    assert "on a new timeline 'Spark'" in out
    assert placed['name'] == 'Spark' and placed['entries'] == [{'video': 'a.mp4', 'spans': [[10.0, 40.0]]}]

    monkeypatch.setattr(find_across_resolve, 'run_op', lambda plan, timeout=300.0: {'error': 'Resolve is not reachable'})
    out = agent_core._find_all_across_bin('rtx spark laptop', timeline_name='Spark', fresh=True)
    assert "didn't build the timeline" in out and 'Resolve is not reachable' in out
