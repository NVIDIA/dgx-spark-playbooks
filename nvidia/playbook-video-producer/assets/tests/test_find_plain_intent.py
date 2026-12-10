"""A find with no number finds ALL matches across the whole bin; a number or another find-style tool keeps its route."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ('', 'tools', 'surfaces', 'resolve_bridge'):
    sys.path.insert(0, os.path.join(ROOT, sub))
import agent_core  # noqa: E402


@pytest.mark.parametrize('text, query', [
    ('find jesne', 'jesne'),
    ('Find Jensen', 'Jensen'),
    ('find all moments with jensen', 'jensen'),
    ('Find moments with laptops', 'laptops'),
    ('find every clip of robots', 'robots'),
    ('please find the golden gate bridge.', 'golden gate bridge'),
    ('show me shots showing a tower', 'a tower'),
])
def test_plain_finds_search_everything(text, query):
    assert agent_core._find_plain_intent(text) == query


@pytest.mark.parametrize('text', [
    'find 3 moments with laptops',
    'find the first moment with jensen',
    'find the best shot of the robot',
    'find one clip with a bridge',
    'find the loudest moment',
    'find key moments',
    'find where they say jensen',
    'find moments with laptops and put them on a timeline',
    'find the silence and cut it',
    'put them on a timeline',
    'what can you find',
])
def test_a_number_or_another_tool_keeps_its_route(text):
    assert agent_core._find_plain_intent(text) is None


def test_single_clip_listing_then_placing_reuses_the_confirmed_spans(monkeypatch):
    """Clip mode: 'find X' lists EVERY confirmed span of the selected clip; 'put them on a timeline' places those
    same spans without searching again. The bin is a separate mode (see below)."""
    import resolve_highlights
    import scope
    import segment_finder

    monkeypatch.setattr(scope, 'resolve_target', lambda explicit=None, need_prepped=False: {
        'ok': True, 'name': 'long.mp4', 'stem': 'long', 'path': 'C:/long.mp4'})
    searches = []
    monkeypatch.setattr(segment_finder, 'find_object_spans',
                        lambda q, clip=None: searches.append(q) or {'spans': [(5.0, 9.0), (70.0, 80.0), (300.0, 310.0), (400.0, 404.0)], 'broad': True})
    monkeypatch.setattr(segment_finder, 'refine_spans', lambda q, spans, clip=None, progress=None: (spans, {}))
    placed = []
    monkeypatch.setattr(resolve_highlights, 'spans_to_timeline',
                        lambda spans, name=None, **kw: placed.append((list(spans), name)) or {'clips': len(spans), 'timeline': name})
    agent_core.LAST_BIN_FOUND.clear()
    agent_core.LAST_CLIP_FOUND.clear()

    out = agent_core._find_all_to_timeline('laptops', place=False)
    assert '4 moment(s)' in out and '00:05-00:09' in out and '06:40-06:44' in out    # all four, not three
    assert not placed and agent_core.LAST_CLIP_FOUND['clip'] == 'long.mp4'

    done = agent_core._find_all_to_timeline('laptops', timeline_name='Laptops', clip='long.mp4',
                                            _spans=agent_core.LAST_CLIP_FOUND['spans'])
    assert len(searches) == 1                                            # the placement did not search again
    assert placed[0][1] == 'Laptops' and len(placed[0][0]) == 4 and 'Laptops' in done


def test_find_moment_about_without_a_count_lists_everything_and_the_reel_places_it(monkeypatch):
    """Hermes calls the tools directly (no run_turn router): find_moment_about with no n must not stop at 3, and
    make_reel_from_found must place the whole listing, not its first 6 at a fixed 8 s."""
    import resolve_highlights
    import scope
    import segment_finder
    import visual_index

    monkeypatch.setattr(scope, 'resolve_target', lambda explicit=None, need_prepped=False: {
        'ok': True, 'name': 'long.mp4', 'stem': 'long', 'path': 'C:/long.mp4'})
    many = [(float(i * 30), float(i * 30 + 6)) for i in range(9)]
    monkeypatch.setattr(segment_finder, 'find_object_spans', lambda q, clip=None: {'spans': many, 'broad': True})
    monkeypatch.setattr(segment_finder, 'refine_spans', lambda q, spans, clip=None, progress=None: (spans, {}))
    monkeypatch.setattr(visual_index, 'search', lambda *a, **k: pytest.fail('top-n search used without a count'))
    placed = []
    monkeypatch.setattr(resolve_highlights, 'spans_to_timeline',
                        lambda spans, name=None, **kw: placed.append((list(spans), name)) or {'clips': len(spans), 'timeline': name})

    out = agent_core._find_moment_about('laptops')                       # no n
    assert '9 moment(s)' in out and 'Top 3' not in out
    agent_core._make_reel_from_found(timeline_name='Laptops')
    assert placed[0][1] == 'Laptops' and placed[0][0] == [(round(s, 3), round(e, 3)) for s, e in many]


def test_find_moment_about_with_a_count_is_still_top_n(monkeypatch):
    import scope
    import visual_index
    monkeypatch.setattr(scope, 'resolve_target', lambda explicit=None, need_prepped=False: {
        'ok': True, 'name': 'long.mp4', 'stem': 'long', 'path': 'C:/long.mp4'})
    monkeypatch.setattr(visual_index, 'search', lambda q, video=None, n=3: {'moments': [
        {'tc': '00:00:01', 't': 1.0, 'desc': 'a laptop'}][:n]})
    out = agent_core._find_moment_about('laptops', n=1)
    assert out.startswith('Top 1 moments in long.mp4')


def test_bin_listing_does_not_build_a_timeline_and_is_remembered(monkeypatch, tmp_path):
    """place=False lists per video and never calls Resolve; 'put them on a timeline' then reuses the query."""
    import find_across_resolve
    import find_cache
    import progress
    import scope
    import segment_finder

    monkeypatch.setattr(progress, 'STATUS_PATH', str(tmp_path / 'progress.json'))
    monkeypatch.setattr(progress, 'PAUSE_FLAG', str(tmp_path / 'pause.flag'))
    monkeypatch.setattr(progress, 'STOP_FLAG', str(tmp_path / 'stop.flag'))
    monkeypatch.setattr(scope, 'resolve_state', lambda: {'bin': {'clips': [
        {'name': 'a.mp4', 'path': 'a'}, {'name': 'b.mp4', 'path': 'b'}]}})
    monkeypatch.setattr(scope, 'is_prepped', lambda stem: True)
    monkeypatch.setattr(segment_finder, 'triage_candidates', lambda q, stems: (None, {}, 0))
    monkeypatch.setattr(segment_finder, 'find_object_spans',
                        lambda q, clip=None: {'spans': [(5.0, 9.0), (70.0, 80.0)] if clip == 'a' else []})
    monkeypatch.setattr(segment_finder, 'refine_spans', lambda q, spans, clip=None: (spans, {}))
    monkeypatch.setattr(find_cache, 'load', lambda: {})
    monkeypatch.setattr(find_cache, 'save', lambda c: None)
    monkeypatch.setattr(find_across_resolve, 'run_op', lambda plan, timeout=300.0: pytest.fail('placed a timeline'))
    agent_core.LAST_BIN_FOUND.clear()
    out = agent_core._find_all_across_bin('laptops', place=False)
    assert '2 moment' in out and '00:05-00:09' in out and '01:10-01:20' in out and 'a.mp4' in out
    assert 'b.mp4' not in out and 'put them on a timeline' in out.lower()
    assert agent_core.LAST_BIN_FOUND == {'query': 'laptops'}
    agent_core._remember_found([{'t': 1.0}], 't')                  # a later single-clip find forgets it
    assert agent_core.LAST_BIN_FOUND == {}
