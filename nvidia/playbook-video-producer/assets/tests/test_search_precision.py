"""A look-alike must not ride into the results on meaning alone (found live 2026-10-02).

Query "golden gate bridge": a communications tower scores well on meaning (steel lattice, San Francisco), its
descriptions never say "bridge", yet it came back in the results. refine_spans treated such a hit as already
confirmed by the index and skipped the vision check, which does reject the tower (checked live: 0 of 5 frames).
Now only hits whose description NAMES the thing may skip the check, and "naming it" takes enough of the
query's words, so "golden" in "golden hour" is not enough.
"""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'surfaces'))
import model_config  # noqa: E402
import segment_finder  # noqa: E402
import visual_index  # noqa: E402


@pytest.fixture
def clip(tmp_path, monkeypatch):
    (tmp_path / 'data/index').mkdir(parents=True)
    video = tmp_path / 'data/clip.mp4'
    video.touch()
    for module in (visual_index, segment_finder):
        monkeypatch.setattr(module, 'ROOT', str(tmp_path))
    monkeypatch.setattr(visual_index, '_duration', lambda video: 60)
    monkeypatch.setattr(model_config, 'vision', lambda: 'vision-model')
    monkeypatch.setattr(model_config, 'orchestrator', lambda: 'chat-model')

    def index(descs, scores):
        frames = [{'t': 10 + 2 * i, 'tc': '00:10', 'desc': d} for i, d in enumerate(descs)]
        (tmp_path / 'data/index/clip.json').write_text(json.dumps({'duration': 60, 'frames': frames}))
        monkeypatch.setattr(segment_finder, '_semantic', lambda *a: list(scores))
        return str(video)
    return index


def test_a_keyword_hit_needs_enough_of_the_query_words(clip):
    clip(['Golden hour light falls across a city', 'The Golden Gate Bridge at dawn', 'A steel lattice tower on a hill'],
         [0.5, 0.5, 0.5])                                    # all three score equally well on meaning
    hits = segment_finder._visual_hits('golden gate bridge', 'clip', detail=True)
    assert [kw for _t, _s, kw in hits] == [False, True, False]   # "golden" alone does not name a golden gate bridge
    assert len(segment_finder._visual_hits('golden gate bridge', 'clip')) == len(hits)   # the plain view is unchanged


@pytest.mark.parametrize('query,desc,named', [
    ('robot', 'A small white robot on a table', True),         # one-word queries behave as before
    ('red car', 'A red balloon floats by', False),
    ('red car', 'A parked red car', True),
    ('rtx spark laptop', 'A laptop on a desk', False),         # a generic laptop is not an RTX Spark laptop
    ('rtx spark laptop', 'NVIDIA RTX Spark computer on stage', True),
])
def test_naming_the_thing_takes_enough_of_the_words(clip, query, desc, named):
    clip([desc], [0.9])
    assert [kw for _t, _s, kw in segment_finder._visual_hits(query, 'clip', detail=True)] == [named]


def test_a_look_alike_that_matches_on_meaning_alone_goes_to_the_vision_check_and_is_dropped(clip, monkeypatch):
    video = clip(['A steel lattice communications tower on a hill above the city'], [0.6])
    asked = []
    monkeypatch.setattr(segment_finder, '_sees', lambda v, t, obj, model: asked.append((t, model)) or (False, None))
    spans, stats = segment_finder.refine_spans('golden gate bridge', [(5.0, 20.0)], clip=video)
    assert spans == [] and asked, 'the vision check must run for a meaning-only match'
    assert stats['dropped'] == 1 and 'vision_errors' not in stats


def test_a_meaning_only_match_the_vision_check_confirms_is_kept(clip, monkeypatch):
    video = clip(['A large orange structure over the water'], [0.6])
    monkeypatch.setattr(segment_finder, '_sees', lambda v, t, obj, model: (True, None))
    spans, _stats = segment_finder.refine_spans('golden gate bridge', [(5.0, 20.0)], clip=video)
    assert spans


def scripted(monkeypatch, answers):
    """Make the vision check return the given yes/no answers, in order."""
    it = iter(answers)
    monkeypatch.setattr(segment_finder, '_sees', lambda v, t, obj, model: (next(it), None))


def test_one_lucky_yes_among_many_frames_does_not_confirm_a_span(clip, monkeypatch):
    video = clip(['A steel lattice tower'], [0.1])           # nothing in the index supports it
    scripted(monkeypatch, [False, True, False, False, False, False, False])   # 7 samples, a single "yes"
    spans, stats = segment_finder.refine_spans('golden gate bridge', [(5.0, 20.0)], clip=video)
    assert spans == [] and stats['sampled'] == 7 and stats['dropped'] == 1


def test_several_agreeing_frames_do_confirm_a_span(clip, monkeypatch):
    video = clip(['An orange structure over the water'], [0.1])
    scripted(monkeypatch, [True, True, True, False, False, False, False])
    spans, _stats = segment_finder.refine_spans('golden gate bridge', [(5.0, 20.0)], clip=video)
    assert spans


def test_text_search_moments_from_frame_descriptions_need_the_semantic_floor(clip, monkeypatch):
    """The tower's frames scored 0.25-0.27 as 'moments'; every one beat the old 0.2 minimum, so the whole
    clip became a candidate. Descriptions are not a transcript: they get the 0.30 floor."""
    clip(['A communications tower'], [0.1])
    monkeypatch.setattr(segment_finder.transcript_search, 'search',
                        lambda q, clip=None, n=14: {'source': 'visual', 'moments': [{'start_s': 5, 'score': 0.27}]})
    monkeypatch.setattr(segment_finder, '_resolve_ai_hits', lambda *a, **k: [])
    assert segment_finder.find_object_spans('golden gate bridge', clip='clip')['n_spans'] == 0
    # a REAL transcript keeps its own, lower minimum
    monkeypatch.setattr(segment_finder.transcript_search, 'search',
                        lambda q, clip=None, n=14: {'source': 'transcript', 'moments': [{'start_s': 5, 'score': 0.27}]})
    assert segment_finder.find_object_spans('golden gate bridge', clip='clip')['n_spans'] == 1
    # and a genuine visual match is unaffected
    monkeypatch.setattr(segment_finder.transcript_search, 'search',
                        lambda q, clip=None, n=14: {'source': 'visual', 'moments': [{'start_s': 5, 'score': 0.6}]})
    assert segment_finder.find_object_spans('golden gate bridge', clip='clip')['n_spans'] == 1


def test_one_clip_with_a_transcript_no_longer_switches_pruning_off_for_the_whole_bin(monkeypatch, tmp_path):
    import agent_core
    import find_cache
    import progress
    import scope

    class Job:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def check(self): pass
        def update(self, **k): pass
        def stopped(self, *a): pass

    searched = []
    monkeypatch.setattr(find_cache, 'CACHE_PATH', str(tmp_path / 'fc.json'))
    monkeypatch.setattr(progress, 'job', lambda *a, **k: Job())
    clips = [{'name': n + '.mp4', 'path': f'C:/{n}.mp4'} for n in ('bridge', 'tower', 'talky')]
    monkeypatch.setattr(scope, 'resolve_state', lambda: {'bin': {'clips': clips}})
    monkeypatch.setattr(scope, 'is_prepped', lambda stem: True)
    # only "talky" has a real transcript; only "bridge" looks like the query; "tower" does not
    monkeypatch.setattr(agent_core, '_clip_has_transcript', lambda stem: stem == 'talky')
    monkeypatch.setattr(segment_finder, 'triage_candidates',
                        lambda q, stems: (['bridge'], {'bridge': 0.6, 'tower': 0.27, 'talky': 0.1}, 0.3))
    monkeypatch.setattr(segment_finder, 'find_object_spans',
                        lambda q, clip=None: searched.append(clip) or {'spans': []})
    out = agent_core._find_all_across_bin('golden gate bridge', fresh=True)
    assert sorted(searched) == ['C:/bridge.mp4', 'C:/talky.mp4']            # the tower was pruned instantly; the talker is still searched
    assert 'none contained' in out


def test_a_description_that_names_the_thing_still_skips_the_vision_check(clip, monkeypatch):
    video = clip(['The Golden Gate Bridge spans the bay'], [0.6])
    asked = []
    monkeypatch.setattr(segment_finder, '_sees', lambda *a: asked.append(a) or (False, None))
    spans, stats = segment_finder.refine_spans('golden gate bridge', [(5.0, 20.0)], clip=video)
    assert spans and not asked and stats['sampled'] == 0
