"""The vision-confirm step of "find every X": a failed check must never be read as "not visible".

Found live 2026-10-02: Ollama could not start the chat model in image mode (HTTP 500), the old code
returned False for every failure, every unconfirmed match was dropped, and "RTX spark laptop" was reported
as not present in footage that showed it. The empty result was also cached as "searched, nothing there".
"""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'surfaces'))

import segment_finder  # noqa: E402


class Reply:
    def __init__(self, status=200, body=None, text=None):
        self.status_code = status
        self._body = body if body is not None else {}
        self.text = text if text is not None else str(self._body)

    def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


def answer(text):
    return Reply(200, {'message': {'content': text}})


@pytest.fixture
def frames(monkeypatch):
    monkeypatch.setattr(segment_finder.visual_index, '_frame_b64', lambda video, t: ('QUJD', None))
    monkeypatch.setattr(segment_finder.model_config, 'vision', lambda: 'vision-model')
    monkeypatch.setattr(segment_finder.model_config, 'orchestrator', lambda: 'chat-model')


def route(monkeypatch, per_model):
    """per_model: model name -> Reply (or callable returning one / raising). Records every call."""
    import requests
    calls = []

    def fake_post(url, json=None, timeout=None, **_):
        calls.append(json['model'])
        r = per_model[json['model']]
        r = r() if callable(r) else r
        return r
    monkeypatch.setattr(requests, 'post', fake_post)
    return calls


# ---- _sees ------------------------------------------------------------------------------------
def test_sees_distinguishes_yes_no_and_failure(monkeypatch, frames):
    route(monkeypatch, {'m': answer('Yes.')})
    assert segment_finder._sees('v.mp4', 1, 'laptop', 'm') == (True, None)
    route(monkeypatch, {'m': answer('No')})
    assert segment_finder._sees('v.mp4', 1, 'laptop', 'm') == (False, None)


@pytest.mark.parametrize('reply', [
    Reply(500, {'error': 'llama-server startup failed after projector CPU offload retry: exit status 0xc0000409'}),
    Reply(500, {'error': 'cudaMalloc failed: out of memory'}),
    Reply(200, {'message': {'content': ''}}),
    Reply(502, ValueError('not json'), text='<html>bad gateway</html>'),
])
def test_sees_reports_failures_as_unknown_not_no(monkeypatch, frames, reply):
    route(monkeypatch, {'m': reply})
    ans, err = segment_finder._sees('v.mp4', 1, 'laptop', 'm')
    assert ans is None and err and err.startswith('m:')


def test_sees_connection_error_and_missing_ffmpeg_are_unknown(monkeypatch, frames):
    def boom():
        raise ConnectionError('Ollama is not running')
    route(monkeypatch, {'m': boom})
    ans, err = segment_finder._sees('v.mp4', 1, 'laptop', 'm')
    assert ans is None and 'ConnectionError' in err

    def no_ffmpeg(video, t):
        raise FileNotFoundError('[WinError 2] The system cannot find the file specified')
    monkeypatch.setattr(segment_finder.visual_index, '_frame_b64', no_ffmpeg)
    ans, err = segment_finder._sees('v.mp4', 1, 'laptop', 'm')
    assert ans is None and 'FileNotFoundError' in err


def test_sees_caps_context_like_preparation(monkeypatch, frames):
    import requests
    seen = {}

    def fake_post(url, json=None, **_):
        seen.update(json['options'])
        return answer('yes')
    monkeypatch.setattr(requests, 'post', fake_post)
    segment_finder._sees('v.mp4', 1, 'laptop', 'm')
    assert seen['num_ctx'] == getattr(segment_finder.visual_index, 'CAPTION_NUM_CTX', 8192)


# ---- refine_spans -------------------------------------------------------------------------------
@pytest.fixture
def footage(tmp_path, monkeypatch):
    video = tmp_path / 'clip.mp4'
    video.write_bytes(b'x')
    monkeypatch.setattr(segment_finder, '_visual_hits', lambda q, s: [])      # no index seeds: every frame needs a check
    monkeypatch.setattr(segment_finder.visual_index, '_duration', lambda video: 600.0)
    return str(video)


def test_all_models_failing_is_reported_not_dropped_as_no(monkeypatch, frames, footage):
    boom = Reply(500, {'error': 'llama-server startup failed: out of memory'})
    calls = route(monkeypatch, {'vision-model': boom, 'chat-model': boom})
    spans, stats = segment_finder.refine_spans('rtx spark laptop', [(100.0, 140.0), (300.0, 330.0)], clip=footage)
    assert spans == []
    assert stats['vision_errors'] >= 1 and stats['unverified'] == 2
    assert 'out of memory' in stats['vision_error']
    assert stats['dropped'] == 0                                  # nothing was judged "not visible"
    assert sorted(stats['vision_models_failed']) == ['chat-model', 'vision-model']
    assert len(calls) <= 4                                         # gave up early instead of ~20 slow failed calls


def test_falls_back_to_the_other_model_when_one_cannot_answer(monkeypatch, frames, footage):
    calls = route(monkeypatch, {'vision-model': Reply(500, {'error': 'no'}), 'chat-model': answer('yes')})
    spans, stats = segment_finder.refine_spans('laptop', [(100.0, 140.0)], clip=footage)
    assert spans and 'vision_errors' not in stats
    assert 'chat-model' in calls


def test_a_real_no_still_drops_the_span(monkeypatch, frames, footage):
    route(monkeypatch, {'vision-model': answer('No'), 'chat-model': answer('No')})
    spans, stats = segment_finder.refine_spans('laptop', [(100.0, 140.0)], clip=footage)
    assert spans == [] and 'vision_errors' not in stats and stats['dropped'] == 1


def test_a_yes_keeps_and_tightens_the_span(monkeypatch, frames, footage):
    route(monkeypatch, {'vision-model': answer('yes'), 'chat-model': answer('yes')})
    spans, stats = segment_finder.refine_spans('laptop', [(100.0, 140.0)], clip=footage)
    assert spans and 'vision_errors' not in stats


def test_vision_model_is_asked_before_the_chat_model(monkeypatch, frames, footage):
    calls = route(monkeypatch, {'vision-model': answer('yes'), 'chat-model': answer('yes')})
    segment_finder.refine_spans('laptop', [(100.0, 120.0)], clip=footage)
    assert calls and set(calls) == {'vision-model'}


# ---- cache and messages ---------------------------------------------------------------------------
def test_old_empty_cache_results_are_untrusted_but_positive_ones_and_new_empties_are_kept(monkeypatch):
    import find_cache
    monkeypatch.setattr(find_cache, 'clip_sig', lambda stem: 'sig')
    key = find_cache._key('rtx spark laptop', True)
    # entries as an OLDER build wrote them (no "ok" marker): an empty one may have come from a failed vision check
    legacy = {key: {'clips': {'empty': {'sig': 'sig', 'spans': []}, 'hit': {'sig': 'sig', 'spans': [[8, 12]]}}}}
    assert find_cache.get(legacy, 'rtx spark laptop', True, 'empty') is None          # re-search it once
    assert find_cache.get(legacy, 'rtx spark laptop', True, 'hit') == [(8, 12)]       # positives are always kept
    # the fixed code marks what it stores, so a genuine "searched, nothing there" is trusted again
    fresh = {}
    find_cache.put(fresh, 'rtx spark laptop', True, 'empty', [])
    assert find_cache.get(fresh, 'rtx spark laptop', True, 'empty') == []


def test_failed_check_message_is_honest():
    import agent_core
    text = agent_core._vision_check_failed_message('rtx spark laptop', '2 prepped video(s)',
                                                   {'vision_error': 'chat-model: out of memory'})
    assert 'failed to run' in text and 'out of memory' in text and 'not cached' in text
    assert 'none contained' not in text and 'Diagnose-Search' in text


def test_across_bin_does_not_cache_or_report_a_failed_check_as_nothing_found(monkeypatch, tmp_path):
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

    monkeypatch.setattr(find_cache, 'CACHE_PATH', str(tmp_path / 'fc.json'))
    monkeypatch.setattr(progress, 'job', lambda *a, **k: Job())
    monkeypatch.setattr(scope, 'resolve_state', lambda: {'bin': {'clips': [{'name': 'a.mp4', 'path': 'C:/a.mp4'}]}})
    monkeypatch.setattr(scope, 'is_prepped', lambda stem: True)
    monkeypatch.setattr(agent_core, '_bin_has_transcripts', lambda stems: False)
    monkeypatch.setattr(segment_finder, 'triage_candidates', lambda q, stems: (None, {}, None))
    monkeypatch.setattr(segment_finder, 'find_object_spans', lambda q, clip=None: {'spans': [(10.0, 40.0)]})
    monkeypatch.setattr(segment_finder, 'refine_spans',
                        lambda q, spans, clip=None, **k: ([], {'vision_errors': 3, 'vision_error': 'boom', 'unverified': 1}))
    out = agent_core._find_all_across_bin('rtx spark laptop')
    assert 'failed to run' in out and 'boom' in out and 'none contained' not in out
    assert find_cache.get(find_cache.load(), 'rtx spark laptop', True, 'a') is None     # not cached as "searched, nothing"
