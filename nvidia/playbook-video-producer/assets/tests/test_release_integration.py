"""Regression checks for release/public routing, generation and native transcripts."""
from contextlib import nullcontext
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'surfaces'))
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'resolve_bridge'))


def test_generated_agent_instructions_preserve_setup_and_shared_rule():
    import agent_core
    import gen_agents_md
    text = gen_agents_md.render()
    assert text == (ROOT / 'AGENTS.md').read_text(encoding='utf-8')
    assert agent_core.ROUTING_RULE[1:] in text
    assert 'deploy/skills/video-producer-setup/SKILL.md' in text
    assert 'docs/agents/contributing.md' in text
    assert 'Preserve source footage' in text
    for _, _, body in agent_core.HARD_ROUTING_RULES:
        assert body in text


@pytest.mark.parametrize('prompt', [
    'get this footage ready for searching', 'make these clips searchable',
    'index the videos', 'prep the current bin',
])
def test_prep_routing_phrases(prompt):
    import agent_core
    assert agent_core._prep_footage_intent(prompt)


@pytest.mark.parametrize('prompt', ['get ready for lunch', 'find the robot clip', 'index the database'])
def test_prep_router_ignores_unrelated_requests(prompt):
    import agent_core
    assert not agent_core._prep_footage_intent(prompt)


@pytest.fixture
def native_analysis(tmp_path, monkeypatch):
    import agent_core
    import progress
    import scope
    import transcribe_native
    import transcript_search
    monkeypatch.setattr(agent_core, 'ROOT', str(tmp_path))
    monkeypatch.setattr(transcript_search, 'ROOT', str(tmp_path))
    monkeypatch.setattr(transcript_search, 'TDIR', str(tmp_path / 'data/transcripts'))
    monkeypatch.setattr(progress, 'job', lambda *a, **kw: nullcontext())
    state = {'selected': [{'name': 'clip.v2', 'path': 'C:/media/clip.v2.mp4'}], 'bin': {'clips': []}}
    monkeypatch.setattr(scope, 'resolve_state', lambda: state)
    result = {'fps': '24', 'language': 'en', 'segments': [
        {'start': '00:00:01:12', 'end': '00:00:02:00', 'text': 'hello robot', 'speaker': 'A'},
    ]}
    calls = []
    def run(name):
        calls.append(name)
        return result
    monkeypatch.setattr(transcribe_native, 'run', run)
    return agent_core, transcript_search, state, result, calls


def test_native_transcript_is_searchable_with_string_fps_and_dotted_name(native_analysis):
    core, search, _, _, calls = native_analysis
    assert '1 clip(s) transcribed' in core._run_ai_clip_analysis()
    transcript = search.get_transcript('clip.v2.mp4')
    assert transcript['source'] == 'resolve_native'
    assert transcript['segments'][0]['start_s'] == 1.5
    assert transcript['segments'][0]['speaker'] == 'A'
    assert calls == ['clip.v2']


def test_native_transcript_priority_below_human_above_whisper(native_analysis):
    core, search, _, _, _ = native_analysis
    core._run_ai_clip_analysis()
    directory = Path(search.TDIR)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'clip.v2.json').write_text(json.dumps({'source': 'whisper', 'segments': []}))
    assert search.get_transcript('clip.v2.mp4')['source'] == 'resolve_native'
    (directory / 'clip.v2.srt').write_text('1\n00:00:01,000 --> 00:00:02,000\nHuman correction\n')
    assert search.get_transcript('clip.v2.mp4')['source'] == 'resolve_srt'


def test_invalid_native_timestamps_do_not_replace_valid_cache(native_analysis):
    core, search, _, result, _ = native_analysis
    core._run_ai_clip_analysis()
    path = Path(core.ROOT) / 'data/resolve_ai/clip.v2.json'
    previous = path.read_text()
    result['segments'][0]['start'] = 'invalid'
    assert 'failed' in core._run_ai_clip_analysis()
    assert path.read_text() == previous


def test_selected_scope_never_falls_back_to_unselected_bin(native_analysis):
    core, _, state, _, calls = native_analysis
    state['selected'] = []
    state['bin']['clips'] = [{'name': 'unselected.mp4'}]
    core._run_ai_clip_analysis(source='selected')
    assert calls == []


def test_native_batch_limit_is_preserved(native_analysis):
    core, _, state, _, calls = native_analysis
    state['selected'] = [{'name': f'clip{i}.mp4'} for i in range(6)]
    assert 'too many' in core._run_ai_clip_analysis()
    assert calls == []
