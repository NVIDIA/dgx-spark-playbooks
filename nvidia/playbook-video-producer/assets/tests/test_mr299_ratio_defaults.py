"""Hermes represents an omitted optional ratio with an empty string."""
from pathlib import Path
import sys
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
for directory in ('tools', 'surfaces', 'resolve_bridge'):
    sys.path.insert(0, str(ROOT / directory))


@pytest.mark.parametrize('fast', [False, True])
@pytest.mark.parametrize('ratio', [None, '', 'all ratios'])
def test_optional_ratio_forms_queue_all_five_formats(monkeypatch, fast, ratio):
    import agent_core
    import delivery_state
    import progress
    import reframe_all_tracked as bridge
    seen = []
    def create(*args, **kwargs):
        seen.append(kwargs['ratios'])
        return {'_clip': 'Bridge', **{f'Bridge_{r}': {'timeline': f'Bridge_{r}'} for r, h in kwargs['ratios']}}
    monkeypatch.setattr(bridge, 'reframe_all', create)
    monkeypatch.setattr(bridge, 'reframe_all_nested', create)
    monkeypatch.setattr(delivery_state, 'current_project', lambda: 'project')
    queue = Mock()
    monkeypatch.setattr(delivery_state, 'enqueue', queue)
    monkeypatch.setattr(progress, 'seed', lambda *a, **k: None)
    monkeypatch.setattr(progress, 'finalize', lambda *a, **k: None)
    fn = agent_core._reframe_all_ratios_fast if fast else agent_core._reframe_all_ratios
    result = fn(timeline_name='Bridge', ratio=ratio)
    assert '5 format' in result
    assert seen == [bridge.RATIOS]
    assert queue.call_count == 5
