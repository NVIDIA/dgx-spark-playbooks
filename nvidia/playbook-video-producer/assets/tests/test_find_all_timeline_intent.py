"""'Find moments with X and put them on a timeline called Y' must reach the find-all tool, not the top-3 search."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ('', 'tools', 'surfaces', 'resolve_bridge'):
    sys.path.insert(0, os.path.join(ROOT, sub))
import agent_core  # noqa: E402


@pytest.mark.parametrize('text, query, name', [
    ('Find moments with laptops and put them in a timeline called Laptops', 'laptops', 'Laptops'),
    ('find all moments with jensen and put them on a timeline', 'jensen', None),
    ('Find every clip with robots and put them on a timeline called Robots', 'robots', 'Robots'),
    ('find clips showing the golden gate bridge and place them on a new timeline named Bridge', 'the golden gate bridge', 'Bridge'),
])
def test_plural_or_every_requests_route_to_find_all(text, query, name):
    assert agent_core._find_all_timeline_intent(text) == (query, name, True)


@pytest.mark.parametrize('text', [
    'find the moment with the robot',                       # a single moment: the normal top-n search
    'find moments with laptops',                            # no timeline asked for
    'put them on a timeline called Laptops',                # handled by the make-reel route
    'find where they say jensen and put it on a timeline',
])
def test_other_requests_are_not_routed_here(text):
    assert agent_core._find_all_timeline_intent(text)[2] is False
