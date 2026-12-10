"""One alias, several canonicals: 'jensen' = man in a leather jacket AND man with grey hair."""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import transcript_search as ts  # noqa: E402


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(ts, 'ALIAS_PATH', str(tmp_path / 'name_aliases.json'))
    monkeypatch.setattr(ts, 'ALIAS_LOG_PATH', str(tmp_path / 'name_aliases.log'))
    return tmp_path


def test_a_second_canonical_is_added_not_overwritten(store):
    ts.add_alias('Jensen', 'man in a leather jacket')
    ts.add_alias('jensen', 'man with grey hair')
    ts.add_alias('jensen', 'Man With Grey Hair')              # repeat (any case) is ignored
    assert ts.load_aliases() == {'jensen': ['man in a leather jacket', 'man with grey hair']}


def test_old_single_string_files_still_load(store):
    (store / 'name_aliases.json').write_text(json.dumps({'reachy': 'rechi'}), encoding='utf-8')
    assert ts.load_aliases() == {'reachy': ['rechi']}
    ts.add_alias('reachy', 'ritchie')
    assert ts.load_aliases()['reachy'] == ['rechi', 'ritchie']


def test_remove_one_canonical_or_all(store):
    for c in ('a leather jacket', 'grey hair', 'the person'):
        ts.add_alias('jensen', c)
    assert ts.remove_alias('jensen', 'grey hair') == (True, 'grey hair')
    assert ts.load_aliases()['jensen'] == ['a leather jacket', 'the person']
    assert ts.remove_alias('jensen', 'not there') == (False, None)
    ok, removed = ts.remove_alias('jensen')
    assert ok and removed == 'a leather jacket | the person' and ts.load_aliases() == {}
    assert ts.remove_alias('jensen') == (False, None)


def test_removing_the_last_canonical_drops_the_alias(store):
    ts.add_alias('jensen', 'grey hair')
    assert ts.remove_alias('jensen', 'grey hair')[0] and 'jensen' not in ts.load_aliases()


def test_expansion_covers_every_canonical(store):
    al = {'jensen': ['man in a leather jacket', 'man with grey hair']}
    q, canon = ts._apply_aliases('find Jensen speaking', al)
    assert 'leather jacket' in q and 'grey hair' in q and canon == al['jensen']
    assert ts.alias_variants('find Jensen speaking', al) == [
        'find man in a leather jacket speaking', 'find man with grey hair speaking']
    assert ts.alias_variants('find a bridge', al) == ['find a bridge']


def test_variants_are_capped(store):
    al = {'a': ['1', '2', '3'], 'b': ['4', '5', '6'], 'c': ['7', '8', '9']}
    assert len(ts.alias_variants('a b c', al, cap=8)) == 8


def test_rank_variants_takes_the_best_score_per_text(monkeypatch):
    import embed_rank
    scores = {'leather': [0.9, 0.1], 'grey': [0.2, 0.8]}
    monkeypatch.setattr(embed_rank, 'rank', lambda q, texts: next(v for k, v in scores.items() if k in q))
    assert ts.rank_variants(['man in leather', 'man with grey'], ['x', 'y']) == [0.9, 0.8]
