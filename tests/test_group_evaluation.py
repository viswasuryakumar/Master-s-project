import json

import pytest

from evaluation.groups import group_report
from evaluation.predictions import PredictionRecord


def record(group='', label=1, prediction=1, identifier='one'):
    return PredictionRecord(identifier, label, prediction, group=group)


def test_groups_keep_individual_counts_and_overall_baseline():
    result = group_report([record('a'), record('a', 0, 1), record('b', 0, 0)], 1)
    a, b = result['groups']
    assert a['confusion'] == {'tp': 1, 'fp': 1, 'tn': 0, 'fn': 0}
    assert b['metrics']['accuracy'] == 1
    assert a['delta_from_overall']['accuracy'] == pytest.approx(.5 - 2 / 3)
    assert result['metric_ranges']['accuracy']['spread'] == .5


def test_missing_group_has_its_own_coverage():
    result = group_report([record(), record('  ', None, 0), record('named')], 1)
    assert result['ungrouped']['coverage']['total'] == 2
    assert result['ungrouped']['coverage']['evaluated'] == 1
    assert result['overall']['coverage']['total'] == 3
    assert result['group_count'] == 1


def test_low_support_is_visible_but_excluded_from_ranges():
    result = group_report([record('small'), record('large'), record('large')], 2)
    assert result['eligible_groups'] == 1
    assert result['groups'][1]['eligible'] is False
    assert result['metric_ranges']['accuracy'] is None


def test_missing_outcomes_do_not_inflate_support():
    result = group_report([record('a', None, 0), record('a', 1, None)], 1)
    assert not result['groups'][0]['eligible']
    assert result['groups'][0]['metrics']['accuracy'] is None
    assert result['groups'][0]['coverage']['excluded'] == 2


def test_empty_input_is_json_safe():
    result = group_report(iter([]))
    assert result['groups'] == []
    assert result['overall']['coverage']['total'] == 0
    json.dumps(result, allow_nan=False)


def test_names_are_preserved_and_sorted():
    result = group_report([record('b'), record('a '), record('a'), record('<script>')])
    assert [row['group'] for row in result['groups']] == ['<script>', 'a', 'a ', 'b']


def test_group_limit_fails_instead_of_dropping_records():
    with pytest.raises(ValueError, match='distinct groups'):
        group_report([record('a'), record('b')], maximum_groups=1)


@pytest.mark.parametrize('value', [0, -1, True, 1.5, '2'])
def test_support_requires_positive_integer(value):
    with pytest.raises(ValueError):
        group_report([], minimum_support=value)


@pytest.mark.parametrize('value', [0, 1001, False, 2.5])
def test_group_limit_validation(value):
    with pytest.raises(ValueError):
        group_report([], maximum_groups=value)


def test_one_pass_iterable():
    class Once:
        used = False

        def __iter__(self):
            assert not self.used
            self.used = True
            yield record('a')
    assert group_report(Once(), 1)['eligible_groups'] == 1


def test_undefined_precision_excluded_from_range():
    result = group_report([record('a', 0, 0), record('b', 1, 1)], 1)
    assert result['metric_ranges']['precision'] is None
    assert result['metric_ranges']['accuracy']['spread'] == 0
