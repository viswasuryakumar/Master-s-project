import copy
import json
import pytest
from experiments.config import TrainingConfig
from experiments.sweeps import expand_sweep


def expand(tmp_path, spec, **kwargs):
    return expand_sweep(spec, tmp_path, tmp_path / 'outputs/sweeps', **kwargs)


def test_cartesian_product(tmp_path):
    result = expand(tmp_path, {'grid': {'seed': [1, 2], 'batch_size': [2, 4]}})
    assert result['run_count'] == 4
    assert {(row['settings']['seed'], row['settings']['batch_size']) for row in result['runs']} == {(1, 2), (1, 4), (2, 2), (2, 4)}
    assert len({row['settings']['output_dir'] for row in result['runs']}) == 4


def test_empty_grid_produces_baseline(tmp_path):
    result = expand(tmp_path, {})
    assert result['run_count'] == 1
    assert result['runs'][0]['settings']['dataset'] == 'Liberty'
    assert result['executes_training'] is False


def test_axis_key_order_does_not_change_plan(tmp_path):
    a = expand(tmp_path, {'grid': {'seed': [1, 2], 'batch_size': [2, 4]}})
    b = expand(tmp_path, {'grid': {'batch_size': [2, 4], 'seed': [1, 2]}})
    assert a == b


def test_stage_vectors_are_single_axis_values(tmp_path):
    result = expand(tmp_path, {'grid': {'epochs': [[1, 0, 0, 0], [0, 1, 0, 0]]}})
    assert result['run_count'] == 2
    assert result['runs'][0]['settings']['epochs'] == [1, 0, 0, 0]


def test_settings_reconstruct_and_match_fingerprint(tmp_path):
    row = expand(tmp_path, {})['runs'][0]
    config = TrainingConfig.from_dict(row['settings'])
    assert config.fingerprint() == row['fingerprint']
    assert config.command(tmp_path) == row['command']


def test_duplicate_axis_values_fail(tmp_path):
    with pytest.raises(ValueError, match='duplicate'):
        expand(tmp_path, {'grid': {'seed': [1, 1]}})


def test_resolved_path_aliases_fail_as_duplicates(tmp_path):
    with pytest.raises(ValueError, match='duplicate'):
        expand(tmp_path, {'grid': {'data': ['data/train.csv', './data/train.csv']}})


def test_limit_is_checked_before_expansion(tmp_path):
    with pytest.raises(ValueError, match='limit'):
        expand(tmp_path, {'grid': {'seed': list(range(1000)), 'batch_size': [1, 2]}})


@pytest.mark.parametrize('spec', [[], {'extra': 1}, {'grid': []}, {'base': []},
                                 {'grid': {'seed': []}}, {'grid': {'seed': 1}},
                                 {'grid': {'unknown': [1]}}, {'base': {'output_dir': 'elsewhere'}},
                                 {'grid': {'output_dir': ['a', 'b']}}, {'grid': {'seed': [-1]}}])
def test_invalid_sweep(tmp_path, spec):
    with pytest.raises(ValueError):
        expand(tmp_path, spec)


def test_input_is_unchanged_and_result_is_json_safe(tmp_path):
    spec = {'base': {'dataset': 'HDFS'}, 'grid': {'seed': [1, 2]}}
    before = copy.deepcopy(spec)
    report = expand(tmp_path, spec)
    assert spec == before
    json.dumps(report, allow_nan=False)
    assert not (tmp_path / 'outputs').exists()
