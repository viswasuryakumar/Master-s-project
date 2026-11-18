import copy
import pytest
from experiments.config import TrainingConfig
from experiments.sweeps import expand_sweep
from experiments.plan_audit import audit_plan


@pytest.fixture
def plan(tmp_path):
    return expand_sweep({'grid': {'seed': [1, 2]}}, tmp_path, tmp_path / 'outputs/sweeps')


def codes(plan):
    return {row['code'] for row in audit_plan(plan)['issues']}


def set_output(plan, index, output):
    row = plan['runs'][index]
    row['settings']['output_dir'] = str(output)
    config = TrainingConfig.from_dict(row['settings'])
    row['fingerprint'] = config.fingerprint()
    row['command'] = config.command(plan['project_root'])


def test_clean_plan_passes_without_creating_files(plan, tmp_path):
    assert audit_plan(plan)['passed']
    assert not (tmp_path / 'outputs').exists()


def test_equal_outputs_fail(plan):
    set_output(plan, 1, plan['runs'][0]['settings']['output_dir'])
    assert 'output_collision' in codes(plan)


def test_nested_output_collision(plan):
    set_output(plan, 1, plan['runs'][0]['settings']['output_dir'] + '/child')
    assert 'output_collision' in codes(plan)


def test_output_cannot_overlap_another_run_input(plan):
    plan['runs'][1]['settings']['data'] = plan['runs'][0]['settings']['output_dir'] + '/train.csv'
    assert 'input_overlap' in codes(plan)


def test_tampered_settings_and_commands(plan):
    plan['runs'][0]['settings']['seed'] = 9
    assert {'fingerprint_mismatch', 'command_mismatch'} <= codes(plan)


def test_duplicate_names(plan):
    plan['runs'][1]['id'] = plan['runs'][0]['id']
    assert 'duplicate_id' in codes(plan)


def test_outside_output_root(plan, tmp_path):
    set_output(plan, 0, tmp_path / 'outside')
    assert 'outside_output_root' in codes(plan)


def test_existing_output_is_not_overwritten(plan):
    from pathlib import Path
    output = Path(plan['runs'][0]['settings']['output_dir'])
    output.mkdir(parents=True)
    (output / 'training.json').write_text('preserve')
    assert 'output_not_empty' in codes(plan)
    assert (output / 'training.json').read_text() == 'preserve'


def test_count_mismatch(plan):
    plan['run_count'] = 3
    assert 'run_count_mismatch' in codes(plan)


def test_empty_plan(plan):
    plan['runs'] = []
    plan['run_count'] = 0
    assert 'empty_plan' in codes(plan)


def test_audit_does_not_mutate_plan(plan):
    before = copy.deepcopy(plan)
    audit_plan(plan)
    assert plan == before


@pytest.mark.parametrize('plan', [[], {}, {'schema_version': 2}, {'schema_version': 1, 'runs': None}])
def test_invalid_plan(plan):
    with pytest.raises(ValueError):
        audit_plan(plan)
