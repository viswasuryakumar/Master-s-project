import json
from pathlib import Path
import pytest
from experiments.sweeps import expand_sweep
from experiments.progress import collect_progress


@pytest.fixture
def plan(tmp_path):
    return expand_sweep({'base': {'epochs': [1, 0, 0, 0]}, 'grid': {'seed': [17, 42]}},
                        tmp_path, tmp_path / 'runs')


def save(plan, index=0, metadata=None):
    row = plan['runs'][index]
    output = Path(row['settings']['output_dir'])
    output.mkdir(parents=True)
    value = {**row['settings'], 'stages': [{'stage': 'llama', 'history': [
        {'epoch': 1, 'loss': 1.2, 'optimizer_updates': 2, 'target_tokens': 10}]}]}
    (output / 'training.json').write_text(json.dumps(value if metadata is None else metadata))
    return output


def test_pending_does_not_create_outputs(plan):
    result = collect_progress(plan)
    assert result['states']['pending'] == 2
    assert result['expected_epochs'] == 2
    assert not Path(plan['output_root']).exists()


def test_history_recorded_and_totals(plan):
    save(plan)
    result = collect_progress(plan)
    assert result['states']['history_recorded'] == 1
    assert result['recorded_epochs'] == 1
    assert result['optimizer_updates'] == 2
    assert result['target_tokens'] == 10


def test_output_without_history_is_not_running_or_complete(plan):
    Path(plan['runs'][0]['settings']['output_dir']).mkdir(parents=True)
    assert collect_progress(plan)['runs'][0]['status'] == 'output_present'


def test_empty_metadata_is_incomplete(plan):
    save(plan, metadata={})
    row = collect_progress(plan)['runs'][0]
    assert row['status'] == 'incomplete_history'
    assert row['issues']


def test_wrong_seed_is_visible(plan):
    output = save(plan)
    metadata = json.loads((output / 'training.json').read_text())
    metadata['seed'] = 999
    (output / 'training.json').write_text(json.dumps(metadata))
    assert collect_progress(plan)['runs'][0]['status'] == 'configuration_mismatch'


def test_one_bad_history_does_not_hide_other_runs(plan):
    output = save(plan)
    (output / 'training.json').write_text('{')
    save(plan, 1)
    result = collect_progress(plan)
    assert result['states']['invalid_history'] == 1
    assert result['states']['history_recorded'] == 1


def test_history_symlink_rejected(plan, tmp_path):
    output = save(plan)
    (output / 'training.json').unlink()
    outside = tmp_path / 'outside.json'
    outside.write_text('{}')
    (output / 'training.json').symlink_to(outside)
    assert collect_progress(plan)['runs'][0]['status'] == 'invalid_history'


def test_output_cannot_escape_allowed_root(plan, tmp_path):
    with pytest.raises(ValueError, match='permitted'):
        collect_progress(plan, allowed_output_root=tmp_path / 'other')


def test_modified_config_is_rejected(plan):
    plan['runs'][0]['settings']['seed'] = 99
    with pytest.raises(ValueError, match='fingerprint'):
        collect_progress(plan)


def test_duplicate_ids_are_rejected(plan):
    plan['runs'][1]['id'] = plan['runs'][0]['id']
    with pytest.raises(ValueError, match='unique'):
        collect_progress(plan)


def test_invalid_schema():
    with pytest.raises(ValueError):
        collect_progress({})


def test_output_symlink_inside_permitted_root_is_rejected(plan):
    output = save(plan, index=1)
    first = Path(plan['runs'][0]['settings']['output_dir'])
    first.symlink_to(output, target_is_directory=True)
    assert collect_progress(plan)['runs'][0]['status'] == 'invalid_history'


def test_missing_planned_epoch_is_incomplete(plan):
    output = save(plan)
    metadata = json.loads((output / 'training.json').read_text())
    metadata['stages'] = []
    (output / 'training.json').write_text(json.dumps(metadata))
    assert collect_progress(plan)['runs'][0]['status'] == 'incomplete_history'
