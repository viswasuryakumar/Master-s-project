import copy
import json
import pytest
from evaluation.training_compare import compare_training, CONFIG_FIELDS


def metadata(losses=(2, 1), stage='all'):
    return {'dataset': 'Liberty', 'stages': [{'stage': stage, 'history': [
        {'epoch': index, 'loss': loss, 'optimizer_updates': 3, 'target_tokens': 10,
         'class_token_accuracy': None} for index, loss in enumerate(losses, 1)]}]}


def test_loss_deltas_have_right_minus_left_direction():
    result = compare_training(metadata(), metadata((3, .5)))
    stage = result['stages'][0]
    assert stage['last_loss_delta'] == -.5
    assert [row['loss_delta'] for row in stage['epochs']] == [1, -.5]
    assert stage['common_epochs'] == 2


def test_unequal_epoch_counts_preserve_missing_side():
    result = compare_training(metadata((2,)), metadata())
    row = result['stages'][0]['epochs'][1]
    assert row['left'] is None
    assert row['right']['epoch'] == 2
    assert row['loss_delta'] is None
    assert result['totals_delta']['total_epochs'] == 1


def test_disjoint_stages_are_not_compared():
    result = compare_training(metadata(stage='llama'), metadata(stage='projector'))
    assert [row['presence'] for row in result['stages']] == ['left_only', 'right_only']
    assert all(row['last_loss_delta'] is None for row in result['stages'])


def test_missing_config_never_claims_match():
    result = compare_training(metadata(), metadata())
    assert not result['recorded_configuration_matches']
    assert 'batch_size' in result['missing_fields']
    assert 'dataset' not in result['missing_fields']


def test_recorded_settings_must_all_match():
    a = metadata()
    a.update({key: 'recorded' for key in CONFIG_FIELDS})
    a['epochs'] = [0, 0, 0, 2]
    a['checkpoint'] = None
    b = copy.deepcopy(a)
    assert compare_training(a, b)['recorded_configuration_matches']
    b['batch_size'] = 8
    assert compare_training(a, b)['different_fields'] == ['batch_size']


def test_empty_history_is_json_safe():
    result = compare_training({}, {})
    assert result['stages'] == []
    assert result['totals_delta']['total_target_tokens'] == 0
    json.dumps(result, allow_nan=False)


def test_optional_training_token_accuracy():
    a, b = metadata(), metadata()
    a['stages'][0]['history'][0]['class_token_accuracy'] = .25
    b['stages'][0]['history'][0]['class_token_accuracy'] = .75
    epochs = compare_training(a, b)['stages'][0]['epochs']
    assert epochs[0]['class_token_accuracy_delta'] == .5
    assert epochs[1]['class_token_accuracy_delta'] is None


def test_inputs_are_not_mutated():
    a, b = metadata(), metadata((3,))
    before = copy.deepcopy((a, b))
    compare_training(a, b)
    assert (a, b) == before


@pytest.mark.parametrize('bad', [[], {'stages': None}, {'stages': [{}]},
                                {'stages': [{'stage': 'all', 'history': [{'loss': 0}]}]}])
def test_malformed_history(bad):
    with pytest.raises(ValueError):
        compare_training(bad, metadata())
