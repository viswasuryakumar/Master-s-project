import json
import shlex
import pytest
from experiments.config import TrainingConfig, compare_configs, load_config


def test_defaults_and_stage_plan():
    config = TrainingConfig.from_dict({})
    assert config.batch_size == 4
    assert [row['stage'] for row in config.stage_plan()] == ['llama', 'projector', 'projector_bert', 'all']
    assert config.stage_plan()[-1]['epochs'] == 2


def test_lists_become_immutable_stage_settings():
    values = [1, 0, 0, 0]
    config = TrainingConfig.from_dict({'epochs': values})
    values[0] = 10
    assert config.epochs == (1, 0, 0, 0)
    assert not config.stage_plan()[1]['enabled']


def test_round_trip(tmp_path):
    config = TrainingConfig.from_dict({'dataset': 'BGL', 'seed': 17})
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(config.to_dict()))
    assert load_config(path) == config
    assert config.fingerprint() == load_config(path).fingerprint()


def test_fingerprint_changes_with_settings():
    assert TrainingConfig().fingerprint() != TrainingConfig(seed=1).fingerprint()


def test_paths_resolve_from_explicit_root(tmp_path):
    settings = TrainingConfig().resolved(tmp_path)
    assert settings['data'] == str(tmp_path / 'data/Liberty/train.csv')
    assert settings['output_dir'] == str(tmp_path / 'outputs/training/Liberty')


def test_shell_metacharacters_are_quoted_not_executed(tmp_path):
    config = TrainingConfig.from_dict({'data': 'data/$(touch BAD); with spaces.csv'})
    command = config.command(tmp_path)
    assert shlex.split(command) == config.argv(tmp_path)
    assert not (tmp_path / 'BAD').exists()


def test_argv_contains_four_values_and_no_none(tmp_path):
    argv = TrainingConfig().argv(tmp_path)
    position = argv.index('--epochs')
    assert argv[position + 1:position + 5] == ['1', '1', '1', '2']
    assert '--checkpoint' not in argv
    assert argv[argv.index('--batch-size') + 1] == '4'


def test_config_difference_is_deterministic():
    rows = compare_configs(TrainingConfig(), TrainingConfig(seed=1, dataset='HDFS'))
    assert [row['field'] for row in rows] == ['dataset', 'seed']


@pytest.mark.parametrize('settings', [
    {'batch_size': True}, {'batch_size': 0}, {'seed': -1}, {'seed': 2 ** 32},
    {'epochs': [0, 0, 0, 0]}, {'epochs': [1, 2]}, {'epochs': [1, 0, 0, False]},
    {'learning_rates': [1, 1, 1, float('nan')]}, {'learning_rates': [0, 1, 1, 1]},
    {'minority_ratio': 1}, {'minority_ratio': True}, {'dataset': 'unknown'},
    {'device': 'invalid'}, {'data': ''}, {'bert_path': None}, {'typo': 1},
    {'max_samples': -1}, {'max_seq_len': 0},
])
def test_invalid_configuration(settings):
    with pytest.raises(ValueError):
        TrainingConfig.from_dict(settings)


def test_non_object_rejected():
    with pytest.raises(ValueError):
        TrainingConfig.from_dict([])


def test_generated_options_match_training_parser(tmp_path):
    import ast
    from pathlib import Path
    source = Path(__file__).resolve().parents[1] / 'train.py'
    tree = ast.parse(source.read_text())
    supported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument':
            supported.update(arg.value for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str))
    arguments = TrainingConfig().argv(tmp_path)
    generated = {item for item in arguments[2:] if item.startswith('--')}
    assert generated <= supported
