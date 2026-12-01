import json
import pytest
from experiments.config import TrainingConfig
from experiments.preflight import preflight, main


@pytest.fixture
def root(tmp_path):
    (tmp_path / 'train.py').write_text('')
    data = tmp_path / 'data/Liberty/train.csv'
    data.parent.mkdir(parents=True)
    data.write_text('Content,Label\na,0\nb,1\n')
    for relative in ('models/bert-base-uncased', 'models/Meta-Llama-3-8B'):
        path = tmp_path / relative
        path.mkdir(parents=True)
        (path / 'config.json').write_text('{}')
    return tmp_path


def check(report, name):
    return next(row for row in report['checks'] if row['check'] == name)


def test_present_inputs_do_not_claim_runtime_readiness(root):
    report = preflight(TrainingConfig(), root)
    assert report['status'] == 'checks_passed'
    assert not report['model_loaded']
    assert check(report, 'runtime')['status'] == 'warning'
    assert not (root / 'outputs').exists()


def test_missing_csv_is_blocked(root):
    (root / 'data/Liberty/train.csv').unlink()
    report = preflight(TrainingConfig(), root)
    assert report['status'] == 'blocked'
    assert check(report, 'training_csv')['status'] == 'failed'


@pytest.mark.parametrize('text', ['Content,Label\n', 'Content,Wrong\na,0\n', 'Content,Label,Label\na,0,0\n'])
def test_header_and_empty_data(root, text):
    (root / 'data/Liberty/train.csv').write_text(text)
    assert check(preflight(TrainingConfig(), root), 'training_csv')['status'] == 'failed'


def test_bom_and_quoted_content_are_supported(root):
    (root / 'data/Liberty/train.csv').write_text('\ufeffContent,Label\n"first, message",0\n')
    assert check(preflight(TrainingConfig(), root), 'training_csv')['status'] == 'passed'


def test_missing_model_configuration(root):
    (root / 'models/bert-base-uncased/config.json').unlink()
    assert check(preflight(TrainingConfig(), root), 'bert_path')['status'] == 'failed'


def test_existing_output_is_preserved(root):
    output = root / 'outputs/training/Liberty'
    output.mkdir(parents=True)
    sentinel = output / 'training.json'
    sentinel.write_text('preserve')
    assert check(preflight(TrainingConfig(), root), 'output_directory')['status'] == 'failed'
    assert sentinel.read_text() == 'preserve'


@pytest.mark.parametrize('output', ['data', 'data/Liberty/train.csv', 'models/bert-base-uncased/new-run'])
def test_output_overlap_is_blocked(root, output):
    config = TrainingConfig.from_dict({'output_dir': output})
    assert check(preflight(config, root), 'output_directory')['status'] == 'failed'


def test_missing_checkpoint_is_blocked(root):
    config = TrainingConfig.from_dict({'checkpoint': 'missing-checkpoint'})
    assert check(preflight(config, root), 'checkpoint')['status'] == 'failed'


def test_missing_entry_point(root):
    (root / 'train.py').unlink()
    assert check(preflight(TrainingConfig(), root), 'entry_point')['status'] == 'failed'


def test_cli_exit_status(root, capsys):
    path = root / 'config.json'
    path.write_text('{}')
    assert main([str(path), '--root', str(root)]) == 0
    assert json.loads(capsys.readouterr().out)['status'] == 'checks_passed'
    (root / 'data/Liberty/train.csv').unlink()
    assert main([str(path), '--root', str(root)]) == 1


def test_invalid_configuration_returns_two(root):
    path = root / 'config.json'
    path.write_text('{"seed":-1}')
    with pytest.raises(SystemExit) as error:
        main([str(path), '--root', str(root)])
    assert error.value.code == 2
