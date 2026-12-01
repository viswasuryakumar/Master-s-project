import json
import shlex
import pytest
from experiments.cli import main


@pytest.fixture
def config(tmp_path):
    path = tmp_path / 'experiment.json'
    path.write_text('{"dataset":"Thunderbird","seed":17}')
    return path


def test_template_can_be_loaded(capsys):
    assert main(['template']) == 0
    assert json.loads(capsys.readouterr().out)['epochs'] == [1, 1, 1, 2]


def test_inspection_contains_fingerprint_and_stages(config, capsys):
    main(['inspect', str(config)])
    report = json.loads(capsys.readouterr().out)
    assert len(report['fingerprint']) == 64
    assert report['settings']['dataset'] == 'Thunderbird'
    assert len(report['stages']) == 4


def test_command_uses_explicit_root(config, capsys):
    main(['command', str(config), '--root', str(config.parent), '--python', '/path with spaces/python'])
    argv = shlex.split(capsys.readouterr().out)
    assert argv[0] == '/path with spaces/python'
    assert argv[1] == str(config.parent / 'train.py')
    assert argv[argv.index('--seed') + 1] == '17'


def test_compare(config, tmp_path, capsys):
    other = tmp_path / 'other.json'
    other.write_text('{"dataset":"Thunderbird","seed":18}')
    main(['compare', str(config), str(other)])
    report = json.loads(capsys.readouterr().out)
    assert not report['matches']
    assert report['changes'] == [{'field': 'seed', 'left': 17, 'right': 18}]


def test_output_does_not_overwrite_input(config):
    before = config.read_bytes()
    with pytest.raises(SystemExit):
        main(['inspect', str(config), '--output', str(config)])
    assert config.read_bytes() == before


def test_atomic_report_output(config):
    output = config.parent / 'reports' / 'inspection.json'
    main(['inspect', str(config), '--output', str(output)])
    assert json.loads(output.read_text())['settings']['seed'] == 17
    assert list(output.parent.iterdir()) == [output]


def test_existing_output_is_preserved(config):
    output = config.parent / 'existing.json'
    output.write_text('preserve this')
    with pytest.raises(SystemExit):
        main(['inspect', str(config), '--output', str(output)])
    assert output.read_text() == 'preserve this'


def test_invalid_file(config):
    config.write_text('{"accumulation_steps":0}')
    with pytest.raises(SystemExit) as error:
        main(['command', str(config)])
    assert error.value.code == 2


def test_missing_input(tmp_path):
    with pytest.raises(SystemExit):
        main(['inspect', str(tmp_path / 'missing.json')])
