import csv
import io
import json
import pytest
from evaluation.training_report import main


@pytest.fixture
def inputs(tmp_path):
    a, b = tmp_path / 'left.json', tmp_path / 'right.json'
    a.write_text('{"dataset":"Liberty","stages":[]}')
    b.write_text('{"dataset":"BGL","stages":[]}')
    return a, b


def test_summary_stdout(inputs, capsys):
    assert main([str(inputs[0])]) == 0
    assert json.loads(capsys.readouterr().out)['dataset'] == 'Liberty'


def test_comparison_stdout(inputs, capsys):
    assert main([str(inputs[0]), '--compare', str(inputs[1])]) == 0
    assert json.loads(capsys.readouterr().out)['different_fields'] == ['dataset']


@pytest.mark.parametrize('index', [0, 1])
def test_inputs_cannot_be_overwritten(inputs, index):
    before = inputs[index].read_bytes()
    with pytest.raises(SystemExit) as error:
        main([str(inputs[0]), '--compare', str(inputs[1]), '--output', str(inputs[index])])
    assert error.value.code == 2
    assert inputs[index].read_bytes() == before


def test_json_nested_output(inputs):
    path = inputs[0].parent / 'reports' / 'result.json'
    main([str(inputs[0]), '--output', str(path)])
    assert json.loads(path.read_text())['status'] == 'empty'
    assert list(path.parent.iterdir()) == [path]


def test_csv_export(inputs):
    path = inputs[0].parent / 'reports' / 'result.csv'
    main([str(inputs[0]), '--format', 'csv', '--output', str(path)])
    rows = dict(list(csv.reader(io.StringIO(path.read_text())))[1:])
    assert rows['dataset'] == 'Liberty'
    assert rows['total_epochs'] == '0'


def test_malformed_json(inputs):
    inputs[0].write_text('{')
    with pytest.raises(SystemExit) as error:
        main([str(inputs[0])])
    assert error.value.code == 2


def test_missing_input(tmp_path):
    with pytest.raises(SystemExit):
        main([str(tmp_path / 'missing.json')])
