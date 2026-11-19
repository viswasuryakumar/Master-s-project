import csv
import io
import json
from pathlib import Path
import pytest
from experiments.sweeps import expand_sweep
from experiments.progress import collect_progress
from experiments.progress_cli import main, progress_csv


@pytest.fixture
def plan_file(tmp_path):
    plan = expand_sweep({}, tmp_path, tmp_path / 'runs')
    path = tmp_path / 'plan.json'
    path.write_text(json.dumps(plan))
    return path, plan


def test_pending_is_not_an_error(plan_file, capsys):
    path, _ = plan_file
    assert main([str(path)]) == 0
    assert json.loads(capsys.readouterr().out)['states']['pending'] == 1


def test_bad_history_returns_one(plan_file, capsys):
    path, plan = plan_file
    output = Path(plan['runs'][0]['settings']['output_dir'])
    output.mkdir(parents=True)
    (output / 'training.json').write_text('invalid')
    assert main([str(path)]) == 1
    assert json.loads(capsys.readouterr().out)['states']['invalid_history'] == 1


def test_csv_export(plan_file):
    path, _ = plan_file
    output = path.parent / 'reports/progress.csv'
    assert main([str(path), '--format', 'csv', '--output', str(output)]) == 0
    rows = list(csv.DictReader(io.StringIO(output.read_text())))
    assert rows[0]['status'] == 'pending'
    assert list(output.parent.iterdir()) == [output]


def test_csv_formula_is_escaped(plan_file):
    _, plan = plan_file
    report = collect_progress(plan)
    report['runs'][0]['id'] = '=HYPERLINK("x")'
    rows = list(csv.DictReader(io.StringIO(progress_csv(report))))
    assert rows[0]['run'].startswith("'=")


def test_plan_cannot_be_overwritten(plan_file):
    path, _ = plan_file
    before = path.read_bytes()
    with pytest.raises(SystemExit):
        main([str(path), '--output', str(path)])
    assert path.read_bytes() == before


def test_output_must_not_be_in_run_directory(plan_file):
    path, plan = plan_file
    output = Path(plan['runs'][0]['settings']['output_dir']) / 'progress.json'
    with pytest.raises(SystemExit):
        main([str(path), '--output', str(output)])
    assert not output.exists()


def test_existing_report_is_preserved(plan_file):
    path, _ = plan_file
    output = path.parent / 'existing.json'
    output.write_text('preserve')
    with pytest.raises(SystemExit):
        main([str(path), '--output', str(output)])
    assert output.read_text() == 'preserve'
