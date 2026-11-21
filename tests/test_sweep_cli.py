import json
from pathlib import Path
import shlex
import pytest
from experiments.config import load_config
from experiments.sweep_cli import export_bundle, main
from experiments.sweeps import expand_sweep


@pytest.fixture
def plan(tmp_path):
    return expand_sweep({'grid': {'seed': [1, 2]}}, tmp_path, tmp_path / 'training-runs')


def test_export_contains_reloadable_settings(plan, tmp_path):
    destination = tmp_path / 'review'
    result = export_bundle(plan, destination)
    assert result['run_count'] == 2
    assert not result['executes_training']
    assert json.loads((destination / 'audit.json').read_text())['passed']
    assert json.loads((destination / 'plan.json').read_text()) == plan
    configs = sorted((destination / 'configs').glob('*.json'))
    assert len(configs) == 2
    commands = (destination / 'commands.txt').read_text().splitlines()
    assert len(commands) == 2
    assert {tuple(shlex.split(command)) for command in commands} == {
        tuple(load_config(path).argv(plan['project_root'])) for path in configs}
    assert not Path(plan['output_root']).exists()


def test_existing_bundle_is_preserved(plan, tmp_path):
    destination = tmp_path / 'review'
    destination.mkdir()
    (destination / 'notes').write_text('preserve')
    with pytest.raises(ValueError, match='exists'):
        export_bundle(plan, destination)
    assert (destination / 'notes').read_text() == 'preserve'


def test_plan_with_invalid_fingerprint_cannot_export(plan, tmp_path):
    plan['runs'][0]['fingerprint'] = 'bad'
    with pytest.raises(ValueError, match='audit'):
        export_bundle(plan, tmp_path / 'review')
    assert not (tmp_path / 'review').exists()


def test_bundle_cannot_live_in_training_outputs(plan):
    with pytest.raises(ValueError, match='separately'):
        export_bundle(plan, Path(plan['output_root']) / 'review')


def test_bundle_cannot_overlap_model_inputs(plan):
    with pytest.raises(ValueError, match='input'):
        export_bundle(plan, Path(plan['project_root']) / 'models/bert-base-uncased')


def test_unsafe_identifier_is_rejected(plan, tmp_path):
    plan['runs'][0]['id'] = '../escape'
    with pytest.raises(ValueError, match='filenames'):
        export_bundle(plan, tmp_path / 'review')


def test_cli_prints_plan(tmp_path, capsys):
    specification = tmp_path / 'grid.json'
    specification.write_text('{"grid":{"seed":[1,2]}}')
    assert main(['plan', str(specification), '--root', str(tmp_path), '--output-root', str(tmp_path / 'runs')]) == 0
    assert json.loads(capsys.readouterr().out)['run_count'] == 2


def test_cli_audit_exit_code(plan, tmp_path, capsys):
    path = tmp_path / 'plan.json'
    path.write_text(json.dumps(plan))
    assert main(['audit', str(path)]) == 0
    capsys.readouterr()
    plan['run_count'] = 100
    path.write_text(json.dumps(plan))
    assert main(['audit', str(path)]) == 1
    assert not json.loads(capsys.readouterr().out)['passed']


def test_cli_exports_bundle(tmp_path, capsys):
    specification = tmp_path / 'grid.json'
    specification.write_text('{}')
    destination = tmp_path / 'review'
    assert main(['plan', str(specification), '--root', str(tmp_path), '--output-root', str(tmp_path / 'runs'),
                 '--bundle', str(destination)]) == 0
    assert json.loads(capsys.readouterr().out)['run_count'] == 1
    assert (destination / 'commands.txt').exists()


def test_bad_json_returns_two(tmp_path):
    path = tmp_path / 'bad.json'
    path.write_text('{')
    with pytest.raises(SystemExit) as error:
        main(['audit', str(path)])
    assert error.value.code == 2
