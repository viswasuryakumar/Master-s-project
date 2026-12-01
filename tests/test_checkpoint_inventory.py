import csv
import io
import json

import pytest

from evaluation.artifacts import REQUIRED_FILES
from evaluation.inventory import checkpoint_inventory, inventory_csv, main


def checkpoint(root, name='ft_model_Liberty'):
    directory = root / name
    for relative in REQUIRED_FILES:
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'payload')
    return directory


def test_complete_inventory_and_extension_totals(tmp_path):
    checkpoint(tmp_path)
    result = checkpoint_inventory(tmp_path)
    assert result['checkpoint_count'] == 1
    row = result['checkpoints'][0]
    assert row['status'] == 'files_present'
    assert row['file_count'] == 5
    assert row['total_bytes'] == 35
    assert row['extensions']['.safetensors'] == {'files': 2, 'bytes': 14}
    assert row['structure'] is None
    assert result['model_loaded'] is False


def test_only_checkpoint_directories_are_selected(tmp_path):
    checkpoint(tmp_path)
    (tmp_path / 'unrelated').mkdir()
    (tmp_path / 'ft_model_file').touch()
    assert checkpoint_inventory(tmp_path)['checkpoint_count'] == 1


def test_incomplete_directory_is_visible(tmp_path):
    directory = checkpoint(tmp_path)
    (directory / 'projector.pt').unlink()
    row = checkpoint_inventory(tmp_path)['checkpoints'][0]
    assert row['status'] == 'incomplete'
    assert row['missing_required'] == ['projector.pt']


def test_structural_inspection_is_explicit(tmp_path):
    checkpoint(tmp_path)
    row = checkpoint_inventory(tmp_path, True)['checkpoints'][0]
    assert row['status'] == 'invalid_structure'
    assert row['structure']['issues']
    assert row['structure']['projector']['contents_inspected'] is False


def test_symlink_does_not_escape_inventory(tmp_path):
    directory = checkpoint(tmp_path)
    (directory / 'link').symlink_to(tmp_path)
    assert checkpoint_inventory(tmp_path)['checkpoints'][0]['status'] == 'unreadable'


def test_one_bad_checkpoint_does_not_hide_others(tmp_path):
    a = checkpoint(tmp_path, 'ft_model_A')
    checkpoint(tmp_path, 'ft_model_B')
    (a / 'link').symlink_to(tmp_path)
    rows = checkpoint_inventory(tmp_path)['checkpoints']
    assert [row['status'] for row in rows] == ['unreadable', 'files_present']


def test_csv_round_trip_with_quoted_name(tmp_path):
    checkpoint(tmp_path, 'ft_model_"quoted, name"')
    rows = list(csv.DictReader(io.StringIO(inventory_csv(checkpoint_inventory(tmp_path)))))
    assert rows[0]['checkpoint'] == 'ft_model_"quoted, name"'
    assert rows[0]['files'] == '5'


def test_empty_root_is_valid(tmp_path):
    assert checkpoint_inventory(tmp_path)['checkpoints'] == []


def test_missing_root(tmp_path):
    with pytest.raises(ValueError):
        checkpoint_inventory(tmp_path / 'absent')


def test_cli_json_stdout(tmp_path, capsys):
    checkpoint(tmp_path)
    assert main([str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)['checkpoint_count'] == 1


def test_cli_csv_file_and_exit_status(tmp_path):
    directory = checkpoint(tmp_path)
    (directory / 'projector.pt').unlink()
    output = tmp_path / 'reports' / 'inventory.csv'
    assert main([str(tmp_path), '--format', 'csv', '--output', str(output)]) == 1
    assert 'incomplete' in output.read_text()
    assert list(output.parent.iterdir()) == [output]


def test_report_cannot_overwrite_checkpoint_file(tmp_path):
    directory = checkpoint(tmp_path)
    path = directory / 'projector.pt'
    with pytest.raises(SystemExit):
        main([str(tmp_path), '--output', str(path)])
    assert path.read_bytes() == b'payload'
