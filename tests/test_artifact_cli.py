import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from evaluation.artifact_cli import main


@pytest.fixture
def paths(tmp_path):
    checkpoint = tmp_path / 'checkpoint'
    checkpoint.mkdir()
    (checkpoint / 'weights.pt').write_bytes(b'not executable')
    return checkpoint, tmp_path / 'manifest.json'


def test_create_and_verify(paths, capsys):
    checkpoint, manifest = paths
    assert main(['create', str(checkpoint), '--output', str(manifest)]) == 0
    assert main(['verify', str(checkpoint), str(manifest)]) == 0
    assert json.loads(capsys.readouterr().out)['verified']


def test_mismatch_returns_one(paths, capsys):
    checkpoint, manifest = paths
    main(['create', str(checkpoint), '--output', str(manifest)])
    (checkpoint / 'weights.pt').write_bytes(b'changed')
    assert main(['verify', str(checkpoint), str(manifest)]) == 1
    assert json.loads(capsys.readouterr().out)['counts']['changed'] == 1


def test_strict_extra_file(paths, capsys):
    checkpoint, manifest = paths
    main(['create', str(checkpoint), '--output', str(manifest)])
    (checkpoint / 'extra').touch()
    assert main(['verify', str(checkpoint), str(manifest), '--strict']) == 1


def test_baseline_is_not_overwritten(paths):
    checkpoint, manifest = paths
    manifest.write_text('existing')
    with pytest.raises(SystemExit) as error:
        main(['create', str(checkpoint), '--output', str(manifest)])
    assert error.value.code == 2
    assert manifest.read_text() == 'existing'


def test_output_inside_checkpoint_rejected(paths):
    checkpoint, manifest = paths
    with pytest.raises(SystemExit):
        main(['create', str(checkpoint), '--output', str(checkpoint / 'manifest.json')])
    assert not (checkpoint / 'manifest.json').exists()


def test_verification_cannot_replace_manifest(paths):
    checkpoint, manifest = paths
    main(['create', str(checkpoint), '--output', str(manifest)])
    original = manifest.read_bytes()
    with pytest.raises(SystemExit):
        main(['verify', str(checkpoint), str(manifest), '--output', str(manifest)])
    assert manifest.read_bytes() == original


def test_report_output_and_no_temporary_files(paths):
    checkpoint, manifest = paths
    main(['create', str(checkpoint), '--output', str(manifest)])
    output = manifest.parent / 'reports' / 'result.json'
    assert main(['verify', str(checkpoint), str(manifest), '--output', str(output)]) == 0
    assert json.loads(output.read_text())['verified']
    assert list(output.parent.iterdir()) == [output]


def test_malformed_manifest(paths):
    checkpoint, manifest = paths
    manifest.write_text('not json')
    with pytest.raises(SystemExit) as error:
        main(['verify', str(checkpoint), str(manifest)])
    assert error.value.code == 2


def test_module_exit_status(paths):
    checkpoint, manifest = paths
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    result = subprocess.run([sys.executable, '-m', 'evaluation.artifact_cli', 'create', str(checkpoint),
                             '--output', str(manifest)], capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr
    (checkpoint / 'weights.pt').unlink()
    result = subprocess.run([sys.executable, '-m', 'evaluation.artifact_cli', 'verify', str(checkpoint),
                             str(manifest)], capture_output=True, text=True, env=env)
    assert result.returncode == 1
    assert json.loads(result.stdout)['counts']['missing'] == 1
