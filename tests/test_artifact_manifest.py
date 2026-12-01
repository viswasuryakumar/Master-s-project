import copy
import hashlib
import json

import pytest

from evaluation.artifacts import create_manifest, verify_manifest, validate_manifest, safe_relative


@pytest.fixture
def checkpoint(tmp_path):
    (tmp_path / 'Bert_ft').mkdir()
    (tmp_path / 'Bert_ft/adapter_config.json').write_text('{"r":2}')
    (tmp_path / 'projector.pt').write_bytes(b'arbitrary bytes, never deserialized')
    return tmp_path


def test_manifest_is_deterministic_and_portable(checkpoint):
    report = create_manifest(checkpoint)
    assert report == create_manifest(checkpoint)
    assert [row['path'] for row in report['files']] == ['Bert_ft/adapter_config.json', 'projector.pt']
    assert report['total_bytes'] == sum(p.stat().st_size for p in checkpoint.rglob('*') if p.is_file())
    assert str(checkpoint) not in json.dumps(report)
    assert 'Llama_ft/adapter_config.json' in report['missing_required']


def test_hash_matches_standard_sha256(checkpoint):
    row = create_manifest(checkpoint)['files'][1]
    assert row['sha256'] == hashlib.sha256((checkpoint / row['path']).read_bytes()).hexdigest()


def test_changed_bytes_same_size_are_detected(checkpoint):
    manifest = create_manifest(checkpoint)
    path = checkpoint / 'projector.pt'
    path.write_bytes(b'x' * path.stat().st_size)
    result = verify_manifest(checkpoint, manifest)
    assert not result['verified']
    assert result['counts'] == {'matched': 1, 'changed': 1, 'missing': 0}


def test_missing_file(checkpoint):
    manifest = create_manifest(checkpoint)
    (checkpoint / 'projector.pt').unlink()
    assert verify_manifest(checkpoint, manifest)['counts']['missing'] == 1


def test_unexpected_file_is_optional_or_strict(checkpoint):
    manifest = create_manifest(checkpoint)
    (checkpoint / 'notes.txt').write_text('local notes')
    assert verify_manifest(checkpoint, manifest)['verified']
    assert not verify_manifest(checkpoint, manifest, strict=True)['verified']


def test_round_trip_and_empty_file(checkpoint):
    (checkpoint / 'empty').touch()
    manifest = json.loads(json.dumps(create_manifest(checkpoint)))
    assert verify_manifest(checkpoint, manifest, strict=True)['verified']


@pytest.mark.parametrize('name', ['../escape', '/absolute', 'a/../b', './a', 'a//b', 'a\\b', 'C:/x', '', 'a\x00b'])
def test_unsafe_paths(name):
    with pytest.raises(ValueError):
        safe_relative(name)


def test_symlink_is_rejected(checkpoint):
    (checkpoint / 'link').symlink_to(checkpoint / 'projector.pt')
    with pytest.raises(ValueError, match='symbolic links'):
        create_manifest(checkpoint)


def test_symlink_directory_is_rejected(checkpoint):
    (checkpoint / 'directory-link').symlink_to(checkpoint / 'Bert_ft', target_is_directory=True)
    with pytest.raises(ValueError):
        create_manifest(checkpoint)


@pytest.mark.parametrize('field,value', [('sha256', 'bad'), ('bytes', -1), ('bytes', True), ('path', '../x')])
def test_invalid_entries(checkpoint, field, value):
    manifest = create_manifest(checkpoint)
    manifest['files'][0][field] = value
    with pytest.raises(ValueError):
        validate_manifest(manifest)


def test_duplicate_entry(checkpoint):
    manifest = create_manifest(checkpoint)
    manifest['files'].append(copy.deepcopy(manifest['files'][0]))
    with pytest.raises(ValueError, match='Duplicate'):
        validate_manifest(manifest)


def test_unknown_schema(checkpoint):
    manifest = create_manifest(checkpoint)
    manifest['schema_version'] = 2
    with pytest.raises(ValueError, match='schema'):
        validate_manifest(manifest)


def test_missing_directory(tmp_path):
    with pytest.raises(ValueError, match='directory'):
        create_manifest(tmp_path / 'missing')
