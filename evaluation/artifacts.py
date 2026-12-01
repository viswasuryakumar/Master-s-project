"""Record file integrity without loading tensor payloads into model objects."""
import hashlib
import os
from pathlib import Path, PurePosixPath
import re

SCHEMA_VERSION = 1
CHUNK_BYTES = 1024 * 1024
REQUIRED_FILES = (
    'Bert_ft/adapter_config.json',
    'Bert_ft/adapter_model.safetensors',
    'Llama_ft/adapter_config.json',
    'Llama_ft/adapter_model.safetensors',
    'projector.pt',
)


def safe_relative(value):
    """Manifest paths use a portable relative spelling, with no traversal."""
    if not isinstance(value, str) or not value or '\\' in value or '\x00' in value or ':' in value:
        raise ValueError('Manifest paths must be nonempty portable relative paths.')
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in ('', '.', '..') for part in value.split('/')):
        raise ValueError('Manifest paths must not be absolute or contain traversal segments.')
    return path


def contained_file(root, relative):
    relative = safe_relative(relative)
    path = root.joinpath(*relative.parts)
    # Reject symlinks even when they currently resolve inside the checkpoint.
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f'Symbolic links are not supported: {relative}')
    return path


def fingerprint(path):
    digest = hashlib.sha256()
    size = 0
    with path.open('rb') as stream:
        initial = os.fstat(stream.fileno())
        while True:
            block = stream.read(CHUNK_BYTES)
            if not block:
                break
            digest.update(block)
            size += len(block)
        final = os.fstat(stream.fileno())
    if (initial.st_size, initial.st_mtime_ns) != (final.st_size, final.st_mtime_ns) or size != final.st_size:
        raise ValueError(f'File changed while being hashed: {path.name}')
    return {'bytes': size, 'sha256': digest.hexdigest()}


def artifact_paths(root):
    """Walk deterministically without following symbolic-link directories."""
    root = Path(root)
    if not root.is_dir():
        raise ValueError('The checkpoint directory does not exist.')
    found = []
    for folder, directories, filenames in os.walk(root, followlinks=False):
        for name in directories + filenames:
            if (Path(folder) / name).is_symlink():
                raise ValueError('Checkpoint directories must not contain symbolic links.')
        for name in filenames:
            path = Path(folder) / name
            relative = path.relative_to(root).as_posix()
            safe_relative(relative)
            if not path.is_file():
                raise ValueError(f'Checkpoint artifact is not a regular file: {relative}')
            found.append(relative)
    return sorted(found)


def create_manifest(directory):
    root = Path(directory).resolve()
    files = [{'path': relative, **fingerprint(contained_file(root, relative))}
             for relative in artifact_paths(root)]
    names = {entry['path'] for entry in files}
    return {
        'schema_version': SCHEMA_VERSION,
        'algorithm': 'sha256',
        'files': files,
        'file_count': len(files),
        'total_bytes': sum(entry['bytes'] for entry in files),
        'missing_required': [name for name in REQUIRED_FILES if name not in names],
    }


def validate_manifest(manifest):
    if not isinstance(manifest, dict) or type(manifest.get('schema_version')) is not int or manifest['schema_version'] != SCHEMA_VERSION:
        raise ValueError('Unsupported artifact manifest schema.')
    if manifest.get('algorithm') != 'sha256' or not isinstance(manifest.get('files'), list):
        raise ValueError('The manifest requires SHA-256 file entries.')
    seen = set()
    entries = []
    for entry in manifest['files']:
        if not isinstance(entry, dict):
            raise ValueError('Manifest file entries must be objects.')
        name = entry.get('path')
        safe_relative(name)
        if name in seen:
            raise ValueError(f'Duplicate manifest path: {name}')
        seen.add(name)
        if type(entry.get('bytes')) is not int or entry['bytes'] < 0:
            raise ValueError('Artifact byte sizes must be nonnegative integers.')
        if not isinstance(entry.get('sha256'), str) or not re.fullmatch('[0-9a-f]{64}', entry['sha256']):
            raise ValueError('Artifact hashes must be lowercase SHA-256 hex digests.')
        entries.append(entry)
    return entries


def verify_manifest(directory, manifest, strict=False):
    """Check integrity against a trusted manifest, independently of model validity."""
    entries = validate_manifest(manifest)
    root = Path(directory).resolve()
    actual = set(artifact_paths(root))
    expected = {entry['path'] for entry in entries}
    results = []
    for entry in sorted(entries, key=lambda item: item['path']):
        name = entry['path']
        if name not in actual:
            results.append({'path': name, 'status': 'missing'})
            continue
        observed = fingerprint(contained_file(root, name))
        status = 'matched' if all(observed[key] == entry[key] for key in ('bytes', 'sha256')) else 'changed'
        results.append({'path': name, 'status': status, 'expected': entry, 'observed': observed})
    unexpected = sorted(actual - expected)
    counts = {state: sum(row['status'] == state for row in results) for state in ('matched', 'missing', 'changed')}
    return {
        'verified': not counts['missing'] and not counts['changed'] and (not strict or not unexpected),
        'strict': strict,
        'counts': counts,
        'unexpected': unexpected,
        'files': results,
        'model_loaded': False,
    }
