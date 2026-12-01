"""Inventory checkpoint storage and adapter structure without loading models."""
import argparse
import csv
import io
import json
from pathlib import Path
import sys

from .artifacts import artifact_paths, REQUIRED_FILES
from .artifact_cli import outside_checkpoint, write_json
from .checkpoints import inspect_checkpoint


def checkpoint_inventory(root, include_structure=False):
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError('The inventory root must be an existing directory.')
    rows = []
    for directory in sorted(root.glob('ft_model_*')):
        if directory.is_symlink() or not directory.is_dir():
            continue
        row = {'checkpoint': directory.name, 'status': 'files_present', 'file_count': 0,
               'total_bytes': 0, 'missing_required': [], 'extensions': {}, 'issues': [], 'structure': None}
        try:
            names = artifact_paths(directory)
            row['missing_required'] = [name for name in REQUIRED_FILES if name not in names]
            for name in names:
                size = (directory / name).stat().st_size
                extension = Path(name).suffix or '(none)'
                bucket = row['extensions'].setdefault(extension, {'files': 0, 'bytes': 0})
                bucket['files'] += 1
                bucket['bytes'] += size
                row['total_bytes'] += size
                row['file_count'] += 1
            if row['missing_required']:
                row['status'] = 'incomplete'
            if include_structure:
                inspected = inspect_checkpoint(directory)
                # Paths are machine-specific; retain structural facts in a portable report.
                row['structure'] = {
                    'status': inspected['status'], 'issues': inspected['issues'],
                    'projector': inspected['projector'], 'model_loaded': inspected['model_loaded'],
                }
                if inspected['status'] == 'invalid':
                    row['status'] = 'invalid_structure'
        except (OSError, ValueError, KeyError, TypeError) as error:
            row['status'] = 'unreadable'
            row['issues'].append(str(error))
        rows.append(row)
    return {'checkpoints': rows, 'checkpoint_count': len(rows),
            'total_bytes': sum(row['total_bytes'] for row in rows),
            'structure_requested': include_structure, 'model_loaded': False}


def inventory_csv(report):
    stream = io.StringIO(newline='')
    writer = csv.writer(stream)
    writer.writerow(['checkpoint', 'status', 'files', 'bytes', 'missing_required'])
    for row in report['checkpoints']:
        name = row['checkpoint']
        writer.writerow([name, row['status'], row['file_count'], row['total_bytes'],
                         '; '.join(row['missing_required'])])
    return stream.getvalue()


def main(argv=None):
    parser = argparse.ArgumentParser(description='List ft_model_* checkpoint directories and storage use.')
    parser.add_argument('root', type=Path)
    parser.add_argument('--structure', action='store_true', help='Also inspect adapter configuration and tensor headers.')
    parser.add_argument('--format', choices=('json', 'csv'), default='json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    try:
        report = checkpoint_inventory(args.root, args.structure)
        if args.output:
            for row in report['checkpoints']:
                outside_checkpoint(args.output, args.root / row['checkpoint'])
            if args.format == 'json':
                write_json(args.output, report)
            else:
                # Reuse atomic replacement for both supported serializations.
                import os
                import tempfile
                args.output.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='', dir=args.output.parent,
                                                 delete=False) as stream:
                    temporary = Path(stream.name)
                    try:
                        stream.write(inventory_csv(report))
                    except BaseException:
                        temporary.unlink(missing_ok=True)
                        raise
                try:
                    os.replace(temporary, args.output)
                finally:
                    temporary.unlink(missing_ok=True)
        else:
            sys.stdout.write(inventory_csv(report) if args.format == 'csv' else
                             json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
        return 1 if any(row['status'] != 'files_present' for row in report['checkpoints']) else 0
    except (OSError, ValueError) as error:
        parser.exit(2, f'Checkpoint inventory failed: {error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
