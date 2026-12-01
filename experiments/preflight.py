"""Check training input paths before importing neural-network dependencies."""
import argparse
import csv
import json
from pathlib import Path
import sys

from .config import load_config


def preflight(config, root):
    settings = config.resolved(root)
    checks = []

    def add(name, status, message):
        checks.append({'check': name, 'status': status, 'message': message})

    script = Path(root).resolve() / 'train.py'
    add('entry_point', 'passed' if script.is_file() else 'failed', str(script))
    data = Path(settings['data'])
    try:
        with data.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            headers = reader.fieldnames or []
            if len(headers) != len(set(headers)) or not {'Content', 'Label'} <= set(headers):
                add('training_csv', 'failed', 'The CSV needs unique headers including Content and Label.')
            elif next(reader, None) is None:
                add('training_csv', 'failed', 'The training CSV contains no records.')
            else:
                add('training_csv', 'passed', 'Required columns and at least one record are present.')
    except (OSError, UnicodeError, csv.Error) as error:
        add('training_csv', 'failed', f'Cannot read training CSV: {error}')
    for field in ('bert_path', 'llama_path'):
        directory = Path(settings[field])
        if not directory.is_dir():
            add(field, 'failed', f'Model directory is missing: {directory}')
        elif not (directory / 'config.json').is_file():
            add(field, 'failed', 'The model directory has no config.json.')
        else:
            add(field, 'passed', 'Directory and config.json exist; tensor and tokenizer contents were not inspected.')
    checkpoint = settings['checkpoint']
    if checkpoint is not None:
        from evaluation.checkpoints import inspect_checkpoint
        try:
            report = inspect_checkpoint(checkpoint)
            add('checkpoint', 'passed' if report['status'] == 'structurally_valid' else 'failed',
                'Adapter structure checked; projection contents were not loaded.' if not report['issues'] else '; '.join(report['issues']))
        except (OSError, ValueError, TypeError, KeyError) as error:
            add('checkpoint', 'failed', f'Cannot inspect checkpoint: {error}')
    else:
        add('checkpoint', 'warning', 'No adapter checkpoint is selected; training starts from base models.')
    output = Path(settings['output_dir'])
    inputs = [Path(settings[key]) for key in ('data', 'bert_path', 'llama_path')]
    if checkpoint:
        inputs.append(Path(checkpoint))
    if any(output == path or output in path.parents or path in output.parents for path in inputs):
        add('output_directory', 'failed', 'The output overlaps an input path; choose a separate run directory.')
    elif output.exists() and (not output.is_dir() or any(output.iterdir())):
        add('output_directory', 'failed', 'The output already contains data or is not a directory; choose a new run directory.')
    else:
        parent = output
        while not parent.exists() and parent != parent.parent:
            parent = parent.parent
        add('output_directory', 'passed' if parent.is_dir() else 'failed',
            'No output files were created. The nearest existing parent must be a directory.')
    add('runtime', 'warning', 'Device availability, model loading, full CSV validity, and both-class support require runtime checks.')
    return {'status': 'blocked' if any(row['status'] == 'failed' for row in checks) else 'checks_passed',
            'checks': checks, 'settings': settings, 'fingerprint': config.fingerprint(), 'model_loaded': False,
            'command': config.command(root)}


def main(argv=None):
    parser = argparse.ArgumentParser(description='Inspect training inputs without loading models or creating outputs.')
    parser.add_argument('config', type=Path)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    try:
        report = preflight(load_config(args.config), args.root)
        sys.stdout.write(json.dumps(report, indent=2, allow_nan=False) + '\n')
        return 1 if report['status'] == 'blocked' else 0
    except (OSError, ValueError, TypeError) as error:
        parser.exit(2, f'Training preflight failed: {error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
