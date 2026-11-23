"""Generate reproducible saved-prediction reports from the command line."""
import argparse
import csv
from dataclasses import replace
import io
import json
from pathlib import Path
import sys
import tempfile

from .metrics import summarize
from .paired import compare_predictions
from .predictions import PredictionColumns, read_predictions
from .thresholds import threshold_report


def flattened(value, prefix=''):
    for key, item in value.items():
        name = f'{prefix}.{key}' if prefix else key
        if isinstance(item, dict):
            yield from flattened(item, name)
        else:
            yield name, json.dumps(item, ensure_ascii=False) if isinstance(item, list) else item


def encode_report(report, format):
    if format == 'json':
        return json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    output = io.StringIO(newline='')
    writer = csv.writer(output)
    writer.writerow(['field', 'value'])
    for field, value in flattened(report):
        if isinstance(value, str) and value.startswith(('=', '+', '-', '@', '\t', '\r')):
            value = "'" + value
        writer.writerow([field, value])
    return output.getvalue()


def main(argv=None):
    parser = argparse.ArgumentParser(description='Report on saved predictions without loading models.')
    parser.add_argument('predictions', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--compare', type=Path)
    mode.add_argument('--thresholds', action='store_true')
    parser.add_argument('--column', action='append', default=[], metavar='FIELD=CSV_HEADER')
    parser.add_argument('--format', choices=['json', 'csv'], default='json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    try:
        mapping = dict(item.split('=', 1) for item in args.column)
        columns = replace(PredictionColumns(), **mapping)
        inputs = [args.predictions] + ([args.compare] if args.compare else [])
        if args.output and args.output.resolve() in [path.resolve() for path in inputs]:
            parser.error('The output must not overwrite an input prediction file.')
        rows = read_predictions(args.predictions, columns)
        if args.compare:
            report = compare_predictions(rows, read_predictions(args.compare, columns))
        elif args.thresholds:
            report = threshold_report(rows)
        else:
            report = summarize(rows)
        content = encode_report(report, args.format)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='',
                                                 dir=args.output.parent, delete=False) as stream:
                    temporary = Path(stream.name)
                    stream.write(content)
                temporary.replace(args.output)
            finally:
                if temporary is not None and temporary.exists():
                    temporary.unlink()
        else:
            sys.stdout.write(content)
    except (OSError, ValueError, TypeError) as error:
        parser.exit(2, f'Evaluation report failed: {error}\n')


if __name__ == '__main__':
    main()
