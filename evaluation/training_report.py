"""Export one saved training history or a two-run comparison."""
import argparse
import json
from pathlib import Path
import sys

from .artifact_cli import write_json
from .report import encode_report
from .training_compare import compare_training, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description='Summarize recorded training metadata without model imports.')
    parser.add_argument('history', type=Path)
    parser.add_argument('--compare', type=Path)
    parser.add_argument('--format', choices=('json', 'csv'), default='json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    try:
        inputs = [args.history] + ([args.compare] if args.compare else [])
        if args.output and args.output.resolve() in [path.resolve() for path in inputs]:
            raise ValueError('The report must not overwrite a training history input.')
        metadata = [json.loads(path.read_text(encoding='utf-8')) for path in inputs]
        report = compare_training(*metadata) if args.compare else summary(metadata[0])
        if args.output:
            if args.format == 'json':
                write_json(args.output, report)
            else:
                write_csv(args.output, encode_report(report, 'csv'))
        else:
            sys.stdout.write(encode_report(report, args.format))
        return 0
    except (OSError, ValueError, TypeError) as error:
        parser.exit(2, f'Training report failed: {error}\n')


def write_csv(path, content):
    import tempfile
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='', dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    raise SystemExit(main())
