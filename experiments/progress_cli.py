"""Export saved sweep progress as JSON or a spreadsheet-safe summary."""
import argparse
import csv
import io
import json
from pathlib import Path
import sys

from .cli import write_report
from .plan_audit import overlaps
from .progress import collect_progress


def progress_csv(report):
    stream = io.StringIO(newline='')
    writer = csv.writer(stream)
    writer.writerow(['run', 'dataset', 'seed', 'status', 'recorded_epochs', 'expected_epochs',
                     'optimizer_updates', 'target_tokens', 'issues'])
    for row in report['runs']:
        cells = [row['id'], row['dataset'], row['seed'], row['status'], row['recorded_epochs'],
                 row['expected_epochs'], row['optimizer_updates'], row['target_tokens'], '; '.join(row['issues'])]
        writer.writerow(["'" + value if isinstance(value, str) and value.startswith(('=', '+', '-', '@', '\t', '\r'))
                         else value for value in cells])
    return stream.getvalue()


def main(argv=None):
    parser = argparse.ArgumentParser(description='Read saved sweep histories; never launch or monitor processes.')
    parser.add_argument('plan', type=Path)
    parser.add_argument('--format', choices=('json', 'csv'), default='json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    try:
        plan = json.loads(args.plan.read_text(encoding='utf-8'))
        report = collect_progress(plan)
        if args.output:
            output = args.output.resolve()
            if output == args.plan.resolve() or overlaps(output, Path(plan['output_root']).resolve()):
                raise ValueError('The report must be outside training outputs and must not overwrite the plan.')
            if output.exists():
                raise ValueError('The output already exists; choose a new filename.')
        content = progress_csv(report) if args.format == 'csv' else json.dumps(report, indent=2, allow_nan=False) + '\n'
        if args.output:
            write_report(args.output, content)
        else:
            sys.stdout.write(content)
        return 1 if any(report['states'][name] for name in ('invalid_history', 'configuration_mismatch', 'incomplete_history')) else 0
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(2, f'Sweep progress failed: {error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
