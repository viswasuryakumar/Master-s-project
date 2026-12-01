"""Inspect experiment JSON and print commands without launching training."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

from .config import TrainingConfig, compare_configs, load_config


def write_report(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Prepare reproducible training commands; never execute them.')
    commands = parser.add_subparsers(dest='action', required=True)
    template = commands.add_parser('template', help='Print the current training defaults as JSON.')
    template.add_argument('--output', type=Path)
    inspect = commands.add_parser('inspect', help='Show normalized settings, stages, and fingerprint.')
    inspect.add_argument('config', type=Path)
    inspect.add_argument('--output', type=Path)
    command = commands.add_parser('command', help='Print a shell-quoted training command.')
    command.add_argument('config', type=Path)
    command.add_argument('--root', type=Path, default=Path.cwd())
    command.add_argument('--python', default='python')
    command.add_argument('--output', type=Path)
    compare = commands.add_parser('compare', help='Show changed settings between two configurations.')
    compare.add_argument('config', type=Path)
    compare.add_argument('other', type=Path)
    compare.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    try:
        inputs = [getattr(args, name, None) for name in ('config', 'other')]
        if args.output and args.output.resolve() in [path.resolve() for path in inputs if path is not None]:
            raise ValueError('The report must not overwrite an input configuration.')
        if args.output and args.output.exists():
            raise ValueError('Output already exists; choose a new report filename.')
        if args.action == 'template':
            result = TrainingConfig().to_dict()
        else:
            config = load_config(args.config)
            if args.action == 'inspect':
                result = {'settings': config.to_dict(), 'fingerprint': config.fingerprint(), 'stages': config.stage_plan()}
            elif args.action == 'compare':
                changes = compare_configs(config, load_config(args.other))
                result = {'matches': not changes, 'changes': changes}
            else:
                result = config.command(args.root, args.python)
        content = result + '\n' if isinstance(result, str) else json.dumps(result, indent=2, allow_nan=False) + '\n'
        if args.output:
            write_report(args.output, content)
        else:
            sys.stdout.write(content)
        return 0
    except (OSError, ValueError, TypeError) as error:
        parser.exit(2, f'Experiment command failed: {error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
