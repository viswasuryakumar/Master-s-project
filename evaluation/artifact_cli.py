"""Create and verify portable checkpoint integrity manifests."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

from .artifacts import create_manifest, verify_manifest


def write_json(path, value):
    """Replace completed reports atomically, leaving no partial JSON on failure."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write('\n')
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def outside_checkpoint(path, directory):
    try:
        Path(path).resolve().relative_to(Path(directory).resolve())
    except ValueError:
        return
    raise ValueError('Store reports outside the checkpoint directory to avoid changing its inventory.')


def main(argv=None):
    parser = argparse.ArgumentParser(description='Hash checkpoint files without loading model objects.')
    commands = parser.add_subparsers(dest='command', required=True)
    create = commands.add_parser('create', help='Create a trusted baseline manifest.')
    create.add_argument('directory', type=Path)
    create.add_argument('--output', type=Path, required=True)
    verify = commands.add_parser('verify', help='Check files against a previously recorded baseline.')
    verify.add_argument('directory', type=Path)
    verify.add_argument('manifest', type=Path)
    verify.add_argument('--strict', action='store_true', help='Also fail for unexpected files.')
    verify.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    try:
        if args.output:
            outside_checkpoint(args.output, args.directory)
        if args.command == 'create':
            if args.output.exists():
                raise ValueError('The baseline output already exists; choose a new filename.')
            result = create_manifest(args.directory)
        else:
            if args.output and args.output.resolve() == args.manifest.resolve():
                raise ValueError('Verification output must not overwrite the baseline manifest.')
            with args.manifest.open(encoding='utf-8') as stream:
                manifest = json.load(stream)
            result = verify_manifest(args.directory, manifest, strict=args.strict)
        if args.output:
            write_json(args.output, result)
        else:
            sys.stdout.write(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
        return 1 if args.command == 'verify' and not result['verified'] else 0
    except (OSError, ValueError, TypeError) as error:
        parser.exit(2, f'Artifact command failed: {error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
