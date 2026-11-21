"""Export reviewable sweep plans and commands without launching training."""
import argparse
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

from .config import TrainingConfig
from .plan_audit import audit_plan, overlaps
from .sweeps import expand_sweep


def export_bundle(plan, destination):
    audit = audit_plan(plan)
    if not audit['passed']:
        raise ValueError('The run plan has audit failures; resolve them before exporting.')
    destination = Path(destination).resolve()
    if destination.exists():
        raise ValueError('The bundle destination already exists; choose a new directory.')
    if overlaps(destination, Path(plan['output_root']).resolve()):
        raise ValueError('Store review bundles separately from training output directories.')
    for row in plan['runs']:
        if not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,127}', row['id']):
            raise ValueError('Run identifiers must be safe filenames.')
        config = TrainingConfig.from_dict(row['settings'])
        settings = config.resolved(plan['project_root'])
        for key in ('data', 'bert_path', 'llama_path', 'checkpoint'):
            if settings[key] and overlaps(destination, Path(settings[key])):
                raise ValueError('The bundle directory overlaps training input paths.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.sweep-bundle-', dir=destination.parent))
    try:
        (staging / 'configs').mkdir()
        for row in plan['runs']:
            (staging / 'configs' / (row['id'] + '.json')).write_text(
                json.dumps(row['settings'], indent=2, allow_nan=False) + '\n', encoding='utf-8')
        (staging / 'plan.json').write_text(json.dumps(plan, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        (staging / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
        commands = [TrainingConfig.from_dict(row['settings']).command(plan['project_root']) for row in plan['runs']]
        (staging / 'commands.txt').write_text('\n'.join(commands) + '\n', encoding='utf-8')
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return {'directory': str(destination), 'run_count': len(plan['runs']), 'executes_training': False}


def main(argv=None):
    parser = argparse.ArgumentParser(description='Plan bounded training sweeps without executing commands.')
    actions = parser.add_subparsers(dest='action', required=True)
    plan = actions.add_parser('plan')
    plan.add_argument('specification', type=Path)
    plan.add_argument('--root', type=Path, default=Path.cwd())
    plan.add_argument('--output-root', type=Path, required=True)
    plan.add_argument('--maximum-runs', type=int, default=128)
    plan.add_argument('--bundle', type=Path)
    audit = actions.add_parser('audit')
    audit.add_argument('plan', type=Path)
    args = parser.parse_args(argv)
    try:
        if args.action == 'audit':
            result = audit_plan(json.loads(args.plan.read_text(encoding='utf-8')))
        else:
            specification = json.loads(args.specification.read_text(encoding='utf-8'))
            result = expand_sweep(specification, args.root, args.output_root, args.maximum_runs)
            if args.bundle:
                # Keep the specification intact even when the requested bundle path is its parent.
                if overlaps(args.bundle.resolve(), args.specification.resolve()):
                    raise ValueError('The bundle directory overlaps the input specification.')
                result = export_bundle(result, args.bundle)
        sys.stdout.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
        return 1 if args.action == 'audit' and not result['passed'] else 0
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(2, f'Sweep command failed: {error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
