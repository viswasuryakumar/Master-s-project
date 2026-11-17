"""Collect saved run history without treating filesystem presence as live execution."""
from collections import Counter
import json
from pathlib import Path

from .config import TrainingConfig, STAGES
from evaluation.training_compare import summary

STATES = ('pending', 'output_present', 'invalid_history', 'configuration_mismatch',
          'incomplete_history', 'history_recorded')


def within(path, root):
    try:
        path.relative_to(root)
    except ValueError:
        raise ValueError('Run outputs must remain inside the permitted output root.') from None


def collect_progress(plan, allowed_output_root=None):
    if not isinstance(plan, dict) or plan.get('schema_version') != 1:
        raise ValueError('Unsupported run plan schema.')
    runs = plan.get('runs')
    if not isinstance(runs, list) or not 1 <= len(runs) <= 1024:
        raise ValueError('A progress plan requires between 1 and 1024 runs.')
    if not all(isinstance(plan.get(key), str) and plan[key] for key in ('project_root', 'output_root')):
        raise ValueError('The plan needs project and output roots.')
    project = Path(plan['project_root']).resolve()
    output_root = Path(plan['output_root']).resolve()
    if allowed_output_root is not None:
        within(output_root, Path(allowed_output_root).resolve())
    identifiers = set()
    results = []
    for run in runs:
        if not isinstance(run, dict) or not isinstance(run.get('id'), str) or not run['id'] or run['id'] in identifiers:
            raise ValueError('Run identifiers must be nonempty and unique.')
        identifiers.add(run['id'])
        config = TrainingConfig.from_dict(run.get('settings'))
        if config.fingerprint() != run.get('fingerprint'):
            raise ValueError('A run fingerprint does not match its settings.')
        settings = config.resolved(project)
        output = Path(settings['output_dir'])
        within(output, output_root)
        if output == output_root:
            raise ValueError('Each run needs its own directory below the output root.')
        row = {'id': run['id'], 'dataset': config.dataset, 'seed': config.seed, 'status': 'pending',
               'expected_epochs': sum(config.epochs), 'recorded_epochs': 0,
               'optimizer_updates': 0, 'target_tokens': 0, 'stages': [], 'issues': []}
        results.append(row)
        history = output / 'training.json'
        # Resolve before reading; a history symlink must never read another run's metadata.
        raw_output = Path(config.output_dir).expanduser() if config.output_dir else output
        raw_output = project / raw_output
        linked = any(path.is_symlink() for path in (raw_output, *raw_output.parents))
        if linked or history.is_symlink():
            row.update(status='invalid_history', issues=['Symbolic links are not supported for run histories.'])
            continue
        if not output.exists():
            continue
        row['status'] = 'output_present'
        if not output.is_dir():
            row.update(status='invalid_history', issues=['The run output is not a directory.'])
            continue
        if not history.exists():
            continue
        try:
            if history.stat().st_size > 8 * 1024 * 1024:
                raise ValueError('Training metadata exceeds the 8 MiB inspection limit.')
            metadata = json.loads(history.read_text(encoding='utf-8'))
            observed = summary(metadata)
            row.update(recorded_epochs=observed['total_epochs'],
                       optimizer_updates=observed['total_optimizer_updates'], target_tokens=observed['total_target_tokens'])
            mismatches = [key for key in ('dataset', 'seed', 'epochs', 'batch_size', 'accumulation_steps', 'learning_rates')
                          if key in metadata and metadata[key] != settings[key]]
            missing = [key for key in ('dataset', 'seed', 'epochs') if key not in metadata]
            if missing:
                row['issues'].append('Missing recorded settings: ' + ', '.join(missing))
            if mismatches:
                row['issues'].append('Settings differ from plan: ' + ', '.join(mismatches))
            by_stage = {stage['stage']: stage for stage in observed['stages']}
            for name, expected in zip(STAGES, config.epochs):
                recorded = by_stage.get(name, {}).get('recorded_epochs', 0)
                row['stages'].append({'stage': name, 'expected_epochs': expected, 'recorded_epochs': recorded,
                                      'matches_plan': recorded == expected})
            extra_stages = set(by_stage) - set(STAGES)
            if extra_stages:
                row['issues'].append('History contains unplanned stages.')
            complete = all(stage['matches_plan'] for stage in row['stages']) and not missing and not extra_stages
            row['status'] = 'configuration_mismatch' if mismatches else 'history_recorded' if complete else 'incomplete_history'
        except (OSError, ValueError, TypeError, RecursionError):
            row.update(status='invalid_history', issues=['The saved training metadata could not be interpreted.'],
                       recorded_epochs=0, optimizer_updates=0, target_tokens=0, stages=[])
    counts = Counter(row['status'] for row in results)
    return {'run_count': len(results), 'states': {state: counts[state] for state in STATES}, 'runs': results,
            'expected_epochs': sum(row['expected_epochs'] for row in results),
            'recorded_epochs': sum(row['recorded_epochs'] for row in results),
            'optimizer_updates': sum(row['optimizer_updates'] for row in results),
            'target_tokens': sum(row['target_tokens'] for row in results),
            'model_loaded': False,
            'interpretation': 'Saved history is not live process status. A recorded history does not prove checkpoint '
                              'integrity, inference quality, or that every training setting matched the plan.'}
