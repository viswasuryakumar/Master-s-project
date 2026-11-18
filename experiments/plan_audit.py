"""Audit generated run plans for output collisions before exporting commands."""
from pathlib import Path

from .config import TrainingConfig


def overlaps(first, second):
    return first == second or first in second.parents or second in first.parents


def audit_plan(plan):
    if not isinstance(plan, dict) or plan.get('schema_version') != 1:
        raise ValueError('Unsupported run plan schema.')
    if not isinstance(plan.get('runs'), list) or not isinstance(plan.get('project_root'), str) or not isinstance(plan.get('output_root'), str):
        raise ValueError('Run plans need runs, project_root, and output_root.')
    if len(plan['runs']) > 1024:
        raise ValueError('Run plans must contain at most 1024 runs.')
    root = Path(plan['project_root']).resolve()
    output_root = Path(plan['output_root']).resolve()
    issues = []
    entries = []
    names = set()
    fingerprints = set()
    all_inputs = []
    for row in plan['runs']:
        if not isinstance(row, dict) or not isinstance(row.get('id'), str) or not row['id']:
            raise ValueError('Every run needs a nonempty identifier.')
        identifier = row['id']
        if identifier in names:
            issues.append({'run': identifier, 'code': 'duplicate_id'})
        names.add(identifier)
        config = TrainingConfig.from_dict(row.get('settings'))
        settings = config.resolved(root)
        output = Path(settings['output_dir'])
        if config.fingerprint() != row.get('fingerprint'):
            issues.append({'run': identifier, 'code': 'fingerprint_mismatch'})
        if config.command(root) != row.get('command'):
            issues.append({'run': identifier, 'code': 'command_mismatch'})
        semantic = dict(settings, output_dir=None)
        identity = TrainingConfig.from_dict(semantic).fingerprint()
        if identity in fingerprints:
            issues.append({'run': identifier, 'code': 'duplicate_settings'})
        fingerprints.add(identity)
        if output == output_root or output_root not in output.parents:
            issues.append({'run': identifier, 'code': 'outside_output_root'})
        try:
            if output.exists() and (not output.is_dir() or any(output.iterdir())):
                issues.append({'run': identifier, 'code': 'output_not_empty'})
        except OSError:
            issues.append({'run': identifier, 'code': 'output_unreadable'})
        for key in ('data', 'bert_path', 'llama_path', 'checkpoint'):
            if settings[key]:
                all_inputs.append((identifier, Path(settings[key])))
        entries.append((identifier, output))
    for index, (identifier, output) in enumerate(entries):
        for other_id, other_output in entries[index + 1:]:
            if overlaps(output, other_output):
                issues.append({'run': identifier, 'other_run': other_id, 'code': 'output_collision'})
        for input_id, input_path in all_inputs:
            if overlaps(output, input_path):
                issues.append({'run': identifier, 'other_run': input_id, 'code': 'input_overlap'})
    if not entries:
        issues.append({'run': None, 'code': 'empty_plan'})
    if type(plan.get('run_count')) is not int or plan['run_count'] != len(entries):
        issues.append({'run': None, 'code': 'run_count_mismatch'})
    return {'passed': not issues, 'run_count': len(entries), 'issues': issues, 'executes_training': False,
            'limitations': 'Checks plan consistency and output conflicts, not training inputs, hardware, or model execution.'}
