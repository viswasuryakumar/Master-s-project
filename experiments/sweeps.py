"""Expand bounded parameter grids into deterministic training run plans."""
import hashlib
import itertools
import json
from pathlib import Path

from .config import TrainingConfig


def expand_sweep(specification, project_root, output_root, maximum_runs=128):
    if not isinstance(specification, dict) or set(specification) - {'base', 'grid'}:
        raise ValueError('A sweep requires an object containing only base and grid settings.')
    base = specification.get('base', {})
    grid = specification.get('grid', {})
    if not isinstance(base, dict) or not isinstance(grid, dict):
        raise ValueError('Sweep base and grid must be objects.')
    if 'output_dir' in base or 'output_dir' in grid:
        raise ValueError('Sweep output directories are generated; use output_root instead.')
    if type(maximum_runs) is not int or not 1 <= maximum_runs <= 1024:
        raise ValueError('The run limit must be an integer between 1 and 1024.')
    TrainingConfig.from_dict(base)
    axes = sorted(grid)
    count = 1
    for name in axes:
        choices = grid[name]
        if not isinstance(choices, list) or not choices:
            raise ValueError(f'{name}: a sweep axis must be a nonempty list of choices.')
        count *= len(choices)
        if count > maximum_runs:
            raise ValueError(f'The grid exceeds the limit of {maximum_runs} runs.')
    project_root = Path(project_root).resolve()
    output_root = Path(output_root).resolve()
    runs = []
    identities = set()
    identifiers = set()
    for values in itertools.product(*(grid[name] for name in axes)):
        candidate = TrainingConfig.from_dict({**base, **dict(zip(axes, values))})
        settings = candidate.resolved(project_root)
        # Output locations are derived after hashing the resolved training settings.
        settings.pop('output_dir')
        canonical = json.dumps(settings, sort_keys=True, separators=(',', ':'), allow_nan=False)
        if canonical in identities:
            raise ValueError('The sweep produces duplicate training configurations.')
        identities.add(canonical)
        digest = hashlib.sha256(canonical.encode()).hexdigest()
        identifier = f'{candidate.dataset.lower()}-s{candidate.seed}-{digest[:16]}'
        if identifier in identifiers:
            raise ValueError('Run identifier collision; split this grid into separate plans.')
        identifiers.add(identifier)
        settings['output_dir'] = str(output_root / identifier)
        config = TrainingConfig.from_dict(settings)
        runs.append({'id': identifier, 'settings': config.to_dict(), 'fingerprint': config.fingerprint(),
                     'command': config.command(project_root), 'stages': config.stage_plan()})
    return {'schema_version': 1, 'project_root': str(project_root), 'output_root': str(output_root),
            'run_count': len(runs), 'axes': axes, 'runs': runs, 'executes_training': False}
