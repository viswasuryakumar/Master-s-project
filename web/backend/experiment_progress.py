"""Expose saved progress only for configured local experiment bundle roots."""
import json
import os
from pathlib import Path
import re

from fastapi import APIRouter, HTTPException
from experiments.progress import collect_progress

router = APIRouter(prefix='/api/experiments', tags=['experiments'])
PROJECT = Path(__file__).resolve().parents[2]
NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}')


def roots():
    return (Path(os.environ.get('EXPERIMENT_PLANS_ROOT', PROJECT / 'outputs/review')).resolve(),
            Path(os.environ.get('EXPERIMENT_OUTPUT_ROOT', PROJECT / 'outputs/training-sweeps')).resolve())


def plan_path(name):
    if not NAME.fullmatch(name):
        raise HTTPException(422, 'Invalid experiment bundle name.')
    root, _ = roots()
    directory = root / name
    path = directory / 'plan.json'
    if directory.is_symlink() or path.is_symlink() or not path.is_file():
        raise HTTPException(404, 'The experiment bundle was not found.')
    return path


@router.get('/plans')
def plans():
    root, _ = roots()
    if not root.is_dir():
        return {'items': []}
    items = []
    try:
        for directory in sorted(root.iterdir()):
            if NAME.fullmatch(directory.name) and directory.is_dir() and not directory.is_symlink():
                path = directory / 'plan.json'
                if path.is_file() and not path.is_symlink():
                    items.append({'id': directory.name})
                    if len(items) == 50:
                        break
    except OSError:
        raise HTTPException(409, 'Experiment bundles could not be listed.') from None
    return {'items': items}


@router.get('/plans/{name}/progress')
def progress(name: str):
    path = plan_path(name)
    try:
        if path.stat().st_size > 4 * 1024 * 1024:
            raise ValueError('The plan is too large.')
        plan = json.loads(path.read_text(encoding='utf-8'))
        report = collect_progress(plan, allowed_output_root=roots()[1])
    except (ValueError, TypeError, KeyError, RecursionError):
        raise HTTPException(422, 'The plan is malformed or references outputs outside the configured root.') from None
    except OSError:
        raise HTTPException(409, 'The experiment plan could not be read.') from None
    return {'name': name, **report}
