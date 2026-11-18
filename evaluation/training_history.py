"""Summarize recorded training stages without interpreting losses as accuracy."""
import json
import math
from pathlib import Path

STAGES = ('llama', 'projector', 'projector_bert', 'all')


def summarize_history(metadata):
    if not isinstance(metadata, dict):
        raise ValueError("Training metadata must be an object.")
    expected = dict(zip(STAGES, metadata.get('epochs', [])))
    recorded = {}
    for stage in metadata.get('stages', []):
        name = stage['stage']
        if name in recorded:
            raise ValueError('Training history contains duplicate stage names.')
        recorded[name] = stage['history']
    names = list(recorded) + [name for name in STAGES if expected.get(name, 0) > 0 and name not in recorded]
    reports = []
    for name in names:
        history = recorded.get(name, [])
        rows = []
        for index, row in enumerate(history, 1):
            loss = row['loss']
            if row['epoch'] != index or not isinstance(loss, (int, float)) or not math.isfinite(loss) or loss < 0:
                raise ValueError('History needs consecutive epochs and finite, nonnegative losses.')
            updates, tokens = row['optimizer_updates'], row['target_tokens']
            if type(updates) is not int or type(tokens) is not int or min(updates, tokens) < 0:
                raise ValueError('Training counts must be nonnegative integers.')
            accuracy = row.get('class_token_accuracy')
            if accuracy is not None and (not math.isfinite(accuracy) or not 0 <= accuracy <= 1):
                raise ValueError('Class-token accuracy must be a fraction or null.')
            rows.append({'epoch': index, 'loss': loss, 'optimizer_updates': updates,
                         'target_tokens': tokens, 'class_token_accuracy': accuracy})
        planned = expected.get(name)
        status = 'recorded' if planned is None else 'complete' if len(rows) == planned else 'incomplete'
        reports.append({
            'stage': name, 'status': status, 'expected_epochs': planned, 'epochs': rows,
            'recorded_epochs': len(rows),
            'optimizer_updates': sum(row['optimizer_updates'] for row in rows),
            'target_tokens': sum(row['target_tokens'] for row in rows),
            'first_loss': rows[0]['loss'] if rows else None,
            'last_loss': rows[-1]['loss'] if rows else None,
            'loss_change': rows[-1]['loss'] - rows[0]['loss'] if len(rows) > 1 else None,
        })
    return {
        'dataset': metadata.get('dataset'), 'device': metadata.get('device'), 'seed': metadata.get('seed'),
        'status': 'empty' if not reports else 'incomplete' if any(row['status'] == 'incomplete' for row in reports) else 'recorded',
        'stages': reports,
        'total_epochs': sum(row['recorded_epochs'] for row in reports),
        'total_optimizer_updates': sum(row['optimizer_updates'] for row in reports),
        'total_target_tokens': sum(row['target_tokens'] for row in reports),
        'interpretation': 'Class-token accuracy measures training answer tokens, not held-out sequence accuracy. Compare losses within the same stage and configuration.',
    }


def load_history(path):
    return summarize_history(json.loads(Path(path).read_text()))
