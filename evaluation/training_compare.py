"""Align recorded training stages and expose configuration differences."""
from .training_history import summarize_history

CONFIG_FIELDS = (
    'dataset', 'data', 'bert_path', 'llama_path', 'checkpoint', 'batch_size',
    'accumulation_steps', 'epochs', 'learning_rates', 'minority_ratio',
    'warmup_samples', 'max_samples', 'max_content_len', 'max_seq_len', 'seed',
)


def summary(metadata):
    try:
        return summarize_history(metadata)
    except (KeyError, TypeError, AttributeError, OverflowError) as error:
        raise ValueError('Training metadata contains malformed stages or epoch records.') from error


def difference(left, right):
    return right - left if left is not None and right is not None else None


def compare_training(left_metadata, right_metadata):
    left, right = summary(left_metadata), summary(right_metadata)
    config = []
    for field in CONFIG_FIELDS:
        a, b = left_metadata.get(field), right_metadata.get(field)
        if field not in left_metadata or field not in right_metadata:
            state = 'missing'
        else:
            state = 'matched' if a == b else 'different'
        config.append({'field': field, 'left': a, 'right': b, 'status': state})
    stages = []
    left_stages = {row['stage']: row for row in left['stages']}
    right_stages = {row['stage']: row for row in right['stages']}
    for name in sorted(set(left_stages) | set(right_stages)):
        a, b = left_stages.get(name), right_stages.get(name)
        a_epochs = {row['epoch']: row for row in a['epochs']} if a else {}
        b_epochs = {row['epoch']: row for row in b['epochs']} if b else {}
        epochs = []
        for number in sorted(set(a_epochs) | set(b_epochs)):
            first, second = a_epochs.get(number), b_epochs.get(number)
            epochs.append({
                'epoch': number, 'left': first, 'right': second,
                'loss_delta': difference(first['loss'], second['loss']) if first and second else None,
                'class_token_accuracy_delta': difference(first['class_token_accuracy'], second['class_token_accuracy'])
                if first and second else None,
            })
        stages.append({
            'stage': name,
            'presence': 'both' if a and b else 'left_only' if a else 'right_only',
            'left': a, 'right': b, 'epochs': epochs,
            'last_loss_delta': difference(a['last_loss'], b['last_loss']) if a and b else None,
            'common_epochs': len(set(a_epochs) & set(b_epochs)),
        })
    return {
        'left': left, 'right': right, 'configuration': config,
        'recorded_configuration_matches': all(row['status'] == 'matched' for row in config),
        'different_fields': [row['field'] for row in config if row['status'] == 'different'],
        'missing_fields': [row['field'] for row in config if row['status'] == 'missing'],
        'stages': stages,
        'totals_delta': {key: right[key] - left[key] for key in
                         ('total_epochs', 'total_optimizer_updates', 'total_target_tokens')},
        'interpretation': 'Deltas are right minus left and describe recorded training only. '
                          'Different or missing settings can make loss comparisons misleading. '
                          'Matching recorded settings does not prove identical training data or base weights. '
                          'Training loss and class-token accuracy are not held-out anomaly detection quality.',
    }
