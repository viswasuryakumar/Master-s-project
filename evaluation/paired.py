"""Compare saved predictions on an explicitly aligned evaluation cohort."""
from .metrics import summarize


def index_records(records):
    indexed = {}
    for record in records:
        if record.identifier in indexed:
            raise ValueError(f'Duplicate sequence identifier: {record.identifier!r}')
        indexed[record.identifier] = record
    return indexed


def compare_predictions(left_records, right_records, example_limit=25):
    left = index_records(left_records)
    right = index_records(right_records)
    common = [identifier for identifier in left if identifier in right]
    left_only = [identifier for identifier in left if identifier not in right]
    right_only = [identifier for identifier in right if identifier not in left]
    paired_left = []
    paired_right = []
    disagreements = []
    conflicts = []
    missing_labels = 0
    missing_predictions = 0
    left_only_correct = 0
    right_only_correct = 0
    both_correct = 0
    both_wrong = 0
    disagreement_count = 0
    for identifier in common:
        first, second = left[identifier], right[identifier]
        unlabeled = first.label is None or second.label is None
        abstained = first.prediction is None or second.prediction is None
        missing_labels += unlabeled
        missing_predictions += abstained
        if not unlabeled and first.label != second.label:
            conflicts.append(identifier)
            continue
        if unlabeled or abstained:
            continue
        paired_left.append(first)
        paired_right.append(second)
        first_correct = first.prediction == first.label
        second_correct = second.prediction == second.label
        both_correct += first_correct and second_correct
        both_wrong += not first_correct and not second_correct
        left_only_correct += first_correct and not second_correct
        right_only_correct += second_correct and not first_correct
        if first.prediction != second.prediction:
            disagreement_count += 1
            if len(disagreements) < example_limit:
                disagreements.append({
                    'sequence_id': identifier,
                    'label': first.label,
                    'left_prediction': first.prediction,
                    'right_prediction': second.prediction,
                    'left_outcome': first.outcome,
                    'right_outcome': second.outcome,
                })
    left_report = summarize(paired_left)
    right_report = summarize(paired_right)
    deltas = {}
    for name, first in left_report['metrics'].items():
        second = right_report['metrics'][name]
        deltas[name] = second - first if first is not None and second is not None else None
    evaluated = len(paired_left)
    return {
        'alignment_basis': 'sequence_id',
        'coverage': {
            'left_total': len(left), 'right_total': len(right), 'shared_ids': len(common),
            'evaluated_pairs': evaluated, 'excluded_shared': len(common) - evaluated,
            'left_only': len(left_only), 'right_only': len(right_only),
            'missing_labels': missing_labels, 'missing_predictions': missing_predictions,
            'conflicting_labels': len(conflicts),
        },
        'left': left_report,
        'right': right_report,
        'metric_deltas_right_minus_left': deltas,
        'paired_outcomes': {
            'both_correct': both_correct, 'both_wrong': both_wrong,
            'left_only_correct': left_only_correct, 'right_only_correct': right_only_correct,
            'disagreements': disagreement_count,
        },
        'examples': {
            'disagreements': disagreements,
            'left_only_ids': left_only[:example_limit],
            'right_only_ids': right_only[:example_limit],
            'conflicting_label_ids': conflicts[:example_limit],
        },
        'interpretation': 'Rows are aligned by identifier. Both runs must use the same input sequences for a meaningful comparison.',
    }
