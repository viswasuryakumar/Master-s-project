"""Evaluate explicitly supplied anomaly scores at selected thresholds."""
import math
from dataclasses import replace
from .metrics import summarize


def threshold_report(records, thresholds=None):
    rows = list(records)
    thresholds = [i / 20 for i in range(21)] if thresholds is None else sorted(set(thresholds))
    if not thresholds or len(thresholds) > 101:
        raise ValueError('Choose between one and 101 thresholds.')
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in thresholds):
        raise ValueError('Thresholds must be finite numbers between zero and one.')
    scored = [row for row in rows if row.score is not None]
    if not scored:
        raise ValueError('No supplied scores are available; scores are not inferred from predicted labels.')
    if any(not math.isfinite(row.score) or not 0 <= row.score <= 1 for row in scored):
        raise ValueError('Supplied scores must be finite numbers between zero and one.')
    labeled = sum(row.label is not None for row in scored)
    if not labeled:
        raise ValueError('Reference labels are required to evaluate score thresholds.')
    curve = []
    for threshold in thresholds:
        # A score equal to the threshold belongs to the anomalous class.
        predicted = (replace(row, prediction=int(row.score >= threshold) if row.score is not None else None) for row in rows)
        report = summarize(predicted)
        curve.append({'threshold': threshold, 'metrics': report['metrics'], 'confusion': report['confusion']})
    return {
        'coverage': {'total': len(rows), 'with_scores': len(scored), 'evaluated': labeled,
                     'missing_scores': len(rows) - len(scored), 'unlabeled_scored': len(scored) - labeled},
        'comparison': 'score >= threshold',
        'curve': curve,
        'interpretation': 'Scores are supplied by the input file. Threshold sweeps do not establish probability calibration or replace held-out evaluation.',
    }
