"""Compare descriptive classification metrics across supplied dataset groups."""
from .metrics import EvaluationAccumulator


METRICS = ('accuracy', 'precision', 'recall', 'f1', 'false_positive_rate', 'false_negative_rate')


def group_report(records, minimum_support=5, maximum_groups=100):
    """Consume records once; never silently truncate groups or merge their names."""
    if isinstance(minimum_support, bool) or not isinstance(minimum_support, int) or minimum_support < 1:
        raise ValueError('Minimum support must be a positive integer.')
    if isinstance(maximum_groups, bool) or not isinstance(maximum_groups, int) or not 1 <= maximum_groups <= 1000:
        raise ValueError('Maximum groups must be between 1 and 1000.')
    overall = EvaluationAccumulator()
    ungrouped = EvaluationAccumulator()
    groups = {}
    for record in records:
        overall.add(record)
        if not record.group.strip():
            ungrouped.add(record)
            continue
        if record.group not in groups:
            if len(groups) >= maximum_groups:
                raise ValueError(f'The input exceeds the limit of {maximum_groups} distinct groups.')
            groups[record.group] = EvaluationAccumulator()
        groups[record.group].add(record)
    overall_summary = overall.snapshot()
    rows = []
    for name, accumulator in sorted(groups.items()):
        summary = accumulator.snapshot()
        eligible = summary['coverage']['evaluated'] >= minimum_support
        deltas = {}
        for metric in METRICS:
            value = summary['metrics'][metric]
            baseline = overall_summary['metrics'][metric]
            deltas[metric] = value - baseline if value is not None and baseline is not None else None
        rows.append({'group': name, 'eligible': eligible, 'delta_from_overall': deltas, **summary})
    ranges = {}
    for metric in METRICS:
        available = [(row['group'], row['metrics'][metric]) for row in rows
                     if row['eligible'] and row['metrics'][metric] is not None]
        if len(available) < 2:
            ranges[metric] = None
            continue
        low = min(available, key=lambda item: (item[1], item[0]))
        high = max(available, key=lambda item: (item[1], item[0]))
        ranges[metric] = {'minimum': low[1], 'maximum': high[1], 'spread': high[1] - low[1],
                          'minimum_group': low[0], 'maximum_group': high[0]}
    return {
        'overall': overall_summary,
        'ungrouped': ungrouped.snapshot(),
        'groups': rows,
        'group_count': len(rows),
        'eligible_groups': sum(row['eligible'] for row in rows),
        'minimum_support': minimum_support,
        'metric_ranges': ranges,
        'interpretation': 'Descriptive group comparisons, not significance tests. Low-support groups remain visible '
                          'but are excluded from metric ranges. Overall metrics include ungrouped records.',
    }
