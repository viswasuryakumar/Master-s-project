"""Summarize saved classifications while keeping missing outcomes explicit."""
import math
from dataclasses import dataclass, fields

from .predictions import PredictionRecord


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


@dataclass
class EvaluationAccumulator:
    total: int = 0
    unlabeled: int = 0
    abstained: int = 0
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    def add(self, record: PredictionRecord):
        for name, value in (('label', record.label), ('prediction', record.prediction)):
            if value is not None and (isinstance(value, bool) or value not in (0, 1)):
                raise ValueError(f'{name} must be zero, one, or missing.')
        self.total += 1
        self.unlabeled += record.label is None
        self.abstained += record.prediction is None
        if record.evaluated:
            outcome = record.outcome
            setattr(self, outcome, getattr(self, outcome) + 1)
        return self

    def update(self, records):
        for record in records:
            self.add(record)
        return self

    def merge(self, other):
        """Combine disjoint result shards without averaging their metric values."""
        for field in fields(self):
            setattr(self, field.name, getattr(self, field.name) + getattr(other, field.name))
        return self

    def snapshot(self):
        evaluated = self.tp + self.fp + self.tn + self.fn
        positive = self.tp + self.fn
        negative = self.tn + self.fp
        precision = ratio(self.tp, self.tp + self.fp)
        recall = ratio(self.tp, positive)
        specificity = ratio(self.tn, negative)
        # MCC is undefined when either reference or predicted classes lack variation.
        product = positive * negative * (self.tp + self.fp) * (self.tn + self.fn)
        matthews = (self.tp * self.tn - self.fp * self.fn) / math.sqrt(product) if product else None
        return {
            'coverage': {
                'total': self.total,
                'evaluated': evaluated,
                'excluded': self.total - evaluated,
                'unlabeled': self.unlabeled,
                'abstained': self.abstained,
                'label_coverage': ratio(self.total - self.unlabeled, self.total),
                'prediction_coverage': ratio(self.total - self.abstained, self.total),
                'evaluation_coverage': ratio(evaluated, self.total),
            },
            'confusion': {'tp': self.tp, 'fp': self.fp, 'tn': self.tn, 'fn': self.fn},
            'support': {'normal': negative, 'anomalous': positive},
            'metrics': {
                'accuracy': ratio(self.tp + self.tn, evaluated),
                'precision': precision,
                'recall': recall,
                'f1': ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn),
                'specificity': specificity,
                'negative_predictive_value': ratio(self.tn, self.tn + self.fn),
                'false_positive_rate': ratio(self.fp, negative),
                'false_negative_rate': ratio(self.fn, positive),
                'balanced_accuracy': (recall + specificity) / 2 if recall is not None and specificity is not None else None,
                'matthews_correlation': matthews,
                'anomaly_prevalence': ratio(positive, evaluated),
            },
        }


def summarize(records):
    """Consume an iterable once and return a JSON-safe report."""
    return EvaluationAccumulator().update(records).snapshot()
