import json
import unittest

from evaluation.metrics import EvaluationAccumulator, summarize
from evaluation.predictions import PredictionRecord


def records(labels, predictions):
    return [PredictionRecord(str(index), label, prediction)
            for index, (label, prediction) in enumerate(zip(labels, predictions))]


class EvaluationMetricsTests(unittest.TestCase):
    def test_known_confusion_matrix(self):
        report = summarize(records([0, 0, 1, 1, 1], [0, 1, 1, 0, 1]))
        self.assertEqual(report['confusion'], {'tp': 2, 'fp': 1, 'tn': 1, 'fn': 1})
        self.assertEqual(report['support'], {'normal': 2, 'anomalous': 3})
        metrics = report['metrics']
        self.assertAlmostEqual(metrics['accuracy'], 3 / 5)
        for name in ('precision', 'recall', 'f1'):
            self.assertAlmostEqual(metrics[name], 2 / 3)
        self.assertAlmostEqual(metrics['specificity'], 1 / 2)
        self.assertAlmostEqual(metrics['balanced_accuracy'], 7 / 12)
        self.assertAlmostEqual(metrics['matthews_correlation'], 1 / 6)

    def test_empty_report_has_no_invented_scores(self):
        report = summarize([])
        self.assertEqual(report['coverage']['evaluated'], 0)
        self.assertTrue(all(value is None for value in report['metrics'].values()))
        self.assertIsNone(report['coverage']['evaluation_coverage'])
        json.dumps(report, allow_nan=False)

    def test_perfect_predictions(self):
        report = summarize(records([0, 1], [0, 1]))
        for name in ('accuracy', 'precision', 'recall', 'f1', 'specificity', 'balanced_accuracy', 'matthews_correlation'):
            self.assertEqual(report['metrics'][name], 1)
        self.assertEqual(report['metrics']['false_positive_rate'], 0)
        self.assertEqual(report['metrics']['false_negative_rate'], 0)

    def test_completely_reversed_predictions(self):
        metrics = summarize(records([0, 1], [1, 0]))['metrics']
        self.assertEqual(metrics['accuracy'], 0)
        self.assertEqual(metrics['matthews_correlation'], -1)
        self.assertEqual(metrics['balanced_accuracy'], 0)

    def test_no_positive_predictions_keeps_precision_undefined(self):
        metrics = summarize(records([0, 1], [0, 0]))['metrics']
        self.assertIsNone(metrics['precision'])
        self.assertEqual(metrics['recall'], 0)
        self.assertEqual(metrics['f1'], 0)
        self.assertIsNone(metrics['matthews_correlation'])

    def test_normal_only_reference_keeps_recall_undefined(self):
        metrics = summarize(records([0, 0], [0, 0]))['metrics']
        self.assertEqual(metrics['specificity'], 1)
        self.assertIsNone(metrics['recall'])
        self.assertIsNone(metrics['f1'])
        self.assertIsNone(metrics['balanced_accuracy'])

    def test_anomalous_only_reference_keeps_specificity_undefined(self):
        metrics = summarize(records([1, 1], [1, 1]))['metrics']
        self.assertEqual(metrics['recall'], 1)
        self.assertIsNone(metrics['specificity'])
        self.assertIsNone(metrics['false_positive_rate'])

    def test_missing_outcomes_do_not_enter_the_confusion_matrix(self):
        report = summarize(records([0, None, 1, None], [0, 1, None, None]))
        self.assertEqual(report['confusion'], {'tp': 0, 'fp': 0, 'tn': 1, 'fn': 0})
        self.assertEqual(report['coverage'], {
            'total': 4, 'evaluated': 1, 'excluded': 3, 'unlabeled': 2, 'abstained': 2,
            'label_coverage': 0.5, 'prediction_coverage': 0.5, 'evaluation_coverage': 0.25,
        })
        self.assertEqual(report['metrics']['accuracy'], 1)

    def test_completely_missing_data_has_zero_evaluated_coverage(self):
        report = summarize(records([None], [None]))
        self.assertEqual(report['coverage']['evaluation_coverage'], 0)
        self.assertTrue(all(value is None for value in report['metrics'].values()))

    def test_merging_shards_matches_a_single_pass(self):
        values = records([0, 1, None, 0, 1], [0, 0, 1, 1, None])
        left = EvaluationAccumulator().update(values[:2])
        right = EvaluationAccumulator().update(values[2:])
        self.assertEqual(left.merge(right).snapshot(), summarize(values))

    def test_merge_does_not_average_shard_accuracies(self):
        left = EvaluationAccumulator().update(records([1], [1]))
        right = EvaluationAccumulator().update(records([1] * 9, [0] * 9))
        self.assertEqual(left.merge(right).snapshot()['metrics']['accuracy'], 0.1)

    def test_merging_an_empty_accumulator_preserves_report(self):
        accumulator = EvaluationAccumulator().update(records([0, 1], [0, 1]))
        expected = accumulator.snapshot()
        accumulator.merge(EvaluationAccumulator())
        self.assertEqual(accumulator.snapshot(), expected)

    def test_snapshot_changes_do_not_mutate_accumulator(self):
        accumulator = EvaluationAccumulator().add(PredictionRecord('a', 1, 1))
        snapshot = accumulator.snapshot()
        snapshot['confusion']['tp'] = 999
        self.assertEqual(accumulator.snapshot()['confusion']['tp'], 1)

    def test_invalid_records_fail_before_counters_change(self):
        for label, prediction in [(2, 0), (0, -1), ('normal', 0), (True, 1)]:
            with self.subTest(label=label, prediction=prediction):
                accumulator = EvaluationAccumulator()
                with self.assertRaises(ValueError):
                    accumulator.add(PredictionRecord('bad', label, prediction))
                self.assertEqual(accumulator.total, 0)

    def test_single_pass_generator(self):
        yielded = []
        def stream():
            for record in records([0, 1], [0, 1]):
                yielded.append(record.identifier)
                yield record
        report = summarize(stream())
        self.assertEqual(yielded, ['0', '1'])
        self.assertEqual(report['coverage']['evaluated'], 2)

    def test_report_serializes_without_nonfinite_numbers(self):
        for labels, predictions in [([], []), ([0], [0]), ([1], [0]), ([None], [None])]:
            json.dumps(summarize(records(labels, predictions)), allow_nan=False)


if __name__ == '__main__':
    unittest.main()
