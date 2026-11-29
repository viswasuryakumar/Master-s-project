import unittest
from evaluation.predictions import PredictionRecord as Record
from evaluation.thresholds import threshold_report


class ThresholdTests(unittest.TestCase):
    def test_known_threshold_counts_and_ties(self):
        rows = [Record('a', 0, 1, score=0.2), Record('b', 1, 0, score=0.8), Record('c', 0, 0, score=0.5)]
        report = threshold_report(rows, [0.5, 0.9])
        self.assertEqual(report['curve'][0]['confusion'], {'tp': 1, 'fp': 1, 'tn': 1, 'fn': 0})
        self.assertEqual(report['curve'][1]['confusion']['fn'], 1)

    def test_missing_scores_are_excluded_without_changing_records(self):
        rows = [Record('a', 1, 1, score=0.8), Record('b', 0, 0)]
        report = threshold_report(rows, [0.5])
        self.assertEqual(report['coverage']['missing_scores'], 1)
        self.assertEqual(report['curve'][0]['confusion']['tn'], 0)
        self.assertEqual(rows[1].prediction, 0)

    def test_unlabeled_scores_do_not_enter_metrics(self):
        rows = [Record('a', None, 0, score=1), Record('b', 0, 0, score=0)]
        report = threshold_report(rows, [0.5])
        self.assertEqual(report['coverage']['evaluated'], 1)
        self.assertEqual(report['curve'][0]['metrics']['accuracy'], 1)

    def test_missing_scores_or_labels_are_rejected(self):
        for rows in [[Record('a', 1, 1)], [Record('a', None, 1, score=0.8)], []]:
            with self.assertRaises(ValueError):
                threshold_report(rows)

    def test_invalid_thresholds_and_scores_are_rejected(self):
        rows = [Record('a', 1, 1, score=0.8)]
        for thresholds in [[], [-0.1], [1.1], [float('nan')], [float('inf')], [i / 200 for i in range(102)]]:
            with self.assertRaises(ValueError):
                threshold_report(rows, thresholds)
        with self.assertRaises(ValueError):
            threshold_report([Record('a', 1, 1, score=float('nan'))])

    def test_thresholds_are_sorted_and_unique(self):
        report = threshold_report([Record('a', 1, 1, score=0.8)], [1, 0, 0.5, 0.5])
        self.assertEqual([row['threshold'] for row in report['curve']], [0, 0.5, 1])

    def test_original_predictions_do_not_control_threshold_results(self):
        left = threshold_report([Record('a', 1, 0, score=0.8)], [0.5])
        right = threshold_report([Record('a', 1, 1, score=0.8)], [0.5])
        self.assertEqual(left, right)

    def test_generator_input_and_default_curve(self):
        report = threshold_report(iter([Record('a', 0, 0, score=0.2)]))
        self.assertEqual(len(report['curve']), 21)


if __name__ == '__main__':
    unittest.main()
