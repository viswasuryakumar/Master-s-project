import json
import unittest

from evaluation.paired import compare_predictions
from evaluation.predictions import PredictionRecord as Record


class PairedEvaluationTests(unittest.TestCase):
    def test_known_paired_outcomes(self):
        left = [Record('a', 1, 1), Record('b', 0, 1), Record('c', 1, 0), Record('d', 0, 0)]
        right = [Record('a', 1, 0), Record('b', 0, 0), Record('c', 1, 0), Record('d', 0, 0)]
        result = compare_predictions(left, right)
        self.assertEqual(result['paired_outcomes'], {'both_correct': 1, 'both_wrong': 1,
                         'left_only_correct': 1, 'right_only_correct': 1, 'disagreements': 2})
        self.assertEqual(result['coverage']['evaluated_pairs'], 4)
        self.assertEqual(result['metric_deltas_right_minus_left']['accuracy'], 0)

    def test_alignment_uses_ids_not_row_order(self):
        left = [Record('a', 1, 1), Record('b', 0, 0)]
        result = compare_predictions(left, reversed(left))
        self.assertEqual(result['paired_outcomes']['both_correct'], 2)
        self.assertEqual(result['paired_outcomes']['disagreements'], 0)

    def test_unmatched_records_do_not_change_shared_metrics(self):
        result = compare_predictions([Record('a', 1, 1), Record('left', 1, 0)],
                                     [Record('a', 1, 1), Record('right', 0, 1)])
        self.assertEqual(result['left']['metrics']['accuracy'], 1)
        self.assertEqual(result['right']['metrics']['accuracy'], 1)
        self.assertEqual(result['coverage']['left_only'], 1)
        self.assertEqual(result['examples']['right_only_ids'], ['right'])

    def test_conflicting_labels_are_excluded(self):
        result = compare_predictions([Record('a', 1, 1)], [Record('a', 0, 1)])
        self.assertEqual(result['coverage']['conflicting_labels'], 1)
        self.assertEqual(result['coverage']['evaluated_pairs'], 0)
        self.assertEqual(result['examples']['conflicting_label_ids'], ['a'])

    def test_missing_predictions_are_not_paired_errors(self):
        result = compare_predictions([Record('a', 1, None)], [Record('a', 1, 0)])
        self.assertEqual(result['coverage']['missing_predictions'], 1)
        self.assertEqual(result['paired_outcomes']['both_wrong'], 0)

    def test_missing_labels_exclude_the_pair(self):
        result = compare_predictions([Record('a', None, 1)], [Record('a', 1, 1)])
        self.assertEqual(result['coverage']['missing_labels'], 1)
        self.assertEqual(result['coverage']['evaluated_pairs'], 0)

    def test_duplicate_ids_fail_in_either_run(self):
        rows = [Record('same', 0, 0), Record('same', 1, 1)]
        for left, right in [(rows, []), ([], rows)]:
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                compare_predictions(left, right)

    def test_empty_comparison_is_json_safe(self):
        result = compare_predictions([], [])
        self.assertTrue(all(value is None for value in result['metric_deltas_right_minus_left'].values()))
        json.dumps(result, allow_nan=False)

    def test_examples_are_bounded_but_counts_are_complete(self):
        left = [Record(str(i), 1, 1) for i in range(100)]
        right = [Record(str(i), 1, 0) for i in range(100)]
        result = compare_predictions(left, right, example_limit=3)
        self.assertEqual(result['paired_outcomes']['disagreements'], 100)
        self.assertEqual(len(result['examples']['disagreements']), 3)

    def test_delta_direction_is_right_minus_left(self):
        result = compare_predictions([Record('a', 1, 0)], [Record('a', 1, 1)])
        self.assertEqual(result['metric_deltas_right_minus_left']['accuracy'], 1)

    def test_single_pass_inputs(self):
        rows = [Record('a', 0, 0)]
        self.assertEqual(compare_predictions(iter(rows), iter(rows))['coverage']['evaluated_pairs'], 1)


if __name__ == '__main__':
    unittest.main()
