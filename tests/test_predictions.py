import csv
from dataclasses import FrozenInstanceError
from pathlib import Path
import tempfile
import unittest

from evaluation.predictions import (
    PredictionColumns, PredictionFormatError, PredictionRecord, read_predictions,
)


class PredictionReaderTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / 'predictions.csv'

    def write(self, rows, headers=None, encoding='utf-8'):
        with self.path.open('w', encoding=encoding, newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(headers or ['sequence_index', 'label', 'prediction', 'response'])
            writer.writerows(rows)
        return self.path

    def test_standard_evaluator_export(self):
        records = list(read_predictions(self.write([
            ['0', 0, 0, 'The sequence is normal.'],
            ['1', 1, 0, 'The sequence is normal.'],
        ])))
        self.assertEqual([record.identifier for record in records], ['0', '1'])
        self.assertEqual([record.outcome for record in records], ['tn', 'fn'])
        self.assertTrue(all(record.evaluated for record in records))

    def test_missing_labels_and_abstentions_are_not_normal_predictions(self):
        records = list(read_predictions(self.write([
            ['unlabeled', '', 1, 'anomalous'],
            ['abstained', 1, '', 'No classification'],
            ['both-missing', '', '', ''],
        ])))
        self.assertTrue(all(not record.evaluated for record in records))
        self.assertTrue(all(record.outcome is None for record in records))
        self.assertIsNone(records[1].prediction)

    def test_case_insensitive_named_labels(self):
        record = next(read_predictions(self.write([['x', 'NORMAL', 'Anomalous', '']])))
        self.assertEqual((record.label, record.prediction, record.outcome), (0, 1, 'fp'))

    def test_all_confusion_outcomes(self):
        for label, prediction, outcome in [(1, 1, 'tp'), (1, 0, 'fn'), (0, 1, 'fp'), (0, 0, 'tn')]:
            with self.subTest(outcome=outcome):
                self.assertEqual(PredictionRecord('x', label, prediction).outcome, outcome)

    def test_custom_column_mapping_and_optional_score(self):
        path = self.write([['a', 'normal', 'anomalous', '0.75', 'HDFS']],
                          ['id', 'truth', 'guess', 'confidence', 'profile'])
        columns = PredictionColumns(identifier='id', label='truth', prediction='guess',
                                    score='confidence', group='profile')
        record = next(read_predictions(path, columns))
        self.assertEqual(record.score, 0.75)
        self.assertEqual(record.group, 'HDFS')
        self.assertEqual(record.response, '')

    def test_score_endpoints_and_missing_scores(self):
        self.write([['a', 0, 0, 0], ['b', 1, 1, 1], ['c', 0, 0, '']],
                   ['sequence_index', 'label', 'prediction', 'score'])
        self.assertEqual([row.score for row in read_predictions(self.path)], [0, 1, None])

    def test_nonfinite_and_out_of_range_scores_are_rejected(self):
        for score in ['nan', 'inf', '-inf', '-0.1', '1.1', 'not-a-number']:
            with self.subTest(score=score):
                self.write([['a', 0, 0, score]], ['sequence_index', 'label', 'prediction', 'score'])
                with self.assertRaisesRegex(PredictionFormatError, 'Line 2'):
                    list(read_predictions(self.path))

    def test_unknown_class_labels_are_rejected(self):
        for label in ['abnormal', 'unknown', 'true', '2', '-1']:
            with self.subTest(label=label):
                self.write([['a', 0, label, '']])
                with self.assertRaises(PredictionFormatError):
                    list(read_predictions(self.path))

    def test_utf8_bom_and_multiline_response(self):
        text = 'first line\n日本語, café'
        record = next(read_predictions(self.write([['a', 0, 0, text]], encoding='utf-8-sig')))
        self.assertEqual(record.response, text)
        self.assertGreater(record.source_line, 2)

    def test_identifier_order_and_text_are_preserved(self):
        values = ['009', ' space retained ', '=identifier', '日本語']
        self.write([[value, 0, 0, ''] for value in values])
        self.assertEqual([row.identifier for row in read_predictions(self.path)], values)

    def test_missing_and_duplicate_headers_fail(self):
        for headers in [['sequence_index', 'label'], ['sequence_index', 'label', 'label']]:
            with self.subTest(headers=headers):
                self.write([], headers)
                with self.assertRaises(PredictionFormatError):
                    list(read_predictions(self.path))

    def test_empty_and_header_only_files(self):
        self.path.write_text('')
        with self.assertRaises(PredictionFormatError):
            list(read_predictions(self.path))
        self.write([])
        self.assertEqual(list(read_predictions(self.path)), [])

    def test_ragged_rows_fail_with_line_number(self):
        for row in [['a', 0], ['a', 0, 0, '', 'extra']]:
            with self.subTest(row=row):
                self.write([row])
                with self.assertRaisesRegex(PredictionFormatError, 'Line 2'):
                    list(read_predictions(self.path))

    def test_empty_identifier_is_rejected(self):
        self.write([[' ', 0, 0, '']])
        with self.assertRaisesRegex(PredictionFormatError, 'identifier'):
            list(read_predictions(self.path))

    def test_overlapping_column_mapping_is_rejected(self):
        self.write([['a', 0, 0, '']])
        with self.assertRaisesRegex(PredictionFormatError, 'different columns'):
            list(read_predictions(self.path, PredictionColumns(prediction='label')))

    def test_records_are_immutable(self):
        record = PredictionRecord('a', 0, 1)
        with self.assertRaises(FrozenInstanceError):
            record.prediction = 0


if __name__ == '__main__':
    unittest.main()
