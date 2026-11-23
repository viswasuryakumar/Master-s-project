import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class ReportCommandTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.csv = self.root / 'predictions.csv'
        self.csv.write_text('sequence_index,label,prediction,score\na,0,1,0.1\nb,1,0,0.9\n')

    def run_report(self, *arguments):
        return subprocess.run([sys.executable, '-m', 'evaluation.report', str(self.csv), *map(str, arguments)], capture_output=True, text=True)

    def test_summary_stdout(self):
        result = self.run_report()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['metrics']['accuracy'], 0)

    def test_paired_and_threshold_modes(self):
        paired = self.run_report('--compare', self.csv)
        self.assertEqual(paired.returncode, 0, paired.stderr)
        self.assertEqual(json.loads(paired.stdout)['coverage']['evaluated_pairs'], 2)
        sweep = self.run_report('--thresholds')
        self.assertEqual(sweep.returncode, 0, sweep.stderr)
        row = next(row for row in json.loads(sweep.stdout)['curve'] if row['threshold'] == 0.5)
        self.assertEqual(row['metrics']['accuracy'], 1)

    def test_csv_output_and_atomic_file(self):
        output = self.root / 'reports/summary.csv'
        result = self.run_report('--format', 'csv', '--output', output)
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = dict((row['field'], row['value']) for row in csv.DictReader(io.StringIO(output.read_text())))
        self.assertEqual(rows['coverage.total'], '2')
        self.assertEqual(list(output.parent.iterdir()), [output])
        self.assertEqual(result.stdout, '')

    def test_custom_columns(self):
        self.csv.write_text('id,truth,guess\na,normal,normal\n')
        result = self.run_report('--column', 'identifier=id', '--column', 'label=truth', '--column', 'prediction=guess')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['metrics']['accuracy'], 1)

    def test_input_cannot_be_overwritten(self):
        original = self.csv.read_bytes()
        result = self.run_report('--output', self.csv)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(self.csv.read_bytes(), original)

    def test_bad_mapping_and_missing_file(self):
        self.assertEqual(self.run_report('--column', 'unknown=x').returncode, 2)
        self.csv.unlink()
        self.assertEqual(self.run_report().returncode, 2)

    def test_invalid_scores_do_not_replace_existing_report(self):
        output = self.root / 'report.json'
        output.write_text('preserve me')
        self.csv.write_text('sequence_index,label,prediction,score\na,0,0,nan\n')
        result = self.run_report('--thresholds', '--output', output)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(output.read_text(), 'preserve me')


if __name__ == '__main__':
    unittest.main()
