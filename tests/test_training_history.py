import json
from pathlib import Path
import tempfile
import unittest
from evaluation.training_history import load_history, summarize_history


def epoch(number=1, loss=2):
    return {'epoch': number, 'loss': loss, 'optimizer_updates': 3, 'target_tokens': 20, 'class_token_accuracy': None}


class TrainingHistoryTests(unittest.TestCase):
    def test_stage_totals_and_loss_changes(self):
        report = summarize_history({'epochs': [2, 0, 0, 0], 'stages': [{'stage': 'llama', 'history': [epoch(), epoch(2, 1)]}]})
        self.assertEqual(report['total_optimizer_updates'], 6)
        self.assertEqual(report['total_target_tokens'], 40)
        self.assertEqual(report['stages'][0]['loss_change'], -1)
        self.assertEqual(report['stages'][0]['status'], 'complete')

    def test_missing_active_stage_is_reported(self):
        report = summarize_history({'epochs': [1, 1, 0, 0], 'stages': [{'stage': 'llama', 'history': [epoch()]}]})
        self.assertEqual(report['status'], 'incomplete')
        self.assertEqual(report['stages'][1]['stage'], 'projector')
        self.assertIsNone(report['stages'][1]['last_loss'])

    def test_single_epoch_has_no_invented_loss_delta(self):
        report = summarize_history({'stages': [{'stage': 'all', 'history': [epoch()]}]})
        self.assertIsNone(report['stages'][0]['loss_change'])
        self.assertEqual(report['stages'][0]['status'], 'recorded')

    def test_empty_history(self):
        report = summarize_history({})
        self.assertEqual(report['status'], 'empty')
        json.dumps(report, allow_nan=False)

    def test_nonfinite_and_negative_loss(self):
        for loss in [float('nan'), float('inf'), -1]:
            with self.assertRaises(ValueError):
                summarize_history({'stages': [{'stage': 'all', 'history': [epoch(loss=loss)]}]})

    def test_duplicate_stages_and_nonconsecutive_epochs(self):
        with self.assertRaises(ValueError):
            summarize_history({'stages': [{'stage': 'all', 'history': []}] * 2})
        with self.assertRaises(ValueError):
            summarize_history({'stages': [{'stage': 'all', 'history': [epoch(2)]}]})

    def test_loading_saved_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'training.json'
            path.write_text(json.dumps({'dataset': 'Liberty', 'seed': 42, 'stages': []}))
            report = load_history(path)
        self.assertEqual(report['dataset'], 'Liberty')
        self.assertEqual(report['seed'], 42)


if __name__ == '__main__':
    unittest.main()
