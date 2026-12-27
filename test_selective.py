import unittest

from scripts.selective_metrics import select_threshold, summarize


class SelectiveTests(unittest.TestCase):
    def test_no_predictions_has_undefined_accuracy(self):
        result = summarize([[0.6, 0.4]], [0], 0.9)
        self.assertIsNone(result["accuracy"])
        self.assertEqual(result["coverage"], 0)

    def test_maximum_eligible_coverage(self):
        probs = [[0.95, 0.05], [0.8, 0.2], [0.4, 0.6]]
        rows = [summarize(probs, [0, 0, 0], t) for t in [0.9, 0.8, 0.5]]
        self.assertEqual(select_threshold(rows, 0.94, min_count=1), 0.8)
        self.assertIsNone(select_threshold(rows, 0.94))
        self.assertEqual(rows[1]["coverage"], 2 / 3)

    def test_missing_weights_stop_before_download(self):
        from models.confidence_gated_classifier import ConfidenceGatedEmotionClassifier

        with self.assertRaises(FileNotFoundError):
            ConfidenceGatedEmotionClassifier(checkpoint_path="absent-model.pt")

    def test_invalid_rows_are_rejected(self):
        with self.assertRaises(ValueError):
            summarize([[0.4, 0.2]], [0], 0.5)
