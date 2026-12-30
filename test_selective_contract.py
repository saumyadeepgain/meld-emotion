"""Synthetic validation only; no model weights or text samples."""
import unittest

from scripts.selective_metrics import select_threshold, summarize


class SelectiveContractTests(unittest.TestCase):
    def test_invalid_labels_fail_not_silent_miss(self):
        for labels in ([-1], [2], [0.5], ['0'], [True]):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                summarize([[0.9, 0.1]], labels, 0.8)

    def test_upper_probability_bound(self):
        with self.assertRaises(ValueError):
            summarize([[1.000009, 0.0]], [0], 0.1)

    def test_bad_threshold_selection_contract(self):
        for target in (float('nan'), -0.1, 1.1):
            with self.assertRaises(ValueError):
                select_threshold([], target)
        for count in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                select_threshold([], 0.8, count)

    def test_valid_counts_and_abstention(self):
        p = [[0.9, 0.1], [0.2, 0.8], [0.45, 0.55]]
        self.assertEqual(summarize(p, [0, 1, 0], 0.8)['accuracy'], 1)
        self.assertIsNone(summarize(p, [0, 1, 0], 1)['accuracy'])


if __name__ == '__main__':
    unittest.main()
