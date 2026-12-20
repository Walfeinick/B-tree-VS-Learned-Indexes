import unittest

import numpy as np

from evaluate import evaluate_series, position_matrix
from learned_index import LearnedIndex


class EvaluationTests(unittest.TestCase):
    def test_matrix_orientation_and_last_position(self):
        matrix = position_matrix(np.array([0, 4, 5, 10]), np.array([5, 10, 5, 0]), 10, 2)
        np.testing.assert_array_equal(matrix, [[0, 2], [1, 1]])

    def test_expansion_in_both_directions(self):
        keys = np.array([10, 20, 30, 30, 30, 30, 100, 110, 120], dtype=np.uint64)
        index = LearnedIndex.build(keys, 2)
        #Для 21 ответ равен hi, расширение нужно только для 31 и 99.
        metrics, matrix = evaluate_series(index, np.array([10, 21, 31, 99, 121], dtype=np.uint64))
        self.assertEqual(matrix.sum(), 5)
        self.assertEqual(metrics["window_queries"], 3)
        self.assertEqual(metrics["expanded_queries"], 2)
        self.assertEqual(metrics["max_error"], 4)
        self.assertEqual(metrics["mae"], 1.8)

    def test_no_windows(self):
        index = LearnedIndex.build(np.array([5], dtype=np.uint64), 1)
        metrics, _ = evaluate_series(index, np.array([5, 6], dtype=np.uint64))
        self.assertIsNone(metrics["mean_window"])
        self.assertIsNone(metrics["expansion_pct"])
