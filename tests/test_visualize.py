import unittest

import numpy as np

from plot_data import METHODS, break_even, distribution, gap_counts, measurements
from visualize import PLOTS


class PlotDataTests(unittest.TestCase):
    def test_positions_and_gaps(self):
        keys = np.array([3, 3, 4, 6, 9, 13, 13], dtype=np.uint64)
        x, first, gaps = distribution(keys)
        np.testing.assert_array_equal(x, [3, 4, 6, 9, 13])
        np.testing.assert_array_equal(first, [0, 2, 3, 4, 5])
        np.testing.assert_array_equal(gaps[:4], [2, 1, 2, 1])
        self.assertEqual(gaps.sum(), len(keys)-1)

    def test_gaps_at_block_and_uint64_boundaries(self):
        keys = np.zeros(500_002, dtype=np.uint64)
        keys[-2:] = [2**63 - 1, 2**64 - 1]
        gaps = gap_counts(keys)
        self.assertEqual(gaps.sum(), len(keys)-1)
        self.assertEqual(gaps[0], 499_999)
        self.assertEqual(gaps[63], 1)
        self.assertEqual(gaps[64], 1)

    def test_break_even_units_and_order(self):
        self.assertEqual(break_even(10, 5, 400, 500), (50_000, "li_first"))
        self.assertEqual(break_even(5, 10, 500, 400), (50_000, "btree_first"))

    def test_no_unique_positive_crossing(self):
        self.assertEqual(break_even(5, 10, 400, 500), (None, "no_positive_crossing"))
        self.assertEqual(break_even(5, 5, 400, 500), (None, "no_positive_crossing"))
        self.assertEqual(break_even(5, 10, 400, 400), (None, "parallel"))
        self.assertEqual(break_even(5, 5, 400, 400), (None, "equal"))

    def test_mixed_order_and_missing_or_duplicate_runs(self):
        rows = [dict(method=m, repeat=i, time=10*i+j)
                for i in (2, 1) for j, m in enumerate(METHODS)]
        times = measurements(rows, 2, "time")
        np.testing.assert_array_equal(times[:, 0], np.arange(len(METHODS))+10)
        for incomplete in (rows[:-1], rows+[rows[0]], rows[:-1]+[rows[0]]):
            with self.assertRaises(ValueError):
                measurements(incomplete, 2, "time")

    def test_catalog_numbers_and_paths_are_unique(self):
        numbers = [p[0] for p in PLOTS]
        self.assertEqual(numbers, sorted(set(numbers)))
        self.assertEqual(len({(p[1], p[2]) for p in PLOTS}), len(PLOTS))
