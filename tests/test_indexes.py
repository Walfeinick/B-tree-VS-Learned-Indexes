import unittest

import numpy as np

from benchmark_common import BTreeIndex
from learned_index import LearnedIndex, rounded_positions


class IndexTests(unittest.TestCase):
    def test_lower_bound(self):
        maximum = 2**64 - 1
        for values in ([], [3], [3, 3, 3], [1, 3, 3, 7],
                       [0, 2**53, 2**53 + 1, maximum, maximum]):
            keys = np.array(values, dtype=np.uint64)
            indexes = [BTreeIndex(keys), *(LearnedIndex.build(keys, s) for s in (1, 2, 8))]
            for index in indexes:
                for q in (0, 1, 2, 3, 4, 7, 8, 2**53, 2**53 + 1, maximum - 1, maximum):
                    with self.subTest(index=type(index).__name__, values=values, q=q):
                        expected = keys.searchsorted(np.uint64(q))
                        for query in (q, np.uint64(q)):
                            result = index.lower_bound(query)
                            self.assertIs(type(result), int)
                            self.assertEqual(result, expected)

    def test_refine_in_both_directions(self):
        keys = np.repeat(np.arange(0, 100, 2, dtype=np.uint64), 3)
        index = LearnedIndex.build(keys, 1)
        #Ошибочный прогноз на каждом краю проверяет оба направления поиска.
        index.model.slopes[:] = 0
        index.model.max_errors[:] = 0
        for prediction in (0, len(keys)):
            index.model.intercepts[:] = prediction
            for q in range(100):
                self.assertEqual(index.lower_bound(q), keys.searchsorted(np.uint64(q)))

    def test_readonly_and_unsigned_boundaries(self):
        keys = np.array([3, 3, 2**53, 2**53 + 1, 2**63 - 1, 2**63,
                         2**63 + 1, 2**64 - 2], dtype=np.uint64)
        keys.flags.writeable = False
        index = LearnedIndex.build(keys, 3)
        for value in keys.tolist():
            for q in (value - 1, value, value + 1):
                self.assertEqual(index.lower_bound(q), keys.searchsorted(np.uint64(q)))
        self.assertEqual(index.lower_bound(-1), 0)
        self.assertEqual(index.lower_bound(2**64), len(keys))

    def test_scalar_rounding_matches_training(self):
        keys = np.arange(8, dtype=np.uint64) + np.uint64(2**63)
        model = LearnedIndex.build(keys, 1).model
        for offset in (-1.5, 0.5, 1.5):
            model.intercepts[0] = offset
            expected = rounded_positions(np.arange(8), 1.0, offset, len(keys))
            self.assertEqual([model.predict_position(k) for k in keys], expected.tolist())
