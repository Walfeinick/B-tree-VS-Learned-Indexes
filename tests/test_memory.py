import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import memory_benchmark as memory
from benchmark_common import BTreeIndex
from learned_index import LearnedIndex
from memory_benchmark import component_sizes, tree_layout


class MemoryTests(unittest.TestCase):
    def test_compilation_check_after_snapshots(self):
        events = []
        keys = np.array([3, 5], dtype=np.uint64)

        def snapshot():
            events.append("snapshot")
            return SimpleNamespace(rss=100, uss=80, peak_wset=120)

        process = SimpleNamespace(pid=1, memory_full_info=snapshot)
        with patch.object(memory, "prepare_trial", return_value=(keys, {}, {})), \
                patch.object(memory.psutil, "Process", return_value=process), \
                patch("benchmark_common.require_compiled_lookup", side_effect=lambda: events.append("jit")):
            memory.run_trial(1, {"unique": 2}, 1)
        self.assertEqual(events, ["snapshot", "snapshot", "snapshot", "jit"])

    def test_peak_column_uses_post_build_snapshot(self):
        trials = [dict(method="btree", repeat=i, pid=i, peak_rss_before=50,
                       peak_rss_after=peak, index_rss_delta_bytes=10, index_uss_delta_bytes=5,
                       components=dict(index_bytes=20, lookup_bytes=20))
                  for i, peak in enumerate((100, 140, 120, 110), start=1)]
        process = SimpleNamespace(memory_info=lambda: SimpleNamespace(peak_wset=0))
        with TemporaryDirectory() as folder, \
                patch.object(memory.psutil, "Process", return_value=process), \
                patch.object(memory, "validate_config", return_value=({}, {"btree": None})), \
                patch.object(memory, "isolated_trials", return_value=trials), \
                patch.object(memory, "create_output", return_value=Path(folder)), \
                patch.object(memory, "save_summary"):
            memory.run()
            with (Path(folder) / "comparison.csv").open(encoding="utf-8") as file:
                row = next(csv.DictReader(file))
            self.assertEqual(float(row["median_peak_rss_through_build_bytes"]), 115)
            self.assertNotIn("median_peak_rss_bytes", row)

    def test_splits_and_growth(self):
        for unique, expected in {
            0: (0, 0, 1, 0),
            1: (1, 16, 1, 2),
            16: (1, 16, 1, 2),
            17: (1, 32, 1, 2),
            120: (1, 128, 1, 2),
            121: (2, 189, 1, 2),
            122: (2, 250, 1, 2),
            181: (3, 311, 1, 4),
        }.items():
            with self.subTest(unique=unique):
                self.assertEqual(tree_layout(unique), expected)
        for leaves, expected in [(999, (1, 1024)), (1000, (3, 1526)),
                                 (1001, (4, 2279)), (1002, (4, 2530)),
                                 (1251, (5, 2781))]:
            with self.subTest(leaves=leaves):
                self.assertEqual(tree_layout(60 * leaves + 1)[2:], expected)

    def test_layout_against_observed_nodes(self):
        #Контрольные значения из B-tree memory cucl.md
        for unique, expected in {
            99_934: (1665, 203136, 6, 3538),
            994_674: (16577, 2022400, 66, 33778),
            9_492_217: (158203, 19300772, 632, 318806),
            100_000: (1666, 203258, 6, 3538),
            1_000_000: (16666, 2033258, 66, 33778),
            10_000_000: (166666, 20333258, 666, 335874),
        }.items():
            with self.subTest(unique=unique):
                self.assertEqual(tree_layout(unique), expected)

    def test_lookup_and_index_sizes(self):
        keys = np.array([3, 3, 4, 10], dtype=np.uint64)
        tree = component_sizes(BTreeIndex(keys), keys, 3)
        self.assertEqual(tree["useful_bytes"], 3 * 16)
        self.assertEqual(tree["lookup_bytes"], tree["index_bytes"])
        self.assertEqual(tree["tree_bytes"], tree["leaf_bytes"] + tree["internal_bytes"])
        model = component_sizes(LearnedIndex.build(keys, 2), keys, 3)
        self.assertEqual(model["parameters_bytes"], 2 * 32)
        self.assertEqual(model["lookup_bytes"] - model["index_bytes"], model["keys_with_header_bytes"])
        self.assertEqual(model["index_bytes"], 64 + model["wrapper_bytes"] + model["array_headers_bytes"])
