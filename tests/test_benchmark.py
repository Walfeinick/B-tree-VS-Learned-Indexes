import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import benchmark_common as benchmark
import inference_time_benchmark as timing


class ConfigTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        sample = Path(folder.name)
        manifest = dict(dataset="wiki_ts", size=10, unique=8, queries_per_series=20)
        (sample / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        settings = patch.multiple(benchmark, SAMPLE=sample, DATASET="wiki_ts", SIZE=10,
                                  SEGMENTS=(1, 8), REPEATS=5, WARMUP_QUERIES=20)
        settings.start()
        self.addCleanup(settings.stop)

    def test_methods(self):
        _, methods = benchmark.validate_config()
        self.assertEqual(methods, {"btree": None, "learned_1": 1, "learned_8": 8})
        with patch.multiple(benchmark, SEGMENTS=(), WARMUP_QUERIES=0):
            self.assertEqual(benchmark.validate_config()[1], {"btree": None})

    def test_numba_required_only_for_learned_lookup(self):
        for lookup in (lambda: None, SimpleNamespace(nopython_signatures=[])):
            with self.subTest(lookup=lookup), patch.object(benchmark, "_lower_bound", lookup):
                with self.assertRaisesRegex(RuntimeError, "NUMBA_DISABLE_JIT"):
                    benchmark.validate_config()
                with patch.object(benchmark, "SEGMENTS", ()):
                    self.assertEqual(benchmark.validate_config()[1], {"btree": None})

    def test_worker_checks_own_compilation(self):
        with patch.object(benchmark, "_lower_bound", lambda: None):
            with self.assertRaisesRegex(RuntimeError, "Numba"):
                benchmark.verify_index(None, 1, {}, {})

    def test_invalid_segments(self):
        for value in (8, (0,), (-1,), (True,), (1.5,), (8, 8), (9,)):
            with self.subTest(value=value), patch.object(benchmark, "SEGMENTS", value):
                with self.assertRaisesRegex(ValueError, "SEGMENTS"):
                    benchmark.validate_config()

    def test_invalid_settings(self):
        for name, value in (("DATASET", "unknown"), ("SIZE", 0), ("REPEATS", 4),
                            ("WARMUP_QUERIES", -1), ("WARMUP_QUERIES", 21)):
            with self.subTest(name=name, value=value), patch.object(benchmark, name, value):
                with self.assertRaisesRegex(ValueError, name):
                    benchmark.validate_config()

    def test_missing_sample(self):
        with patch.object(benchmark, "SAMPLE", benchmark.SAMPLE / "missing"):
            with self.assertRaises(FileNotFoundError):
                benchmark.validate_config()


class TimingTests(unittest.TestCase):
    def test_series_order_over_two_cycles(self):
        keys = np.array([2, 4], dtype=np.uint64)
        queries = {"hits": [2, 4], "misses": [3]}
        expected = {"hits": [0, 1], "misses": [1]}
        forward = [("hits", 1, 2), ("misses", 2, 1)]
        reverse = [("misses", 1, 1), ("hits", 2, 2)]
        schedule = [forward, forward, reverse, reverse] * 2
        with patch.object(timing, "prepare_trial", return_value=(keys, queries, expected)):
            for repeat, order in enumerate(schedule, start=1):
                for segments in (None, 1):
                    with self.subTest(repeat=repeat, segments=segments):
                        rows = timing.run_trial(segments, {}, repeat)["rows"]
                        self.assertEqual([(r["series"], r["series_order"], r["queries"])
                                          for r in rows], order)
