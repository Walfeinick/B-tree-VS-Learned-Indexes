"""Загрузка выборок, проверка индексов и запуск замеров."""

import csv
import gc
import json
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta, timezone
from importlib.metadata import version
from multiprocessing import get_context
from operator import index as integer_key
from statistics import median


import numpy as np
import psutil

from BTrees._QQBTree import QQBTree  #Только C-реализация

from benchmark_config import DATASET, REPEATS, SEGMENTS, SIZE, WARMUP_QUERIES
from data import DATASETS, PREPARED_DIR, sha256
from learned_index import LearnedIndex, _lower_bound

MSK = timezone(timedelta(hours=3))
SAMPLE = PREPARED_DIR / f"{DATASET}_{SIZE}"
RESULTS_DIR = PREPARED_DIR.parents[1] / "results"


class BTreeIndex:
    def __init__(self, keys):
        self.size = len(keys)
        self.tree = QQBTree()
        for position, key in enumerate(keys):
            self.tree.insert(int(key), position)  #При повторе остается первая позиция

    def lower_bound(self, key: int | np.uint64) -> int:
        return next(self.tree.itervalues(min=integer_key(key)), self.size)


def require_compiled_lookup():
    #Явная сигнатура запускает компиляцию при импорте.
    if not getattr(_lower_bound, "nopython_signatures", None):
        raise RuntimeError("Numba не скомпилировала поиск LI. Нужно проверить NUMBA_DISABLE_JIT")


def validate_config():
    if not isinstance(DATASET, str) or DATASET not in DATASETS:
        raise ValueError("Неизвестный DATASET в benchmark_config.py")
    if type(SIZE) is not int or SIZE <= 0:
        raise ValueError("SIZE должен быть положительным целым числом")
    if type(REPEATS) is not int or REPEATS < 5:
        raise ValueError("REPEATS должен быть целым числом не меньше 5")
    if not isinstance(SEGMENTS, (list, tuple)) or any(type(n) is not int or n < 1 for n in SEGMENTS):
        raise ValueError("В SEGMENTS нужно указать список или кортеж положительных целых чисел, например (64,)")
    if len(set(SEGMENTS)) != len(SEGMENTS):
        raise ValueError("Значения SEGMENTS не должны повторяться")

    path = SAMPLE / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Нет готовой выборки в {SAMPLE}. Нужно проверить benchmark_config.py")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["dataset"] != DATASET or manifest["size"] != SIZE:
        raise ValueError(f"Настройки не соответствуют выборке {SAMPLE}")
    if any(n > manifest["unique"] for n in SEGMENTS):
        raise ValueError(f"SEGMENTS превышает число различных ключей ({manifest['unique']})")
    if type(WARMUP_QUERIES) is not int or not 0 <= WARMUP_QUERIES <= manifest["queries_per_series"]:
        raise ValueError("WARMUP_QUERIES должен быть от 0 до числа запросов в серии")
    if SEGMENTS:
        require_compiled_lookup()
    return manifest, {"btree": None, **{f"learned_{n}": n for n in SEGMENTS}}


def check_answers(index, queries, expected):
    for key, position in zip(queries, expected, strict=True):
        actual = index.lower_bound(key)
        if actual != position:
            raise ValueError(f"lower_bound({key}): получено {actual}, ожидалось {position}")


def load_sample():
    manifest = json.loads((SAMPLE / "manifest.json").read_text(encoding="utf-8"))
    arrays = {}
    for name in ("keys", "hits", "misses"):
        path = SAMPLE / f"{name}.npy"
        if sha256(path) != manifest["sha256"][path.name]:
            raise ValueError(f"Контрольная сумма не совпала: {path}")
        arrays[name] = np.load(path, allow_pickle=False)
        if arrays[name].dtype != np.uint64 or arrays[name].ndim != 1:
            raise ValueError(f"Ожидается одномерный массив uint64: {path}")
    keys = arrays.pop("keys")
    if manifest["dataset"] != DATASET or manifest["size"] != SIZE or len(keys) != SIZE:
        raise ValueError(f"Датасет или размер выборки не соответствует настройкам: {SAMPLE}")
    if manifest["source"] != DATASETS[DATASET]["source"]:
        raise ValueError("Источник выборки отличается от выбранного датасета")
    if any(len(q) != manifest["queries_per_series"] or not len(q) for q in arrays.values()):
        raise ValueError("Некорректный размер серии запросов")
    return manifest, keys, arrays


def prepare_trial(manifest):
    loaded, keys, arrays = load_sample()
    if loaded != manifest:
        raise ValueError("Выборка изменилась во время замеров")
    queries = {name: values.tolist() for name, values in arrays.items()}
    expected = {name: keys.searchsorted(values, side="left") for name, values in arrays.items()}
    #Для одинаковых условий Numba прогревается и в процессе B-tree.
    LearnedIndex.build(np.array([1, 3], dtype=np.uint64), 1).lower_bound(2)
    keys.sum()
    gc.collect()
    return keys, queries, expected


def build_index(keys, segments):
    return BTreeIndex(keys) if segments is None else LearnedIndex.build(keys, segments)


def verify_index(index, segments, queries, expected):
    if segments is not None:
        require_compiled_lookup()
        if len(index.model.starts) != segments:
            raise ValueError("Фактическое число участков отличается от SEGMENTS")
    for series, values in queries.items():
        check_answers(index, values, expected[series])


def isolated_trials(run_trial, manifest, configs):
    """Каждый замер идет в новом процессе, строго по очереди."""
    methods = list(configs)
    print(f"Выборка: {SAMPLE.name}, методы: {', '.join(methods)}", flush=True)
    for repeat in range(1, REPEATS + 1):
        for method in (methods if repeat % 2 else methods[::-1]):
            with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as worker:
                trial = worker.submit(run_trial, configs[method], manifest, repeat).result()
            print(f"{repeat}/{REPEATS} {method} PID={trial['pid']}", flush=True)
            yield dict(method=method, repeat=repeat, **trial)


def spread(values):
    return dict(median=median(values), min=min(values), max=max(values))


def create_output(category, started):
    stamp = started.strftime("%Y%m%dT%H%M%S%f")
    output = RESULTS_DIR / category / f"{stamp}-{DATASET}-{SIZE}"
    output.mkdir(parents=True)
    return output


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def save_summary(output, started, manifest, stats, **settings):
    report = dict(started_at=started.isoformat(), sample=SAMPLE.name, manifest=manifest,
                  repeats=REPEATS, lookup_threads=1, python=sys.version, os=platform.platform(),
                  cpu=platform.processor(), ram_bytes=psutil.virtual_memory().total,
                  learned_lookup="numba" if SEGMENTS else None, **settings,
                  packages={p: version(p) for p in ("numpy", "BTrees", "psutil", "numba", "llvmlite")},
                  checked_queries={name: manifest["queries_per_series"] for name in ("hits", "misses")},
                  results=stats)
    (output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(output)
