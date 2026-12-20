"""Подготовка сводных таблиц и данных для графиков."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from data import PREPARED_DIR, sha256

RESULTS = Path(__file__).resolve().parent / "results"
DATASETS = {"wiki_ts": "Wikipedia", "osm_cellids": "OpenStreetMap"}
SIZES = (100_000, 1_000_000, 10_000_000)
SEGMENTS = (1, 16, 64, 256, 1024, 2048)
METHODS = ("btree", *(f"learned_{s}" for s in SEGMENTS))
SERIES = ("hits", "misses")
QUALITY = ("mae", "max_error", "exact_prediction_pct", "mean_window", "expansion_pct")
MEMORY = ("index_bytes", "lookup_bytes", "median_rss_delta_bytes",
          "median_uss_delta_bytes", "median_peak_rss_through_build_bytes")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def report_folder(category, dataset, size):
    folders = list((RESULTS / category).glob(f"*-{dataset}-{size}"))
    if len(folders) != 1:
        raise ValueError(f"{category}, {dataset}, {size}: нужен один запуск, найдено {len(folders)}")
    return folders[0]


def break_even(build_tree_ms, build_li_ms, tree_ns, li_ns):
    """Число запросов Q > 0, при котором суммарное время методов совпадает."""
    saving_ns = (build_tree_ms - build_li_ms) * 1_000_000
    extra_ns = li_ns - tree_ns
    if extra_ns == 0:
        return None, "equal" if saving_ns == 0 else "parallel"
    q = saving_ns / extra_ns
    if q <= 0:
        return None, "no_positive_crossing"
    return q, "li_first" if extra_ns > 0 else "btree_first"


def gap_counts(keys):
    """Группа 0 – повторы, группа i – расстояния в [2**(i-1), 2**i)."""
    bounds = np.uint64(1) << np.arange(64, dtype=np.uint64)
    counts = np.zeros(65, dtype=np.int64)
    #Общий ключ соседних блоков сохраняет разность на границе.
    for start in range(0, len(keys) - 1, 500_000):
        gaps = np.diff(keys[start:start + 500_001])
        bins = np.searchsorted(bounds, gaps, side="right")
        counts += np.bincount(bins, minlength=len(counts))
    return counts


def distribution(keys):
    #Прореживание касается только линии графика.
    selected = np.linspace(0, len(keys) - 1, min(4001, len(keys)), dtype=int)
    x = np.unique(keys[selected])
    first = np.searchsorted(keys, x, side="left")
    return x, first, gap_counts(keys)


@dataclass
class Sample:
    dataset: str
    size: int
    unique: int
    keys: np.ndarray
    positions: np.ndarray
    gaps: np.ndarray
    trials: np.ndarray  #Серия, метод, повтор
    build_ms: np.ndarray
    memory: dict
    quality: dict
    sources: dict

    @property
    def times(self):
        return np.median(self.trials, axis=-1)

    @property
    def builds(self):
        return np.median(self.build_ms, axis=-1)


def measurements(rows, repeats, field, series=None):
    """Матрица замеров без пропусков и повторных записей."""
    records = [r for r in rows if series is None or r["series"] == series]
    values = {(r["method"], int(r["repeat"])): float(r[field]) for r in records}
    expected = {(m, r) for m in METHODS for r in range(1, repeats + 1)}
    if values.keys() != expected or len(records) != len(expected):
        raise ValueError(f"Неполный набор или повтор замеров {field}, {series}")
    return np.array([[values[m, r] for r in range(1, repeats + 1)] for m in METHODS])


def load_sample(dataset, size):
    folders = {c: report_folder(c, dataset, size) for c in ("benchmark", "memory", "evaluation")}
    bench, mem, evaluation = folders.values()
    prepared = PREPARED_DIR / f"{dataset}_{size}"
    timing, memory = (json.loads((f / "summary.json").read_bytes()) for f in (bench, mem))
    manifest = json.loads((prepared / "manifest.json").read_bytes())
    if not (manifest == timing["manifest"] == memory["manifest"]
            == json.loads((evaluation / "manifest.json").read_bytes())
            and manifest["dataset"] == dataset and manifest["size"] == size):
        raise ValueError(f"Разные выборки в отчётах для {dataset}, {size}")
    repeats = timing["repeats"]
    if repeats != memory["repeats"] or repeats != 8:
        raise ValueError("Для этой серии экспериментов ожидаются восемь повторов")
    path = prepared / "keys.npy"
    if sha256(path) != manifest["sha256"]["keys.npy"]:
        raise ValueError(f"Контрольная сумма не совпала для {path}")
    x, positions, gaps = distribution(np.load(path, mmap_mode="r", allow_pickle=False))

    runs = read_csv(bench / "runs.csv")
    if len(runs) != len(SERIES) * len(METHODS) * repeats or any(
            int(r["queries"]) != manifest["queries_per_series"] for r in runs):
        raise ValueError(f"Неверный размер серий {bench}")
    trials = np.array([measurements(runs, repeats, "ns_per_query", s) for s in SERIES])
    build = measurements(read_csv(bench / "build.csv"), repeats, "build_ns") / 1e6
    comparison = read_csv(mem / "comparison.csv")
    by_method = {r["method"]: r for r in comparison}
    if set(by_method) != set(METHODS) or len(comparison) != len(METHODS):
        raise ValueError(f"Неверный набор методов в {mem}")
    sizes = {k: np.array([float(by_method[m][k]) for m in METHODS]) for k in MEMORY}

    metrics = read_csv(evaluation / "metrics.csv")
    by_model = {(r["series"], int(r["segments"])): r for r in metrics}
    if (len(metrics) != len(SERIES) * len(SEGMENTS)
            or set(by_model) != {(s, n) for s in SERIES for n in SEGMENTS}
            or any(int(r["lookup_errors"]) or int(r["queries"]) != manifest["queries_per_series"]
                   for r in metrics)):
        raise ValueError(f"Нужно проверить метрики и ошибки поиска в {evaluation}")
    quality = {k: np.array([[float(by_model[s, n][k]) for n in SEGMENTS] for s in SERIES])
               for k in QUALITY}
    quality["nmae_pct"] = quality["mae"] / size * 100
    return Sample(dataset, size, manifest["unique"], x, positions, gaps, trials, build,
                  sizes, quality, {k: p.name for k, p in folders.items()})


def export_tables(samples, output):
    output.mkdir(parents=True, exist_ok=True)
    search, build, quality, crossings, gaps = [], [], [], [], []
    for sample in samples:
        common = dict(dataset=sample.dataset, size=sample.size, unique=sample.unique)
        times, ms = sample.times, sample.builds
        mem = sample.memory
        for i, count in enumerate(sample.gaps):
            lower = 0 if i == 0 else 2 ** (i - 1)
            gaps.append(dict(**common, gap_min=lower, gap_max=2**i - 1, pairs=count))
        for j, method in enumerate(METHODS):
            info = dict(**common, method=method, segments=SEGMENTS[j-1] if j else None)
            build.append(dict(**info, median_ms=ms[j], min_ms=sample.build_ms[j].min(),
                              max_ms=sample.build_ms[j].max(), build_btree_over_method=ms[0]/ms[j],
                              **{k: int(v[j]) for k, v in mem.items()},
                              lookup_btree_over_method=mem["lookup_bytes"][0]/mem["lookup_bytes"][j],
                              **sample.sources))
            for i, series in enumerate(SERIES):
                t = times[i]
                runs = sample.trials[i, j]
                search.append(dict(**info, series=series, repeats=len(runs), median_ns=t[j],
                                   min_ns=runs.min(), max_ns=runs.max(), btree_over_method=t[0]/t[j]))
                if not j:
                    continue
                quality.append(dict(**info, series=series,
                                    **{k: v[i, j-1] for k, v in sample.quality.items()}))
                q, status = break_even(ms[0], ms[j], t[0], t[j])
                crossings.append(dict(**info, series=series, tree_ms=ms[0], li_ms=ms[j],
                                      tree_ns=t[0], li_ns=t[j], break_even_queries=q, status=status))
    for name, rows in (("search", search), ("build_memory", build), ("quality", quality),
                       ("break_even", crossings), ("gaps", gaps)):
        write_csv(output / f"{name}.csv", rows)
