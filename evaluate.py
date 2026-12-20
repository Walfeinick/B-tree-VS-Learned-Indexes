"""Оценка прогнозов LI до точного поиска."""

import csv
import json
from datetime import datetime, timedelta, timezone

import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure

from benchmark_common import RESULTS_DIR, check_answers, load_sample, validate_config
from benchmark_config import DATASET, SEGMENTS, SIZE
from learned_index import LearnedIndex


def position_matrix(expected, predicted, size, bins=10):
    """Строки – эталон, столбцы – прогноз. Позиция N входит в последнюю группу."""
    bins = min(bins, size)
    rows = np.minimum(expected * bins // size, bins - 1)
    cols = np.minimum(predicted * bins // size, bins - 1)
    return np.bincount(rows * bins + cols, minlength=bins**2).reshape(bins, bins)


def evaluate_series(index, queries):
    keys, model = index.keys, index.model
    expected = keys.searchsorted(queries, side="left")
    check_answers(index, queries.tolist(), expected)
    predicted = np.fromiter((model.predict_position(q) for q in queries), dtype=np.int64)
    errors = np.abs(predicted - expected)

    #Запросы с готовым ответом не входят в статистику окна.
    active = (queries > keys[0]) & (queries <= keys[-1])
    groups = model.starts.searchsorted(queries[active], side="right") - 1
    radius = model.max_errors[groups]
    lo = np.maximum(0, predicted[active] - radius)
    hi = np.minimum(len(keys), predicted[active] + radius + 1)
    #Для среза [lo, hi) позиция вставки hi тоже допустима.
    target = expected[active]
    expanded = int(np.count_nonzero((target < lo) | (target > hi)))
    count = len(target)
    metrics = dict(queries=len(queries), mae=float(errors.mean()), max_error=int(errors.max()),
                   exact_prediction_pct=100 * float(np.mean(errors == 0)),
                   window_queries=count, mean_window=float((hi - lo).mean()) if count else None,
                   expanded_queries=expanded, expansion_pct=100 * expanded / count if count else None,
                   lookup_errors=0)
    return metrics, position_matrix(expected, predicted, len(keys))


def plot_matrices(matrices, series, output):
    columns = min(2, len(matrices))
    rows = (len(matrices) + columns - 1) // columns
    fig = Figure(figsize=(6.6 * columns, 5.7 * rows + 1), layout="constrained")
    axes = fig.subplots(rows, columns, squeeze=False)
    kind = "существующие" if series == "hits" else "отсутствующие"
    fig.suptitle(f"{DATASET}  ·  {SIZE:,} ключей  ·  {kind} ключи\n"
                 "Позиции до уточнения, в % от длины массива", fontsize=15)
    norm = LogNorm(vmin=1, vmax=max(2, max(m.max() for m in matrices.values())))
    for ax, (segments, matrix) in zip(axes.flat, matrices.items()):
        image = ax.imshow(np.ma.masked_equal(matrix, 0), cmap="Blues", norm=norm)
        ticks = np.arange(len(matrix))
        labels = [f"{i*100/len(matrix):g}–{(i+1)*100/len(matrix):g}" for i in ticks]
        ax.set_xticks(ticks, labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(ticks, labels, fontsize=8)
        ax.set_xlabel("Прогноз модели")
        ax.set_ylabel("Истинная позиция")
        ax.set_title(f"S = {segments}   ·   в своём диапазоне {100*matrix.trace()/matrix.sum():.3f}%")
        for (i, j), value in np.ndenumerate(matrix):
            if value:
                ax.text(j, i, str(value), ha="center", va="center", fontsize=8,
                        color="white" if norm(value) > 0.6 else "#102945")
    for ax in list(axes.flat)[len(matrices):]:
        ax.remove()
    fig.colorbar(image, ax=fig.axes, shrink=0.7, label="Число запросов (логарифмическая шкала)")
    fig.savefig(output / f"confusion_{series}.png", dpi=150)


def run():
    manifest, _ = validate_config()
    if not SEGMENTS:
        raise ValueError("Для оценки модели нужно указать хотя бы одно число участков в SEGMENTS")
    loaded, keys, arrays = load_sample()
    if loaded != manifest:
        raise ValueError("Выборка изменилась во время загрузки")
    rows = []
    matrices = {name: {} for name in arrays}
    for segments in SEGMENTS:
        index = LearnedIndex.build(keys, segments)
        for series, queries in arrays.items():
            metrics, matrix = evaluate_series(index, queries)
            rows.append(dict(dataset=DATASET, size=SIZE, segments=segments, series=series, **metrics))
            matrices[series][segments] = matrix
    stamp = datetime.now(timezone(timedelta(hours=3))).strftime("%Y%m%dT%H%M%S%f")
    output = RESULTS_DIR / "evaluation" / f"{stamp}-{DATASET}-{SIZE}"
    output.mkdir(parents=True)
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for series, group in matrices.items():
        plot_matrices(group, series, output)
    print(output)


if __name__ == "__main__":
    run()
