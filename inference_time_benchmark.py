"""Время построения и полного поиска lower_bound для одной выборки."""

from datetime import datetime
from os import getpid
from time import perf_counter_ns

from benchmark_common import (
    MSK, build_index, create_output, isolated_trials, prepare_trial, save_summary,
    spread, validate_config, verify_index, write_csv,
)
from benchmark_config import WARMUP_QUERIES


def series_order(repeat):
    #За два повтора методы проходят в прямом и обратном порядке.
    if (repeat - 1) % 4 < 2:
        return ("hits", "misses")
    return ("misses", "hits")


def run_trial(segments, manifest, repeat):
    keys, queries, expected = prepare_trial(manifest)
    start = perf_counter_ns()
    index = build_index(keys, segments)
    build_ns = perf_counter_ns() - start
    verify_index(index, segments, queries, expected)

    lookup = index.lower_bound
    rows = []
    for order, series in enumerate(series_order(repeat), start=1):
        values = queries[series]
        for key in values[:WARMUP_QUERIES]:
            lookup(key)
        start = perf_counter_ns()
        for key in values:
            lookup(key)
        total = perf_counter_ns() - start
        rows.append(dict(series=series, series_order=order, queries=len(values), total_ns=total,
                         ns_per_query=total / len(values)))
    return dict(pid=getpid(), build_ns=build_ns, rows=rows)


def run():
    manifest, configs = validate_config()
    started = datetime.now(MSK)
    runs, builds = [], []
    for trial in isolated_trials(run_trial, manifest, configs):
        for row in trial.pop("rows"):
            runs.append(dict(method=trial["method"], repeat=trial["repeat"], **row))
        builds.append(trial)

    stats = {}
    for method, segments in configs.items():
        trials = [t for t in builds if t["method"] == method]
        build = spread([t["build_ns"] for t in trials])
        result = dict(segments=segments, trials=trials, build_ns=build["median"],
                      build_min_ns=build["min"], build_max_ns=build["max"])
        for series in ("hits", "misses"):
            times = [r["ns_per_query"] for r in runs
                     if r["method"] == method and r["series"] == series]
            result[series] = {f"{name}_ns": value for name, value in spread(times).items()}
        stats[method] = result
        print(method, result["hits"], result["misses"])

    output = create_output("benchmark", started)
    write_csv(output / "runs.csv", runs)
    write_csv(output / "build.csv", builds)
    save_summary(output, started, manifest, stats, warmup_queries=WARMUP_QUERIES)


if __name__ == "__main__":
    run()
