"""Размер индекса и память процесса Windows в байтах."""

import gc
import struct
from datetime import datetime
from importlib.metadata import version
from sys import getsizeof

import psutil
from BTrees._QQBTree import QQBucket

from benchmark_common import (
    MSK, BTreeIndex, build_index, create_output, isolated_trials, prepare_trial,
    save_summary, spread, validate_config, verify_index, write_csv,
)


def tree_layout(unique):
    """Расчет структуры QQBTree 6.5 при последовательной вставке ключей по возрастанию."""
    if unique < 0:
        raise ValueError("Число различных ключей не может быть отрицательным")
    if unique == 0:
        return 0, 0, 1, 0

    #После разделения левый лист сохраняет 60 пар и прежний буфер.
    leaves = max(1, (unique - 1) // 60)
    if leaves == 1:
        leaf_slots = max(16, 1 << (unique - 1).bit_length())
    else:
        last = unique - 60 * (leaves - 1)
        leaf_slots = 128 + 122 * (leaves - 2) + (61 if last == 61 else 122)

    #После деления корня в каждом узле по 500 записей. Слева остается 1024 места.
    children = leaves
    internal = internal_slots = 0
    while children >= 1000:
        nodes = 2
        slots = 1024 + 500
        if children > 1000:
            #После деления справа остается 251 запись. Следующее деление через 250 вставок.
            extra_splits, tail = divmod(children - 1001, 250)
            nodes = 3 + extra_splits
            slots = 1024 + 1000 + 502 * extra_splits + (251 if tail == 0 else 502)
        internal += nodes
        internal_slots += slots
        children = nodes
    internal += 1
    internal_slots += max(2, 1 << (children - 1).bit_length())
    return leaves, leaf_slots, internal, internal_slots


def tree_components(tree, unique):
    if (version("BTrees") != "6.5" or struct.calcsize("P") != 8
            or (tree.max_leaf_size, tree.max_internal_size) != (120, 500)):
        raise RuntimeError("Аналитическая формула требует 64-битной BTrees 6.5 с порогами 120/500")
    if len(tree) != unique:
        raise ValueError("Число пар в дереве отличается от manifest.json")
    leaves, leaf_slots, internal, internal_slots = tree_layout(unique)
    leaf_bytes = leaves * getsizeof(QQBucket()) + 16 * leaf_slots
    internal_bytes = internal * getsizeof(tree) + 16 * internal_slots
    return dict(leaves=leaves, leaf_slots=leaf_slots, internal_nodes=internal,
                internal_slots=internal_slots, leaf_bytes=leaf_bytes,
                internal_bytes=internal_bytes, tree_bytes=leaf_bytes + internal_bytes)


def object_bytes(obj):
    """Размер объекта и его словаря без обхода ссылок."""
    return getsizeof(obj) + getsizeof(vars(obj))


def component_sizes(index, keys, unique):
    """Размеры числовых данных, индекса и всего набора для поиска."""
    if not keys.flags.owndata:
        raise ValueError("Для расчета памяти массив ключей должен владеть своим буфером")
    common = dict(keys_bytes=keys.nbytes, keys_with_header_bytes=getsizeof(keys))
    if isinstance(index, BTreeIndex):
        tree = tree_components(index.tree, unique)
        wrapper = object_bytes(index) + getsizeof(index.size)
        size = tree["tree_bytes"] + wrapper
        return dict(**common, **tree, lookup_data="tree + size", useful_bytes=16 * unique,
                    wrapper_bytes=wrapper, index_bytes=size, lookup_bytes=size)

    model = index.model
    arrays = (model.starts, model.slopes, model.intercepts, model.max_errors)
    if index.keys is not keys or not all(a.flags.owndata for a in arrays):
        raise ValueError("Изменилось владение буферами модели. Нужно проверить расчет памяти")
    parameters = sum(a.nbytes for a in arrays)
    headers = sum(getsizeof(a) - a.nbytes for a in arrays)
    wrapper = object_bytes(index) + object_bytes(model) + getsizeof(model.size)
    size = parameters + headers + wrapper
    return dict(**common, lookup_data="keys + model", useful_bytes=parameters,
                parameters_bytes=parameters, array_headers_bytes=headers,
                wrapper_bytes=wrapper, index_bytes=size, lookup_bytes=size + getsizeof(keys))


def run_trial(segments, manifest, _repeat):
    keys, queries, expected = prepare_trial(manifest)
    process = psutil.Process()
    process.memory_full_info()  #Первый вызов psutil может выделить память
    gc.collect()
    before = process.memory_full_info()
    index = build_index(keys, segments)
    gc.collect()
    after = process.memory_full_info()

    sizes = component_sizes(index, keys, manifest["unique"])
    verify_index(index, segments, queries, expected)
    return dict(pid=process.pid, rss_before=before.rss, rss_after=after.rss,
                index_rss_delta_bytes=after.rss - before.rss,
                uss_before=before.uss, uss_after=after.uss,
                index_uss_delta_bytes=after.uss - before.uss,
                peak_rss_before=before.peak_wset, peak_rss_after=after.peak_wset,
                components=sizes)


def run():
    manifest, configs = validate_config()
    if not hasattr(psutil.Process().memory_info(), "peak_wset"):
        raise RuntimeError("Для системного пика рабочего набора нужен Windows peak_wset")
    started = datetime.now(MSK)
    stats = {method: dict(segments=n, trials=[]) for method, n in configs.items()}
    raw = []
    for trial in isolated_trials(run_trial, manifest, configs):
        result = stats[trial["method"]]
        sizes = trial.pop("components")
        if result.setdefault("components", sizes) != sizes:
            raise ValueError(f"Размеры компонентов изменились между повторами {trial['method']}")
        result["trials"].append(trial)
        raw.append(dict(**trial, segments=result["segments"], index_bytes=sizes["index_bytes"],
                        lookup_bytes=sizes["lookup_bytes"]))

    comparisons = []
    for method, result in stats.items():
        group = result["trials"]
        sizes = result["components"]
        metrics = {key: spread([t[key] for t in group]) for key in group[0]
                   if key not in ("method", "pid", "repeat")}
        result["measurements"] = metrics
        rss = metrics["index_rss_delta_bytes"]["median"]
        uss = metrics["index_uss_delta_bytes"]["median"]
        comparisons.append(dict(method=method, segments=result["segments"], **sizes,
                                median_rss_delta_bytes=rss, median_uss_delta_bytes=uss,
                                rss_minus_index_bytes=rss - sizes["index_bytes"],
                                uss_minus_index_bytes=uss - sizes["index_bytes"],
                                median_peak_rss_through_build_bytes=metrics["peak_rss_after"]["median"]))
        print(method, "index:", sizes["index_bytes"], "RSS delta:", rss, "USS delta:", uss)

    output = create_output("memory", started)
    write_csv(output / "memory.csv", raw)
    fields = dict.fromkeys(k for row in comparisons for k in row)
    write_csv(output / "comparison.csv", [fields | row for row in comparisons])
    save_summary(output, started, manifest, stats, units="bytes",
                 peak_scope="Windows peak_wset since process start through post-build snapshot")


if __name__ == "__main__":
    run()
