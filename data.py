"""Подготовка выборки и запросов из архива SOSD."""

import hashlib
import json
import shutil
import struct
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import zstandard as zstd


DATASETS = {
    "wiki_ts": {
        "filename": "wiki_ts_200M_uint64.zst",
        "source": "https://doi.org/10.7910/DVN/JGVF9A/SVN8PI",
        "population": 200_000_000,
    },
    "osm_cellids": {
        "filename": "osm_cellids_200M_uint64.zst",
        "source": "https://doi.org/10.7910/DVN/JGVF9A/8FX9BV",
        "population": 200_000_000,
    },
}

DATASET = "wiki_ts"
SIZE = 100_000
SEED = 42
QUERIES_PER_SERIES = 100_000
DATA_DIR = Path(__file__).resolve().parent / "data"
ARCHIVE = DATA_DIR / "raw" / DATASETS[DATASET]["filename"]
PREPARED_DIR = DATA_DIR / "prepared"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sample_keys(archive, size, seed):
    """Равномерная выборка позиций без возвращения."""
    rng = np.random.default_rng(seed)
    with archive.open("rb") as source, zstd.ZstdDecompressor().stream_reader(source) as stream:
        count, = struct.unpack("<Q", stream.read(8))
        if count != DATASETS[DATASET]["population"] or not 0 < size <= count:
            raise ValueError(f"Недопустимый размер файла или выборки: {count}, {size}")
        positions = np.sort(rng.choice(count, size=size, replace=False))
        keys = np.empty(size, dtype="<u8")
        offset = 0
        start = 0
        while offset < count:
            block = stream.read(min(1_000_000, count - offset) * 8)
            if not block or len(block) % 8:
                raise ValueError("Повреждён поток uint64")
            values = np.frombuffer(block, dtype="<u8")
            end = positions.searchsorted(offset + values.size)
            keys[start:end] = values[positions[start:end] - offset]
            start = end
            offset += values.size
        if stream.read(1) or np.any(keys[1:] < keys[:-1]):
            raise ValueError("Некорректная длина файла или порядок ключей")
    return keys


def prepare(archive, prepared_dir, size, seed):
    config = DATASETS[DATASET]
    if archive.name != config["filename"]:
        raise ValueError(f"Для {DATASET} ожидается архив {config['filename']}")
    output = prepared_dir / f"{DATASET}_{size}"
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Каталог выборки уже содержит файлы: {output}")
    keys = sample_keys(archive, size, seed)
    rng = np.random.default_rng(seed + 1)
    unique, first = np.unique(keys, return_index=True)
    gaps = np.flatnonzero(np.diff(unique) > 1)
    if not gaps.size:
        raise ValueError("В выборке нет внутренних пропусков для серии запросов")
    selected = rng.choice(gaps, size=QUERIES_PER_SERIES)
    arrays = {
        "keys": keys,
        "hits": rng.choice(keys, size=QUERIES_PER_SERIES),
        "misses": rng.integers(unique[selected] + np.uint64(1), unique[selected + 1], dtype=np.uint64),
    }
    with TemporaryDirectory(dir=output) as temp:
        folder = Path(temp)
        for name, array in arrays.items():
            np.save(folder / (name + ".npy"), array, allow_pickle=False)
        from matplotlib.figure import Figure
        fig = Figure()
        ax = fig.subplots()
        ax.plot(unique, first)
        ax.set(xlabel=f"Ключ {DATASET}", ylabel="Первая позиция в выборке")
        fig.savefig(folder / "distribution.png", bbox_inches="tight")
        
        manifest = dict(dataset=DATASET, source=config["source"],
                        population=config["population"], size=size, dtype="uint64",
                        min=int(keys[0]), max=int(keys[-1]), unique=int(unique.size),
                        duplicates=size-int(unique.size), seed=seed, query_seed=seed+1,
                        numpy=np.__version__, queries_per_series=QUERIES_PER_SERIES,
                        sampling="Uniform positions without replacement; hits uniform over rows; " \
                        "misses uniform over nonempty internal gaps, then uniform within gap.",
                        sha256={p.name: sha256(p) for p in folder.glob("*.npy")})
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        for file in sorted(folder.iterdir(), key=lambda p: p.name == "manifest.json"):
            #При переносе файла Windows сохраняет права временной папки.
            with NamedTemporaryFile(dir=output, delete=False) as destination:
                pending = Path(destination.name)
                try:
                    with file.open("rb") as source:
                        shutil.copyfileobj(source, destination)
                    destination.close()
                    pending.replace(output / file.name)
                finally:
                    destination.close()
                    pending.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        prepare(ARCHIVE, PREPARED_DIR, SIZE, SEED)
    except FileExistsError as error:
        raise SystemExit(str(error))
