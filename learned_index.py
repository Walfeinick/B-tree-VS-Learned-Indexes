"""Кусочно-линейная модель позиции ключа и точный поиск."""

from dataclasses import dataclass
from operator import index as integer_key

import numpy as np
from numba import njit, types


def rounded_positions(offsets, slope, intercept, size):
    estimate = slope * offsets + intercept
    return np.clip(np.rint(estimate), 0, size).astype(np.int64)


@dataclass
class PositionModel:
    size: int
    starts: np.ndarray      #Первый ключ участка
    slopes: np.ndarray
    intercepts: np.ndarray  #Прогноз позиции в начале участка
    max_errors: np.ndarray  #Максимальные ошибки на обучающих ключах

    @classmethod
    def fit(cls, keys, segments):
        if keys.ndim != 1 or keys.dtype != np.uint64:
            raise ValueError("Ожидается одномерный массив uint64")
        if segments < 1:
            raise ValueError("Количество участков должно быть положительным")
        if np.any(keys[1:] < keys[:-1]):
            raise ValueError("Ключи должны быть отсортированы")

        #Позиции первых вхождений считаются в массиве с повторами.
        is_first = np.ones(keys.size, dtype=bool)
        is_first[1:] = keys[1:] != keys[:-1]
        first = np.flatnonzero(is_first)
        unique = keys[first]
        count = min(segments, unique.size)
        starts = np.empty(count, dtype=np.uint64)
        slopes = np.empty(count)
        intercepts = np.empty(count)
        errors = np.empty(count, dtype=np.int64)

        for i in range(count):
            left = i * unique.size // count
            right = (i + 1) * unique.size // count
            starts[i] = unique[left]
            x = (unique[left:right] - starts[i]).astype(np.float64)
            y = first[left:right]
            #МНК с центрированием
            mean_x, mean_y = x.mean(), y.mean()
            dx = x - mean_x
            slope = np.sum(dx * (y - mean_y)) / np.sum(dx * dx) if len(x) > 1 else 0.0
            intercept = mean_y - slope * mean_x
            slopes[i], intercepts[i] = slope, intercept
            predictions = rounded_positions(x, slope, intercept, keys.size)
            errors[i] = np.abs(predictions - y).max()

        return cls(keys.size, starts, slopes, intercepts, errors)

    def predict_position(self, key):
        if not self.size or key < int(self.starts[0]):
            return 0
        key = np.uint64(key)
        i = self.starts.searchsorted(key, side="right") - 1
        return self.predict_in_segment(key, i)

    def predict_in_segment(self, key, segment):
        return _predict(np.uint64(key), self.starts[segment], self.slopes[segment],
                        self.intercepts[segment], self.size)


@njit(cache=True)
def _predict(key, start, slope, intercept, size):
    estimate = slope * float(key - start) + intercept
    return round(min(float(size), max(0.0, estimate)))


#Тип uint64 позволяет обработать ключи от 2**63 до 2**64 - 1.
_keys_type = types.Array(types.uint64, 1, "A", readonly=True)


@njit(types.int64(types.uint64, _keys_type, types.uint64[:], types.float64[:],
                  types.float64[:], types.int64[:]), cache=True)
def _lower_bound(key, keys, starts, slopes, intercepts, errors):
    n = len(keys)
    if not n or key <= keys[0]:
        return 0
    if key > keys[-1]:
        return n

    segment = np.searchsorted(starts, key, side="right") - 1
    prediction = _predict(key, starts[segment], slopes[segment], intercepts[segment], n)
    error = errors[segment]
    lo = max(0, prediction - error)
    hi = min(n, prediction + error + 1)
    step = max(1, hi - lo)
    while True:
        pos = lo + np.searchsorted(keys[lo:hi], key, side="left")
        #Проверка соседей определяет направление сдвига окна.
        if pos > 0 and keys[pos - 1] >= key:
            hi = pos
            lo = max(0, pos - step)
        elif pos < n and keys[pos] < key:
            lo = pos + 1
            hi = min(n, lo + step)
        else:
            return pos
        step *= 2


@dataclass
class LearnedIndex:
    keys: np.ndarray
    model: PositionModel

    @classmethod
    def build(cls, keys, segments):
        return cls(keys, PositionModel.fit(keys, segments))

    def lower_bound(self, key: int | np.uint64) -> int:
        key = integer_key(key)
        if key < 0:
            return 0
        if key >= 2**64:
            return len(self.keys)
        model = self.model
        return _lower_bound(key, self.keys, model.starts, model.slopes, model.intercepts,
                            model.max_errors)
