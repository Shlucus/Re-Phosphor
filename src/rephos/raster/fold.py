"""Adding samples into raster bins without an index per sample.

A folded sample lands in bin floor(a + step * i) mod size. The step is almost always a whole number
of bins plus a few parts per million, so the bins of a long chunk are a few straight runs, and
adding a run is one array addition. The result is the same, bit for bit, as numpy.bincount."""

from __future__ import annotations

import numpy as np


def _runs(start: float, step: float, count: int, size: int, stride: int
          ) -> list[tuple[int, int, int]] | None:
    """[(first sample, end sample, first bin)] with `stride` bins between samples of a run, or
    None when the runs would be too short to pay off."""
    drift = step - stride
    if size % stride or count == 0 or (drift and abs(drift) < 1e-8):
        return None
    if abs(drift) * count > count / 256 + 8:
        return None

    def at(i: np.ndarray) -> np.ndarray:
        return (start + step * i).astype(np.int64)

    cuts = np.zeros(0, np.int64)
    if drift:  # a run ends where rounding down skips or repeats a bin
        lo, hi = sorted((start, start + drift * (count - 1)))
        edges = np.arange(np.floor(lo), np.floor(hi) + 2)
        near = np.rint((edges - start) / drift).astype(np.int64)
        near = np.unique(np.clip(near[:, None] + np.arange(-2, 3), 1, max(count - 1, 1)))
        cuts = near[at(near) - at(near - 1) != stride]
        cuts = cuts[cuts < count]
    first = np.concatenate([[0], cuts])
    out = []
    for i, end, b in zip(first.tolist(), [*cuts.tolist(), count], at(first).tolist(), strict=True):
        b %= size
        while i < end:
            m = min(end - i, (size - b + stride - 1) // stride)  # up to the end of the raster
            out.append((i, i + m, b))
            i, b = i + m, (b + stride * m) % size
    return out


def fold(start: float, step: float, size: int, *signals: np.ndarray) -> list[np.ndarray]:
    """[sum per bin of each signal, ..., samples per bin], float64, for sample i of every signal
    landing in bin floor(start + step * i) mod size (start >= 0)."""
    count = len(signals[0])
    stride = max(1, round(step))
    runs = _runs(start, step, count, size, stride)
    if runs is None:
        idx = (start + step * np.arange(count)).astype(np.int64) % size
        out = [np.bincount(idx, x.real, size) + 1j * np.bincount(idx, x.imag, size)
               if np.iscomplexobj(x) else np.bincount(idx, x, size) for x in signals]
        return [*out, np.bincount(idx, minlength=size).astype(np.float64)]
    out = [*(np.zeros(size, np.result_type(x, np.float64)) for x in signals), np.zeros(size)]
    for i, end, b in runs:
        bins = slice(b, b + stride * (end - i), stride)
        for total, x in zip(out, signals, strict=False):
            total[bins] += x[i:end]
        out[-1][bins] += 1
    return out
