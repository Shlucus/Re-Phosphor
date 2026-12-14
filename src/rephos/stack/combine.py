"""Online accumulation + combine (mean / median / sigma-clipped mean) (roadmap 6.4, 7.3).

16 GB RAM rule: never hold every frame. Welford gives running mean/var in O(1 frame); the
sigma-clip is a deterministic second pass that re-reads frames from disk.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np


class Welford:
    def __init__(self, shape: tuple[int, ...]) -> None:
        self.n = 0
        self.mean = np.zeros(shape, np.float64)
        self._m2 = np.zeros(shape, np.float64)

    def update(self, x: np.ndarray) -> None:
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self._m2 += d * (x - self.mean)

    @property
    def var(self) -> np.ndarray:
        return self._m2 / (self.n - 1) if self.n > 1 else np.zeros_like(self._m2)


def sigma_clip_mean(frames: Iterable[np.ndarray], mean: np.ndarray, var: np.ndarray,
                    k: float) -> tuple[np.ndarray, float]:
    """Second pass: average only samples within k*std of the Welford mean.

    Returns (clipped mean, fraction of samples rejected). Pixels where everything was rejected
    fall back to the plain mean.
    """
    std = np.sqrt(var)
    acc = np.zeros_like(mean)
    cnt = np.zeros(mean.shape, np.int64)
    total = 0
    for x in frames:
        keep = np.abs(x - mean) <= k * std if std.any() else np.ones(mean.shape, bool)
        acc += np.where(keep, x, 0.0)
        cnt += keep
        total += 1
    out = np.where(cnt > 0, acc / np.maximum(cnt, 1), mean)
    rejected = 1.0 - cnt.sum() / max(total * mean.size, 1)
    return out, float(rejected)


def median_combine(frames: Iterable[np.ndarray]) -> np.ndarray:
    """Exact median: holds the segment in memory. Fine at 480p; avoid at 1080p x 150 frames."""
    return np.median(np.stack(list(frames)), axis=0)


def combine(method: str, welford: Welford, reread: Callable[[], Iterable[np.ndarray]],
            k: float) -> tuple[np.ndarray, dict]:
    if method == "mean" or welford.n < 3:
        return welford.mean, {"combine_used": "mean"}
    if method == "median":
        return median_combine(reread()), {"combine_used": "median"}
    out, rej = sigma_clip_mean(reread(), welford.mean, welford.var, k)
    return out, {"combine_used": "sigma_clip", "sigma": k, "rejected_frac": round(rej, 5)}
