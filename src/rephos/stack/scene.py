"""Scene-change reset (REQUIRED, ours to build; roadmap 7.3).

A tile "fires" when its residual against the running mean exceeds the running noise floor:

    excess_tile = sum((x - mean)^2) / sum(var * (1 + 1/n)) - 1   >  scene_change_threshold

Normalising by the stack's own inter-frame variance (not by image contrast) keeps the detector
SNR-independent, which matters because single TEMPEST frames are often below 0 dB.

False-trigger guards (cursor blink, clock ticks, AGC):
* spatial: at least `min_tiles` of the tiles must fire, so one blinking region cannot flush;
* temporal hysteresis: `confirm` consecutive firing frames are required;
* ignore regions: known-dynamic rectangles (x, y, w, h) are masked out.
"""

from __future__ import annotations

import numpy as np


class SceneChangeDetector:
    def __init__(self, shape: tuple[int, int], grid: tuple[int, int], threshold: float,
                 min_tiles: float, confirm: int, ignore: list[tuple[int, int, int, int]],
                 min_frames: int = 3) -> None:
        h, w = shape
        gx, gy = grid
        mask = np.ones(shape, bool)
        for x, y, rw, rh in ignore:
            mask[y : y + rh, x : x + rw] = False
        ty = np.minimum(np.arange(h) * gy // h, gy - 1)
        tx = np.minimum(np.arange(w) * gx // w, gx - 1)
        labels = ty[:, None] * gx + tx[None, :]
        self._labels = np.where(mask, labels, gx * gy)  # masked pixels -> dump bin
        self._n_tiles = gx * gy
        self._valid = np.bincount(self._labels.ravel(), minlength=self._n_tiles + 1)[:-1] > 0
        self.threshold = threshold
        self.min_tiles = min_tiles
        self.confirm = confirm
        self.min_frames = max(min_frames, 3)

    def score(self, x: np.ndarray, mean: np.ndarray, var: np.ndarray, n: int) -> float:
        """Fraction of valid tiles whose excess residual exceeds the threshold."""
        lab = self._labels.ravel()
        r2 = np.bincount(lab, ((x - mean) ** 2).ravel(), self._n_tiles + 1)[:-1]
        ev = np.bincount(lab, (var * (1 + 1 / n)).ravel(), self._n_tiles + 1)[:-1]
        excess = r2 / np.maximum(ev, 1e-12) - 1.0
        fired = (excess > self.threshold) & self._valid
        return float(fired.sum() / max(self._valid.sum(), 1))

    def fires(self, x: np.ndarray, mean: np.ndarray, var: np.ndarray, n: int) -> bool:
        """True if this frame looks like a change (before hysteresis)."""
        if n < self.min_frames:
            return False
        return self.score(x, mean, var, n) >= self.min_tiles
