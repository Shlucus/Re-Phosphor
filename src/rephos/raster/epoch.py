"""Epoch folding: one clock for a whole window of short folds.

Folding a weak screen leak needs the line rate to a small fraction of a part per million, and the
rate wanders. Aligning each short fold to the picture so far fails at low signal: noise moves the
alignment, and the picture smears. Pulsar astronomy solves the same problem by keeping every short
fold and choosing the single rate and drift that make the sum of all of them sharpest. So no piece
is ever aligned on its own, and every new piece improves the clock for the old ones too.

Pieces from different receiver bands or different pictures can't be summed, but they share the
display's clock: each (band, scene) gets its own sum and all of them vote on one clock."""

from __future__ import annotations

import numpy as np


class EpochFolder:
    """push() power samples with their absolute sample index, solve(), then rasters()."""

    def __init__(self, sample_rate: float, line_rate: float, v_total: int, bins: int | None = None,
                 bands: int = 1, max_rate: float = 8.0, max_curve: float = 0.2,
                 window_s: float = 20.0, change: float = 0.01) -> None:
        """max_rate (bins/s) and max_curve (bins/s^2) bound the search around `line_rate`;
        `change` is the fraction of the screen that has to move to count as a new scene."""
        self.fs, self.vt = float(sample_rate), int(v_total)
        self.nc = bins or max(1, round(sample_rate / line_rate))
        self.n = self.vt * self.nc
        self.step = line_rate * self.nc / sample_rate  # bins per sample
        self.bands, self.window, self.change = bands, window_s, change
        self.max_rate, self.max_curve = max_rate, max_curve
        k = np.arange(self.n // 2 + 1)
        self.k = k[(k > self.vt // 200 + 1) & (k < self.n // 4)]  # no hum, no sample noise
        self.fine = max(8, 2 ** 18 // self.n)  # steps per bin in the table of phase turns
        m = self.fine * self.n
        self.turn = np.exp(-2j * np.pi / m * np.arange(m)).astype(np.complex64)
        self.pieces: list[tuple] = []  # (time, band, scene, power sum, sample count, spectrum)
        self.scene = [0] * bands
        self.t0: float | None = None
        self.rate = self.curve = 0.0  # shift of a piece at t: rate * t + curve * t^2 bins
        self.base = 0.0
        self.searches = 3
        self.settle = min(2.5, window_s / 2)  # seconds of signal before the clock is trusted

    def push(self, power: np.ndarray, start: int, band: int = 0) -> None:
        idx = ((start * self.step) % self.n + self.step * np.arange(len(power))).astype(np.int64)
        idx %= self.n
        s = np.bincount(idx, power, self.n)
        c = np.bincount(idx, minlength=self.n).astype(np.float64)
        m = np.where(c > 0, s / np.maximum(c, 1) - s.sum() / c.sum(), 0.0)
        t = (start + len(power) / 2) / self.fs
        if self.t0 is None:
            self.t0 = t
        z = np.fft.rfft(m)[self.k].astype(np.complex64)
        self.pieces.append((t - self.t0, band, self.scene[band], s.astype(np.float32),
                            c.astype(np.float32), z))
        self._trim()
        if self.searches < 3:
            self._split_scene(band)

    def _trim(self) -> None:
        t1 = self.pieces[-1][0] - self.window
        if self.pieces[0][0] >= t1:
            return
        self.pieces = [p for p in self.pieces if p[0] >= t1]
        d = self.pieces[0][0]  # move the time origin along, keep the picture where it is
        self.base += self.rate * d + self.curve * d * d
        self.rate += 2 * self.curve * d
        self.t0 += d
        self.pieces = [(p[0] - d, *p[1:]) for p in self.pieces]

    def _sharpness(self, tries: list[tuple[float, float]], z: np.ndarray, k: np.ndarray
                   ) -> np.ndarray:
        t = np.array([p[0] for p in self.pieces])
        group = np.array([p[1] * 100003 + p[2] for p in self.pieces])
        masks = [(group == g, float((np.abs(z[group == g]) ** 2).sum()) + 1e-30)
                 for g in np.unique(group)]
        out = np.empty(len(tries))
        for i, (r, q) in enumerate(tries):
            steps = np.rint(self.fine * (r * t + q * t * t)).astype(np.int64)
            p = z * self.turn[np.outer(steps, k) % len(self.turn)]
            out[i] = sum(float((np.abs(p[m].sum(0)) ** 2).sum()) / e for m, e in masks)
        return out

    def solve(self) -> tuple[float, float]:
        """Best (rate, curve). Full search at the start, then only around the last answer."""
        if len(self.pieces) < 2:
            return self.rate, self.curve
        z = np.stack([p[5] for p in self.pieces])
        span = max(self.pieces[-1][0], 0.2)
        dr, dq = 1.5 / span, 1.5 / span ** 2  # 1.5 bins at the end of the window
        best = (self.rate, self.curve)
        if self.searches:
            m = int(np.searchsorted(self.k, self.n / 9))  # broad structure first
            k = self.k[:m:6]
            rates = np.arange(-self.max_rate, self.max_rate + 1e-9, dr)
            curves = np.zeros(1)
            if span > 2:
                half = np.arange(2 * dq, self.max_curve + 1e-9, 2 * dq)
                curves = np.concatenate([-half[::-1], [0.0], half])
            grid = [(r, q) for r in rates for q in curves]
            w = np.exp(-(k / (self.n / 16)) ** 2).astype(np.float32)
            best = grid[int(self._sharpness(grid, z[:, :m:6] * w, k).argmax())]
            self.searches -= span > self.settle
        s = max(1, len(self.k) // 1500)
        zf, kf = z[:, ::s], self.k[::s]
        dr, dq = dr / 2, dq / 2
        while dr > 0.1 / span:
            r, q = best
            tries = [best, (r - dr, q), (r + dr, q), (r, q - dq), (r, q + dq), (r - dr, q + dq),
                     (r + dr, q - dq)]
            tries = [best] + [(a, b) for a, b in tries[1:] if abs(b) <= self.max_curve]
            i = int(self._sharpness(tries, zf, kf).argmax())
            best = tries[i]
            if i == 0:
                dr, dq = dr / 2, dq / 2
        self.rate, self.curve = best
        return best

    def _shift(self, t: float) -> int:
        return int(round(self.base + self.rate * t + self.curve * t * t))

    def _split_scene(self, band: int, recent: int = 3, rows: int = 8, min_past: int = 5) -> None:
        """Start a new sum when the last pieces stop looking like the ones before them. The clock
        carries on: only the picture changed."""
        mine = [i for i, p in enumerate(self.pieces) if p[1] == band and p[2] == self.scene[band]]
        mine = mine[-10:]
        if len(mine) < recent + min_past:
            return
        h = self.vt // rows
        x = []
        for i in mine:
            t, _, _, s, c, _ = self.pieces[i]
            m = np.roll(s / np.maximum(c, 1), self._shift(t)).reshape(self.vt, self.nc)
            m = m[:h * rows].reshape(h, rows, self.nc).mean(1)
            x.append(m / np.median(m))
        a, b = np.stack(x[:-recent]), np.stack(x[-recent:])
        sd = a.std(0, ddof=1)
        sd = np.maximum(sd, np.median(sd)) * np.sqrt(1 / len(a) + 1 / recent)
        if np.mean(np.abs(b.mean(0) - a.mean(0)) > 4 * sd) > self.change:
            self.scene[band] += 1
            for i in mine[-recent + 1:]:
                p = self.pieces[i]
                self.pieces[i] = (*p[:2], self.scene[band], *p[3:])

    def rasters(self) -> np.ndarray:
        """(bands, v_total, bins) mean power of the current scene, all pieces on one clock."""
        s, c = np.zeros((self.bands, self.n)), np.zeros((self.bands, self.n))
        for t, band, scene, a, b, _ in self.pieces:
            if scene == self.scene[band]:
                shift = self._shift(t)
                s[band] += np.roll(a, shift)
                c[band] += np.roll(b, shift)
        self.count = c
        return (s / np.maximum(c, 1)).reshape(self.bands, self.vt, self.nc)

    def frames(self) -> np.ndarray:
        """Frames averaged per band in the last rasters()."""
        return self.count.mean(1) * self.step
