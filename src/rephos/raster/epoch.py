"""Epoch folding: one clock for a whole window of short folds.

Folding a weak screen leak needs the line rate to a small fraction of a part per million, and the
rate wanders. Aligning each short fold to the picture so far fails at low signal: noise moves the
alignment, and the picture smears. Pulsar astronomy solves the same problem by keeping every short
fold and choosing the single rate and drift that make the sum of all of them sharpest. So no piece
is ever aligned on its own, and every new piece improves the clock for the old ones too.

Pieces from different receiver bands or different pictures can't be summed, but they share the
display's clock: each (band, scene) gets its own sum and all of them vote on one clock.

A cheap receiver also loses samples when it retunes: about two every time on an RTL-SDR, and once in
a while about a hundred. Both are measured and put back, so all bands stay on top of each other."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter


def remove_spurs(raster: np.ndarray, factor: float = 5.0, guard: int = 12, window: int = 101
                 ) -> np.ndarray:
    """Take steady tones (power supplies, other clocks) out of a whole (v_total, bins) raster.

    A tone is one sharp line in the spectrum of the raster read as one long signal. Pictures put
    their sharp lines at multiples of the line rate, so `guard` frequencies around those stay."""
    z = np.fft.rfft(raster.ravel())
    a, k, vt = np.abs(z), np.arange(len(z)), raster.shape[0]
    usual = median_filter(a, window)
    free = (np.abs((k + vt // 2) % vt - vt // 2) > guard) & (k > guard)
    bad = a > factor * usual
    bad = (bad | np.roll(bad, 1) | np.roll(bad, -1)) & free
    z[bad] *= np.minimum(1, usual[bad] / np.maximum(a[bad], 1e-30))
    return np.fft.irfft(z, raster.size).reshape(raster.shape)


class EpochFolder:
    """push() power samples with their absolute sample index, solve(), then rasters()."""

    def __init__(self, sample_rate: float, line_rate: float, v_total: int, bins: int | None = None,
                 bands: int = 1, max_rate: float = 8.0, max_curve: float = 0.2,
                 window_s: float = 20.0, change: float = 0.005,
                 hop: float | None = None) -> None:
        """max_rate (bins/s) and max_curve (bins/s^2) bound the search around `line_rate`;
        `change` is the fraction of the screen that has to move to count as a new scene; `hop` is
        the loss per retune in bins, if an earlier run measured it."""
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
        self.visit, self.end = 0, None  # stretches without a hop, end of the last piece
        self.hop, self.max_hop = hop or 0.0, 6.0  # bins lost at every hop
        self.known = hop
        self.jumps: dict[int, int] = {}  # visit -> extra bins lost just before it
        self.min_jump = 3.0
        self.fed = 0  # pieces since the last solve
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
        if self.end is not None and (start != self.end or band != self.pieces[-1][1]):
            self.visit += 1
        self.end = start + len(power)
        self.pieces.append((t - self.t0, band, self.scene[band], s.astype(np.float32),
                            c.astype(np.float32), z, self.visit))
        self.fed += 1
        self._trim()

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

    def _sharpness(self, turns: np.ndarray, z: np.ndarray, k: np.ndarray, group: np.ndarray
                   ) -> np.ndarray:
        """Power of the sums over each group, for every row of `turns` (bins per piece)."""
        masks = [(group == g, float((np.abs(z[group == g]) ** 2).sum()) + 1e-30)
                 for g in np.unique(group)]
        out = np.empty(len(turns))
        for i, turn in enumerate(turns):
            steps = np.rint(self.fine * turn).astype(np.int64)
            p = z * self.turn[np.outer(steps, k) % len(self.turn)]
            out[i] = sum(float((np.abs(p[m].sum(0)) ** 2).sum()) / e for m, e in masks)
        return out

    def solve(self) -> tuple[float, float]:
        """Best (rate, curve). Full search at the start, then only around the last answer.

        A receiver that retunes loses a few samples each time, and now and then a lot of them. So
        the clock is read inside the visits first, where nothing is lost, and then the loss per
        hop and the odd jumps are whatever lines the visits up with each other."""
        if len(self.pieces) < 2:
            return self.rate, self.curve
        z = np.stack([p[5] for p in self.pieces])
        t = np.array([p[0] for p in self.pieces])
        v = np.array([p[6] for p in self.pieces])
        scene = np.array([p[1] * 100003 + p[2] for p in self.pieces])
        ids = np.unique(v)
        inside = max(max(float(np.ptp(t[v == i])) for i in ids), 0.2)
        span = max(float(np.ptp(t)), 0.2)
        dr, dq = 1.5 / inside, 1.5 / span ** 2  # 1.5 bins at the end
        x = np.array([self.rate, self.curve, self.hop])
        lost = self._jumped(v)
        if self.searches:
            m = int(np.searchsorted(self.k, self.n / 9))  # broad structure first
            k = self.k[:m:6]
            w = np.exp(-(k / (self.n / 16)) ** 2).astype(np.float32)
            rates = np.arange(-self.max_rate, self.max_rate + 1e-9, dr)
            curves = np.zeros(1)
            if inside > 2:
                half = np.arange(2 * dq, self.max_curve + 1e-9, 2 * dq)
                curves = np.concatenate([-half[::-1], [0.0], half])
            grid = [(r, q) for r in rates for q in curves]
            turns = np.array([r * t + q * t * t for r, q in grid])
            x[:2] = grid[int(self._sharpness(turns, z[:, :m:6] * w, k, v).argmax())]
            self.searches -= span > self.settle
        s = max(1, len(self.k) // 800)
        zf, kf = z[:, ::s], self.k[::s]
        if len(ids) < 2:
            x = self._climb(x, zf, kf, t, v, scene, lost, (dr / 2, dq / 2, 0))[0]
        else:
            # from the clock as read inside the visits, and from the last answer: keep the better
            y = self._climb(x, zf, kf, t, v, v, lost, (dr / 2, 0, 0))[0]
            if self.known is not None:
                y[1:] = 0.0, self.known
            else:  # the loss that lines the visits up with no jumps at all
                hops = np.arange(-self.max_hop, self.max_hop + 1e-9, 0.25)
                turns = np.array([y[0] * t + y[1] * t * t + h * v for h in hops])
                y[2] = hops[int(self._sharpness(turns, zf, kf, scene).argmax())]
            each = span / (len(ids) - 1)
            best = -np.inf
            for a in (y, x):
                lost = self._find_jumps(z, a[0] * t + a[1] * t * t + a[2] * v, v, scene)
                a, score = self._climb(a, zf, kf, t, v, scene, lost,
                                       (dr / 2, dq / 2, 1.0 / len(ids)), each)
                score *= 1 - 0.02 * len(self.jumps)  # a jump is rare, so it has to earn its place
                if score > best:
                    best, x, jumps = score, a, self.jumps
            self.jumps = jumps
        self.rate, self.curve, self.hop = (float(a) for a in x)
        if self.searches < 3:
            self._split_scenes()
        self.fed = 0
        return self.rate, self.curve

    def _climb(self, x: np.ndarray, z: np.ndarray, k: np.ndarray, t: np.ndarray, v: np.ndarray,
               group: np.ndarray, lost: np.ndarray, steps: tuple, each: float = 0.0
               ) -> tuple[np.ndarray, float]:
        """Walk (rate, curve, hop) uphill with shrinking steps. `each` is the time per visit: the
        rate step turns the visits in place, the hop step moves them apart."""
        a, b, c = steps
        ways = np.array([(a, 0, -a * each), (0, b, 0), (0, 0, c), (a, -b, -a * each),
                         (0, b, -b * each * v.max()), (a, 0, c - a * each)])
        ways = np.unique(ways[np.any(ways != 0, 1)], axis=0)
        for _ in range(60):
            tries = np.concatenate([x[None], x + ways, x - ways])
            ok = np.abs(tries[:, 1]) <= self.max_curve
            if self.known is not None:
                ok &= np.abs(tries[:, 2] - self.known) <= 0.2
            ok[0] = True
            tries = tries[ok]
            turns = tries[:, :1] * t + tries[:, 1:2] * t * t + tries[:, 2:] * v + lost
            score = self._sharpness(turns, z, k, group)
            i = int(score.argmax())
            x = tries[i]
            if i == 0:
                ways = ways / 2
                if np.abs(ways[:, 0]).max() * np.ptp(t) < 0.1 and np.abs(ways[:, 2]).max() < 0.05:
                    break
        return x, float(score[i])

    def _gain(self, cross: np.ndarray) -> tuple[float, int]:
        """How much better two sums match after a move than in place, and that move in bins."""
        c = np.fft.irfft(cross, self.n)
        s = int(c.argmax())
        gain = float((c[s] - max(c[:3].max(), c[-2:].max())) / (c.std() + 1e-30))
        return gain, (s + self.n // 2) % self.n - self.n // 2

    def _jumped(self, v: np.ndarray) -> np.ndarray:
        return sum((s * (v >= j) for j, s in self.jumps.items()), np.zeros(len(v)))

    def _find_jumps(self, z: np.ndarray, turn: np.ndarray, v: np.ndarray, scene: np.ndarray,
                    most: int = 4) -> np.ndarray:
        """Hops that lost far more than the usual few samples. Every band votes on where it was
        and how far everything after it moved."""
        phase = self.turn[np.outer(np.rint(self.fine * turn).astype(np.int64), self.k)
                          % len(self.turn)]
        ids, groups = np.unique(v), np.unique(scene)
        zs = np.zeros((len(ids), len(groups), len(self.k)), np.complex64)
        np.add.at(zs, (np.searchsorted(ids, v), np.searchsorted(groups, scene)), z * phase)
        power = (np.abs(zs) ** 2).sum((0, 2)) + 1e-30
        full = np.zeros(self.n // 2 + 1, np.complex64)
        self.jumps = {}
        for _ in range(most):
            after = np.cumsum(zs[::-1], 0)[::-1]
            best = (self.min_jump, 0, 0)
            for i in range(1, len(ids)):
                full[self.k] = ((after[0] - after[i]) * np.conj(after[i]) / power[:, None]).sum(0)
                gain, s = self._gain(full)
                if gain > best[0]:
                    best = (gain, i, s)
            _, i, s = best
            if not i:
                break
            self.jumps[int(ids[i])] = self.jumps.get(int(ids[i]), 0) + s
            zs[i:] *= self.turn[(self.fine * s * self.k) % len(self.turn)]
        return self._jumped(v)

    def _shift(self, t: float, visit: int) -> int:
        lost = self.hop * visit + sum(s for j, s in self.jumps.items() if visit >= j)
        return int(round(self.base + self.rate * t + self.curve * t * t + lost))

    def _split_scenes(self) -> None:
        """Look at the pieces since the last solve in the order they came."""
        for end in range(len(self.pieces) - min(self.fed, len(self.pieces)), len(self.pieces)):
            self._split_scene(self.pieces[end][1], end + 1)

    def _split_scene(self, band: int, end: int, recent: int = 3, rows: int = 8,
                     min_past: int = 5) -> None:
        """Start a new sum when the last pieces stop looking like the ones before them. The clock
        carries on: only the picture changed."""
        mine = [i for i, p in enumerate(self.pieces[:end]) if p[1] == band and p[2] == self.scene[band]]
        mine = mine[-10:]
        if len(mine) < recent + min_past:
            return
        h = self.vt // rows
        x, whole = [], []
        for i in mine:
            t, _, _, s, c, _, v = self.pieces[i]
            m = np.roll(s / np.maximum(c, 1), self._shift(t, v))
            whole.append(m - m.mean())
            m = m.reshape(self.vt, self.nc)[:h * rows].reshape(h, rows, self.nc).mean(1)
            x.append(m / np.median(m))
        # the middle one of the last pieces: a new picture stays, a receiver still settling doesn't
        a, b = np.stack(x[:-recent]), np.median(x[-recent:], 0)
        sd = a.std(0, ddof=1)
        sd = np.maximum(sd, np.median(sd)) * np.sqrt(1 / len(a) + 1 / recent)
        # an edge that moved by one bin is the clock's rounding, not a new picture
        off = np.min([np.abs(b - np.roll(a.mean(0), d, 1)) for d in (-1, 0, 1)], 0)
        if np.sum(off > 4 * sd) > max(self.change * off.size, 5):
            if self._gain(np.fft.rfft(sum(whole[:-recent])) * np.conj(
                    np.fft.rfft(sum(whole[-recent:]))))[0] > self.min_jump:
                return  # the same picture, moved: a jump that the clock has yet to place
            self.scene[band] += 1
            for i in mine[-recent + 1:]:
                p = self.pieces[i]
                self.pieces[i] = (*p[:2], self.scene[band], *p[3:])

    def rasters(self) -> np.ndarray:
        """(bands, v_total, bins) mean power of the current scene, all pieces on one clock."""
        s, c = np.zeros((self.bands, self.n)), np.zeros((self.bands, self.n))
        for t, band, scene, a, b, _, v in self.pieces:
            if scene == self.scene[band]:
                shift = self._shift(t, v)
                s[band] += np.roll(a, shift)
                c[band] += np.roll(b, shift)
        self.count = c
        return (s / np.maximum(c, 1)).reshape(self.bands, self.vt, self.nc)

    def frames(self) -> np.ndarray:
        """Frames averaged per band in the last rasters()."""
        return self.count.mean(1) * self.step
