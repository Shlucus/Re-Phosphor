"""Finds and removes a spread clock: the swing most PCs may put on the DisplayPort link clock.

The swing is a triangle, up to 0.5 % deep, about 30 000 times a second. To a narrow radio it is only a
turning phase: once its rate, depth and timing are known, the recording can be turned back.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from dp_decode import _template
from dp_link import Mode
from scipy import fft

_X = np.linspace(0, 1, 4001)
_TURNS = np.cumsum(np.abs(2 * _X - 1) - 0.5) * (_X[1] - _X[0])
_TURNS -= _TURNS.mean()


@dataclass(frozen=True)
class Spread:
    rate: float  # swings per second
    depth: float  # top to bottom, as a share of the clock
    start: float  # where in the swing the recording begins, 0 to 1
    mean_ppm: float  # average clock error
    clarity: float

    def turns(self, sample, fs: float, freq: float) -> np.ndarray:
        at = (np.asarray(sample) * (self.rate / fs) + self.start) % 1
        return self.depth * freq / self.rate * np.interp(at, _X, _TURNS)

    def remove(self, iq, fs: float, freq: float) -> np.ndarray:
        out = np.empty(len(iq), np.complex64)
        for a in range(0, len(iq), 1 << 20):
            k = np.arange(a, min(len(iq), a + (1 << 20)))
            out[k] = iq[k] * np.exp(-2j * np.pi * self.turns(k, fs, freq))
        return out


def _fit(iq, fs, freq, link, ppm, at, delay, blocks, rates, depths, starts) -> Spread:
    """Best swing for one stretch, given where the scrambler starts in it."""
    t, period = _template(Mode(link_rate=link), fs, freq, ppm)
    m, best = len(t) - 2, (0.0,)
    first = np.round(at + np.arange(blocks) * period).astype(int) + int(delay)
    where = first[:, None] + np.arange(m)
    x = iq[where] * np.conj(t[:m])
    for rate in rates:
        for start in starts:
            s = Spread(rate, 1.0, start, 0.0, 0.0)
            unit = s.turns(where, fs, freq)
            for depth in depths:
                p = (np.abs(fft.fft(x * np.exp(-2j * np.pi * depth * unit), 2 * m, axis=1)) ** 2).sum(0)
                if p.max() > best[0]:
                    best = (p.max(), rate, depth, start, fft.fftfreq(2 * m, 1 / fs)[p.argmax()])
    clarity = (best[0] / (np.abs(x) ** 2).sum(1).mean() - blocks) / blocks**0.5
    return Spread(best[1], best[2], best[3] % 1, ppm + best[4] / freq * 1e6, float(clarity))


def find_spread(iq, fs, freq, link, candidates, line_rate, pool, blocks=8) -> Spread:
    """`candidates`: (sample, mean ppm, delay, swing rate) from the comb search. The wrong ones stay near
    the noise once the swing is taken out, the right one stands far above it."""

    def coarse(c):
        at, ppm, delay, rate = c
        return _fit(
            iq,
            fs,
            freq,
            link,
            ppm,
            at,
            delay,
            blocks,
            rate + np.arange(-120, 121, 30.0),
            np.arange(0.0036, 0.0055, 0.0002),
            np.arange(20) / 20,
        ), c

    s, (at, ppm, delay, _) = max(pool.map(coarse, candidates), key=lambda r: r[0].clarity)
    s = _fit(
        iq,
        fs,
        freq,
        link,
        ppm,
        at,
        delay,
        blocks,
        s.rate + np.arange(-30, 31, 10.0),
        s.depth + np.arange(-2e-4, 2.1e-4, 4e-5),
        s.start + np.arange(-0.05, 0.051, 0.01),
    )
    # Drawing line by line puts weaker copies of the carrier one line rate apart: take the strongest
    looks = []
    for k in range(-4, 5):
        ppm = s.mean_ppm + k * line_rate / freq * 1e6
        t, period = _template(Mode(link_rate=link), fs, freq, ppm)
        m, size = len(t) - 2, fft.next_fast_len(2 * len(t))
        a = np.round(at + np.arange(blocks) * period).astype(int)[:, None] + np.arange(2 * m)
        y = iq[a] * np.exp(-2j * np.pi * s.turns(a, fs, freq))
        p = (
            np.abs(fft.ifft(fft.fft(y, size, axis=1) * np.conj(fft.fft(t, size)), axis=1)[:, :m]) ** 2
        ).sum(0)
        looks.append((p.max() / np.median(p), ppm))
    return follow(iq, fs, freq, link, replace(s, mean_ppm=max(looks)[1]), at, blocks)


def follow(iq, fs, freq, link, s: Spread, at: float, blocks: int) -> Spread:
    """Sharpens the swing's rate by checking its timing further and further away."""
    t, period = _template(Mode(link_rate=link), fs, freq, s.mean_ppm)
    m, size = len(t) - 2, fft.next_fast_len(2 * len(t))
    ref, k = np.conj(fft.fft(t, size)), np.arange(2 * m)
    trial = np.arange(-0.2, 0.2001, 0.02)

    def late(where):
        """How far the swing's timing is off here, as a share of one swing."""
        a = np.round(where + np.arange(blocks) * period).astype(int)[:, None] + k
        p = []
        for d in trial:
            y = iq[a] * np.exp(-2j * np.pi * replace(s, start=s.start + d).turns(a, fs, freq))
            p.append((np.abs(fft.ifft(fft.fft(y, size, axis=1) * ref, axis=1)[:, :m]) ** 2).sum(0).max())
        j = int(np.clip(np.argmax(p), 1, len(p) - 2))
        lo, mid, hi = p[j - 1 : j + 2]
        return trial[j] + 0.02 * np.clip(0.5 * (lo - hi) / (lo - 2 * mid + hi), -1, 1), max(
            p
        ) / np.median(p)

    seen, reach, end = [], 0.0, len(iq) - (blocks + 3) * period
    while reach < 2 * len(iq):
        for middle in {at - reach, at + reach}:
            got = []  # a scrambler reset or a burst of noise can spoil one look, not most of five
            for where in middle + np.arange(-2, 3) * max(1.7 * period, 0.03 * reach):
                if 0 < where < end:
                    off, clear = late(where)
                    if clear > 1.2:
                        got.append((off, where))
            if len(got) >= 3:
                off, where = sorted(got)[len(got) // 2]
                if abs(off) < 0.16:  # further off could be the neighbouring swing
                    seen.append((where, off + s.start + s.rate / fs * where))
        if len(seen) > 1:
            slope, zero = np.polyfit(*np.array(seen).T, 1)
            s = replace(s, rate=slope * fs, start=zero)
        reach = max(0.003 * fs, 1.6 * reach)
    return replace(s, start=s.start % 1)


def polish(decoder, s: Spread, pool, rounds: int = 3) -> None:
    """Takes out what is left of the swing, whatever its exact shape, using the locked decoder."""
    for _ in range(rounds):
        left = decoder.swing_error(s.rate, s.start, pool)
        points = (np.arange(-1, len(left) + 1) + 0.5) / len(left)
        table = np.unwrap(np.r_[left[-1], left, left[0]])
        for a in range(0, len(decoder.iq), 1 << 20):
            k = np.arange(a, min(len(decoder.iq), a + (1 << 20)))
            at = (k * (s.rate / decoder.fs) + s.start) % 1
            decoder.iq[k] *= np.exp(-1j * np.interp(at, points, table)).astype(np.complex64)
