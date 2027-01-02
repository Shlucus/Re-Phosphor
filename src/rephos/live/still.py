"""Weak-signal view of a still screen: add up waves in step, not their strength.

The normal live view averages the strength of the signal. That throws the wave's phase away, and
once the leak is weaker than the noise the average mostly collects noise. But the leak is an exact
multiple of the display's pixel clock, so it carries a steady tone (the average of the picture) that
is easy to find far below the noise. Following that tone gives two things at once:

  * the phase to turn every sample by, so the picture adds up while the noise cancels;
  * the display's clock to a few parts per billion, since tone / harmonic = pixel clock. Only the
    receiver's own tuning-step error is left, a constant slide found by one small search.

Then the picture so far steers the phase of every short piece of signal (the piece itself left out,
so noise can't confirm itself). Pieces are kept as a few thousand Fourier terms, which makes a
whole minute cheap to add up again after each correction. The picture is shown as sharp as two
independent halves of the recording agree on, and the average is only as long as that takes. A
picture that moves is blurred over the window."""

from __future__ import annotations

import itertools
import time
import warnings
from collections import deque
from collections.abc import Callable, Iterable
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from scipy.fft import fft, ifft
from scipy.ndimage import convolve1d, gaussian_filter, gaussian_filter1d, uniform_filter1d

from rephos.live.folder import cu8_to_complex
from rephos.live.mode import Porches

C_VERSION = 10
try:
    from rephos.live import _clear as compiled
    if getattr(compiled, "VERSION", 0) != C_VERSION:
        warnings.warn("rephos.live._clear was built from older code and is not used, so the live "
                      "view is slower: install rephos again", stacklevel=1)
        compiled = None
except ImportError:                # installed without a C compiler: numpy does it
    compiled = None


@lru_cache(4)
def hann(n: int) -> np.ndarray:
    return np.hanning(n).astype(np.float32)


OWN_STEPS = 8.5         # frame steps beside the tone (and its line copies) where any line on a
                        # step is the picture, however strong


class CarrierFinder:
    """Collects a few seconds of signal and finds the leak's tone near a harmonic."""

    def __init__(self, fs: float, freq_hz: float, pixel_clock_hz: float, h_total: int,
                 v_total: int = 0, ppm: float = 60.0) -> None:
        self.fs, self.freq, self.h_total, self.v_total = fs, freq_hz, h_total, v_total
        self.harmonic = max(1, round(freq_hz / pixel_clock_hz))
        self.expected = self.harmonic * pixel_clock_hz - freq_hz
        self.line = pixel_clock_hz / h_total
        self.span = min(ppm * 1e-6 * freq_hz, 0.45 * self.line)
        if abs(self.expected) + self.span > 0.48 * fs:
            near = self.harmonic * pixel_clock_hz / 1e6
            raise ValueError(f"no harmonic of the pixel clock inside the received band: tune near "
                             f"{near:.1f} MHz (a little beside it is best)")
        self.power: np.ndarray | None = None
        self.count = 0

    def push(self, x: np.ndarray) -> None:
        """One block of samples, always the same length (about a second)."""
        z = fft(x * hann(len(x)))
        p = z.real ** 2 + z.imag ** 2
        self.power = p if self.power is None else self.power + p
        self.count += 1

    def find(self) -> tuple[float, float]:
        """(tone in Hz from the tuned frequency, how far it stands out in dB). A leak repeats every
        line, so its tone has copies one line rate apart. Tones without them belong to others."""
        n = len(self.power)
        df = self.fs / n
        half = int(self.span / df)
        k = round(self.expected / df) + np.arange(-half, half + 1)
        # wide enough for a tone that wandered a little during the block. Only the copies' part of
        # the spectrum: all of it is a hundred times as much with a fast radio
        size = max(1, round(8 / df) | 1)
        reach = int(4.1 * self.line / df) + half + size
        first = round(self.expected / df) - reach
        p = convolve1d(self.power[np.arange(first, first + 2 * reach + 1) % n], np.ones(size))
        score, copies = np.zeros(len(k)), 0
        for m in range(-4, 5):
            line = self.line * (1 + (k * df - self.expected) / (self.freq + self.expected))
            i = np.rint(k + m * line / df).astype(np.int64)
            if i[0] <= -n // 2 or i[-1] >= n // 2:
                continue
            q = p[i - first]
            score += np.log(q / np.median(q))
            copies += 1
        i = int(score.argmax())
        spread = 1.4826 * np.median(np.abs(score - np.median(score))) + 1e-12
        return float(k[i] * df), float((score[i] - np.median(score)) / spread)

    def others(self, tone_hz: float, share: float = 0.01, most: int = 6) -> list[float]:
        """Strong tones of other devices: `share` of the noise of 2.5 MHz or more, and not on the
        frame-rate steps where everything of the picture is. Taking one of those out takes large
        areas of the page with it. But no part of a picture is much stronger than the leak's own
        tone, so one that is only happens to be on a step."""
        n = len(self.power)
        df = self.fs / n
        near = max(1, round(20 / df) | 1)
        p = convolve1d(self.power, np.ones(near), mode="wrap")
        # the median of a part of them is exact enough
        total = float(np.median(self.power[::7])) * n * min(1.0, 2.5e6 / self.fs)
        # the tone may have wandered since it was found
        k = round(tone_hz / df) + np.arange(-near, near + 1)
        tone = self._centre(float(k[self.power[k % n].argmax()]) * df)
        own = float(p[k % n].max())
        frame = (self.freq + tone) / self.harmonic / self.h_total / self.v_total
        out: list[float] = []
        while len(out) < most:
            i = int(p.argmax())
            if p[i] < share * total:
                break
            f = self._centre((i if i < n // 2 else i - n) * df)
            steps = (f - tone) / frame
            lines = (f - tone) / (frame * self.v_total)
            # a few frame steps beside the tone or one of its line copies is the picture: a page can
            # make a line there as strong as the tone, or the tone followed may be one of those
            # (live, 594.2 MHz: 3 steps off, and the right tone's copies were taken out)
            beside = abs(lines - round(lines)) * self.v_total
            if ((abs(steps - round(steps)) * frame > max(2.5, 1.5 * df) or
                 (p[i] > 4 * own and beside > OWN_STEPS)) and beside > 0.7):
                out.append(f)
            p[np.arange(i - round(60 / df), i + round(60 / df) + 1) % n] = 0
        return out

    def _centre(self, f: float) -> float:
        """Where within 10 Hz of f the power is. The strongest place of a wide sum is anywhere
        around a sharp tone."""
        n = len(self.power)
        df = self.fs / n
        k = round(f / df) + np.arange(-round(10 / df), round(10 / df) + 1)
        p = self.power[k % n]
        return float((k * p).sum() / p.sum()) * df


class Piece(NamedTuple):
    """A short stretch of signal, turned so that the leak stands still."""

    y: np.ndarray
    at: int          # its first sample, lost ones included
    cycles: float    # turns of the tone up to there, from the tuned frequency
    rate: float      # turns per sample


class Rider:
    """Rides on the leak's tone. A cheap receiver wanders by several Hz within a second, which is
    turns of phase, while waves only add up when they are in step to a fraction of one. Averaged
    over a whole frame the picture cancels and the tone is left, so its phase can be read off frame
    by frame, and over more frames when it is weak."""

    STEP = 250                         # samples turned by the same phase
    # Hz the tone may be from its home, and the seconds its home takes to follow: a receiver that warms
    # up drifts slowly. In a fade another device's tone would lead away from there for good
    REACH, FOLLOW_S = 40.0, 0.8

    def __init__(self, fs: float, freq_hz: float, tone_hz: float, harmonic: int, h_total: int,
                 v_total: int, piece_s: float) -> None:
        self.fs, self.freq, self.tone = fs, freq_hz, tone_hz
        self.home = tone_hz
        self.steps = max(1, round(piece_s * fs / self.STEP))        # per piece
        frame = harmonic * h_total * v_total / (freq_hz + tone_hz)
        self.frame = frame * fs / self.STEP
        self.wide = 1                  # frames the tone is averaged over
        self.level = self.noise = 0.0
        self.reset(0, 0.0)

    def reset(self, at: int, cycles: float) -> None:
        self.at, self.cycles = at, cycles       # of the first sample in `left`
        self.left = np.zeros(0, np.complex64)
        self.past = np.zeros(0, np.complex128)  # the tone before that, one value per step
        self.angle: float | None = None         # of the tone against our copy, in turns

    def skip(self, samples: int) -> None:
        samples += len(self.left)
        self.reset(self.at + samples, self.cycles + (self.angle or 0.0) + self.tone * samples / self.fs)

    def push(self, x: np.ndarray | Raw) -> list[Piece]:
        m, turn = self.STEP, self.tone / self.fs
        kept = 0                        # rows of `left`, when x is still raw
        if not isinstance(x, Raw):
            x = np.concatenate([self.left, x]) if len(self.left) else x
        elif len(self.left) % m:
            x = np.concatenate([self.left, x.rows()])
        else:
            kept = len(self.left) // m
        raw = isinstance(x, Raw)
        n = kept + x.n if raw else len(x) // m
        size = max(3, round(self.wide * self.frame) | 1)
        count = (n - size // 2) // self.steps       # pieces that can be finished
        if count < 1:
            self.left = np.concatenate([self.left, x.rows()]) if raw else x.copy()
            return []
        fine = np.exp(-2j * np.pi * turn * np.arange(m)).astype(np.complex64)
        steps = np.exp(-2j * np.pi * ((self.cycles + turn * m * np.arange(n)) % 1))
        body = self.left.reshape(kept, m) if raw else x[:n * m].reshape(n, m)
        tone = tone_levels(body, fine[:, None])[:, 0]
        few = body[::8]
        if raw:
            tone = np.concatenate([tone, x.level(fine)])
            few = np.concatenate([few, x.rows(-kept % 8, 8).reshape(-1, m)])
        tone = tone * steps
        seen = np.concatenate([self.past, tone])
        smooth = _box(seen, size)[len(self.past):]
        used = count * self.steps
        turns = np.unwrap(np.angle(smooth[:used + 1])) / (2 * np.pi)
        if self.angle is not None:
            turns += round(self.angle - turns[0])
        heard = self._tune(few, _box(seen, max(3, round(self.frame) | 1)))
        took = used * m / self.fs
        faster = float(turns[min(used, len(turns) - 1)] - turns[0]) / took
        speed = self._leash(faster, took, heard) / self.fs
        if abs(speed * self.fs - faster) > 1e-9:    # those turns are another tone's: they would move
            turns[:] = turns[0] if self.angle is None else self.angle       # the picture sideways
        coarse = steps[:used] * np.exp(-2j * np.pi * turns[:used])
        y = np.empty((used, m), np.complex64)
        turned(body[:used], fine, coarse[:kept] if raw else coarse, y[:kept] if raw else y)
        if raw and used > kept:
            x.turned(fine, coarse[kept:], y[kept:])
        out, k = [], self.steps
        ends = turns[np.minimum(np.arange(count + 1) * k, len(turns) - 1)]
        for i in range(count):
            out.append(Piece(y[i * k:(i + 1) * k].ravel(), self.at + i * k * m,
                             self.cycles + turn * i * k * m + float(ends[i]),
                             turn + float(ends[i + 1] - ends[i]) / (k * m)))
        self.past = seen[:len(self.past) + used][-(size + round(12 * self.frame)):]
        # carry on with a copy that turns as fast as the tone did here
        gone = turn * used * m
        self.past = self.past * np.exp(2j * np.pi * speed * m * np.arange(-len(self.past), 0))
        self.at += used * m
        self.cycles += gone
        self.angle = float(ends[-1])
        # `past` is kept against the new copy, which starts in step with the old one
        self.past = self.past * np.exp(-4j * np.pi * speed * m * np.arange(-len(self.past), 0))
        self.tone += speed * self.fs
        self.left = np.concatenate([self.left[used * m:], x.rows(max(0, used - kept))]) if raw else \
            x[used * m:].copy()
        return out

    def _leash(self, faster: float, seconds: float, heard: bool) -> float:
        """That change of the tone, in Hz, or the way back home if it leads too far away. heard: there
        was a tone to go by."""
        off = self.tone + faster - self.home
        if abs(off) > self.REACH:
            return self.home - self.tone
        if heard:
            self.home += off * min(1.0, seconds / self.FOLLOW_S)
        return faster

    def _tune(self, few: np.ndarray, frame: np.ndarray) -> bool:
        """Average over as few frames as give a phase good to about a quarter radian. True if there is
        a tone just now. few: enough of the samples to tell how loud it all is."""
        noise = float((few.real ** 2 + few.imag ** 2).mean()) / (self.frame * self.STEP)
        level = float((np.abs(frame) ** 2).mean()) - noise
        self.level += (level - self.level) * (0.3 if self.level else 1)
        self.noise = noise
        self.wide = int(np.clip(np.ceil(8 * noise / max(self.level, noise / 10)), 1, 8))
        return level > noise


def _taps(parts: int = 128, wide: int = 8) -> np.ndarray:
    """(parts, wide) weights that read a signal between its samples, one row for every part of the
    way from one to the next."""
    x = np.arange(wide) - (wide // 2 - 1) - (np.arange(parts)[:, None] + 0.5) / parts
    taps = np.sinc(x) * np.sinc(2 * x / (wide + 1))
    return (taps / taps.sum(1, keepdims=True)).astype(np.float32)


TAPS = _taps()
TAPS_IQ = np.repeat(TAPS, 2, axis=1)         # the same, for I and Q beside each other


def fold(x: np.ndarray, out: np.ndarray, start: float, step: float) -> None:
    """The signal at the middle of every bin it passes, averaged where it passes one more than once.
    Sample i sits at bin start + step * i. A bin is about as wide as a sample is long, so putting
    each sample in its nearest bin would move the picture to and fro by up to half a bin while the
    two drift past each other."""
    if compiled is not None:
        compiled.fold(x, out, TAPS_IQ, start, step)
        return
    parts, wide = TAPS.shape
    first = int(np.ceil(start - 0.5 * step - 0.5))
    # places as whole numbers of 2^-40 samples, as the C version has them, so both round alike
    one = 1 << 40
    here, go = int(((first + 0.5 - start) / step + 2) * one), int(1 / step * one)
    at = here + go * np.arange(max(0, -((here - int((len(x) + 1.5) * one)) // go)))
    near, part = (at >> 40) - 2, ((at & (one - 1)) * parts) >> 40
    read = np.clip(near[:, None] + np.arange(wide) - (wide // 2 - 1), 0, len(x) - 1)
    y = (x[read] * TAPS[part]).sum(1)
    b = (first + np.arange(len(at))) % len(out)
    count = np.maximum(np.bincount(b, minlength=len(out)), 1)
    out[:] = (np.bincount(b, y.real, len(out)) + 1j * np.bincount(b, y.imag, len(out))) / count


def fold_load(fs: float) -> float:
    """The share of one core that fold() takes of this computer at fs. All of the picture's work
    beside it takes about five times as much again."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((int(fs / 50), 2), np.float32).view(np.complex64).ravel()
    out, best = np.zeros(1 << 18, np.complex64), np.inf
    for _ in range(5):                          # the best one: others may use the computer too
        t = time.perf_counter()
        fold(x, out, 0.3, 0.98)
        best = min(best, time.perf_counter() - t)
    return best * 50


def tone_levels(body: np.ndarray, fine: np.ndarray) -> np.ndarray:
    """Mean over each row of body times each tone, a column of fine."""
    m, count = fine.shape
    if compiled is None or m % 2:
        return (body @ fine) / m
    out = np.empty((len(body), count), np.complex64)
    compiled.tones(np.ascontiguousarray(body, np.complex64), *_parts(fine), out, m)
    return out


def take_out(body: np.ndarray, fine: np.ndarray, level: np.ndarray) -> None:
    """Subtracts from each row the tones, columns of fine, at its levels. In place."""
    level = level.astype(np.complex64)
    if compiled is None or fine.shape[0] % 2:
        body -= level @ np.conj(fine).T
    else:
        compiled.less(body, *_parts(fine), level, fine.shape[0])


def _parts(fine: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The tones row by row, real and imaginary parts, each value twice."""
    return (np.repeat(fine.T.real, 2, axis=1).astype(np.float32),
            np.repeat(fine.T.imag, 2, axis=1).astype(np.float32))


def turned(x: np.ndarray, fine: np.ndarray, coarse: np.ndarray, y: np.ndarray) -> None:
    """y = x * fine[sample in the row] * coarse[row]"""
    coarse = coarse.astype(np.complex64)
    if compiled is None:
        np.multiply(x, fine, out=y)
        y *= coarse[:, None]
    elif len(x):
        compiled.turn(np.ascontiguousarray(x, np.complex64), y, fine, coarse)


class Raw:
    """Samples as the radio sends them, in 8 bits, less the tones of other devices. They only become
    floats, four times as large, a row at a time where they are needed: a small computer spends
    longer on fetching large arrays than on calculating with them."""

    def __init__(self, x: bytes, m: int, tones: np.ndarray, levels: np.ndarray) -> None:
        """tones: a column for each, m long; levels: each row's."""
        self.x, self.m, self.n = np.frombuffer(x, np.uint8), m, len(x) // (2 * m)
        self.fine, self.parts = tones, _parts(tones)
        self.levels = np.ascontiguousarray(levels, np.complex64)

    def level(self, fine: np.ndarray) -> np.ndarray:
        """Mean over each row times this tone."""
        both = raw_levels(self.x, fine[:, None])[:, 0]
        return both - self.levels @ (np.conj(self.fine).T @ fine / self.m).astype(np.complex64)

    def rows(self, start: int = 0, every: int = 1) -> np.ndarray:
        """The samples of every so many rows, one after the other."""
        out = np.empty((max(0, -((start - self.n) // every)), self.m), np.complex64)
        self._turn(np.ones(self.m, np.complex64), np.ones(len(out), np.complex64), out, start, every)
        return out.ravel()

    def turned(self, fine: np.ndarray, coarse: np.ndarray, y: np.ndarray) -> None:
        """y = the first rows * fine[sample in the row] * coarse[row]"""
        self._turn(fine, coarse.astype(np.complex64), y)

    def _turn(self, fine, coarse, y, start: int = 0, every: int = 1) -> None:
        if len(y):
            compiled.raw_turn(self.x[2 * self.m * start:], *self.parts, self.levels[start:], y, fine,
                              coarse, self.m, every)


def raw_levels(x: np.ndarray, fine: np.ndarray) -> np.ndarray:
    """tone_levels() straight from 8-bit samples."""
    m, count = fine.shape
    out = np.empty((len(x) // (2 * m), count), np.complex64)
    compiled.raw_tones(x, *_parts(fine), out, m)
    return out


def _box(a: np.ndarray, size: int) -> np.ndarray:
    return (uniform_filter1d(a.real, size, mode="nearest")
            + 1j * uniform_filter1d(a.imag, size, mode="nearest"))


WIDE_HZ, STEER_HZ = 3.5e6, 2.5e6       # from where a radio is a wide one, and what it is steered by


class StillFolder:
    """push() cu8 samples as complex64, solve(), then picture()."""

    PIECE_S = 0.05

    def __init__(self, fs: float, freq_hz: float, tone_hz: float, harmonic: int, h_total: int,
                 v_total: int, window_s: float = 20.0, enough: float = 0.97) -> None:
        """window_s is the longest average. The one in use is only as long as it takes for the two
        halves to agree by `enough`, so a strong leak follows the screen in a few seconds."""
        self.fs, self.freq, self.harmonic = fs, freq_hz, harmonic
        self.ht, self.vt = h_total, v_total
        line = (freq_hz + tone_hz) / harmonic / h_total
        self.nc = max(8, round(fs / line))
        self.n = self.vt * self.nc
        self.per_cycle = self.nc / harmonic / h_total   # bins per turn of the tone
        self.rider = Rider(fs, freq_hz, tone_hz, harmonic, h_total, v_total, self.PIECE_S)
        self.window = max(8, int(round(window_s / self.PIECE_S)))
        self.enough = enough
        self.use = self.window      # pieces to average next time
        self.used = 0               # and last time
        self.fresh = 0              # pieces since the picture last changed
        # Fourier terms kept per piece: every step across, the coarser ones down the screen
        self.rows = min(80, self.vt // 2 - 1)
        r = np.arange(-self.rows, self.rows + 1)
        c = np.arange(-(self.nc // 2), self.nc - self.nc // 2)
        self.k = c[:, None] * self.vt + r[None]
        self.level = int(np.flatnonzero(self.k.ravel() == 0)[0])
        # a wide radio locks on to what a narrow one hears too, the strongest part: with all of
        # its band in it, a faint page was lost in the noise and never found
        near = self.near = self.n if fs < WIDE_HZ else self.n * STEER_HZ / fs
        self.steer = np.flatnonzero((np.abs(self.k) < near / 6) & (np.abs(r)[None] < 16))
        self.lead = np.flatnonzero((np.abs(self.k) < near / 6) & (np.abs(r)[None] < 13)
                                   & (np.abs(self.k) > 4))
        self.z: deque[np.ndarray] = deque(maxlen=self.window)
        self.t: deque[float] = deque(maxlen=self.window)
        self.known: tuple[float, float] | None = None   # (seconds it came from, slide)
        self.slide = 0.0            # bins per second
        self.sum: np.ndarray | None = None
        self.half: list[np.ndarray] = []
        self.full: deque[np.ndarray] | None = None     # whole pieces, for another averager

    @property
    def seconds(self) -> float:
        """Signal received since the picture last changed, up to the longest average."""
        return min(self.fresh, len(self.z)) * self.PIECE_S

    def skip(self, samples: int) -> None:
        """Samples lost before the next push."""
        self.rider.skip(samples)

    def push(self, x: np.ndarray) -> None:
        for p in self.rider.push(x):
            self.take(p)

    def take(self, p: Piece) -> None:
        z = fft(self.raster(p))
        if self.full is not None:
            self.full.append(z.astype(np.complex64))
        self.z.append(z[self.k % self.n].astype(np.complex64))
        self.t.append((p.at + len(p.y) / 2) / self.fs)
        self.fresh += 1

    def raster(self, p: Piece, slide: float = 0.0, offset: float = 0.0) -> np.ndarray:
        """The piece folded into one frame: frames so far = turns of the tone at the antenna /
        harmonic / pixels per frame, plus a slide in bins per second and an offset in bins."""
        start = ((self.freq / self.fs * p.at + p.cycles) * self.per_cycle + offset) % self.n
        step = (self.freq / self.fs + p.rate) * self.per_cycle + slide / self.fs
        out = np.zeros(self.n, np.complex64)
        fold(np.ascontiguousarray(p.y, np.complex64), out, start, step)
        return out

    def _sharpness(self, z: np.ndarray, t: np.ndarray, k: np.ndarray, slides: np.ndarray
                   ) -> np.ndarray:
        """How well the pieces fit each other at each slide. Two pieces are compared whatever turn all
        their terms share: when the tone's phase is a little off, or the page changes, that turn grows
        with time, and where one side of the spectrum is stronger it looks like a slide."""
        turns = np.exp(-2j * np.pi / self.n * np.outer(t, k) * (slides[1] - slides[0])
                       ).astype(np.complex64)
        x = (z * np.exp(-2j * np.pi / self.n * slides[0] * np.outer(t, k))).astype(np.complex64)
        out = np.empty(len(slides))
        for i in range(len(slides)):
            pairs = np.abs(x @ np.conj(x.T))
            out[i] = pairs.sum() - np.trace(pairs)
            x *= turns
        return out

    def pieces(self) -> tuple[list[np.ndarray], list[float]]:
        """What solve() needs, so that it can run beside the next push()."""
        n = min(self.use, self.fresh, len(self.z))
        first = len(self.z) - n
        return (list(itertools.islice(self.z, first, None)),
                list(itertools.islice(self.t, first, None)))

    def solve(self, pieces: tuple[list[np.ndarray], list[float]] | None = None) -> None:
        """Phase and clock of the pieces, then their sum, then how many to use next time."""
        zs, ts = pieces or self.pieces()
        z = np.stack(zs)
        t = np.array(ts) - ts[-1]
        flat = z.reshape(len(z), -1)
        # the tone itself is the zeroth term: a first phase for every piece
        phase = np.angle(_smooth(flat[:, self.level], 1.0))
        # the tone wanders by a few Hz. Every extra turn is also a bit of clock: put it back
        moved = np.unwrap(phase) / (2 * np.pi) * self.per_cycle
        turned = flat * np.exp(-1j * phase)[:, None].astype(np.complex64)
        # the slide: a few pieces at a time are enough, and far fewer to turn
        g = max(1, min(5, len(z) // 8))
        n = len(z) // g
        k = self.k.ravel()[self.lead]
        w = np.exp(-(k / (self.near / 10)) ** 2)
        lead = turned[-n * g:, self.lead].reshape(n, g, -1).mean(1) * w
        lead = lead * np.exp(-2j * np.pi / self.n * np.outer(moved[-n * g:].reshape(n, g).mean(1), k))
        tg = t[-n * g:].reshape(n, g).mean(1)
        span = max(np.ptp(t), 0.5)
        d = 0.4 / span
        # the slide belongs to the tuner, so one read off a longer stretch still holds
        near = self.known is not None and self.known[0] >= span
        grid = self.known[1] + np.arange(-3, 4) * d / 4 if near else np.arange(-6.0, 6.0 + d, d)
        s = self._sharpness(lead, tg, k, grid)
        d = grid[1] - grid[0]
        fine = grid[int(s.argmax())] + np.linspace(-d, d, 17)
        self.slide = float(fine[int(self._sharpness(lead, tg, k, fine).argmax())])
        flat = flat * np.exp(-2j * np.pi / self.n * np.outer(self.slide * t + moved, self.k.ravel())
                             ).astype(np.complex64)
        # the picture steers the phase
        part = flat[:, self.steer]
        own = (part.real ** 2 + part.imag ** 2).sum(1)
        for _ in range(4):
            turn = np.exp(-1j * phase).astype(np.complex64)
            match = part @ np.conj(turn @ part) - own * np.conj(turn)
            phase = np.angle(_smooth(match, 2.0))
        self.phase, self.moved = phase, moved
        turn = np.exp(-1j * phase).astype(np.complex64)
        # blocks of a few pieces, taken in turn, make two halves that share no noise
        odd = (np.arange(len(z)) // 2) % 2 == 1
        late = np.arange(len(z)) >= len(z) // 2
        part = [[turn[m] @ flat[m] for m in (o & ~late, o & late)] for o in (odd, ~odd)]
        self.half = [(sum(p) / max(1, o.sum())).reshape(self.k.shape)
                     for p, o in zip(part, (odd, ~odd), strict=True)]
        self.sum = (sum(map(sum, part)) / len(z)).reshape(self.k.shape)
        self.used = len(z)
        self._plan(span, part)

    def _plan(self, span: float, part: list[list[np.ndarray]]) -> None:
        """Pick the length of the next average, and start over when the picture changed."""
        now = self.agreement()
        if now > 0.8 and (self.known is None or span > self.known[0]):
            self.known = span, self.slide
        # both ways of cutting the signal in two leave the same noise, so only a new picture
        # makes first half and second half less alike than alternate pieces are
        early, late = (part[0][i] + part[1][i] for i in (0, 1))
        if now > 0.6 and self._alike(early, late) < now - 0.2:
            self.fresh = max(self.fresh - (self.used - self.used // 3), 20)
            self.use = self.window
        elif now > self.enough + 0.005:
            self.use = max(int(self.used * 0.8), 40)
        elif now < self.enough:
            self.use = min(int(max(self.use, self.used) * 1.5), self.window)
        else:
            self.use = self.used

    def _alike(self, a: np.ndarray, b: np.ndarray) -> float:
        a, b = a.ravel()[self.lead], b.ravel()[self.lead]
        return float(max(0.0, np.vdot(a, b).real)
                     / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))

    def agreement(self) -> float:
        """How alike the two halves are, 0..1, without the steady level."""
        return self._alike(*self.half)

    def picture(self) -> np.ndarray:
        """Complex (v_total, bins) raster. Each term is kept as far as the halves agree on it."""
        a, b = self.half
        both = gaussian_filter((a * np.conj(b)).real, (0.7, 3.0))
        each = gaussian_filter((a.real ** 2 + a.imag ** 2 + b.real ** 2 + b.imag ** 2) / 2, (0.7, 3.0))
        q = np.clip((both / (each + 1e-30) - 0.2) / 0.8, 0.0, 1.0)   # chance alone gives up to ~0.2
        full = np.zeros(self.n, np.complex64)
        gain = 2 * q / (1 + q)
        full[self.k % self.n] = self.sum * gain
        full[0] = self.sum.ravel()[self.level]
        return ifft(full).reshape(self.vt, self.nc)


def _smooth(a: np.ndarray, sigma: float) -> np.ndarray:
    return gaussian_filter1d(a.real, sigma) + 1j * gaussian_filter1d(a.imag, sigma)


def _along(a: np.ndarray, n: int, axis: int) -> np.ndarray:
    """Sum of the n values from each place on along an axis, wrapping around. Running sums: two
    additions a place, however large n."""
    # along each row, and down all columns at once, memory is read in order
    size, at = a.shape[axis], (slice(None),) * axis
    total = np.zeros((*a.shape[:axis], size + n + 1, *a.shape[axis + 1:]), a.dtype)
    total[(*at, slice(1, size + 1))] = a
    total[(*at, slice(size + 1, None))] = a[(*at, slice(0, n))]
    np.cumsum(total, axis, out=total)
    return total[(*at, slice(n, n + size))] - total[(*at, slice(0, size))]


def _down(a: np.ndarray, spans: tuple) -> list[np.ndarray]:
    """For each (rows, n): the sum of the n rows from each of those on, wrapping around."""
    size, few = len(a), len(spans[0][0]) < len(a) // 16
    if few:                                     # from one to the next, only the ends change
        out = []
        for rows, n in spans:
            sums = [a.take(np.arange(rows[0], rows[0] + n), 0, mode="wrap").sum(0)]
            for y in rows[:-1]:
                sums.append(sums[-1] - a[y % size] + a[(y + n) % size])
            out.append(np.array(sums))
        return out
    total = np.zeros((size + 1, *a.shape[1:]), a.dtype)
    np.cumsum(a, 0, out=total[1:])
    # past the last row it goes on at the first
    return [total[(rows % size + n) % size] - total[rows % size]
            + total[-1] * ((rows % size + n) // size)[:, None] for rows, n in spans]


def _windows(a: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Sum of the rows x cols window that starts at each place, wrapping around."""
    return _along(_along(a, rows, 0), cols, 1)


def _run(on: np.ndarray) -> tuple[int, int]:
    """(start, length) of the one stretch of True, which may wrap around."""
    return int(np.flatnonzero(on & ~np.roll(on, 1))[0]), int(on.sum())


class Place(NamedTuple):
    row: int
    bin: float               # in quarter bins (PlaceFinder.FINER per bin)
    turns: int               # the right tone is the followed one + turns x the frame rate
    sure: float              # of the turns: 0 as good as the next, 1 as clear as a usual place is bad


class _Areas(NamedTuple):
    edge: tuple[int, int]       # first column that is not surely blanking, and how many
    inside: tuple[int, int]     # first column that is all picture, and how many
    hsync: np.ndarray           # share of each column
    both: np.ndarray            # columns that have some of the picture and of the hsync
    inverse: np.ndarray         # of the blanking, hsync and vsync areas' products
    blank_n: float
    picture_n: float
    ramp: np.ndarray            # one turn from top to bottom, to undo


@lru_cache(maxsize=4)
def _areas(mode: tuple, p: Porches, bins: int, finer: int) -> _Areas:
    """Which part of a raster is what, if the picture started at its first row and column.
    Kept, because before the lock every raster is placed anew."""
    width, height, h_total, v_total = mode
    n, u = bins * finer, 16
    t = np.arange(n * u)

    def columns(a: float, b: float) -> np.ndarray:
        """Share of each column, one bin wide, that pixels a to b fill."""
        on = (t >= a * n * u / h_total) & (t < b * n * u / h_total)
        return uniform_filter1d(on.astype(float), finer * u, mode="wrap")[u // 2::u]

    active = columns(0, width)
    # a row and a column beyond the picture's edges are half picture and count for neither
    edge, inside = _run(active >= 0.02), _run(active > 0.98)
    hsync = columns(width + p.h_front, width + p.h_front + p.h_sync).copy()
    both = np.flatnonzero((active >= 0.02) & (hsync > 0))   # columns with some of each
    blank = np.ones((v_total, n))
    blank[np.ix_(np.arange(-1, height + 1), active >= 0.02)] = 0
    vsync = np.zeros_like(blank)
    vsync[height + p.v_front:height + p.v_front + p.v_sync] = 1
    parts = [blank, blank * hsync, blank * vsync]
    inverse = np.linalg.inv([[(a * b).sum() for b in parts] for a in parts])
    return _Areas(edge, inside, hsync, both, inverse, blank.sum(), height * inside[1],
                  np.exp(-2j * np.pi * np.arange(v_total * n) / (v_total * n)).astype(np.complex64))


class PlaceFinder:
    """Where the picture starts, from the mode's own timing. The blanking keeps one complex level,
    but for the hsync stripe and the vsync rows, which have one of their own; the picture varies
    about another. Sound sent in the blanking (HDMI) does not fool this as it fools evenness alone.
    A tone k frame steps beside the right one turns the raster k times from top to bottom: then
    the blanking has no one level. A page can make such a tone as strong as the right one (live,
    594.2 MHz at 1280x720: 3 steps, in 8 of 9 runs, the "H" cut off), so each k is undone and tried,
    bin by bin, and only the best one is placed between bins."""

    FINER = 4                # places tried per bin, for the place itself
    NEAR = 4                 # rows above and below the rough place, where it is looked for
    PLAIN, CLEAR = 0.4, 60   # weight of the picture's evenness, once the signal is so clear: find()
    SKIP = 4                 # every so many rows are enough to tell the turns that are surely wrong

    def __init__(self, width: int, height: int, h_total: int, v_total: int, p: Porches,
                 bins: int) -> None:
        self.mode, self.porches, self.bins = (width, height, h_total, v_total), p, bins
        self.areas = {f: _areas(self.mode, p, bins, f) for f in (1, self.FINER)}
        self.found: tuple | None = None         # turns, bin and row of the last place, and it
        self.weight = self.PLAIN

    def find(self, raster: np.ndarray, turns: range = range(-6, 7), again: bool = False) -> Place:
        """raster: complex, v_total rows of bins, averaged on the tone. turns: those tried.
        In much noise both areas have to tell. But a page is not as even as is assumed here: with a plain
        bar down one side it fits better without, and half the blanking in its place. So in a clear
        signal what the blanking says counts for more."""
        line = raster.ravel().astype(np.complex64)
        m = line.reshape(raster.shape)
        everywhere = np.arange(len(m))
        if len(turns) > 3 and not again and self.weight != self.PLAIN:
            self.weight, self.found = self.PLAIN, None  # a wrong place looks like a faint signal
        if len(turns) > 3:                      # all roughly, and the two that are left exactly
            rough = self._costs(m, turns, 1, everywhere[::self.SKIP])
            turns = sorted(rough, key=lambda k: rough[k].min())[:2]
        coarse = self._costs(m, turns, 1, everywhere)
        order = sorted(coarse, key=lambda k: coarse[k].min())
        k = order[0]
        least, usual = float(coarse[k].min()), float(np.median(coarse[k]))
        sure = (float(coarse[order[1]].min()) - least) / max(usual - least, 1e-12) \
            if len(order) > 1 else float("nan")
        y, x = np.unravel_index(int(coarse[k].argmin()), raster.shape)
        weight = self._clear(m, k, y, x)
        if weight != self.weight and not again:
            self.weight, self.found = weight, None
            return self.find(raster, turns, again=True)
        if self.found is not None and (k, x) == self.found[:2] and abs(y - self.found[2]) <= 1:
            return self.found[3]._replace(sure=sure)    # as before: no need to look between the bins,
        at = k, x, y                                    # which takes longest
        rows = np.arange(y - self.NEAR, y + self.NEAR + 1) % len(m)
        cost = self._costs(_finer(m, self.FINER), [k], self.FINER, rows)[k]
        y, x = np.unravel_index(int(cost.argmin()), cost.shape)
        place = Place(int(rows[y]), float(x) / self.FINER, k, sure)
        self.found = *at, place
        return place

    def _clear(self, m: np.ndarray, k: int, y: int, x: int) -> float:
        """The weight for a signal in which the picture varies as much more than the blanking as here."""
        rows, weight, cost = np.array([y, y + 1]) % len(m), self.weight, []
        for self.weight in (0.0, 1.0):
            cost.append(float(self._costs(m, [k], 1, rows)[k][0, x]))
        self.weight, a = weight, self.areas[1]
        more = float(np.exp((cost[1] - cost[0]) / a.picture_n - cost[0] / a.blank_n)) - 1
        clear = a.picture_n * more * abs(more)
        return 1.0 if clear < self.CLEAR else self.PLAIN

    def _cost(self, m: np.ndarray, k: int, finer: int, rows: np.ndarray) -> np.ndarray:
        """_costs() of one turn in C: a uConsole's cache is too small for whole pictures of sums."""
        a, height, out = self.areas[finer], self.mode[1], np.empty((len(rows), m.shape[1]))
        compiled.places(np.ascontiguousarray(m, np.complex64), out, a.hsync, a.inverse, *m.shape, k,
                        int(rows[0]), int(rows[1] - rows[0]) % len(m), height,
                        height + self.porches.v_front, self.porches.v_sync, *a.edge, *a.inside,
                        a.blank_n, a.picture_n, self.weight)
        return out

    def _costs(self, m: np.ndarray, turns: Iterable[int], finer: int, rows: np.ndarray
               ) -> dict[int, np.ndarray]:
        """Log likelihood, negative, of the picture starting at each of these rows and each column, per
        turn. Undoing a turn changes the phases, never the power, so what needs only the power is done
        once. All areas are rows by columns, so running sums do. rows: evenly spaced."""
        if compiled is not None:
            return {k: self._cost(m, k, finer, rows) for k in turns}
        areas, height = self.areas[finer], self.mode[1]
        first_v, n_v = height + self.porches.v_front, self.porches.v_sync
        (edge, wide), (left, narrow) = areas.edge, areas.inside

        def around(tall: np.ndarray) -> np.ndarray:
            """Sum of what is not surely blanking."""
            return np.roll(_along(tall, wide, 1), -edge, 1)

        # with a row more above and below, those are half picture
        spans = (rows - 1, height + 2), (rows, height)
        power = m.real ** 2 + m.imag ** 2
        tall, short = _down(power, spans)
        in_blank = power.sum() - around(tall)
        in_page = np.roll(_along(short, narrow, 1), -left, 1)
        out = {}
        for k in turns:
            y = m if k == 0 else (m.ravel() * (areas.ramp if k > 0 else
                                               np.conj(areas.ramp)) ** abs(k)).reshape(m.shape)
            tall, short = _down(y, spans)
            across = y.sum(1)
            stripe = ifft(fft(y.sum(0)) * np.conj(fft(areas.hsync)))[None].astype(np.complex64)
            for x in areas.both:                 # on the picture's rows that column is not blanking
                stripe = stripe - np.float32(areas.hsync[x]) * np.roll(tall, -x, 1)
            band = _along(across, n_v, 0)[(rows + first_v) % len(m)][:, None]
            c = across.sum() - around(tall), stripe, band
            explained = np.zeros(tall.shape, np.float32)
            for a in range(3):                  # c* inverse c, which is symmetric
                left_c = sum(float((1 + (a != b)) * areas.inverse[a, b]) * c[b] for b in range(a, 3))
                explained += c[a].real * left_c.real + c[a].imag * left_c.imag
            blank = np.maximum(in_blank - explained, 1e-12) / areas.blank_n
            level = np.roll(_along(short, narrow, 1), -left, 1)
            page = np.maximum(in_page - (level.real ** 2 + level.imag ** 2) / areas.picture_n, 1e-12
                              ) / areas.picture_n
            out[k] = areas.blank_n * np.log(blank) + self.weight * areas.picture_n * np.log(page)
        return out


def _finer(m: np.ndarray, finer: int) -> np.ndarray:
    """The raster as one long line, read between its bins."""
    vt, nc = m.shape
    f = fft(m.ravel())
    n, half = len(f), len(f) // 2
    wide = np.zeros(n * finer, np.complex64)
    wide[:half], wide[half - n:] = f[:half], f[half:]
    return (ifft(wide) * finer).reshape(vt, nc * finer)


class BlankingFinder:
    """Where the picture starts in the raster: the blanking is the L-shaped area that keeps one
    complex level, whatever is on the screen. One plain page can have a larger even area than that,
    but it does not stay, so the evidence of the last looks is added up. For a mode whose syncs are
    known (mode.porches) PlaceFinder does it, which also sees past a tone a few frame steps off."""

    KEEP = 0.8                         # of the evidence so far, per look
    SURER = 0.25                       # a new place must beat the one in use by this share of how
                                       # much better than a usual place it is
    SURE = 0.3                         # PlaceFinder: less, and the page is changing or too faint
                                       # (saved runs: 0.63 or more when right, 0.01 or less then)
    AGAIN = 10                         # looks between two searches over all turns
    OFTEN = 3                          # found so often in a row, a place very close by is the right one

    def __init__(self, shape: tuple[int, int], h_blank: float, v_blank: int,
                 mode: tuple[int, int, int, int] | None = None, porches: Porches | None = None
                 ) -> None:
        """mode: (width, height, h_total, v_total), with porches its syncs' places, if known."""
        vt, nc = shape
        self.active = vt - v_blank, nc - max(1, round(h_blank * nc))
        self.inside = vt * nc - self.active[0] * self.active[1]
        self.origin: tuple[int, int] | None = None
        self.against: np.ndarray | float = 0.0
        self.placer = PlaceFinder(*mode, porches, nc) if mode and porches and mode[3] == vt \
            else None
        self.turns, self.looks = 0, 0
        self.surest = 0.0                       # of the place in use, when it was found
        self.beside = (0, 0), 0                 # a place very close to it, and how often it was found

    def look(self, raster: np.ndarray) -> tuple[int, int]:
        """(row, bin) where the active picture starts, from this raster and the ones before."""
        if self.placer is not None:
            return self._place(raster)
        power = raster.real.astype(float) ** 2 + raster.imag.astype(float) ** 2
        # over the blanking, if the picture started at each row and bin: all but the picture
        whole, all_power = raster.sum(dtype=complex), power.sum()
        s = whole - _windows(raster.astype(np.complex128), *self.active)
        p = all_power - _windows(power, *self.active)
        inside, out = self.inside, raster.size - self.inside
        var = np.maximum(p / inside - np.abs(s / inside) ** 2, 1e-30)
        rest = np.maximum((all_power - p) / out - np.abs((whole - s) / out) ** 2, 1e-30)
        against = inside * np.log(var) + out * np.log(rest)
        self.against = self.KEEP * self.against + (against - against.min())
        y, x = np.unravel_index(int(self.against.argmin()), raster.shape)
        near = max(2, raster.shape[0] // 300), max(1, round(0.02 * raster.shape[1]))
        if self.origin is None or abs(y - self.origin[0]) > near[0] or abs(x - self.origin[1]) > near[1]:
            # else it is the same place, and should not tremble. A place about as good as the one
            # in use is not taken either: live, part of the blanking (where sound may be sent)
            # was no more even than a plain margin on the page, and the picture went 4 bins
            # sideways and back every few seconds
            best = float(self.against[y, x])
            if self.origin is None or (float(self.against[self.origin]) - best
                                       > self.SURER * (float(np.median(self.against)) - best)):
                self.origin = int(y), int(x)
        return self.origin


    def _place(self, raster: np.ndarray) -> tuple[int, int]:
        """With the mode's timing: all turns now and then, else the one in use and its neighbours."""
        wide = self.looks % self.AGAIN == 0
        p = self.placer.find(raster, range(-6, 7) if wide else
                             range(self.turns - 1, self.turns + 2))
        self.looks += 1
        if p.sure < self.SURE:              # a changing page or too faint: no place is surely right
            self.looks = 0                  # the next look searches all turns again
            if self.origin is not None and p.sure <= self.surest:
                return self.origin
        self.surest = p.sure
        self.turns = p.turns
        y, x = p.row, round(p.bin) % raster.shape[1]
        near = max(2, raster.shape[0] // 300), max(1, round(0.02 * raster.shape[1]))
        at, times = self.beside
        times = times + 1 if max(abs(y - at[0]), abs(x - at[1])) <= 1 else 1
        self.beside = (int(y), int(x)), times
        off = (0, 0) if self.origin is None else (abs(y - self.origin[0]), abs(x - self.origin[1]))
        if self.origin is None or off[0] > near[0] or off[1] > near[1] or \
                (max(off) > 1 and times >= self.OFTEN):
            self.origin = int(y), int(x)
        return self.origin


def find_steady_blanking(raster: np.ndarray, h_blank: float, v_blank: int) -> tuple[int, int]:
    """(row, bin) where the active picture starts, from one raster."""
    return BlankingFinder(raster.shape, h_blank, v_blank).look(raster)


class Notch:
    """Takes steady tones of other devices out of the signal, before anything is folded. One tone
    can hold more power than all the noise, and then hides what averaging should show."""

    STEP, KEEP = 250, 0.012            # samples per look at a tone; seconds it is averaged over

    APART_HZ = 100.0                   # closer to the screen's tone, a known one stays in

    def __init__(self, fs: float, tones: list[float], known: Iterable[float] = (),
                 tone_hz: float = np.inf) -> None:
        """known: tones of the radio itself, which don't wander. tone_hz: the screen's."""
        known = [f for f in known if abs(f - tone_hz) > self.APART_HZ]
        others = [f for f in tones if all(abs(f - k) > self.APART_HZ for k in known)]
        self.fs, self.tones, self.wander = fs, others + known, len(others)

    def raw(self, b: bytes) -> np.ndarray | Raw:
        """clean() for samples straight from the radio, which stay as small as they are if they can."""
        m, n = self.STEP, len(b) // (2 * self.STEP)
        if compiled is None or len(b) != 2 * m * n or n < 8:
            return self.clean(cu8_to_complex(b), keep=False)
        x = np.frombuffer(b, np.uint8)
        return Raw(b, m, *self._levels(n, lambda fine: raw_levels(x, fine)))

    def clean(self, x: np.ndarray, keep: bool = True) -> np.ndarray:
        """keep: False if nobody needs x as it was."""
        m = self.STEP
        n = len(x) // m
        if not self.tones or n < 8:
            return x
        if keep:
            x = x.copy()
        body = x[:n * m].reshape(n, m)
        take_out(body, *self._levels(n, lambda fine: tone_levels(body, fine)))
        return x

    def _levels(self, n: int, measure: Callable[[np.ndarray], np.ndarray]
                ) -> tuple[np.ndarray, np.ndarray]:
        """The tones, (samples, tones), and how strong each is in each of n rows."""
        m, f = self.STEP, np.array(self.tones, float)
        # all tones in one go: (looks, samples) x (samples, tones) and back
        fine = np.exp(-2j * np.pi / self.fs * np.outer(np.arange(m), f)).astype(np.complex64)
        if not self.tones:
            return fine, np.zeros((n, 0), np.complex64)
        size = min(n, max(3, round(self.KEEP * self.fs / m)))
        coarse = np.exp(-2j * np.pi * (np.outer(np.arange(n), f * m / self.fs) % 1))
        level = measure(fine) * coarse
        level = (uniform_filter1d(level.real, size, axis=0, mode="reflect")
                 + 1j * uniform_filter1d(level.imag, size, axis=0, mode="reflect"))
        if n > 2 * size:           # follow them when they wander
            turn = np.angle((np.conj(level[:-size]) * level[size:]).sum(0))
            turn[self.wander:] = 0
            self.tones = list(f + 0.5 * turn * self.fs / (2 * np.pi * size * m))
        return fine, level * np.conj(coarse)


def inside(img: np.ndarray) -> np.ndarray:
    """What an active view shows that only the picture can. The steady frame around it is far stronger
    and rings into it: leaves the border out, and stripes that run straight across."""
    dy, dx = img.shape[0] // 16, max(2, img.shape[1] // 16)
    img = img[dy:-dy, dx:-dx]
    return img - img.mean(0) - img.mean(1)[:, None] + img.mean()
