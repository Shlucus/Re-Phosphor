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
independent halves of the recording agree on. A picture that moves is blurred over the window."""

from __future__ import annotations

from collections import deque

import numpy as np
from scipy.fft import fft, ifft
from scipy.ndimage import convolve1d, gaussian_filter, gaussian_filter1d

from rephos.raster.fold import fold


class CarrierFinder:
    """Collects a few seconds of signal and finds the leak's tone near a harmonic."""

    def __init__(self, fs: float, freq_hz: float, pixel_clock_hz: float, h_total: int,
                 ppm: float = 60.0) -> None:
        self.fs, self.freq, self.h_total = fs, freq_hz, h_total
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
        z = fft(x * np.hanning(len(x)).astype(np.float32))
        p = z.real ** 2 + z.imag ** 2
        self.power = p if self.power is None else self.power + p
        self.count += 1

    def find(self) -> tuple[float, float]:
        """(tone in Hz from the tuned frequency, how far it stands out in dB). A leak repeats every
        line, so its tone has copies one line rate apart. Tones without them belong to others."""
        p, n = self.power, len(self.power)
        df = self.fs / n
        half = int(self.span / df)
        k = round(self.expected / df) + np.arange(-half, half + 1)
        # wide enough for a tone that wandered a little during the block
        p = convolve1d(p, np.ones(max(1, round(8 / df) | 1)), mode="wrap")
        score, copies = np.zeros(len(k)), 0
        for m in range(-4, 5):
            line = self.line * (1 + (k * df - self.expected) / (self.freq + self.expected))
            i = np.rint(k + m * line / df).astype(np.int64)
            if i[0] <= -n // 2 or i[-1] >= n // 2:
                continue
            q = p[i % n]
            score += np.log(q / np.median(q))
            copies += 1
        i = int(score.argmax())
        spread = 1.4826 * np.median(np.abs(score - np.median(score))) + 1e-12
        return float(k[i] * df), float((score[i] - np.median(score)) / spread)


class StillFolder:
    """push() cu8 samples as complex64, solve(), then picture()."""

    PIECE_S = 0.05
    PER_BLOCK = 20   # pieces between two looks at the tone: about a second

    def __init__(self, fs: float, freq_hz: float, tone_hz: float, harmonic: int, h_total: int,
                 v_total: int, window_s: float = 20.0) -> None:
        self.fs, self.freq, self.harmonic = fs, freq_hz, harmonic
        self.ht, self.vt = h_total, v_total
        line = (freq_hz + tone_hz) / harmonic / h_total
        self.nc = max(8, round(fs / line))
        self.n = self.vt * self.nc
        self.per_cycle = self.nc / harmonic / h_total   # bins per turn of the tone
        self.piece = int(round(self.PIECE_S * fs))
        self.window = max(8, int(round(window_s / self.PIECE_S)))
        self.tone = tone_hz
        self.at = 0                 # samples so far, lost ones included
        self.cycles = 0.0           # turns of our copy of the tone so far
        self.left = np.zeros(0, np.complex64)
        # Fourier terms kept per piece: every step across, the coarser ones down the screen
        self.rows = min(80, self.vt // 2 - 1)
        r = np.arange(-self.rows, self.rows + 1)
        c = np.arange(-(self.nc // 2), self.nc - self.nc // 2)
        self.k = c[:, None] * self.vt + r[None]
        self.level = int(np.flatnonzero(self.k.ravel() == 0)[0])
        self.steer = np.flatnonzero((np.abs(self.k) < self.n / 6) & (np.abs(r)[None] < 16))
        self.lead = np.flatnonzero((np.abs(self.k) < self.n / 6) & (np.abs(r)[None] < 13)
                                   & (np.abs(self.k) > 4))
        self.z: deque[np.ndarray] = deque(maxlen=self.window)
        self.t: deque[float] = deque(maxlen=self.window)
        self.slide = 0.0            # bins per second
        self.lock = 0.0
        self.sum: np.ndarray | None = None
        self.half: list[np.ndarray] = []

    @property
    def seconds(self) -> float:
        return len(self.z) * self.PIECE_S

    def skip(self, samples: int) -> None:
        """Samples lost before the next push."""
        samples += len(self.left)
        self.left = self.left[:0]
        self.at += samples
        self.cycles += self.tone * samples / self.fs

    def push(self, x: np.ndarray) -> None:
        x = np.concatenate([self.left, x]) if len(self.left) else x
        m, block = self.piece, self.piece * self.PER_BLOCK
        for a in range(0, len(x) - block + 1, block):
            self._follow(x[a:a + block])
            for b in range(a, a + block, m):
                self._add(x[b:b + m])
        self.left = x[len(x) // block * block:].copy()

    def _add(self, x: np.ndarray) -> None:
        m, turn = len(x), self.tone / self.fs
        i = np.arange(m)
        spin = np.exp(-2j * np.pi * ((self.cycles % 1) + turn * i)).astype(np.complex64)
        y = x * spin
        # frames so far = turns of the tone at the antenna / harmonic / pixels per frame
        start = ((self.freq / self.fs * self.at + self.cycles) * self.per_cycle) % self.n
        step = (self.freq / self.fs + turn) * self.per_cycle
        re, im, count = fold(start, step, self.n, y.real, y.imag)
        z = fft((re + 1j * im) / np.maximum(count, 1))
        self.z.append(z[self.k % self.n].astype(np.complex64))
        self.t.append((self.at + m / 2) / self.fs)
        self.at += m
        self.cycles += turn * m

    def _follow(self, x: np.ndarray, step_s: float = 0.004) -> None:
        """Put our copy of the tone on the real one before adding the block up: a cheap receiver
        drifts by some Hz per second while it warms up, and a piece only counts while both turn
        together. The tone rarely moves far, so near peaks are preferred."""
        m = int(round(step_s * self.fs))
        spin = np.exp(-2j * np.pi * self.tone / self.fs * np.arange(m)).astype(np.complex64)
        a = x[:len(x) // m * m].reshape(-1, m) @ spin
        a = a * np.exp(-2j * np.pi * ((self.tone * m / self.fs * np.arange(len(a))) % 1))
        pad = 16 * len(a)
        f = np.fft.fftfreq(pad, m / self.fs)
        s = np.abs(fft(a * np.hanning(len(a)), pad)) ** 2 * np.exp(-(f / 17) ** 2)
        self.tone += float(f[int(s.argmax())])

    def _sharpness(self, z: np.ndarray, t: np.ndarray, k: np.ndarray, slides: np.ndarray
                   ) -> np.ndarray:
        turns = np.exp(-2j * np.pi / self.n * np.outer(t, k) * (slides[1] - slides[0]))
        x = z * np.exp(-2j * np.pi / self.n * slides[0] * np.outer(t, k))
        out = np.empty(len(slides))
        for i in range(len(slides)):
            s = x.sum(0)
            out[i] = np.vdot(s, s).real
            x *= turns
        return out

    def pieces(self) -> tuple[list[np.ndarray], list[float]]:
        """What solve() needs, so that it can run beside the next push()."""
        return list(self.z), list(self.t)

    def solve(self, pieces: tuple[list[np.ndarray], list[float]] | None = None) -> None:
        """Phase and clock of everything in the window, from scratch every time: a wrong early
        answer can't stick."""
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
        w = np.exp(-(k / (self.n / 10)) ** 2)
        lead = turned[-n * g:, self.lead].reshape(n, g, -1).mean(1) * w
        lead = lead * np.exp(-2j * np.pi / self.n * np.outer(moved[-n * g:].reshape(n, g).mean(1), k))
        tg = t[-n * g:].reshape(n, g).mean(1)
        span = max(np.ptp(t), 0.5)
        d = 0.4 / span
        grid = np.arange(-6.0, 6.0 + d, d)
        s = self._sharpness(lead, tg, k, grid)
        spread = 1.4826 * np.median(np.abs(s - np.median(s))) + 1e-30
        self.lock = float((s.max() - np.median(s)) / spread)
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
        turn = np.exp(-1j * phase).astype(np.complex64)
        # blocks of a few pieces, taken in turn, make two halves that share no noise
        odd = (np.arange(len(z)) // 2) % 2 == 1
        self.half = [(turn[m] @ flat[m] / max(1, m.sum())).reshape(self.k.shape) for m in (odd, ~odd)]
        self.sum = turn @ flat / len(z)
        self.sum = self.sum.reshape(self.k.shape)

    def agreement(self) -> float:
        """How alike the two halves are, 0..1, without the steady level."""
        a, b = (h.ravel()[self.lead] for h in self.half)
        return float(max(0.0, np.vdot(a, b).real)
                     / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))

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


def find_steady_blanking(raster: np.ndarray, h_blank: float, v_blank: int) -> tuple[int, int]:
    """(row, bin) where the active picture starts: the blanking is the L-shaped area that keeps one
    complex level, whatever is on the screen."""
    vt, nc = raster.shape
    mask = np.ones((vt, nc))
    mask[:vt - v_blank, :nc - max(1, round(h_blank * nc))] = 0
    inside = mask.sum()
    fm = np.conj(np.fft.fft2(mask))

    def total(x: np.ndarray) -> np.ndarray:
        return np.fft.ifft2(np.fft.fft2(x) * fm)

    power = raster.real ** 2 + raster.imag ** 2
    s, p = total(raster), total(power).real
    out = raster.size - inside
    var = np.maximum(p / inside - np.abs(s / inside) ** 2, 1e-30)
    rest = np.maximum((power.sum() - p) / out - np.abs((raster.sum() - s) / out) ** 2, 1e-30)
    y, x = np.unravel_index(int((inside * np.log(var) + out * np.log(rest)).argmin()), raster.shape)
    return int(y), int(x)
