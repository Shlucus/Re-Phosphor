"""Experimental: a still picture from a radio recording of a DisplayPort cable.

    python dp_decode.py recording.cu8 --fs 2.5e6 --freq 350e6 --out picture.png

Every frame is scrambled differently, but the scrambler is public. The decoder finds the scrambler's
clock and position in the recording, then asks of every symbol: closer to a white pixel or a black one?
Averaged over many frames this gives far finer detail than the radio's bandwidth suggests.

Limits: the page must stand still, the video mode and link rate must be given, and the link clock must
not be spread. With more than one lane, neighbouring pixels travel side by side only two symbols apart,
far closer than a narrow radio can tell apart. They come out blended, so 4 lanes give a quarter of the
columns. That case has only been tried on simulated signals.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import fft

sys.path.insert(0, str(Path(__file__).parent))
from dp_link import PERIOD, RESET_LINES, Mode, pixel_symbols, scrambler, symbol_values  # noqa: E402

SCRAMBLE = scrambler()


def _upsample(x: np.ndarray, up: int) -> np.ndarray:
    n, spec = len(x), fft.fft(x)
    wide = np.zeros(n * up, np.complex64)
    wide[: n // 2], wide[-(n - n // 2) :] = spec[: n // 2], spec[n // 2 :]
    return fft.ifft(wide) * up


def _template(mode: Mode, fs: float, freq: float, ppm: float) -> tuple[np.ndarray, float]:
    """One scrambler period of an idle lane (scrambled zeros) as the radio hears it."""
    rate, up = mode.symbol_rate * (1 + ppm * 1e-6), 8
    k = np.arange(PERIOD)
    z = symbol_values(freq, rate * 10).mean(1)[SCRAMBLE] * np.exp(-2j * np.pi * (freq * k / rate % 1))
    at, n = k * fs * up / rate, int(round(PERIOD / rate * fs)) + 2
    i, f = at.astype(int), at % 1
    fine = np.zeros(n * up, complex)
    np.add.at(fine, i, z * (1 - f))
    np.add.at(fine, i + 1, z * f)
    spec = fft.fft(fine)
    return fft.ifft(np.r_[spec[: n // 2], spec[-(n - n // 2) :]]).astype(
        np.complex64
    ), PERIOD / rate * fs


def _positions(iq, mode, fs, freq, ppm, starts, blocks, pool):
    """Where the scrambler sequence starts after each of `starts` (samples), and how clearly."""
    t, period = _template(mode, fs, freq, ppm)
    m, n = len(t) - 2, fft.next_fast_len(2 * len(t))
    ref = np.conj(fft.fft(t, n))

    def one(start):
        power = np.zeros(m)
        for b in range(blocks):
            a = int(round(start + b * period))
            power += np.abs(fft.ifft(fft.fft(iq[a : a + 2 * m], n) * ref)[:m]) ** 2
        j = int(power.argmax())
        a, b, c = power[j - 1], power[j], power[(j + 1) % m]
        return start + j + 0.5 * (a - c) / (a - 2 * b + c), (b - power.mean()) / power.std()

    return np.array(list(pool.map(one, starts))), period


def find_scrambler(
    iq, mode: Mode, fs: float, freq: float, pool, blocks: int = 8, ppm_range=60, centre=0.0, log=print
):
    """(clock error in ppm, first reset modulo the sequence length, samples between resets, clarity)."""
    _, period = _template(mode, fs, freq, 0.0)
    starts = np.arange(10, len(iq) - period * (blocks + 2), period * blocks)
    few = starts[:: max(1, len(starts) // 24)][:24]
    ppm = max(
        (np.median(_positions(iq, mode, fs, freq, p, few, blocks, pool)[0][:, 1]), p)
        for p in np.arange(-ppm_range, ppm_range + 1, 2.0) + centre
    )[1]
    got, period = _positions(iq, mode, fs, freq, ppm, starts, blocks, pool)
    pos, middle = got[:, 0], starts + period * blocks / 2
    nominal, tol = RESET_LINES * mode.h_total / mode.pixel_clock * fs, max(1.0, 80e-9 * fs)
    pick = np.linspace(0, len(starts) - 1, min(len(starts), 1200)).astype(int)

    def fit(reset):
        best = (0,)
        for x in np.arange(0, reset, period / 2):
            left = (pos[pick] - np.floor((middle[pick] - x) / reset) * reset) % period
            count, edge = np.histogram(left, int(period / tol))
            if count.max() > best[0]:
                best = (count.max(), x, reset, edge[count.argmax()] + tol / 2)
        return best

    step = tol / max(2, len(iq) / nominal) * 4
    span = max(step, nominal * 100e-6)
    _, x, reset, first = max(
        pool.map(fit, np.arange(nominal - span, nominal + span, step)), key=lambda b: b[0]
    )
    first += np.round((x - first) / period) * period
    for t in (4 * tol, 2 * tol, tol, tol):  # clock, reset spacing and first reset together
        n = np.floor((middle - first) / reset)
        m = np.round((pos - first - n * reset) / period)
        e = pos - first - n * reset - m * period
        ok = np.abs(e) < t
        a = np.linalg.lstsq(np.c_[m, n, np.ones(len(n))][ok], e[ok], rcond=None)[0]
        period, reset, first = period + a[0], reset + a[1], first + a[2]
    ppm = (PERIOD * fs / period / mode.symbol_rate - 1) * 1e6
    log(
        f"scrambler: clock {ppm:+.2f} ppm, clarity {np.median(got[:, 1]):.1f}, "
        f"{ok.mean():.0%} of the recording fits"
    )
    return ppm, first, reset, float(np.median(got[:, 1]))


class Decoder:
    def __init__(self, iq, mode: Mode, fs: float, freq: float, ppm: float, first: float, reset: float):
        self.iq, self.mode, self.fs, self.freq = iq, mode, fs, freq
        self.first, self.reset, self.step = first, reset, 1024
        self._set_clock(ppm)

    def _set_clock(self, ppm: float, phase_time: float = 1e-3) -> None:
        self.ppm, mode = ppm, self.mode
        self.rate = mode.symbol_rate * (1 + ppm * 1e-6)
        self.line = self.reset / self.fs * self.rate / RESET_LINES  # symbols per line
        self.k = k = np.arange(int(self.reset / self.fs * self.rate) - 1)
        self.values = symbol_values(self.freq, self.rate * 10).mean(1).astype(np.complex64)
        self.carrier = np.exp(2j * np.pi * (self.freq * k / self.rate % 1)).astype(np.complex64)
        self.row = np.floor(k / self.line + 1e-9).astype(int)
        self.col = np.maximum(k - np.ceil(self.row * self.line - 1e-9).astype(int), 0)
        self.blank = (1 - mode.width / mode.h_total) * self.line
        self.pilot = (self.col > 30) & (self.col < self.blank - 15)  # always zeros
        self.smooth = max(3, int(phase_time * self.rate / self.step) | 1)

    def _symbols(self, n: int):
        """The recording between two resets, read at every symbol time, carrier removed."""
        at = self.first + n * self.reset + self.k * (self.fs / self.rate)
        a = int(at[0]) - 32
        size = fft.next_fast_len(int(at[-1]) + 33 - a)
        if a < 0 or a + size > len(self.iq):
            return None
        u, q = _upsample(self.iq[a : a + size], 4), (at - a) * 4
        i = q.astype(int)
        f = (q - i).astype(np.float32)
        return (u[i] * (1 - f) + u[i + 1] * f) * self.carrier

    def _match(self, v, byte: int, shift: int = 0):
        return v * np.conj(self.values[byte ^ SCRAMBLE[(self.k + shift) % PERIOD]])

    def _pilot(self, zero):
        return np.add.reduceat(zero * self.pilot, np.arange(0, len(zero), self.step))

    def align(self) -> None:
        """The reset is known up to whole scrambler periods. Only the right one puts the idle part of
        every line where it belongs. The pilot's leftover turning then gives the clock to about 0.1 ppm,
        far better than timing: without it the phase can't be averaged."""
        period, home, best = PERIOD / self.rate * self.fs, self.first, (0.0, 0, 0.0)
        pick = np.unique(np.linspace(4, int((len(self.iq) - home) / self.reset) - 5, 8).astype(int))
        for m in range(-6, 7):
            self.first, power = home + m * period, 0.0
            for v in map(self._symbols, pick):
                if v is None:
                    continue
                part = self._pilot(self._match(v, 0))
                n = 8 * len(part)
                power = power + np.abs(fft.fft(part, n)) ** 2
            if np.max(power) > best[0]:
                best = (power.max(), m, fft.fftfreq(n, self.step / self.rate)[power.argmax()])
        self.first = home + best[1] * period
        self._set_clock(self.ppm + best[2] / self.freq * 1e6)

    def swing_error(self, rate: float, start: float, pool, bins: int = 48) -> np.ndarray:
        """Phase left over at each point of a clock swing, averaged over the recording (radians)."""

        def one(n):
            v = self._symbols(n)
            if v is None:
                return 0
            zero = self._match(v, 0) * self.pilot
            slow = np.convolve(
                np.add.reduceat(zero, np.arange(0, len(zero), self.step)),
                np.hanning(self.smooth + 2)[1:-1],
                "same",
            )
            turn = np.interp(self.k, (np.arange(len(slow)) + 0.5) * self.step, np.unwrap(np.angle(slow)))
            zero = zero * np.exp(-1j * turn)
            at = (
                (self.first + n * self.reset + self.k * (self.fs / self.rate)) * rate / self.fs + start
            ) % 1
            bin_ = (at * bins).astype(int) % bins
            return np.bincount(bin_, zero.real, bins) + 1j * np.bincount(bin_, zero.imag, bins)

        count = int((len(self.iq) - self.first) / self.reset) + 1
        return np.angle(sum(pool.map(one, range(0, count, max(1, count // 160)))))

    def picture(self, pool, shift: int = 0) -> np.ndarray:
        """(height, width) picture: high = like white, low = like black, middle = any other colour.
        `shift` reads with a wrong scrambler position, as a control."""
        m, width = self.mode, int(self.line) + 2
        total, seen = np.zeros((2, m.v_total * width)), np.zeros(m.v_total * width)

        def one(n):
            v = self._symbols(n)
            if v is None:
                return None
            ph = np.convolve(self._pilot(self._match(v, 0)), np.hanning(self.smooth + 2)[1:-1], "same")
            turn = np.interp(self.k, (np.arange(len(ph)) + 0.5) * self.step, np.unwrap(np.angle(ph)))
            v *= np.exp(-1j * turn).astype(np.complex64)
            cell = (n * RESET_LINES + self.row) % m.v_total * width + self.col
            return (
                np.array(
                    [np.bincount(cell, self._match(v, b, shift).real, len(seen)) for b in (0, 255)]
                ),
                np.bincount(cell, minlength=len(seen)),
            )

        count, workers = int((len(self.iq) - self.first) / self.reset) + 1, pool._max_workers
        for a in range(0, count, workers):  # a few at a time: each holds millions of symbols
            for r in pool.map(one, range(a, min(count, a + workers))):
                if r:
                    total, seen = total + r[0], seen + r[1]
        black, white = (total / np.maximum(seen, 1)).reshape(2, m.v_total, width)
        idle = np.r_[black, black][:, int(self.blank) + 40 : int(self.line) - 20].mean(1)
        gap = m.v_total - m.height
        top = np.convolve(idle, np.ones(gap), "valid")[: m.v_total].argmax() + gap
        diff = np.roll(white - black, -top, 0)[: m.height]
        at = np.minimum(int(round(self.blank)) + 5 + pixel_symbols(m), width - 1)
        return np.repeat(diff[:, at].reshape(m.height, -1, 3).mean(2), m.lanes, 1)


def load(path: Path) -> np.ndarray:
    from rephos.io_utils import read_iq  # the same reader the HDMI side uses

    iq = read_iq(path)
    return np.asarray(iq[: len(iq)], dtype=np.complex64)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("recording", type=Path, help=".cu8 or .cf32")
    ap.add_argument("--fs", type=float, required=True, help="samples per second")
    ap.add_argument("--freq", type=float, required=True, help="tuned frequency in Hz")
    ap.add_argument(
        "--mode", default="800,600,1056,628,40e6", help="width,height,h_total,v_total,pixel clock"
    )
    ap.add_argument("--link", type=float, default=1.62e9, help="bits per second on each lane")
    ap.add_argument("--lanes", type=int, default=1, choices=(1, 2, 4))
    ap.add_argument(
        "--spread",
        type=float,
        nargs="?",
        const=-2500.0,
        metavar="PPM",
        help="the link clock is spread; its mean error in ppm (dp_find.py shows it)",
    )
    ap.add_argument("--blocks", type=int, default=8, help="scrambler periods per look, more if weak")
    ap.add_argument("--smooth", type=float, default=1.5, help="blur of the saved picture, in pixels")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("displayport.png"))
    a = ap.parse_args()
    from PIL import Image
    from scipy.ndimage import gaussian_filter

    w, h, ht, vt, clock = a.mode.split(",")
    mode = Mode(int(w), int(h), int(ht), int(vt), float(clock), a.link, a.lanes)
    iq = load(a.recording)
    with ThreadPoolExecutor(a.workers) as pool:
        swing, centre = None, 0.0
        if a.spread is not None:
            from dp_find import unspread

            swing = unspread(
                iq, a.fs, a.freq, a.link, mode.pixel_clock / mode.h_total, pool, a.spread or 1e-9
            )
            print(
                f"clock swing: {swing.rate:.2f} times a second, {swing.depth:.2%} deep, "
                f"mean {swing.mean_ppm:+.0f} ppm, clarity {swing.clarity:.1f}"
            )
            iq, centre = swing.remove(iq, a.fs, a.freq), round(swing.mean_ppm)
        reach = 60 if swing is None else 700
        ppm, first, reset, _ = find_scrambler(iq, mode, a.fs, a.freq, pool, a.blocks, reach, centre)
        d = Decoder(iq, mode, a.fs, a.freq, ppm, first, reset)
        d.align()
        if swing is not None:
            from dp_spread import polish

            polish(d, swing, pool)
        print(f"clock from the carrier: {d.ppm:+.2f} ppm")
        for name, shift in ((a.out, 0), (a.out.with_stem(a.out.stem + "_control"), 5000)):
            p = gaussian_filter(d.picture(pool, shift), a.smooth)
            lo, hi = np.percentile(p, (2, 90))
            Image.fromarray((255 * np.clip((p - lo) / (hi - lo), 0, 1)).astype(np.uint8)).save(name)
            print("saved", name)


if __name__ == "__main__":
    main()
