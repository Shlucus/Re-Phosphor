"""Experimental: whole-recording search for a DisplayPort link with a spread clock.

    python dp_comb.py recording.cu8 --fs 2.5e6 --freq 345.5e6 --spacing 4

A spread clock swings about 31 000 times a second, so a narrow radio hears the link as a comb: copies of
the known zeros, shifted in frequency by whole multiples of the swing rate. dp_deep.py adds every
frequency in between as well, which is mostly noise. This adds only the teeth, for each swing rate.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np
from scipy import fft
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).parent))
from dp_decode import SCRAMBLE, load  # noqa: E402
from dp_deep import whiten  # noqa: E402
from dp_link import PERIOD, RESET_LINES, Mode, symbol_values  # noqa: E402

SIZE = 1024  # samples per repeat of the scrambler
LEVEL = 12  # steps per standard deviation in the stored maps


def lines(mode, freq, ppm, count):
    """The idle lane's spectrum: 2 * count lines around `freq`, one per repeat of the scrambler."""
    rate, k = mode.symbol_rate * (1 + ppm * 1e-6), np.arange(PERIOD)
    z = symbol_values(freq, rate * 10).mean(1)[SCRAMBLE] * np.exp(-2j * np.pi * (freq * k / rate % 1))
    x = fft.fft(z)
    x = np.r_[x[-count:], x[:count]].astype(np.complex64)
    return x / np.sqrt(np.mean(np.abs(x) ** 2))


def fit_rate(iq, mode, fs, ppm):
    """Resampled so that one repeat of the scrambler is SIZE samples long, and the new rate."""
    ratio = SIZE / (PERIOD / (mode.symbol_rate * (1 + ppm * 1e-6)) * fs)
    ratio = Fraction(ratio).limit_denominator(150)
    up, down = ratio.numerator, ratio.denominator
    piece, pad = down * 8000, down * 4
    out = []
    for a in range(0, len(iq) - pad, piece):
        lead = pad if a else 0
        x = resample_poly(iq[a - lead : a + piece + pad], up, down).astype(np.complex64)
        out.append(x[lead * up // down :][: piece * up // down])
    return np.concatenate(out), fs * up / down


def maps(iq, mode, fs, freq, ppm, wide, slopes, group, pool, wrong=False, scratch=None):
    """uint8 (slopes, shifts, groups, places) for input from fit_rate(): power per frequency shift from
    -wide to wide in half lines, folded on the reset, `group` resets at a time, for each spacing error
    of `slopes` in ppm. `scratch`: folder to keep the maps in instead of in memory."""
    half = SIZE // 2
    ref = np.conj(lines(mode, freq, ppm, SIZE + wide))
    if wrong:
        ref = np.conj(ref)  # the sequence backwards: no link sends it
    middle, period = SIZE + wide, PERIOD / (mode.symbol_rate * (1 + ppm * 1e-6)) * fs
    reset = RESET_LINES * mode.h_total / mode.pixel_clock * fs * (1 + np.mean(slopes) * 1e-6)
    blocks, places = int(reset // period), int(round(reset))
    groups = int((len(iq) - 3 * SIZE) / reset) // group
    at = [np.round(np.arange(SIZE) + j * period).astype(int) for j in range(blocks)]
    at = [a[a < places] for a in at]
    shape = (len(slopes), 4 * wide + 1, groups, places)
    if scratch:
        out = np.memmap(TemporaryFile(dir=scratch), np.uint8, "w+", shape=shape)
    else:
        out = np.zeros(shape, np.uint8)
    late = (
        (np.arange(group) - group / 2) * reset * (np.asarray(slopes)[:, None] - np.mean(slopes)) * 1e-6
    )
    runs = [[(k, np.flatnonzero(x == k)) for k in np.unique(x)] for x in np.round(late).astype(int)]
    scale = np.sqrt((blocks - np.arange(blocks)) * group)[:, None]
    turn = np.exp(-1j * np.pi * np.arange(SIZE) / SIZE).astype(np.complex64)

    for g in range(groups):
        a = (np.arange(blocks) * period)[:, None] + (g * group + np.arange(group)) * reset
        x = iq[np.round(a).astype(int)[..., None] + np.arange(SIZE)]
        x /= np.sqrt((np.abs(x) ** 2).mean(2, keepdims=True))  # evens out loud moments
        spec = [fft.fftshift(fft.fft(x * w, axis=2), axes=2).astype(np.complex64) for w in (1, turn)]

        def one(row, spec=spec, g=g):
            shift, odd = divmod(row - 2 * wide, 2)
            r = ref[middle - half - shift : middle + half - shift]
            total = np.zeros((len(slopes), blocks, SIZE), np.float32)
            for b in range(blocks):
                y = fft.ifft(spec[odd][b] * r, axis=1)
                y = y.real**2 + y.imag**2
                for j, run in enumerate(runs):
                    total[j, b] = sum(np.roll(y[k].sum(0), -n) for n, k in run)
            total = total / total.mean(2, keepdims=True) * group - group
            total = np.cumsum(total[:, ::-1], 1)[:, ::-1] / scale  # a reset is seen by every later block
            for j in range(len(slopes)):
                line = np.zeros(places, np.float32)
                for b in range(blocks):
                    line[at[b]] = total[j, b, : len(at[b])]
                line += 0.5 * (np.roll(line, 1) + np.roll(line, -1))
                line *= LEVEL / line.std()
                out[j, row, g] = np.clip(line + 100, 0, 255)

        list(pool.map(one, range(4 * wide + 1)))
    return out, group * reset


def combs_for(shifts, bin_hz, reach, rates):
    """(swing rate, middle tooth, rows of the map with a tooth) for every comb to try."""
    middle, combs = shifts // 2, []
    for rate in rates:
        k = np.arange(-int(reach / rate + 0.5), int(reach / rate + 0.5) + 1)
        for mid in range(-int(rate / bin_hz / 2) - 1, int(rate / bin_hz / 2) + 2):
            rows = middle + np.round(mid + k * rate / bin_hz).astype(int)
            combs.append((rate, mid, rows[(rows >= 0) & (rows < shifts)]))
    return combs


def teeth(stored, step, combs, fine, pool):
    """Best (sigma, swing rate, middle tooth in bins, place, extra spacing in ppm)."""
    n = stored.shape[1]

    def track(p):
        total = np.zeros((stored.shape[0], stored.shape[2]), np.uint16)
        for g in range(n):
            s = int(round(g * step * p * 1e-6)) % stored.shape[2]
            total += np.roll(stored[:, g], -s, 1)
        best = (0.0,)
        for rate, mid, rows in combs:
            x = total[rows].sum(0, dtype=np.int32)
            j = int(x.argmax())
            some = x[::7].astype(np.float32)
            z = (x[j] - some.mean()) / some.std()
            best = max(best, (float(z), float(rate), mid, j, float(p)))
        return best

    return max(pool.map(track, fine))


def search(
    iq,
    mode,
    fs,
    freq,
    pool,
    ppm=-2500.0,
    slopes=(0.0,),
    group=75,
    wrong=False,
    together=3,
    scratch=None,
    gpu=None,
):
    iq, fs = fit_rate(iq, mode, fs, ppm)
    depth, line_hz = 0.005, mode.symbol_rate * (1 + ppm * 1e-6) / PERIOD
    wide = int((depth / 2 * freq + 34e3) / line_hz)
    best = (0.0,)
    for a in range(0, len(slopes), together):
        some = slopes[a : a + together]
        stored = x = None  # frees the last maps first
        if gpu:
            import dp_comb_gpu

            ref = lines(mode, freq, ppm, SIZE + wide)
            ref = ref if wrong else np.conj(ref)
            stored, step = dp_comb_gpu.maps(iq, mode, fs, ppm, wide, some, group, ref, SIZE, LEVEL, gpu)
        else:
            stored, step = maps(iq, mode, fs, freq, ppm, wide, some, group, pool, wrong, scratch)
        for x, slope in zip(stored, some, strict=True):
            fine = np.arange(-0.5, 0.501, min(0.5, 2.4e6 / (x.shape[1] * step)))
            fine += slope - np.mean(some)
            combs = combs_for(len(x), line_hz / 2, depth / 2 * freq, np.arange(29.6e3, 33.6e3, 90))
            z = (
                dp_comb_gpu.teeth(x, step, combs, fine, gpu)
                if gpu
                else teeth(x, step, combs, fine, pool)
            )
            best = max(best, (*z[:4], z[4] + float(np.mean(some))))
    return best


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("recording", type=Path)
    ap.add_argument("--fs", type=float, required=True)
    ap.add_argument("--freq", type=float, required=True)
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--clock", type=float, default=-2500, help="average clock error in ppm")
    ap.add_argument("--spacing", type=float, default=0, help="expected reset spacing error in ppm")
    ap.add_argument("--reach", type=int, default=3, help="search this many ppm either side of it")
    ap.add_argument("--together", type=int, default=3, help="spacings per pass, about 1 GB each")
    ap.add_argument("--scratch", type=Path, help="keep the maps in this folder, not in memory")
    ap.add_argument("--gpu", help="run on this torch device, for example cuda")
    ap.add_argument("--raw", action="store_true", help="don't flatten the spectrum first")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    iq = load(a.recording)[: int(a.seconds * a.fs)]
    if not a.raw:
        iq = whiten(iq)
    slopes = a.spacing + np.arange(-a.reach, a.reach + 1.0)
    with ThreadPoolExecutor(a.workers) as pool:
        for name in ("signal ", "control"):
            wrong = name == "control"
            z, rate, mid, place, p = search(
                iq,
                Mode(),
                a.fs,
                a.freq,
                pool,
                a.clock,
                slopes,
                wrong=wrong,
                together=a.together,
                scratch=a.scratch,
                gpu=a.gpu,
            )
            slopes = np.array([round(p)])  # one spacing is enough for the control
            print(
                f"{name} {z:.1f} (swing {rate:.0f} Hz, middle {mid}, place {place}, spacing {p:+.2f})",
                flush=True,
            )


if __name__ == "__main__":
    main()
