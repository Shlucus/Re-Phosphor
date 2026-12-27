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
from pathlib import Path

import numpy as np
from scipy import fft

sys.path.insert(0, str(Path(__file__).parent))
from dp_decode import _template, load  # noqa: E402
from dp_deep import whiten  # noqa: E402
from dp_link import RESET_LINES, Mode  # noqa: E402

LEVEL = 12  # steps per standard deviation in the stored maps


def maps(iq, mode, fs, freq, ppm, bins, slope, group, pool, wrong=False):
    """uint8 (bins, groups, places): power per frequency shift, folded on the reset with spacing error
    `slope` in ppm, `group` resets at a time."""
    t, period = _template(mode, fs, freq, ppm)
    if wrong:
        t = np.conj(t[::-1])  # a sequence no link sends
    m, size = len(t) - 2, fft.next_fast_len(2 * len(t))
    ref = np.conj(fft.fft(t, size)).astype(np.complex64)
    reset = RESET_LINES * mode.h_total / mode.pixel_clock * fs * (1 + slope * 1e-6)
    blocks, places = int(reset // period), int(round(reset))
    groups = int((len(iq) - 3 * m) / reset) // group
    at = [np.round(np.arange(m) + j * period).astype(int) for j in range(blocks + 1)]
    at = [a[a < places] for a in at]
    out = np.zeros((len(bins), groups, places), np.uint8)
    scale = np.sqrt((blocks - np.arange(blocks)) * group)[:, None]

    for g in range(groups):
        a = (np.arange(blocks) * period)[:, None] + (g * group + np.arange(group)) * reset
        spec = fft.fft(
            iq[np.round(a).astype(int)[..., None] + np.arange(2 * m)], size, axis=2, workers=pool._max_workers
        )
        level = m / (np.abs(spec) ** 2).mean(2)  # evens out loud moments

        def one(job, spec=spec, level=level, g=g):
            row, i = job
            total = np.zeros((blocks, m), np.float32)
            for b in range(blocks):
                x = fft.ifft(np.roll(spec[b], -i, 1) * ref, axis=1)[:, :m]
                total[b] = level[b] @ (x.real**2 + x.imag**2)
            total = total / total.mean(1, keepdims=True) * group - group
            total = np.cumsum(total[::-1], 0)[::-1] / scale  # a reset is seen by every later block
            line = np.zeros(places, np.float32)
            for b in range(blocks):
                line[at[b]] = total[b, : len(at[b])]
            line += 0.5 * (np.roll(line, 1) + np.roll(line, -1))
            line *= LEVEL / line.std()
            out[row, g] = np.clip(line + 100, 0, 255)

        list(pool.map(one, enumerate(bins)))
    return out, group * reset


def teeth(stored, bins, step, fs, size, freq, rates, depth, fine, pool):
    """Best (sigma, swing rate, middle tooth in bins, place, extra spacing in ppm)."""
    n = stored.shape[1]
    bin_hz, reach = fs / size, depth / 2 * freq
    index = {int(b): k for k, b in enumerate(bins)}
    combs = []
    for rate in rates:
        k = np.arange(-int(reach / rate + 0.5), int(reach / rate + 0.5) + 1)
        for mid in range(-int(rate / bin_hz / 2) - 1, int(rate / bin_hz / 2) + 2):
            rows = [index[b] for b in np.round(mid + k * rate / bin_hz).astype(int) if b in index]
            combs.append((rate, mid, rows))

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


def search(iq, mode, fs, freq, pool, ppm=-2500.0, slopes=(0.0,), depth=0.005, group=75, wrong=False):
    size = fft.next_fast_len(2 * len(_template(mode, fs, freq, ppm)[0]))
    wide = int((depth / 2 * freq + 34e3) / fs * size)
    bins = np.arange(-wide, wide + 1)
    best = (0.0,)
    for slope in slopes:
        stored, step = maps(iq, mode, fs, freq, ppm, bins, slope, group, pool, wrong)
        fine = np.arange(-0.5, 0.501, min(0.5, 1.2e6 / (stored.shape[1] * step)))
        z = teeth(stored, bins, step, fs, size, freq, np.arange(29.6e3, 33.6e3, 60), depth, fine, pool)
        best = max(best, (*z[:4], z[4] + slope))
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
    ap.add_argument("--raw", action="store_true", help="don't flatten the spectrum first")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    iq = load(a.recording)[: int(a.seconds * a.fs)]
    if not a.raw:
        iq = whiten(iq)
    slopes = a.spacing + np.arange(-a.reach, a.reach + 1.0)
    with ThreadPoolExecutor(a.workers) as pool:
        for name in ("signal ", "control"):
            z, rate, mid, place, p = search(
                iq, Mode(), a.fs, a.freq, pool, a.clock, slopes, wrong=name == "control"
            )
            print(
                f"{name} {z:.1f} (swing {rate:.0f} Hz, middle {mid}, place {place}, spacing {p:+.2f})",
                flush=True,
            )


if __name__ == "__main__":
    main()
