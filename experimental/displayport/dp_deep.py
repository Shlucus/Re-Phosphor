"""Experimental: looks for a very weak DisplayPort link by adding up a whole recording.

    python dp_deep.py recording.cu8 --fs 2.5e6 --freq 345.5e6

dp_find.py adds a few milliseconds. The scrambler restarts every 512 lines, so with a known video mode
the same known zeros come round after every reset, and a whole recording can be added up. For a spread
clock the power of all frequencies the clock swings through is added. Steady signals of other devices are
first turned down to the level of the noise around them.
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
from dp_link import RESET_LINES, Mode  # noqa: E402


def whiten(iq, size: int = 1 << 16):
    """Flattens the spectrum in steps of fs / size, so that strong carriers stop drowning the rest."""
    hop, win = size // 2, np.sqrt(np.hanning(size + 1)[:-1]).astype(np.float32)
    starts = range(0, len(iq) - size, hop)
    pick = list(starts)[:: max(1, len(starts) // 200)]
    level = np.sqrt(np.mean([np.abs(fft.fft(iq[a : a + size] * win)) ** 2 for a in pick], 0))
    gain = (np.median(level) / level).astype(np.float32)
    out = np.zeros(len(iq), np.complex64)
    for a in starts:
        out[a : a + size] += fft.ifft(fft.fft(iq[a : a + size] * win) * gain) * win
    return out


def stack(iq, mode, fs, freq, ppm, turns, slopes, group, pool, wrong=False):
    """{slope: (groups, positions)} power folded on the reset, `group` resets at a time.
    `turns`: carrier offsets to add up, in bins. `slopes`: errors of the reset spacing in ppm."""
    t, period = _template(mode, fs, freq, ppm)
    if wrong:
        t = np.conj(t[::-1])  # a sequence no link sends
    m, size = len(t) - 2, fft.next_fast_len(2 * len(t))
    ref = np.conj(fft.fft(t, size)).astype(np.complex64)
    reset = RESET_LINES * mode.h_total / mode.pixel_clock * fs
    blocks, places = int(reset // period), int(round(reset))
    groups = int((len(iq) - 3 * m) / reset) // group
    index = (np.arange(size) + np.asarray(turns)[:, None]) % size
    at = [np.round(np.arange(m) + j * period).astype(int) for j in range(blocks + 1)]
    at = [a[a < places] for a in at]

    def one(g):
        n = g * group + np.arange(group)
        a = (np.arange(blocks) * period)[:, None] + n * reset
        spec = fft.fft(iq[np.round(a).astype(int)[..., None] + np.arange(2 * m)], size, axis=2)
        power = np.zeros((blocks, group, m), np.float32)
        for i in index:
            power += np.abs(fft.ifft(spec[..., i] * ref, axis=2)[..., :m]) ** 2
        power = power / power.mean(2, keepdims=True) - 1
        out = np.zeros((len(slopes), places), np.float32)
        for j, slope in enumerate(slopes):
            late = np.round((np.arange(group) - group / 2) * reset * slope * 1e-6).astype(int)
            total = sum(np.roll(power[:, r], -late[r], 1) for r in range(group))
            total = np.cumsum(total[::-1], 0)[::-1]  # a reset is seen by every later block
            for b in range(blocks):
                out[j, at[b]] += total[b, : len(at[b])] / np.sqrt((blocks - b) * group)
        return out

    maps = np.array(list(pool.map(one, range(groups)))).transpose(1, 0, 2)
    return dict(zip(slopes, maps, strict=True)), group * reset


def slide(maps, step, centre, reach, pool):
    """Best straight track through the groups, for reset spacings `centre` +- `reach` ppm."""
    n = len(maps)
    soft = maps + 0.5 * (np.roll(maps, 1, 1) + np.roll(maps, -1, 1))
    res = 0.7 / (n * step) * 1e6

    def one(p):
        total = np.zeros(maps.shape[1], np.float32)
        for row, k in zip(soft, np.round(np.arange(n) * step * p * 1e-6).astype(int), strict=True):
            k %= len(row)
            total[: len(row) - k] += row[k:]
            total[len(row) - k :] += row[:k]
        noise = np.subtract(*np.percentile(total[::23], (84, 16))) / 2
        return float((total.max() - np.median(total[::23])) / noise), float(p), int(total.argmax())

    return max(pool.map(one, np.arange(centre - reach, centre + reach + res, res)))


def search(iq, mode, fs, freq, ppm, turns, slopes, pool, wrong=False, group=8):
    maps, step = stack(iq, mode, fs, freq, ppm, turns, slopes, group, pool, wrong)
    half = 0.5 * (slopes[1] - slopes[0]) if len(slopes) > 1 else 2.0
    return max(slide(x, step, s, half, pool) for s, x in maps.items())


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("recording", type=Path)
    ap.add_argument("--fs", type=float, required=True)
    ap.add_argument("--freq", type=float, required=True)
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--range", type=float, default=30, help="clock error to search, in ppm")
    ap.add_argument("--kind", choices=("steady", "spread", "both"), default="both")
    ap.add_argument("--raw", action="store_true", help="don't flatten the spectrum first")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    mode, iq = Mode(), load(a.recording)[: int(a.seconds * a.fs)]
    if not a.raw:
        iq = whiten(iq)
    bin_hz = a.fs / fft.next_fast_len(2 * (int(65535 / mode.symbol_rate * a.fs) + 2))
    with ThreadPoolExecutor(a.workers) as pool:
        for wrong in (False, True):
            name = "control" if wrong else "signal "
            if a.kind != "spread":
                rows = []
                for ppm in np.arange(-a.range, a.range + 1, 0.6 / 404.5e-6 / a.freq * 1e6):
                    slopes = np.arange(-12, 12.1, 3.0) - round(ppm)  # both clocks come from one crystal
                    rows.append(
                        (*search(iq, mode, a.fs, a.freq, ppm, [0], slopes, pool, wrong), float(ppm))
                    )
                rows.sort(reverse=True)
                print(
                    name,
                    "steady:",
                    *(
                        f"{z:.1f} (spacing {p:+.2f}, place {x}, clock {c:+.0f})"
                        for z, p, x, c in rows[:3]
                    ),
                    flush=True,
                )
            if a.kind != "steady":
                wide = int(0.0026 * a.freq / bin_hz)
                slopes = np.arange(-a.range, a.range + 0.1, 3.0)
                z, p, x = search(
                    iq, mode, a.fs, a.freq, -2500.0, np.arange(-wide, wide + 1, 2), slopes, pool, wrong
                )
                print(name, f"spread: {z:.1f} (spacing {p:+.2f}, place {x})", flush=True)


if __name__ == "__main__":
    main()
