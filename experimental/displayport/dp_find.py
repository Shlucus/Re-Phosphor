"""Experimental: is there a DisplayPort link in this recording, at which speed, and is its clock spread?

    python dp_find.py recording.cu8 --fs 2.5e6 --freq 350e6

Most PCs may spread the link clock: it swings by up to 0.5 % about 30 000 times a second. The scrambled
zeros then appear as a comb of faint lines instead of one. This adds up the comb.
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
from dp_link import Mode  # noqa: E402

LINKS = (1.62e9, 2.7e9, 5.4e9, 8.1e9)


def look(iq, fs, freq, link, middle, blocks, at, pool):
    """Best fit of one stretch: steady clock and spread clock, each in noise sigmas."""
    t, period = _template(Mode(link_rate=link), fs, freq, middle)
    m = len(t) - 2
    size = fft.next_fast_len(2 * len(t))
    ref, step = np.conj(fft.fft(t, size)), fs / size
    wide = int((0.0032 * freq + 60e3) / step)
    turns = np.arange(-wide, wide + 1)

    def one(b):
        a = int(round(at + b * period))
        spec = fft.fft(iq[a : a + 2 * m], size)
        out = np.empty((len(turns), m), np.float32)
        for i in range(0, len(turns), 256):  # shift the spectrum instead of turning the samples
            rows = spec[(np.arange(size) + turns[i : i + 256, None]) % size] * ref
            out[i : i + 256] = np.abs(fft.ifft(rows, axis=1)[:, :m]) ** 2
        return out / np.median(out) * np.log(2)

    maps = list(pool.map(one, range(blocks)))
    best = {"steady": (0,), "spread": (0,), "list": []}
    drifts = np.arange(-300, 301, 0.25 / (blocks * period) * 1e6) if middle else (0.0,)
    for drift in drifts:  # the mean clock may be off by this much from `middle`
        total = sum(np.roll(x, -int(round(-b * period * drift * 1e-6)), 1) for b, x in enumerate(maps))
        if not middle:
            j = np.unravel_index(total.argmax(), total.shape)
            z = (total[j] - blocks) / blocks**0.5
            best["steady"] = max(best["steady"], (z, turns[j[0]] * step / freq * 1e6, int(j[1])))
        for rate in np.arange(29e3, 34e3, 100.0) if middle else ():
            lines = np.round(
                np.arange(-int(0.0022 * freq / rate), int(0.0022 * freq / rate) + 1) * rate / step
            )
            lines, span = lines.astype(int), int(rate / step) + 1
            centre = len(turns) // 2 + np.arange(-span // 2, span // 2 + 1)
            comb = sum(total[centre + k] for k in lines)
            j = np.unravel_index(comb.argmax(), comb.shape)
            z = (comb[j] - blocks * len(lines)) / (blocks * len(lines)) ** 0.5
            best["spread"] = max(best["spread"], (z, middle + drift, int(j[1]), rate))
            best["list"].append((float(z), at, middle + drift, int(j[1]), rate))
    return best


def unspread(iq, fs, freq, link, line_rate, pool, middle=-2500.0, looks=4, keep=10, blocks=8):
    """The clock swing in this recording, from the best candidates of a few looks."""
    from dp_spread import find_spread

    found = []
    for at in np.linspace(0.1, 0.85, looks) * len(iq):
        mine = []
        for _, a, ppm, delay, rate in sorted(
            look(iq, fs, freq, link, middle, blocks, int(at), pool)["list"], reverse=True
        ):
            if all(abs(delay - m[2]) > 1 for m in mine):
                mine.append((a, ppm, delay, rate))
            if len(mine) == keep:
                break
        found += mine
    return find_spread(iq, fs, freq, link, found, line_rate, pool, blocks)


def survey(iq, fs, freq, pool, blocks=8, looks=3, log=print):
    found = []
    for link in LINKS:
        for middle in (0.0, -2500.0, -2000.0, -1500.0):
            kind = "spread" if middle else "steady"
            r = [
                look(iq, fs, freq, link, middle, blocks, a, pool)[kind]
                for a in np.linspace(1000, len(iq) * 0.9, looks)
            ]
            r.sort(reverse=True)
            found.append((float(np.median([x[0] for x in r])), link, middle, r[0]))
            log(
                f"{link / 1e9:.2f} Gbit/s, {kind} clock {middle:+.0f} ppm: "
                + ", ".join(f"{x[0]:.1f}" for x in r)
                + f"  best {[round(float(v), 1) for v in r[0][1:]]}"
            )
    return max(found)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("recording", type=Path)
    ap.add_argument("--fs", type=float, required=True)
    ap.add_argument("--freq", type=float, required=True)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--looks", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    with ThreadPoolExecutor(a.workers) as pool:
        print("strongest:", survey(load(a.recording), a.fs, a.freq, pool, a.blocks, a.looks))


if __name__ == "__main__":
    main()
