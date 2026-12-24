"""Real recordings of known screens as training data for FoldNet.

A simulated leak never matches a real cable, monitor and room. Show known screens on your own
monitor, record them, average each one in step (rephos.live.still), and store one .npz per screen:

    z    (slices, v_total, bins) complex: separate stretches of the recording, waves added in
         step, the picture's top left corner at row 0 and the left edge of bin 0
    img  (h, w, 3) uint8: what was on the screen
    fit  how well the screen explains the signal, 0..1 (optional: badly placed ones are left out)

The band is narrower than one bin per sample, so the raster can be read between its bins too:
every draw samples it on a finer grid that starts anywhere, with a little noise on top."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rephos.restore.foldsim import OUT_UP, Frame, content


def finer(z: np.ndarray, up: int, shift: float = 0.0) -> np.ndarray:
    """(..., bins) complex -> (..., up * bins), read `shift` bins further right. Exact for a
    signal narrower than the bins' own rate."""
    n = z.shape[-1]
    f = np.fft.fft(z, axis=-1)
    k = np.fft.fftfreq(n, 1 / n).astype(int)
    out = np.zeros((*z.shape[:-1], up * n), np.complex64)
    out[..., k % (up * n)] = f * np.exp(2j * np.pi * k * (shift + 0.5 / up - 0.5) / n)
    return (np.fft.ifft(out, axis=-1) * up).astype(np.complex64)


def _columns(a: np.ndarray, n: int, width: float, start: float) -> np.ndarray:
    """(h, w) pixels -> (h, n): means over columns `width` pixels wide, the first at `start`."""
    total = np.pad(np.cumsum(a, axis=1, dtype=np.float64), ((0, 0), (1, 0)))
    edge = np.clip(start + width * np.arange(n + 1), 0, a.shape[1])
    i = np.minimum(edge.astype(int), a.shape[1] - 1)
    at = total[:, i] + (edge - i) * (total[:, i + 1] - total[:, i])
    return (np.diff(at, axis=1) / width).astype(np.float32)


class RecordingLibrary:
    """Every .npz under `folder`. Read from disk at each draw (a few ms): kept in memory they
    would cost close to 1 GB in every worker process."""

    def __init__(self, folder: str | Path, min_fit: float = 0.05) -> None:
        self.items: list[Path] = []
        for f in sorted(Path(folder).rglob("*.npz")):
            with np.load(f) as d:
                if "fit" not in d or float(d["fit"]) >= min_fit:
                    self.items.append(f)
        if not self.items:
            raise ValueError(f"no usable recordings in {folder}")

    def __len__(self) -> int:
        return len(self.items)

    def frame(self, i: int, slices: int = 4, up: int = 4, rng: np.random.Generator | None = None,
              h_total: int = 1056) -> Frame:
        """Recording i as the network sees it. With rng: a random start between the bins, some
        of the averaging left out, extra noise, half of them upside down (every line is sent
        by itself, so a flipped screen leaks the flipped signal)."""
        with np.load(self.items[i]) as d:
            z, img = d["z"].astype(np.complex64), d["img"]
        h, w = img.shape[:2]
        z = z[:, :h]
        bin_px = h_total / z.shape[-1]
        if rng is not None and rng.random() < 0.5:
            z, img = z[:, ::-1], img[::-1]
        used = int(w / bin_px)                       # whole bins of picture
        shift, order = 0.0, np.arange(slices) * len(z) // slices
        if rng is not None:
            shift = float(rng.random())
            if rng.random() < 0.5:                   # as if recorded for a shorter time
                order = rng.integers(0, len(z), slices)
            level = np.sqrt(np.mean(np.abs(z[:-1] - z[1:]) ** 2) / 2) if len(z) > 1 else 0.0
            extra = level * rng.uniform(0, 1.5) / np.sqrt(2)
            used -= 1
        x = z[order]
        if rng is not None and extra > 0:
            x = x + extra * (rng.standard_normal(x.shape, np.float32)
                             + 1j * rng.standard_normal(x.shape, np.float32))
        env = np.abs(finer(x, up, shift))[..., :used * up].astype(np.float32)
        fine = bin_px / up
        target = _columns(content(img), OUT_UP * env.shape[-1], fine / OUT_UP, shift * bin_px)
        return Frame(env.mean(0), target, fine, np.ones_like(target), np.zeros((0, 6), np.float32),
                     env)

    def draw(self, rng: np.random.Generator, slices: int = 4) -> Frame:
        return self.frame(int(rng.integers(len(self.items))), slices, rng=rng)

