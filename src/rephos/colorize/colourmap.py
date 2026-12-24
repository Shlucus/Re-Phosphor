"""Coarse colour map from stacked complex rasters.

Two estimators share one interface (tile grid in, per-tile colour flag + RGB guess out):

- `AmplitudeLUT`: the baseline. One harmonic, magnitude only, brightness bands mapped to a
  7-colour palette (the classic single-carrier approach). Every learned colour model must beat it.
- `VibranceMap`: >= 2 harmonics, complex. Each tile is compared with the calibrated neutral
  locus; the distance off the locus is the "vibrance" (how far from grey), and the nearest
  candidate colour through the forward model gives an RGB guess.

Each capture has an unknown complex gain per harmonic (carrier phase, AGC, antenna position).
Both estimators expect inputs already divided by the capture's blanking reference
(`stack.blanking_reference`): the control tokens in blanking are the same on every capture of a
given monitor and cable, so the test card and every later capture share one scale.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from rephos.colorize.forward import GREYS, Calibration
from rephos.colorize.palette import NEUTRALS, PALETTE, palette_rgb


def tile_means(img: np.ndarray, tile: int) -> np.ndarray:
    """(H,W,...) -> (H//tile, W//tile, ...) block means (edge remainder dropped)."""
    h, w = img.shape[0] // tile * tile, img.shape[1] // tile * tile
    a = img[:h, :w]
    return a.reshape(h // tile, tile, w // tile, tile, *a.shape[2:]).mean(axis=(1, 3))


def _nearest(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows of a (N,K) vs rows of b (M,K), complex: (index of nearest b, distance)."""
    d = np.zeros((len(a), len(b)))
    for k in range(a.shape[1]):  # loop over the few harmonics, not over tiles
        d += np.abs(a[:, k, None] - b[None, :, k]) ** 2
    i = d.argmin(1)
    return i, np.sqrt(d[np.arange(len(a)), i])


# ------------------------------------------------------------------ one-harmonic baseline
@dataclass
class AmplitudeLUT:
    """Brightness band -> palette colour, from one harmonic's magnitude."""

    names: tuple[str, ...] = tuple(PALETTE)
    centroids: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @classmethod
    def fit(cls, amp: np.ndarray, rgb: np.ndarray) -> AmplitudeLUT:
        """amp: (P,) tile amplitudes of a test card, rgb: (P,3) their colours. Uses the tiles of
        palette colours only."""
        names, cents = [], []
        for name, c in PALETTE.items():
            sel = np.all(rgb == np.array(c), axis=1)
            if sel.any():
                names.append(name)
                cents.append(float(np.median(amp[sel])))
        return cls(tuple(names), np.array(cents))

    def predict(self, amp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(T,) normalised tile amplitudes -> (class index (T,), is_colour (T,))."""
        cls_ = np.abs(amp[:, None] - self.centroids[None]).argmin(1)
        colour = np.array([n not in NEUTRALS for n in self.names])
        return cls_, colour[cls_]

    def rgb(self, cls_: np.ndarray) -> np.ndarray:
        return palette_rgb(self.names)[cls_]


# ------------------------------------------------------------------ multi-harmonic map
def colour_grid(step: int = 32) -> np.ndarray:
    v = np.arange(0, 256, step)
    v = np.unique(np.append(v, 255))
    g = np.stack(np.meshgrid(v, v, v, indexing="ij"), -1).reshape(-1, 3)
    return np.concatenate([g, palette_rgb()]).astype(np.uint8)


@dataclass
class VibranceMap:
    cal: Calibration
    candidates: np.ndarray = field(default_factory=colour_grid)  # (C,3) colours for the RGB guess

    def __post_init__(self) -> None:
        self.locus = self.cal.locus()  # (256, K)
        self.norm = np.sqrt(np.mean(np.abs(self.locus) ** 2, 0))  # per-harmonic weight
        self._cand_y: np.ndarray | None = None

    @property
    def cand_y(self) -> np.ndarray:
        if self._cand_y is None:
            self._cand_y = self.cal.predict(self.candidates)
        return self._cand_y

    def __call__(self, y: np.ndarray, rgb: bool = True) -> dict:
        """(T,K) normalised complex tiles -> vibrance (T,), nearest grey (T,) and, with rgb,
        an RGB guess (T,3) from the nearest candidate colour."""
        yn = y / self.norm
        grey, vib = _nearest(yn, self.locus / self.norm)
        if not rgb:
            return {"vibrance": vib, "grey": grey}
        ci, cd = _nearest(yn, self.cand_y / self.norm)
        rgb = np.where((vib <= cd)[:, None], GREYS[grey], self.candidates[ci])
        return {"vibrance": vib, "grey": grey, "rgb": rgb.astype(np.uint8)}
