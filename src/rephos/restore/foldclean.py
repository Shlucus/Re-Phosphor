"""FoldNet for the live view, with NumPy alone (no PyTorch needed, so it runs on small computers).

In: the complex average of all beats in step, the whole raster with its blanking (rows x bins), at
any size and level. Out: the same picture with less noise, same size, same units. It sits between
the average and the drawing, so Strength, Phase, invert and heat all work on the cleaned picture.

The network: a small U-Net of convolutions without bias, ReLU, residual blocks, strided
convolutions down and transposed ones up, joined by adding. Every convolution wraps round in both
directions, as the raster does (the end of a line goes on at the start of the next). The weights
come from a .npz file (load()); the widths are read from it, so bigger models need no change here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

LEVELS = 3                       # times the picture is made smaller, then larger again
ROWS_EVERY = 8                   # rows are halved at every level
BINS_EVERY = 2                   # bins only at the last


def load(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path) as f:
        w = {k: f[k] for k in f.files}
    if "i.weight" not in w or "n" not in w:
        raise ValueError(f"{path}: not a FoldNet model for the live view")
    return {k: v.astype(np.float32) if v.dtype.kind == "f" else v for k, v in w.items()}


def _conv(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """x (channels, rows, bins), w (out, in, kr, kb); wraps round in both directions."""
    o, _, kr, kb = w.shape
    c, h, b = x.shape
    p = np.pad(x, ((0, 0), (kr // 2,) * 2, (kb // 2,) * 2), mode="wrap")
    y = np.zeros((o, h * b), np.float32)
    for r in range(kr):
        for s in range(kb):
            y += w[:, :, r, s] @ p[:, r:r + h, s:s + b].reshape(c, -1)
    return y.reshape(o, h, b)


def _down(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    o, _, r, s = w.shape
    c, h, b = x.shape
    t = x.reshape(c, h // r, r, b // s, s).transpose(0, 2, 4, 1, 3).reshape(c * r * s, -1)
    return (w.reshape(o, -1) @ t).reshape(o, h // r, b // s)


def _up(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    i, o, r, s = w.shape
    c, h, b = x.shape
    t = w.transpose(1, 2, 3, 0).reshape(o * r * s, i) @ x.reshape(c, -1)
    return t.reshape(o, r, s, h, b).transpose(0, 3, 1, 4, 2).reshape(o, h * r, b * s)


def clean(w: dict[str, np.ndarray], z: np.ndarray) -> np.ndarray:
    """The complex picture z (rows, bins) with less noise."""
    size = float(np.sqrt(np.mean(np.abs(z) ** 2))) or 1.0
    h, b = z.shape
    x = np.stack([z.real, z.imag]).astype(np.float32) / size
    x = np.pad(x, ((0, 0), (0, -h % ROWS_EVERY), (0, -b % BINS_EVERY)), mode="wrap")
    n = int(w["n"])

    def blocks(name: str, x: np.ndarray) -> np.ndarray:
        for j in range(n):
            y = np.maximum(_conv(x, w[f"{name}.{j}.a.weight"]), 0)
            x = x + _conv(y, w[f"{name}.{j}.b.weight"])
        return x

    y, kept = _conv(x, w["i.weight"]), []
    for j in range(LEVELS):
        y = blocks(f"d.{j}", y)
        kept.append(y)
        y = _down(y, w[f"dn.{j}.weight"])
    y = blocks(f"d.{LEVELS}", y)
    for j in reversed(range(LEVELS)):
        y = blocks(f"e.{j}", _up(y, w[f"up.{j}.weight"]) + kept[j])
    x = (x - _conv(y, w["o.weight"]))[:, :h, :b]          # the network says what the noise is
    return (x[0] + 1j * x[1]).astype(np.complex64) * size
