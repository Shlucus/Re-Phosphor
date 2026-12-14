"""Restore input preparation (numpy only, no torch): match what the pretrained model was fed.

Deep-TEMPEST's screenshot sink (`buttonToFileSink`) turns a complex raster into the network
input like this, and its released captures were saved that way:

1. I and Q jointly min-max stretched to 0..255 and stored as uint8 (R = I, G = Q, B = 0).
2. `remove_outliers`: 3x3 median per channel; replace a pixel by the median when
   `abs(pixel - median) > 20`. On uint8 arrays the subtraction wraps, so in practice a pixel is
   replaced whenever it is below its median or more than 20 above it. `deep_tempest` mode copies
   that quirk on purpose (it is the distribution the model was trained on); `symmetric` is the
   textbook version, for ablations.
3. `adjust_dynamic_range` over all three channels; the empty B channel pins the minimum at 0,
   so it is a divide-by-max.
4. Network input = channels R, G as float in [0, 1].

`minmax` skips 2-3: use it for frames that already went through them (deep-tempest PNGs).
"""

from __future__ import annotations

import cv2
import numpy as np


def joint_minmax_u8(chans: np.ndarray) -> np.ndarray:
    """(C,H,W) float -> uint8 with one shared min/max across channels (keeps the I/Q phase)."""
    lo, hi = float(chans.min()), float(chans.max())
    scale = 255.0 / (hi - lo) if hi > lo else 0.0
    return ((chans - lo) * scale).astype(np.uint8)  # truncation, as numpy astype in the fork


def remove_outliers(u8: np.ndarray, mode: str = "deep_tempest", threshold: int = 20) -> np.ndarray:
    """(C,H,W) uint8 -> (C,H,W) uint8, 3x3 median outlier replacement per channel."""
    out = u8.copy()
    for c in range(u8.shape[0]):
        med = cv2.medianBlur(np.ascontiguousarray(u8[c]), 3)
        if mode == "deep_tempest":
            diff = u8[c] - med  # uint8 wraparound, as in the reference implementation
        else:
            diff = np.abs(u8[c].astype(np.int16) - med.astype(np.int16))
        mask = diff > threshold
        out[c][mask] = med[mask]
    return out


def divide_by_max(u8: np.ndarray) -> np.ndarray:
    """`adjust_dynamic_range` with the zero B channel: min = 0, scale to 0..255, uint8."""
    hi = float(u8.max())
    return (u8.astype(np.float32) * (255.0 / hi if hi > 0 else 0.0)).astype(np.uint8)


def prepare(chans: np.ndarray, mode: str) -> np.ndarray:
    """(C,H,W) float raster (C = 2 for I/Q, 1 for magnitude) -> (C,H,W) float32 in [0, 1]."""
    u8 = joint_minmax_u8(np.asarray(chans, dtype=np.float64))
    if mode in ("deep_tempest", "symmetric"):
        u8 = divide_by_max(remove_outliers(u8, mode))
    return u8.astype(np.float32) / 255.0
