"""Frame alignment: ECC (preferred, ITAT 2026) or FFT phase correlation (roadmap 7.3).

Translation-only for the PoC (residual clock drift + sync jitter). Shifts are estimated on the
MAGNITUDE frame; this is not phase-coherent, which is why complex frames are never averaged.

Convention: shift (dx, dy) means `mov(x + dx, y + dy) ~= ref(x, y)`; `apply_shift` undoes it.
"""

from __future__ import annotations

import cv2
import numpy as np


def _norm(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.float32)
    s = img.std()
    return (img - img.mean()) / (s if s > 0 else 1.0)


def _down(img: np.ndarray, d: int) -> np.ndarray:
    if d <= 1:
        return img
    h, w = img.shape
    return cv2.resize(img, (max(w // d, 1), max(h // d, 1)), interpolation=cv2.INTER_AREA)


def shift_fft(ref: np.ndarray, mov: np.ndarray) -> tuple[float, float]:
    (dx, dy), _ = cv2.phaseCorrelate(_norm(ref).astype(np.float64), _norm(mov).astype(np.float64))
    return float(dx), float(dy)


def shift_ecc(ref: np.ndarray, mov: np.ndarray, iterations: int = 50) -> tuple[float, float]:
    warp = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iterations, 1e-5)
    _, warp = cv2.findTransformECC(_norm(ref), _norm(mov), warp, cv2.MOTION_TRANSLATION, crit,
                                   None, 5)
    return float(warp[0, 2]), float(warp[1, 2])


def estimate_shift(ref: np.ndarray, mov: np.ndarray, method: str, downscale: int = 1,
                   iterations: int = 50) -> tuple[float, float, str]:
    """Return (dx, dy, method_used). ECC falls back to FFT if it fails to converge."""
    if method == "none":
        return 0.0, 0.0, "none"
    r, m = _down(ref, downscale), _down(mov, downscale)
    used = method
    if method == "ecc":
        try:
            dx, dy = shift_ecc(r, m, iterations)
        except cv2.error:
            dx, dy = shift_fft(r, m)
            used = "fft_xcorr(fallback)"
    else:
        dx, dy = shift_fft(r, m)
    return dx * downscale, dy * downscale, used


def apply_shift(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    if dx == 0 and dy == 0:
        return img
    h, w = img.shape
    M = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
    return cv2.warpAffine(img.astype(np.float32), M, (w, h),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)
