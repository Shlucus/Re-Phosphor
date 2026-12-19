"""Colour map as an extra restore input (the with/without-map A/B).

Training pairs come from a fast pixel-domain simulator rather than the full radio + raster
chain: the per-pixel TMDS baseband at two harmonics (4-lane model, random cable), normalised by
its blanking value as the real pipeline does, band-limited along rows to the SDR rate, plus
complex noise at a post-stack SNR. That is ~50x cheaper per sample, so training can generate
data on the fly on a laptop CPU and a GPU stays busy.

The map is computed from the simulated harmonics exactly as at inference (tile vibrance against
the calibrated neutral locus), then deliberately degraded: random tile size, blur, noise and
dropout. The network must treat it as a soft hint about where colour is, never as edges; map
dropout also lets one trained network serve as its own no-map baseline.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from rephos.colorize.colourmap import VibranceMap, tile_means
from rephos.colorize.forward import Calibration, ui_screen
from rephos.config import TargetConfig
from rephos.restore.degrade import LaneModel, Timing, emanation, tmds_frame
from rephos.restore.preprocess import prepare


@dataclass
class HintSimSpec:
    resolution: tuple[int, int] = (640, 480)
    h_total: int = 800
    v_total: int = 525
    harmonics: tuple[int, ...] = (3, 4)
    samples_per_pixel: tuple[float, float] = (0.4, 1.0)  # SDR rate / pixel clock (range)
    snr_db: tuple[float, float] = (-3.0, 12.0)  # post-stack SNR range
    map_tile: tuple[int, int] = (8, 32)
    map_blur_px: tuple[float, float] = (2.0, 12.0)
    map_dropout: float = 0.3
    preprocess: str = "deep_tempest"

    @property
    def target(self) -> TargetConfig:
        return TargetConfig(resolution=self.resolution, h_total=self.h_total,
                            v_total=self.v_total)


def _lowpass_rows(z: np.ndarray, frac: float) -> np.ndarray:
    """Ideal-ish low-pass along rows to `frac` of the pixel bandwidth (SDR rate < pixel rate)."""
    n = z.shape[-1]
    f = np.abs(np.fft.fftfreq(n))
    h = 1.0 / (1.0 + (f / (frac / 2)) ** 10)
    return np.fft.ifft(np.fft.fft(z, axis=-1) * h, axis=-1).astype(np.complex64)


def vibrance_to_hint(vib: np.ndarray, shape: tuple[int, int], blur_px: float = 0.0,
                     scale: float = 0.3) -> np.ndarray:
    """(Ht,Wt) vibrance -> (H,W) float32 hint in [0,1]: soft-saturated, upsampled, blurred."""
    m = (1.0 - np.exp(-np.asarray(vib, np.float32) / scale)).astype(np.float32)
    m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    if blur_px > 0:
        m = cv2.GaussianBlur(m, (0, 0), blur_px)
    return m


def make_sample(spec: HintSimSpec, seed: int) -> dict:
    """One training example: x (3,H,W) = [I, Q, hint] float32, target luma (1,H,W), meta."""
    rng = np.random.default_rng(seed)
    w, h = spec.resolution
    t = spec.target
    img, lines = ui_screen(w, h, seed=seed, with_text=True)
    lanes = LaneModel.random(rng, spec.harmonics)
    words = tmds_frame(img, t, Timing())
    z = emanation(words, spec.harmonics, lanes).reshape(len(spec.harmonics), t.v_total,
                                                       t.h_total)
    blank = np.ones((t.v_total, t.h_total), bool)
    blank[:h, :w] = False
    ref = z[:, blank].mean(-1)
    z = z / ref[:, None, None]
    spp = rng.uniform(*spec.samples_per_pixel)
    z = _lowpass_rows(z, spp)[:, :h, :w]
    snr = rng.uniform(*spec.snr_db)
    sig = np.sqrt(np.mean(np.abs(z) ** 2, axis=(1, 2)))
    sigma = sig / np.sqrt(2) * 10 ** (-snr / 20)
    z = z + (sigma[:, None, None] * (rng.standard_normal(z.shape, np.float32)
                                     + 1j * rng.standard_normal(z.shape, np.float32)))
    # Map exactly as at inference: tile vibrance vs the calibrated locus (blanking units).
    cal = Calibration.from_lanes(lanes, spec.harmonics)
    cal.weights = cal.weights / ref[:, None]
    tile = int(rng.integers(spec.map_tile[0], spec.map_tile[1] + 1))
    y = np.stack([tile_means(zk, tile) for zk in z], -1)
    vib = VibranceMap(cal)(y.reshape(-1, len(spec.harmonics)), rgb=False)["vibrance"]
    hint = vibrance_to_hint(vib.reshape(y.shape[:2]), (h, w), rng.uniform(*spec.map_blur_px))
    hint = np.clip(hint + rng.normal(0, 0.05, hint.shape).astype(np.float32), 0, 1)
    if rng.random() < spec.map_dropout:
        hint[:] = 0
    iq = prepare(np.stack([z[0].real, z[0].imag]), spec.preprocess)
    luma = img.astype(np.float32).mean(-1, keepdims=True).transpose(2, 0, 1) / 255.0
    return {"x": np.concatenate([iq, hint[None]]).astype(np.float32), "y": luma,
            "lines": lines, "snr_db": snr, "spp": spp}
