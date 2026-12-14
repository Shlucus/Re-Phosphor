"""Deterministic synthetic IQ generator for the tiny bundled sample + tests.

This is a TEST FIXTURE, not the Phase B forward model (`restore/degrade.py` + deep-tempest's
simulator, with domain randomization). It only models: pixel stream with blanking -> box-filter
to the SDR sample rate (the anisotropic horizontal smear) -> random carrier phase/offset ->
complex AWGN. Enough to exercise raster/stack contracts end to end with no radio.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rephos.config import TargetConfig


def text_like_pattern(w: int, h: int, seed: int, bg: float = 0.1, fg: float = 1.0) -> np.ndarray:
    """Rows of 'glyph' blocks on a dark background: a crude stand-in for lines of text."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w), bg, np.float32)
    y = 2
    while y + 5 < h:
        gh = int(rng.integers(3, 6))
        x = 2
        while x < w - 3:
            gw = int(rng.integers(1, 5))
            if rng.random() < 0.75:
                img[y : y + gh, x : x + gw] = fg
            x += gw + int(rng.integers(1, 3))
        y += gh + int(rng.integers(2, 4))
    return img


@dataclass
class SynthResult:
    iq: np.ndarray  # complex64
    patterns: list[np.ndarray]  # ground-truth active frames per scene
    scene_of_frame: list[int]
    meta: dict = field(default_factory=dict)


def synth_iq(
    target: TargetConfig,
    sample_rate_sps: float,
    n_frames: int,
    seed: int = 0,
    snr_db: float = 0.0,
    scene_changes: list[int] | None = None,
    freq_offset_hz: float = 1234.5,
    blank_level: float = 0.0,
    start_offset: int = 0,
) -> SynthResult:
    """blank_level: emission during blanking. Real HDMI control periods are high-transition TMDS
    words, so blanking reads as a distinct (often brighter) band; 0 keeps the Phase A fixture.
    start_offset: drop this many samples so the capture does not start on a frame boundary."""
    rng = np.random.default_rng(seed)
    w, h = target.resolution
    ht, vt = target.h_total, target.v_total
    scene_changes = sorted(scene_changes or [])
    scene_of_frame = [sum(1 for s in scene_changes if k >= s) for k in range(n_frames)]
    patterns = [text_like_pattern(w, h, seed + 1000 * (i + 1)) for i in range(len(scene_changes) + 1)]

    # Pixel stream at the pixel clock, blanking = 0.
    px = np.full((n_frames, vt, ht), blank_level, np.float32)
    for k in range(n_frames):
        px[k, :h, :w] = patterns[scene_of_frame[k]]
    px = px.ravel()

    # Box filter each SDR sample interval over the pixel stream (exact via cumulative sum).
    pclk = target.pixel_clock
    ratio = pclk / sample_rate_sps  # pixels per sample
    n_samp = int(np.floor((px.size - 1) / ratio))
    csum = np.concatenate([[0.0], np.cumsum(px, dtype=np.float64)])
    u = np.arange(n_samp + 1, dtype=np.float64) * ratio
    c = np.interp(u, np.arange(csum.size, dtype=np.float64), csum)
    avg = (np.diff(c) / ratio).astype(np.float32)

    n = np.arange(n_samp, dtype=np.float64)
    phase = 2 * np.pi * freq_offset_hz * n / sample_rate_sps + rng.uniform(0, 2 * np.pi)
    sig = avg * np.exp(1j * phase)
    p_sig = float(np.mean(avg[avg > 0] ** 2)) if np.any(avg > 0) else 1.0
    sigma = np.sqrt(p_sig / (10 ** (snr_db / 10)) / 2)
    noise = sigma * (rng.standard_normal(n_samp) + 1j * rng.standard_normal(n_samp))
    iq = (sig + noise).astype(np.complex64)[start_offset:]
    meta = {
        "generator": "rephos.capture.synthetic.synth_iq",
        "seed": seed,
        "snr_db": snr_db,
        "n_frames": n_frames,
        "scene_changes": scene_changes,
        "freq_offset_hz": freq_offset_hz,
        "blank_level": blank_level,
        "start_offset": start_offset,
        "sample_rate_sps": sample_rate_sps,
        "pixel_clock_hz": pclk,
    }
    return SynthResult(iq, patterns, scene_of_frame, meta)


# Tiny sample used by configs/file_replay.yaml and the tests. Keep in sync with that config.
TINY_TARGET = TargetConfig(resolution=(64, 48), refresh_hz=60.0, h_total=80, v_total=52)
TINY_SAMPLE_RATE = 100e3
TINY_FRAMES = 40


def make_tiny_sample(path: Path, seed: int = 7, snr_db: float = 0.0,
                     scene_changes: list[int] | None = None) -> SynthResult:
    from rephos.io_utils import write_iq, write_json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    res = synth_iq(TINY_TARGET, TINY_SAMPLE_RATE, TINY_FRAMES, seed, snr_db, scene_changes)
    write_iq(path, res.iq)
    np.save(path.with_suffix(".gt.npy"), np.stack(res.patterns))
    write_json(path.with_suffix(".json"), res.meta)
    return res
