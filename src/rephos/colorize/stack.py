"""Phase-referenced complex stacking for colour.

Magnitude stacking throws away the phase that separates colours from greys, and plain complex
averaging fails because the carrier phase drifts from frame to frame (crystal drift, ~30 deg
over a dozen frames). Each frame is therefore rotated onto a reference before it is summed:
the first frame for the first block, then the first block's mean (higher SNR). The reference
region should be neutral content (e.g. the background or a taskbar); on a static screen the
whole frame works. Block means are combined with a complex sigma-clip so a corrupted block
(impulse noise, a scene change) does not poison the result.

A residual carrier offset df also leaves a phase ramp down every frame (2 pi df t), identical in
each frame, so per-frame rotation cannot see it; it would make the top and bottom of a screen
disagree with a calibration taken on another capture. The mean frame-to-frame phase step is
exactly 2 pi df T_frame (mod 2 pi), so with `rows_per_frame` (v_total) the stack is de-ramped
row by row. Measured on rastered content, so CW spurs do not steer it; exact for |df| below
half the refresh rate.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def as_complex(frame: np.ndarray) -> np.ndarray:
    """(2,H,W) I/Q float frame (raster output) or complex (H,W) -> complex64 (H,W)."""
    f = np.asarray(frame)
    if np.iscomplexobj(f):
        return f.astype(np.complex64, copy=False)
    return (f[0] + 1j * f[1]).astype(np.complex64)


def coherent_stack(frames: Iterable[np.ndarray], block: int = 30,
                   ref_mask: np.ndarray | None = None, sigma: float = 3.0,
                   rows_per_frame: int | None = None) -> tuple[np.ndarray, dict]:
    """Stream frames -> (complex64 (H,W) stack, info). Memory: one accumulator + block means.
    rows_per_frame: total lines per frame incl. blanking; enables the de-ramp."""
    ref = acc = prev = None
    step = 0j
    n = 0
    means: list[np.ndarray] = []
    phases: list[float] = []
    for fr in frames:
        z = as_complex(fr)
        if ref is None:
            ref = z.copy()
            sel = np.s_[...] if ref_mask is None else ref_mask
            acc = np.zeros_like(z)
        if prev is not None:
            step += np.vdot(prev[sel], z[sel])
        prev = z
        rot = np.vdot(ref[sel], z[sel])
        phases.append(float(np.angle(rot)))
        acc += z * np.complex64(np.conj(rot) / (abs(rot) or 1.0))
        n += 1
        if n == block:
            means.append(acc / n)
            if len(means) == 1:
                ref = means[0]
            acc[...] = 0
            n = 0
    if ref is None:
        raise ValueError("no frames to stack")
    if n >= max(1, block // 3) or not means:  # keep a substantial tail block
        means.append(acc / n)
    m = np.stack(means)
    if len(m) >= 3:
        med = np.median(m.real, 0) + 1j * np.median(m.imag, 0)
        r = np.abs(m - med)
        s = 1.4826 * np.median(r, 0) + 1e-12
        keep = r <= sigma * s
        out = (m * keep).sum(0) / np.maximum(keep.sum(0), 1)
    else:
        out = m.mean(0)
    ramp = float(np.angle(step)) if step else 0.0
    if rows_per_frame:
        y = np.arange(out.shape[0])[:, None]
        out = out * np.exp(-1j * ramp * y / rows_per_frame)
    drift = np.unwrap(phases)
    info = {"frames": len(phases), "blocks": len(means), "frame_step_rad": ramp,
            "phase_drift_rad": float(drift.max() - drift.min()) if phases else 0.0}
    return out.astype(np.complex64), info


def blanking_reference(z: np.ndarray, w: int, h: int, guard: int = 2) -> complex:
    """Mean complex value of the blanking in a full-raster frame/stack (active area top-left).

    Blanking carries fixed control tokens (+ the clock pair), so its value is a per-capture
    reference for gain and carrier phase. HDMI data islands (audio/InfoFrames) also live in
    blanking; they average in but add noise, so prefer targets with audio off.
    """
    vt, ht = z.shape
    parts = []
    if ht - w > 2 * guard:
        parts.append(z[:h, w + guard : ht - guard].ravel())
    if vt - h > 2 * guard:
        parts.append(z[h + guard : vt - guard].ravel())
    if not parts:
        raise ValueError("frame has no blanking: rasterize with raster.full_frame")
    return complex(np.concatenate(parts).mean())
