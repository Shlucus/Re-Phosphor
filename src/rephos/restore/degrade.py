"""HDMI emanation forward model: screen image -> what an SDR records at a pixel-clock harmonic.

First version of the synthetic degradation generator (domain randomization comes next). It follows
the physics Deep-TEMPEST's simulator uses, computed directly at the harmonic instead of at the
bit rate, so a 1600x900 frame takes about a second instead of gigabytes of bit samples:

1. TMDS 8b/10b encode each channel (transition minimisation + DC balance with a per-line running
   disparity); blanking carries the control token 0b1101010100 (852).
2. The cable emits the bit transitions (differential pair, edge-dominated) of the three channels,
   summed. Bits go out LSB first at 10x the pixel clock.
3. The SDR tunes to `harmonic` x pixel clock. Because that is a whole multiple of the pixel rate,
   every pixel's 10 bits project onto the same 10 complex weights, so the baseband stream is one
   complex value per pixel: z[p] = sum_ch sum_b edge_ch,b[p] * exp(-j 2 pi harmonic b / 10).
4. Resample to the SDR rate (band-limited), add carrier offset/phase and complex noise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

from rephos.config import TargetConfig

CTRL_TOKEN = 852  # 0b1101010100: DVI control period C1C0 = 00


def _tmds_stage1() -> tuple[np.ndarray, np.ndarray]:
    """Per-byte transition-minimised 9-bit word q_m (LSB = bit 0) and its ones count (bits 0-7)."""
    qm = np.zeros(256, np.int64)
    for d in range(256):
        bits = [(d >> i) & 1 for i in range(8)]
        n1 = sum(bits)
        xnor = n1 > 4 or (n1 == 4 and bits[0] == 0)
        q = [bits[0]]
        for i in range(1, 8):
            q.append(1 - (q[-1] ^ bits[i]) if xnor else q[-1] ^ bits[i])
        q.append(0 if xnor else 1)
        qm[d] = sum(b << i for i, b in enumerate(q))
    ones = np.array([bin(v & 0xFF).count("1") for v in qm], np.int64)
    return qm, ones


_QM, _QM_ONES = _tmds_stage1()


def tmds_encode(channel: np.ndarray) -> np.ndarray:
    """(H,W) uint8 -> (H,W) 10-bit TMDS words. Disparity resets each line (blanking precedes it)."""
    ch = np.asarray(channel, np.uint8)
    h, w = ch.shape
    qm = _QM[ch]
    n1 = _QM_ONES[ch]
    n0 = 8 - n1
    out = np.zeros((h, w), np.int64)
    cnt = np.zeros(h, np.int64)
    for x in range(w):
        q, a, b = qm[:, x], n1[:, x], n0[:, x]
        q8 = (q >> 8) & 1
        low = q & 0xFF
        inv = (~low) & 0xFF
        even = (cnt == 0) | (a == b)
        flip = ~even & (((cnt > 0) & (a > b)) | ((cnt < 0) & (b > a)))
        keep = ~even & ~flip
        word = np.where(even, ((1 - q8) << 9) | (q8 << 8) | np.where(q8 == 1, low, inv), 0)
        word = np.where(flip, (1 << 9) | (q8 << 8) | inv, word)
        word = np.where(keep, (q8 << 8) | low, word)
        cnt = np.where(even, cnt + np.where(q8 == 0, b - a, a - b), cnt)
        cnt = np.where(flip, cnt + 2 * q8 + (b - a), cnt)
        cnt = np.where(keep, cnt - 2 * (1 - q8) + (a - b), cnt)
        out[:, x] = word
    return out


def tmds_frame(img: np.ndarray, target: TargetConfig) -> np.ndarray:
    """(H,W) or (H,W,3) uint8 screen -> (3, v_total, h_total) TMDS words incl. blanking."""
    w, h = target.resolution
    rgb = img if img.ndim == 3 else np.repeat(img[..., None], 3, axis=2)
    if rgb.shape[:2] != (h, w):
        raise ValueError(f"image is {rgb.shape[1]}x{rgb.shape[0]}, target is {w}x{h}")
    words = np.full((3, target.v_total, target.h_total), CTRL_TOKEN, np.int64)
    for c in range(3):
        words[c, :h, :w] = tmds_encode(rgb[..., c])
    return words


def harmonic_baseband(words: np.ndarray, harmonic: int, differential: bool = True) -> np.ndarray:
    """(3,V,H) TMDS words -> (V*H,) complex baseband at the pixel rate for that harmonic."""
    bits = ((words.reshape(3, -1)[..., None] >> np.arange(10)) & 1).astype(np.float32)  # LSB first
    s = bits.reshape(3, -1) * 2 - 1  # NRZ levels, (3, n_px * 10)
    if differential:  # the differential pair radiates mostly at transitions
        s = np.diff(s, axis=1, prepend=s[:, -1:])
    w = np.exp(-2j * np.pi * harmonic * np.arange(10) / 10)
    return (s.sum(axis=0).reshape(-1, 10) @ w).astype(np.complex64)


@dataclass
class EmanationParams:
    harmonic: int = 3
    sample_rate_sps: float = 50e6
    snr_db: float = 10.0
    freq_offset_hz: float = 7.0
    phase_rad: float = 0.4
    clock_ppm: float = 0.0  # monitor pixel clock vs nominal (exercises frame sync)
    differential: bool = True
    seed: int = 0
    meta: dict = field(default_factory=dict)


def simulate_capture(img: np.ndarray, target: TargetConfig, n_frames: int,
                     p: EmanationParams) -> np.ndarray:
    """Static screen -> complex64 IQ of `n_frames` frames as an SDR would record it."""
    from scipy.signal import resample_poly

    rng = np.random.default_rng(p.seed)
    z = harmonic_baseband(tmds_frame(img, target), p.harmonic, p.differential)
    z = np.tile(z, n_frames)
    pclk = target.pixel_clock * (1 + p.clock_ppm * 1e-6)
    ratio = Fraction(p.sample_rate_sps / pclk).limit_denominator(2000)
    iq = resample_poly(z, ratio.numerator, ratio.denominator).astype(np.complex64)
    n = np.arange(len(iq), dtype=np.float64)
    iq *= np.exp(1j * (2 * np.pi * p.freq_offset_hz * n / p.sample_rate_sps + p.phase_rad))
    sig_p = float(np.mean(np.abs(iq) ** 2))
    sigma = np.sqrt(sig_p / 10 ** (p.snr_db / 10) / 2)
    iq += (sigma * (rng.standard_normal(len(iq)) + 1j * rng.standard_normal(len(iq))))
    return iq.astype(np.complex64)


def text_screen(target: TargetConfig, seed: int = 0, dark: bool = False) -> np.ndarray:
    """A test screen: headline, medium and body text tiers (uint8 grayscale)."""
    from PIL import Image, ImageDraw, ImageFont

    w, h = target.resolution
    bg, fg = (30, 220) if dark else (255, 0)
    im = Image.new("L", (w, h), bg)
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(seed)
    words = ("signal raster stack restore phosphor capture harmonic pixel clock frame line "
             "blanking carrier sample noise filter model screen cable shield emission").split()
    y = int(h * 0.04)
    for size, n_lines in ((h // 12, 1), (h // 22, 3), (h // 40, 8)):
        font = ImageFont.load_default(size=size)
        for _ in range(n_lines):
            text = " ".join(rng.choice(words, 12)).capitalize()
            d.text((int(w * 0.04), y), text, fill=fg, font=font)
            y += int(size * 1.35)
        y += size // 2
    return np.asarray(im, np.uint8)


def write_capture(out: Path, img: np.ndarray, iq: np.ndarray, meta: dict) -> None:
    from PIL import Image

    from rephos.io_utils import write_iq, write_json

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_iq(out, iq)
    Image.fromarray(img).save(out.with_suffix(".gt.png"))
    write_json(out.with_suffix(".json"), meta)
