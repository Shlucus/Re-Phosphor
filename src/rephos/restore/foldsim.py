"""Training data for restoring the live fold: a whole screen -> what `rephos live` folds.

The live fold (rephos.live.folder) keeps, per (line, bin), the average envelope |I + jQ| of the
samples that landed there. That picture is what a restore model sees at run time, so this
simulator produces it directly, on the fold's bin grid, from a random whole desktop
(rephos.restore.desktop):

1. Leak: per-lane TMDS 8b/10b encode, projected onto a random pixel-clock harmonic, lanes summed
   with random complex gains and skew (rephos.restore.degrade.LaneModel), one complex value per
   pixel.
2. Receiver: band-limit along the line to the sample rate, then the fold's averaging: the mean
   envelope of signal plus noise is close to sqrt(|z|^2 + s^2) (Rician mean), a long
   horizontal halo, then the mean per fold bin (`make_frame`).
3. Noise, drawn fresh at training time per short average ("slice", `noisy_slices`): white
   noise, row stripes, sparkles and crawling frame-locked interference.

Target: how far each pixel's grey is from the screen's dominant grey (0 = background, 1 = the
strongest contrast). The leak does not say which of two greys is brighter (TMDS codes for 0x10
and 0xF0 can leak alike), so the target is content vs background, shown as dark ink on white:
the same for dark and light themes.

Everything is parameterised by pixels per bin, so the same model covers an RTL-SDR at 800x600
(4 px bins with sub-sample binning) and a HackRF at 1080p (~2 px bins).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from rephos.restore.degrade import LaneModel, _symbol_table_c64, tmds_encode
from rephos.restore.screens import ScreenLibrary

_FONT_DIRS = ("/usr/share/fonts", "/usr/local/share/fonts", str(Path.home() / ".fonts"),
              "C:/Windows/Fonts")


def _draws_latin(path: str) -> bool:
    """The font loads, renders, and has real Latin glyphs (fonts for other scripts draw the
    same placeholder box for every letter, and a few Windows fonts fail to render at all)."""
    try:
        f = _font(path, 16)
        a, b = f.getmask("A"), f.getmask("B")
        return a.size != (0, 0) and (a.size != b.size or bytes(a) != bytes(b))
    except (OSError, ValueError):
        return False


@lru_cache(maxsize=1)
def font_paths() -> tuple[str, ...]:
    """Latin TrueType/OpenType fonts on this host (sorted, so a seed picks the same ones)."""
    skip = ("emoji", "symbol", "unifont", "wqy", "ipa", "noto", "opensymbol", "webdings",
            "wingding", "marlett", "mtextra")
    out = []
    for d in _FONT_DIRS:
        p = Path(d)
        if not p.is_dir():
            continue
        for f in p.rglob("*"):
            if (f.suffix.lower() in (".ttf", ".otf") and not any(s in f.name.lower() for s in skip)
                    and _draws_latin(str(f))):
                out.append(str(f))
    if not out:
        raise RuntimeError("no TrueType fonts found; install e.g. fonts-dejavu or fonts-liberation")
    return tuple(sorted(out))


@lru_cache(maxsize=256)
def _font(path: str, size: int):
    from PIL import ImageFont
    return ImageFont.truetype(path, size)


@dataclass
class FoldSimSpec:
    """Ranges the simulator draws from; defaults span RTL-SDR to HackRF Pro at 480p-1080p."""

    px_per_sample: tuple[float, float] = (1.5, 24.0)
    max_ets: int = 4                          # fold bins per sample (equivalent-time sampling)
    harmonics: tuple[int, ...] = (3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14)
    # Rician floor s (relative to the rms leak): 0 = strong signal, 2 = deep in the noise
    floor: tuple[float, float] = (0.0, 1.5)
    # long horizontal halo (cable/receiver ringing): share of the envelope, width in pixels
    halo: tuple[float, float] = (0.0, 0.6)
    halo_px: tuple[float, float] = (20.0, 200.0)
    # residual noise after averaging, as content contrast over noise std (per bin)
    snr: tuple[float, float] = (1.5, 30.0)
    stripes: tuple[float, float] = (0.0, 0.8)   # row-stripe std relative to the bin noise
    interference: tuple[float, float] = (0.0, 0.35)  # stripe amplitude / content contrast
    sparkle: float = 0.01        # up to this share of bins per slice get an impulsive spike


def leak(rgb: np.ndarray, harmonic: int, lanes: LaneModel) -> np.ndarray:
    """(h, w, 3) uint8 -> (h, w) complex64 leak at the harmonic (TMDS, lanes weighted)."""
    words = tmds_encode(np.moveaxis(rgb, 2, 0))                     # (3, h, w)
    prev = np.roll(words, 1, axis=2) >> 9 & 1
    prev[:, :, 0] = 0                                               # control token ends in 0
    z = _symbol_table_c64(harmonic, True)[prev, words]              # (3, h, w)
    wgt = lanes.weights(harmonic)
    return np.tensordot(wgt[:3].astype(np.complex64), z, axes=1) + np.complex64(
        wgt[3] * _clock(harmonic))


@lru_cache(maxsize=32)
def _clock(harmonic: int) -> complex:
    from rephos.restore.degrade import clock_symbol
    return clock_symbol(harmonic)


def fold_view(z: np.ndarray, px_per_sample: float, ets: int, floor: float,
              phase: float = 0.0, halo: float = 0.0, halo_px: float = 50.0) -> np.ndarray:
    """What the live fold shows for a leak z, before residual noise, on the pixel grid.

    Band-limit to the sample rate, take the mean envelope over many frames, box over one fold
    bin and hold each bin across the pixels it covers (the view the live window stretches)."""
    h, w = z.shape
    # receiver band ~0.8 x sample rate: Gaussian along the line, sigma in pixels
    sig = 0.35 * px_per_sample
    zl = _gauss_rows(z, sig)
    rms = float(np.sqrt(np.mean(np.abs(zl) ** 2))) + 1e-12
    env = np.sqrt(np.abs(zl) ** 2 + (floor * rms) ** 2).astype(np.float32)
    if halo > 0:
        env = (1 - halo) * env + halo * _box_rows(env, halo_px)
    bin_px = px_per_sample / ets
    return _bin_hold(env, bin_px, phase % max(bin_px, 1.0))


def _gauss_rows(a: np.ndarray, sigma: float) -> np.ndarray:
    if sigma < 0.3:
        return a
    r = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k = (k / k.sum()).astype(np.float32)
    pad = np.pad(a, ((0, 0), (r, r)), mode="edge")
    out = np.zeros_like(a)
    for i, kv in enumerate(k):                       # short kernel: shifted adds, vectorised
        out += kv * pad[:, i:i + a.shape[1]]
    return out


def _box_rows(a: np.ndarray, width: float) -> np.ndarray:
    """Mean over a centred window `width` pixels wide along each row (edges clamped)."""
    r = max(1, int(width) // 2)
    c = np.cumsum(np.pad(a, ((0, 0), (r + 1, r)), mode="edge"), axis=1, dtype=np.float64)
    return ((c[:, 2 * r + 1:] - c[:, :-2 * r - 1]) / (2 * r + 1)).astype(np.float32)


def _bin_hold(env: np.ndarray, bin_px: float, phase: float = 0.0) -> np.ndarray:
    """Average env over bins bin_px wide (starting `phase` px in), then hold each bin's value."""
    h, w = env.shape
    if bin_px <= 1.0:
        return env
    idx = ((np.arange(w) + phase) // bin_px).astype(np.int64)
    nb = int(idx[-1]) + 1
    flat = (np.arange(h)[:, None] * nb + idx[None, :]).ravel()
    s = np.bincount(flat, env.ravel(), h * nb).reshape(h, nb)
    c = np.bincount(idx, minlength=nb)
    return (s / c)[:, idx].astype(np.float32)


@dataclass
class Frame:
    """One simulated screen as the fold sees it, before noise."""
    clean: np.ndarray       # (H, bins) mean envelope per fold bin
    target: np.ndarray      # (H, OUT_UP * bins) content map in [0, 1]
    bin_px: float           # screen pixels per fold bin
    # with glyphs: per-pixel loss weight (small text weighs more) on the target grid, and the
    # visible characters as (n, 5) [label, x0, y0, x1, y1] in target-grid coordinates
    weight: np.ndarray | None = None
    chars: np.ndarray | None = None
    # a real recording brings its own noise: (K, H, bins) short averages, `clean` is their mean
    slices: np.ndarray | None = None


OUT_UP = 4      # the network outputs this many columns per fold bin


def content(rgb: np.ndarray) -> np.ndarray:
    """(h, w) in [0, 1]: how far each pixel is from the screen's dominant grey."""
    grey = rgb.astype(np.float32).mean(axis=2)
    vals, counts = np.unique(grey.astype(np.uint8), return_counts=True)
    dev = np.abs(grey - float(vals[np.argmax(counts)]))
    return dev / max(float(dev.max()), 48.0)


def make_frame(rng: np.random.Generator, spec: FoldSimSpec | None = None,
               bins: tuple[int, int] = (128, 320), glyphs: bool = False,
               small_text: float = 32.0, screens: ScreenLibrary | None = None,
               screens_share: float = 0.6, simple: float = 0.35) -> Frame:
    """A whole random desktop -> its clean fold on the bin grid + the target.

    Screen width 480-1280 px, 4:3 or 16:9; bins per line drawn from `bins`, so a bin is
    1.5-10 px (RTL-SDR at 800x600 with 4 sub-sample bins: 4 px; HackRF 20 MS/s: ~2 px).
    With `screens`, that share of the frames shows a real screenshot instead of a drawn
    desktop; those have no character list, only the pixel target. `simple` is the share of
    the drawn ones that are plain patterns or big text."""
    from rephos.restore.desktop import random_desktop

    spec = spec or FoldSimSpec()
    w = int(rng.integers(480, 1281)) // 8 * 8
    h = int(w * (0.75 if rng.random() < 0.6 else 0.5625))
    nb = int(rng.integers(bins[0], min(bins[1], int(w / 1.5)) + 1))
    bin_px = w / nb
    ets = int(rng.integers(1, max(1, min(spec.max_ets, int(24 / bin_px))) + 1))
    pps = bin_px * ets
    if screens is not None and rng.random() < screens_share:
        rgb = screens.draw(rng, h, w)
        chars, stroke_size = np.zeros((0, 6), np.float32), np.zeros((h, w), np.float32)
    elif glyphs:
        rgb, chars, stroke_size = random_desktop(rng, h, w, glyphs=True, simple=simple)
    else:
        rgb = random_desktop(rng, h, w, simple=simple)
    target = content(rgb)
    k = int(rng.choice(spec.harmonics))
    z = leak(rgb, k, LaneModel.random(rng, harmonics=(k,)))
    sig = 0.35 * pps
    zl = _gauss_rows(z, sig)
    rms = float(np.sqrt(np.mean(np.abs(zl) ** 2))) + 1e-12
    env = np.sqrt(np.abs(zl) ** 2 + (rng.uniform(*spec.floor) * rms) ** 2).astype(np.float32)
    halo = rng.uniform(*spec.halo)
    if halo > 0:
        env = (1 - halo) * env + halo * _box_rows(env, rng.uniform(*spec.halo_px))
    idx = ((np.arange(w) + rng.uniform(0, bin_px)) // bin_px).astype(np.int64)
    idx = np.minimum(idx, nb - 1)
    flat = (np.arange(h)[:, None] * nb + idx[None, :]).ravel()
    clean = (np.bincount(flat, env.ravel(), h * nb).reshape(h, nb)
             / np.maximum(np.bincount(idx, minlength=nb), 1)).astype(np.float32)
    import cv2

    tgt = cv2.resize(target, (OUT_UP * nb, h), interpolation=cv2.INTER_AREA)
    if not glyphs:
        return Frame(clean, tgt.astype(np.float32), float(bin_px))
    # strokes of text smaller than `small_text` px weigh up to 4x: they are few pixels, and
    # a model trained on plain pixel loss learns that erasing them costs little
    wpx = np.where(stroke_size > 0, np.clip(small_text / np.maximum(stroke_size, 1.0), 1.0, 4.0),
                   1.0).astype(np.float32)
    wgt = cv2.resize(wpx, (OUT_UP * nb, h), interpolation=cv2.INTER_AREA)
    sx = OUT_UP * nb / w
    box = chars[:, :5].copy()
    box[:, [1, 3]] *= sx
    # only characters bright enough in the target to be read at all
    ok = np.array([tgt[max(int(y0), 0):int(np.ceil(y1)), max(int(x0), 0):int(np.ceil(x1))]
                   .max(initial=0.0) > 0.3 for _, x0, y0, x1, y1 in box], bool)
    return Frame(clean, tgt.astype(np.float32), float(bin_px), wgt.astype(np.float32),
                 box[ok].astype(np.float32))


def noisy_slices(rng: np.random.Generator, clean: np.ndarray, k: int,
                 spec: FoldSimSpec | None = None) -> np.ndarray:
    """(k, H, bins) short averages of one still screen, each with its own noise.

    The mean of the k slices has the residual noise of the whole average (SNR drawn from
    spec.snr); each slice is sqrt(k) noisier. On top, what averaging handles badly:
    sparkles (impulsive spikes, the white dots on real RTL folds) that differ per slice, and
    frame-locked interference stripes that crawl between slices."""
    spec = spec or FoldSimSpec()
    h, nb = clean.shape
    lo, hi = np.percentile(clean, [2, 98])
    contrast = max(float(hi - lo), 1e-6)
    snr = float(np.exp(rng.uniform(np.log(spec.snr[0]), np.log(spec.snr[1]))))
    sd = contrast / snr * np.sqrt(k)
    out = clean[None] + sd * rng.standard_normal((k, h, nb)).astype(np.float32)
    out += (sd * rng.uniform(*spec.stripes)) * rng.standard_normal((k, h, 1)).astype(np.float32)
    # frame-locked row ripple that also scales the content (it rides on the envelope): what
    # the notch filter leaves of the real stripes beads vertical strokes
    if rng.random() < 0.6:
        yy = np.arange(h, dtype=np.float32)[:, None]
        fy, m = 1.0 / rng.uniform(3.0, 12.0), rng.uniform(0.0, 0.3)
        ph0, crawl = rng.uniform(0, 2 * np.pi), rng.uniform(-0.5, 0.5)
        for j in range(k):
            out[j] = lo + (out[j] - lo) * (1.0 + m * np.sin(2 * np.pi * fy * yy + ph0 + crawl * j))
    rate = rng.uniform(0, spec.sparkle)
    if rate > 0:
        hit = rng.random((k, h, nb)) < rate
        out += hit * (contrast * rng.uniform(1.0, 5.0, (k, h, nb))).astype(np.float32)
    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(nb, dtype=np.float32)[None, :]
    for _ in range(int(rng.integers(0, 3))):
        amp = contrast * rng.uniform(*spec.interference)
        fy = 1.0 / rng.uniform(2.0, 12.0)
        fx = rng.choice([-1, 1]) / rng.uniform(40.0, 1200.0)
        ph0, crawl = rng.uniform(0, 2 * np.pi), rng.uniform(-np.pi, np.pi)
        for j in range(k):
            ph = 2 * np.pi * (fy * yy + fx * xx) + ph0 + crawl * j
            out[j] += amp * np.sin(ph)
    return out
