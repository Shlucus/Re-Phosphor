"""Training pairs for restoring the live fold: screen patch -> what `rephos live` shows.

The live fold (rephos.live.folder) keeps, per (line, bin), the average envelope |I + jQ| of the
samples that landed there. That picture is what a restore model sees at run time, so this
simulator produces it directly, on the pixel grid, from a random screen patch:

1. Screen: random UI-like grey content (text in many fonts and sizes, boxes, rules, bars) on a
   random background; some elements get a colour tint.
2. Leak: per-lane TMDS 8b/10b encode, projected onto a random pixel-clock harmonic, lanes summed
   with random complex gains and skew (rephos.restore.degrade.LaneModel), one complex value per
   pixel.
3. Receiver: band-limit along the line to the sample rate, then the fold's averaging: the mean
   envelope of signal plus noise is close to sqrt(|z|^2 + s^2) (Rician mean), boxed over one
   fold bin.
4. Residual noise after averaging, frame-locked row stripes and a little line-to-line jitter
   are added at training time (`add_noise`), so one clean pair yields many noisy inputs.

Target: how far each pixel's grey is from the patch background (0 = background, 1 = the
strongest contrast in the patch). The leak does not say which of two greys is brighter (TMDS
codes for 0x10 and 0xF0 can leak alike), so the target is content vs background, shown as dark
ink on white, which is what a reader or OCR needs.

Everything is parameterised by pixels per sample and bins per sample, so the same model covers
an RTL-SDR at 800x600 (16 px/sample) and a HackRF at 1080p (3.7 px/sample).
"""

from __future__ import annotations

import string
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from rephos.restore.degrade import LaneModel, _symbol_table_c64, tmds_encode

_FONT_DIRS = ("/usr/share/fonts", "/usr/local/share/fonts", str(Path.home() / ".fonts"),
              "C:/Windows/Fonts")
_CHARS = string.ascii_letters + string.digits + "     .,:;-_/()[]@#%&*+=?!'\""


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
            if f.suffix.lower() in (".ttf", ".otf") and not any(s in f.name.lower() for s in skip):
                out.append(str(f))
    if not out:
        raise RuntimeError("no TrueType fonts found; install e.g. fonts-dejavu or fonts-liberation")
    return tuple(sorted(out))


@lru_cache(maxsize=256)
def _font(path: str, size: int):
    from PIL import ImageFont
    return ImageFont.truetype(path, size)


def _grey_pair(rng: np.random.Generator, min_diff: int = 24) -> tuple[int, int]:
    """(background, foreground) greys, weighted toward real desktops (dark or light themes)."""
    bg = int(np.clip(rng.choice([rng.normal(20, 14), rng.normal(240, 14), rng.uniform(0, 255)],
                                p=[0.45, 0.35, 0.2]), 0, 255))
    while True:
        fg = int(rng.integers(0, 256))
        if abs(fg - bg) >= min_diff:
            return bg, fg


def random_screen(rng: np.random.Generator, h: int, w: int) -> tuple[np.ndarray, int]:
    """(h, w, 3) uint8 UI-like patch and its background grey."""
    from PIL import Image, ImageDraw

    bg, fg = _grey_pair(rng)
    im = Image.new("RGB", (w, h), (bg, bg, bg))
    d = ImageDraw.Draw(im)
    fonts = font_paths()

    def colour(base: int) -> tuple[int, int, int]:
        if rng.random() < 0.8:
            return (base, base, base)
        tint = rng.integers(-60, 61, 3)
        c = np.clip(base + tint, 0, 255)
        return int(c[0]), int(c[1]), int(c[2])

    for _ in range(int(rng.integers(1, 7))):
        kind = rng.choice(["text", "text", "text", "box", "rule", "bars"])
        g = fg if rng.random() < 0.7 else int(rng.integers(0, 256))
        if abs(g - bg) < 16:
            g = fg
        if kind == "text":
            size = int(np.exp(rng.uniform(np.log(9), np.log(min(260, 2.2 * h)))))
            d.fontmode = "1" if rng.random() < 0.5 else "L"
            f = _font(fonts[int(rng.integers(len(fonts)))], size)
            n = int(rng.integers(3, max(4, 3 * w // size + 2)))
            t = "".join(rng.choice(list(_CHARS), n))
            x = int(rng.integers(-size, w - size // 2))
            y = int(rng.integers(-size // 2, h - size // 3))
            d.text((x, y), t, fill=colour(g), font=f)
        elif kind == "box":
            x0, y0 = int(rng.integers(-w // 4, w)), int(rng.integers(-h // 4, h))
            x1, y1 = x0 + int(rng.integers(8, w)), y0 + int(rng.integers(6, h))
            if rng.random() < 0.5:
                d.rectangle([x0, y0, x1, y1], fill=colour(g))
            else:
                d.rectangle([x0, y0, x1, y1], outline=colour(g), width=int(rng.integers(1, 4)))
        elif kind == "rule":
            if rng.random() < 0.5:
                y = int(rng.integers(0, h))
                d.line([0, y, w, y], fill=colour(g), width=int(rng.integers(1, 5)))
            else:
                x = int(rng.integers(0, w))
                d.line([x, 0, x, h], fill=colour(g), width=int(rng.integers(1, 9)))
        else:
            period = int(rng.integers(4, 96))
            x0 = int(rng.integers(0, w))
            for x in range(x0, w, period):
                d.rectangle([x, 0, x + period // 2 - 1, h], fill=colour(g))
    return np.asarray(im), bg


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
    snr: tuple[float, float] = (1.0, 30.0)
    stripes: tuple[float, float] = (0.0, 0.8)   # row-stripe std relative to the bin noise
    interference: tuple[float, float] = (0.0, 0.35)  # stripe amplitude / content contrast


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


def make_pair(rng: np.random.Generator, h: int, w: int, spec: FoldSimSpec | None = None
              ) -> tuple[np.ndarray, np.ndarray, float]:
    """(clean fold view float32, target float32 in [0, 1], fold bin width in px) for one
    patch. Noise comes later (add_noise), so a pair can be reused with fresh noise."""
    spec = spec or FoldSimSpec()
    rgb, bg = random_screen(rng, h, w)
    grey = rgb.astype(np.float32).mean(axis=2)
    dev = np.abs(grey - bg)
    target = dev / max(float(dev.max()), 48.0)
    lo, hi = np.log(spec.px_per_sample[0]), np.log(spec.px_per_sample[1])
    pps = float(np.exp(rng.uniform(lo, hi)))
    ets = int(rng.integers(1, max(1, min(spec.max_ets, int(pps))) + 1))
    k = int(rng.choice(spec.harmonics))
    lanes = LaneModel.random(rng, harmonics=(k,))
    z = leak(rgb, k, lanes)
    view = fold_view(z, pps, ets, float(rng.uniform(*spec.floor)), float(rng.uniform(0, pps)),
                     float(rng.uniform(*spec.halo)), float(rng.uniform(*spec.halo_px)))
    return view, target.astype(np.float32), pps / ets


def add_noise(rng: np.random.Generator, view: np.ndarray, bin_px: float,
              spec: FoldSimSpec | None = None) -> np.ndarray:
    """Residual fold noise: white per bin (held across the bin's pixels like the real view),
    per-row stripes, and frame-locked interference: an interferer that is not a multiple of
    the line rate folds into fine slanted stripes (on the real RTL captures: 5 lines apart with
    their 2nd harmonic, ~0.2 of the text contrast). Broad bands that span the frame are taken
    out before the network (foldnet.deinterfere), so they are not simulated."""
    spec = spec or FoldSimSpec()
    h, w = view.shape
    lo, hi = np.percentile(view, [2, 98])
    contrast = max(float(hi - lo), 1e-6)
    snr = float(np.exp(rng.uniform(np.log(spec.snr[0]), np.log(spec.snr[1]))))
    sd = contrast / snr
    idx = ((np.arange(w) + rng.uniform(0, max(bin_px, 1.0))) // max(bin_px, 1.0)).astype(np.int64)
    nb = int(idx[-1]) + 1
    out = view + sd * rng.standard_normal((h, nb)).astype(np.float32)[:, idx]
    out += (sd * rng.uniform(*spec.stripes)) * rng.standard_normal((h, 1)).astype(np.float32)
    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    for _ in range(int(rng.integers(0, 3))):
        amp = contrast * rng.uniform(*spec.interference)
        fy = 1.0 / rng.uniform(2.0, 12.0)
        fx = rng.choice([-1, 1]) / rng.uniform(150.0, 5000.0)
        ph = 2 * np.pi * (fy * yy + fx * xx) + rng.uniform(0, 2 * np.pi)
        out += amp * (np.sin(ph) + rng.uniform(0, 0.5) * np.sin(2 * ph + rng.uniform(0, 6.3)))
    return out.astype(np.float32)


def normalise(view: np.ndarray) -> np.ndarray:
    """Robust per-image scaling shared by training and inference: median 0, 1-99 % span 1."""
    lo, med, hi = np.percentile(view[:: max(1, view.shape[0] // 128)], [1, 50, 99])
    span = max(float(hi - lo), 0.02 * abs(float(med)), 1e-6)   # a flat view stays near 0
    return np.clip((view - med) / span, -8.0, 8.0).astype(np.float32)
