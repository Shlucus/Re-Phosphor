"""TMDS forward model for colour: what a uniform screen region looks like at each harmonic.

A uniform region of colour c, seen at harmonic k, averages to one complex number

    y_k(c) = sum_lane w_k[lane] * B_k(c)[lane]

where B_k(c) is the per-lane mean of the TMDS symbol projection (computed exactly by encoding a
run of c, which includes the DC-balance cycling: one colour can produce several symbol patterns)
and w_k are four unknown complex lane weights (R, G, B pairs + clock). Neutral colours trace a
curve (the neutral locus) in C^K. A test-card capture fixes w_k by linear least squares, so the
model then predicts every colour, the locus included, for that monitor and cable.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from rephos.colorize.palette import PALETTE
from rephos.restore.degrade import clock_symbol, lane_baseband, tmds_encode


def lane_basis(rgb: np.ndarray, harmonics: tuple[int, ...], width: int = 64, settle: int = 8,
               differential: bool = True) -> np.ndarray:
    """(N,3) colours -> (N, K, 4) complex per-lane region means (lane order R, G, B, clock).

    Each colour is encoded as a run of `width` pixels from a line start (disparity 0); the
    first `settle` pixels are skipped so the mean is over the steady symbol cycle. The basis
    does not depend on the cable, so it is cached per colour set (greys, candidate grids).
    """
    rgb = np.ascontiguousarray(rgb, np.uint8).reshape(-1, 3)
    return _lane_basis(rgb.tobytes(), tuple(harmonics), width, settle, differential).copy()


@lru_cache(maxsize=32)
def _lane_basis(key: bytes, harmonics: tuple[int, ...], width: int, settle: int,
                differential: bool) -> np.ndarray:
    rgb = np.frombuffer(key, np.uint8).reshape(-1, 3)
    n = len(rgb)
    words = tmds_encode(np.broadcast_to(rgb.T[:, :, None], (3, n, width)))
    out = np.empty((n, len(harmonics), 4), np.complex128)
    for i, k in enumerate(harmonics):
        z = lane_baseband(words, k, differential).reshape(3, n, width)
        out[:, i, :3] = z[:, :, settle:].mean(-1).T
        out[:, i, 3] = clock_symbol(k, differential)
    return out


GREYS = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)


@dataclass
class Calibration:
    """Per-harmonic complex lane weights fitted from a test card (up to one complex scale per
    harmonic, which each new capture re-estimates)."""

    harmonics: tuple[int, ...]
    weights: np.ndarray  # (K, 4) complex
    residual: float = 0.0  # relative rms fit error on the test card

    @classmethod
    def fit(cls, y: np.ndarray, rgb: np.ndarray, harmonics: tuple[int, ...]) -> Calibration:
        """y: (P, K) complex patch means of a test card; rgb: (P, 3) patch colours."""
        B = lane_basis(rgb, harmonics)
        w = np.empty((len(harmonics), 4), np.complex128)
        err = 0.0
        for i in range(len(harmonics)):
            w[i] = np.linalg.lstsq(B[:, i], y[:, i], rcond=None)[0]
            r = B[:, i] @ w[i] - y[:, i]
            err += float(np.sum(np.abs(r) ** 2) / np.sum(np.abs(y[:, i]) ** 2))
        return cls(tuple(harmonics), w, float(np.sqrt(err / len(harmonics))))

    @classmethod
    def from_lanes(cls, lanes, harmonics: tuple[int, ...]) -> Calibration:
        """Ideal calibration from a known lane model (simulation ground truth)."""
        return cls(tuple(harmonics), np.stack([lanes.weights(k) for k in harmonics]))

    def predict(self, rgb: np.ndarray) -> np.ndarray:
        """(N,3) colours -> (N, K) complex region values."""
        return np.einsum("nkl,kl->nk", lane_basis(rgb, self.harmonics), self.weights)

    def locus(self) -> np.ndarray:
        """(256, K) complex: the neutral (grey) locus."""
        return self.predict(GREYS)


# ------------------------------------------------------------------ screens for simulation
def calibration_card(w: int, h: int, seed: int = 0, cols: int = 10, rows: int = 8
              ) -> tuple[np.ndarray, list[tuple[int, int, int, int]], np.ndarray]:
    """Calibration test card: grey ramp, the palette and random colours on black.

    Returns (rgb image, patch boxes (y0, y1, x0, x1), patch colours (P, 3)).
    """
    rng = np.random.default_rng(seed)
    n = cols * rows
    greys = np.repeat(np.linspace(0, 255, 16).round()[:, None], 3, 1)
    colours = np.concatenate([greys, np.array(list(PALETTE.values())),
                              rng.integers(0, 256, (max(0, n - 23), 3))])[:n].astype(np.uint8)
    img = np.zeros((h, w, 3), np.uint8)
    cw, ch = w // cols, h // rows
    gx, gy = max(2, cw // 8), max(2, ch // 8)
    boxes = []
    for i, c in enumerate(colours):
        y0, x0 = (i // cols) * ch + gy, (i % cols) * cw + gx
        y1, x1 = y0 + ch - 2 * gy, x0 + cw - 2 * gx
        img[y0:y1, x0:x1] = c
        boxes.append((y0, y1, x0, x1))
    return img, boxes, colours


_WORDS = ("file edit view search window help settings account password server network folder "
          "report invoice meeting project open save close build test commit branch merge deploy "
          "status signal raster stack restore capture harmonic pixel clock frame line").split()
TEXT_TIERS = {"large": 30, "medium": 20, "body": 13}  # px at 640 wide (scaled with width)


def ui_screen(w: int, h: int, seed: int = 0, dark: bool | None = None,
              with_text: bool = False):
    """A desktop-app-like RGB screen: themed background, accent title bar, tinted sidebar,
    coloured buttons/banners (palette and random accents), and neutral text lines in three
    sizes. with_text=True also returns the text lines: [{"box": (x0, y0, x1, y1), "text",
    "tier"}] for OCR scoring."""
    import colorsys

    from PIL import Image, ImageDraw, ImageFont

    rng = np.random.default_rng(seed)
    dark = bool(rng.random() < 0.5) if dark is None else dark
    bg = (30, 30, 30) if dark else (245, 245, 245)
    panel = (45, 45, 48) if dark else (225, 225, 228)  # tinted grey, as many themes use
    fg = (220, 220, 220) if dark else (20, 20, 20)
    s = w / 640

    def accent() -> tuple[int, int, int]:
        if rng.random() < 0.4:
            return tuple(int(v) for v in list(PALETTE.values())[rng.integers(3, 7)])
        rgb = colorsys.hsv_to_rgb(rng.random(), rng.uniform(0.5, 1.0), rng.uniform(0.5, 1.0))
        return tuple(int(v * 255) for v in rgb)

    im = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(im)
    bar = int(36 * s)
    d.rectangle([0, 0, w, bar], fill=accent())
    side = int(w * rng.uniform(0.18, 0.26))
    d.rectangle([0, bar, side, h], fill=panel)
    sel = bar + int(rng.integers(1, 6)) * int(28 * s)
    d.rectangle([0, sel, side, sel + int(26 * s)], fill=accent())  # selected item
    lines = []
    y = bar + int(14 * s)
    x = side + int(16 * s)
    while True:
        tier = str(rng.choice(list(TEXT_TIERS), p=[0.15, 0.25, 0.6]))
        size = max(9, int(TEXT_TIERS[tier] * s))
        if y + size * 1.5 > h - int(90 * s):
            break
        font = ImageFont.load_default(size=size)
        words: list[str] = []
        while True:
            cand = " ".join(words + [str(rng.choice(_WORDS))])
            if d.textlength(cand, font=font) > (w - x) * 0.92:
                break
            words = cand.split()
        text = " ".join(words)
        d.text((x, y), text, fill=fg, font=font)
        x0, y0, x1, y1 = d.textbbox((x, y), text, font=font)
        lines.append({"box": (x0, y0, x1, y1), "text": text, "tier": tier})
        y += int(size * 1.6)
    text_rows = (bar, y)
    for _ in range(int(rng.integers(3, 7))):  # buttons (may cover text: those lines are dropped)
        bw, bh = int(rng.integers(90, 160) * s), int(rng.integers(30, 44) * s)
        x0 = int(rng.integers(side + 10, max(side + 11, w - bw - 10)))
        y0 = int(rng.integers(bar + 10, max(bar + 11, h - bh - 10)))
        d.rectangle([x0, y0, x0 + bw, y0 + bh], fill=accent())
        lines = [ln for ln in lines if not _overlap(ln["box"], (x0, y0, x0 + bw, y0 + bh))]
    if rng.random() < 0.7:  # banner below the text
        y0 = max(text_rows[1], int(h - rng.integers(60, 100) * s))
        d.rectangle([side, y0, w, min(h, y0 + int(40 * s))], fill=accent())
    img = np.asarray(im, np.uint8)
    return (img, lines) if with_text else img


def _overlap(a: tuple, b: tuple) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])
