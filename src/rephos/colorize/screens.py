"""Test screens for real colour-map captures: a calibration card and themed app-like screens.

Every screen is drawn without anti-aliasing, so each pixel is exactly one of the theme's colours
and the screen itself is the per-pixel ground truth. Layouts scale with the resolution.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Theme:
    name: str
    bg: tuple[int, int, int]
    panel: tuple[int, int, int]  # sidebar / cards
    bar: tuple[int, int, int]  # title bar
    text: tuple[int, int, int]
    accents: tuple[tuple[int, int, int], ...]  # buttons, badges, status bar, selection

    @property
    def colours(self) -> np.ndarray:
        c = [self.bg, self.panel, self.bar, self.text, *self.accents]
        return np.unique(np.array(c, np.uint8), axis=0)


# Generic themes in the style of common desktop and web apps (dark and light, neutral-heavy, a
# few saturated accents). Neutral entries use R = G = B on purpose: tinted greys are colours to
# TMDS and are covered by the patch tests instead.
THEMES: tuple[Theme, ...] = (
    Theme("dark-editor", (30, 30, 30), (37, 37, 37), (51, 51, 51), (204, 204, 204),
          ((0, 122, 204), (14, 99, 156), (78, 201, 176), (206, 145, 120))),
    Theme("light-docs", (255, 255, 255), (246, 246, 246), (36, 36, 36), (31, 31, 31),
          ((45, 164, 78), (9, 105, 218), (207, 34, 46))),
    Theme("dark-chat", (54, 54, 54), (47, 47, 47), (32, 32, 32), (220, 220, 220),
          ((88, 101, 242), (59, 165, 93), (237, 66, 69), (250, 166, 26))),
    Theme("dark-music", (18, 18, 18), (0, 0, 0), (40, 40, 40), (179, 179, 179),
          ((30, 215, 96), (232, 17, 91))),
    Theme("light-video", (255, 255, 255), (242, 242, 242), (255, 255, 255), (15, 15, 15),
          ((255, 0, 0), (6, 95, 212))),
    Theme("light-workspace", (255, 255, 255), (248, 248, 248), (74, 21, 75), (29, 29, 29),
          ((236, 178, 46), (46, 182, 125), (54, 197, 240), (224, 30, 90))),
    Theme("light-sheet", (255, 255, 255), (230, 230, 230), (33, 115, 70), (0, 0, 0),
          ((16, 124, 65), (255, 192, 0), (68, 114, 196))),
    Theme("light-mail", (250, 250, 250), (237, 237, 237), (0, 120, 212), (36, 36, 36),
          ((0, 90, 158), (196, 49, 75), (255, 185, 0))),
    Theme("dark-terminal", (12, 12, 12), (28, 28, 28), (48, 48, 48), (204, 204, 204),
          ((19, 161, 14), (197, 15, 31), (193, 156, 0), (58, 150, 221))),
    Theme("light-settings", (243, 243, 243), (251, 251, 251), (230, 230, 230), (26, 26, 26),
          ((0, 95, 184), (16, 137, 62), (196, 43, 28))),
    Theme("dark-dashboard", (22, 22, 22), (33, 33, 33), (13, 13, 13), (201, 201, 201),
          ((255, 153, 0), (0, 166, 153), (115, 87, 255), (255, 85, 85))),
    Theme("light-notes", (255, 255, 255), (245, 245, 245), (64, 64, 64), (17, 17, 17),
          ((255, 242, 171), (255, 140, 0), (0, 153, 188))),
)


def ui_screen(theme: Theme, w: int, h: int, seed: int = 0) -> np.ndarray:
    """An app-like (h, w, 3) uint8 screen in one theme: title bar, sidebar with a selected item,
    cards, buttons, a status bar and lines of neutral text, all solid fills."""
    from PIL import Image, ImageDraw, ImageFont

    rng = np.random.default_rng(seed)
    s = h / 600
    im = Image.new("RGB", (w, h), theme.bg)
    d = ImageDraw.Draw(im)
    d.fontmode = "1"  # no anti-aliasing: every pixel stays a theme colour
    acc = list(theme.accents)
    rng.shuffle(acc)
    bar, status = int(36 * s), int(24 * s)
    side = int(w * rng.uniform(0.18, 0.26))
    d.rectangle([0, 0, w, bar], fill=theme.bar)
    d.rectangle([0, h - status, w, h], fill=acc[0])
    d.rectangle([0, bar, side, h - status], fill=theme.panel)
    item = int(30 * s)
    sel = bar + int(rng.integers(1, 6)) * item
    d.rectangle([0, sel, side, sel + item - int(4 * s)], fill=acc[1 % len(acc)])
    font = ImageFont.load_default(size=max(9, int(15 * s)))
    for y in range(bar + int(10 * s), h - status - item, item):  # sidebar labels
        if not sel <= y < sel + item:
            d.text((int(12 * s), y + int(6 * s)), "item", fill=theme.text, font=font)
    x0, y = side + int(20 * s), bar + int(18 * s)
    cw = (w - x0 - int(20 * s) - int(16 * s)) // 2
    ch = int(rng.integers(110, 150) * s)
    for row in range(2):  # 2x2 cards, each with a heading line and a button
        for col in range(2):
            cx, cy = x0 + col * (cw + int(16 * s)), y + row * (ch + int(16 * s))
            d.rectangle([cx, cy, cx + cw, cy + ch], fill=theme.panel)
            d.text((cx + int(12 * s), cy + int(10 * s)), "Card title", fill=theme.text, font=font)
            for ln in range(2):
                d.rectangle([cx + int(12 * s), cy + int((36 + 14 * ln) * s),
                             cx + int(cw * rng.uniform(0.5, 0.9)), cy + int((40 + 14 * ln) * s)],
                            fill=theme.text)
            bw, bh = int(rng.integers(90, 140) * s), int(30 * s)
            d.rectangle([cx + int(12 * s), cy + ch - bh - int(12 * s), cx + int(12 * s) + bw,
                         cy + ch - int(12 * s)], fill=acc[(2 + 2 * row + col) % len(acc)])
    ty = y + 2 * (ch + int(16 * s)) + int(4 * s)
    while ty + int(14 * s) < h - status - int(8 * s):  # body text as bars (neutral)
        d.rectangle([x0, ty, x0 + int((w - x0 - 20 * s) * rng.uniform(0.4, 0.95)),
                     ty + max(1, int(5 * s))], fill=theme.text)
        ty += int(14 * s)
    return np.asarray(im, np.uint8)


def calibration_patches(seed: int = 0, n: int = 72) -> np.ndarray:
    """Colours for a power-calibration card: the 8 references, a grey ramp and random colours."""
    rng = np.random.default_rng(seed)
    refs = np.array([(0, 0, 0), (255, 255, 255), (85, 85, 85), (170, 170, 170), (255, 0, 0),
                     (0, 255, 0), (0, 0, 255), (128, 128, 128)])
    greys = np.repeat(np.linspace(0, 255, 16).round()[:, None], 3, 1)
    return np.concatenate([refs, greys, rng.integers(0, 256, (n - len(greys), 3))]).astype(np.uint8)


def patch_card(colours: np.ndarray, w: int, h: int, cols: int = 8, rows: int = 10) -> np.ndarray:
    """Grid card (the first `cols` colours on row 0, the rest row-major); every patch is a
    w/cols x h/rows solid block, the layout the patch extractor expects."""
    img = np.zeros((h, w, 3), np.uint8)
    pw, ph = w // cols, h // rows
    for i, c in enumerate(colours[: cols * rows]):
        r, k = divmod(i, cols)
        img[r * ph:(r + 1) * ph, k * pw:(k + 1) * pw] = c
    return img
