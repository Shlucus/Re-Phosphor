"""Random whole-screen desktops for training: windows, title bars, buttons, lists, text in both
themes, plus full-screen test patterns (checkerboards, bars) and text ladders.

Whole screens, not patches: whether a region is "background" or "a big block" is only
decidable with the whole screen in view, so training renders the full frame and crops later.
Greys mostly; a fifth of the elements get a colour tint (the restore target is grey).
"""

from __future__ import annotations

import string

import numpy as np

from rephos.restore.foldsim import _font, font_paths

_CHARS = string.ascii_letters + string.digits + "     .,:;-_/()@#%&*+=?!'"
_WORDS = ("File", "Edit", "View", "Help", "Settings", "Open", "Save", "Cancel", "OK", "Search",
          "Inbox", "Sent", "Login", "Password", "Account", "Total", "Invoice", "Report",
          "Terminal", "Network", "Status", "Online", "Download", "Update", "Delete", "Share")


def _text(rng: np.random.Generator, n: int) -> str:
    if rng.random() < 0.5:
        return " ".join(rng.choice(_WORDS, max(1, n // 6)))
    return "".join(rng.choice(list(_CHARS), n))


def _far(rng: np.random.Generator, base: int, min_diff: int = 40) -> int:
    """A grey at least min_diff from base."""
    while True:
        g = int(rng.integers(0, 256))
        if abs(g - base) >= min_diff:
            return g


def _near(rng: np.random.Generator, base: int, spread: int = 25) -> int:
    return int(np.clip(base + rng.integers(-spread, spread + 1), 0, 255))


def _theme(rng: np.random.Generator) -> tuple[int, int]:
    """(background, text) for a dark, light or random theme."""
    r = rng.random()
    if r < 0.4:
        bg = int(rng.integers(0, 50))
        return bg, int(rng.integers(150, 256)) if rng.random() < 0.8 else _far(rng, bg)
    if r < 0.8:
        bg = int(rng.integers(200, 256))
        return bg, int(rng.integers(0, 110)) if rng.random() < 0.8 else _far(rng, bg)
    bg = int(rng.integers(0, 256))
    return bg, _far(rng, bg)


def random_desktop(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    """(h, w, 3) uint8 screen."""
    from PIL import Image, ImageDraw

    bg, fg = _theme(rng)
    im = Image.new("RGB", (w, h), (bg, bg, bg))
    d = ImageDraw.Draw(im)
    d.fontmode = "1" if rng.random() < 0.5 else "L"
    fonts = font_paths()

    def font(size: int):
        return _font(fonts[int(rng.integers(len(fonts)))], max(6, int(size)))

    def col(g: int) -> tuple[int, int, int]:
        if rng.random() < 0.8:
            return g, g, g
        c = np.clip(g + rng.integers(-70, 71, 3), 0, 255)
        return int(c[0]), int(c[1]), int(c[2])

    def text_block(x0, y0, x1, y1, ink, size):
        y = y0 + 2
        while y + size < y1:
            n = int(rng.integers(3, max(4, (x1 - x0) // max(4, size // 2))))
            d.text((x0 + 4, y), _text(rng, n), fill=col(ink), font=font(size))
            y += int(size * rng.uniform(1.2, 1.8))

    kind = rng.random()
    if kind < 0.12:                                   # full-screen pattern
        g = _far(rng, bg, 30)
        cell = int(np.exp(rng.uniform(np.log(12), np.log(max(13, w // 3)))))
        ch = int(cell * rng.uniform(0.6, 1.4))
        if rng.random() < 0.5:                        # checkerboard
            for y in range(0, h, ch):
                for x in range(0, w, cell):
                    if (x // cell + y // ch) % 2 == 0:
                        d.rectangle([x, y, x + cell - 1, y + ch - 1], fill=col(g))
        elif rng.random() < 0.5:                      # vertical bars
            for x in range(0, w, 2 * cell):
                d.rectangle([x, 0, x + cell - 1, h], fill=col(g))
        else:                                         # horizontal bands
            for y in range(0, h, 2 * ch):
                d.rectangle([0, y, w, y + ch - 1], fill=col(g))
        if rng.random() < 0.4:                        # with a label on top
            s = int(rng.integers(30, max(31, h // 4)))
            d.text((int(rng.integers(0, w // 2)), int(rng.integers(0, h - s))),
                   _text(rng, 6), fill=col(_far(rng, g, 30)), font=font(s))
        return np.asarray(im)
    if kind < 0.35:                                   # text ladder / big text, no boxes
        y = int(rng.integers(0, 20))
        size = int(rng.integers(max(20, h // 8), max(21, h // 3)))
        while y < h:
            d.text((int(rng.integers(0, 20)), y), _text(rng, int(rng.integers(4, 12))),
                   fill=col(fg), font=font(size))
            y += int(size * 1.1)
            size = max(8, int(size * rng.uniform(0.6, 0.9)))
        return np.asarray(im)

    # desktop: panel/taskbar, windows with title bars, text, buttons, lists
    if rng.random() < 0.7:
        tb = int(rng.integers(20, 45))
        tg = _near(rng, bg, 40)
        top = rng.random() < 0.3
        y0 = 0 if top else h - tb
        d.rectangle([0, y0, w, y0 + tb], fill=col(tg))
        for i in range(int(rng.integers(2, 8))):
            x = 8 + i * int(rng.integers(30, 60))
            d.rectangle([x, y0 + 4, x + tb - 8, y0 + tb - 4], fill=col(_far(rng, tg, 30)))
    for _ in range(int(rng.integers(1, 5))):
        ww, wh = int(rng.integers(w // 4, w)), int(rng.integers(h // 4, h))
        x0, y0 = int(rng.integers(-ww // 4, w - ww // 2)), int(rng.integers(-wh // 8, h - wh // 2))
        wbg, wfg = _theme(rng) if rng.random() < 0.4 else (_near(rng, bg), fg)
        d.rectangle([x0, y0, x0 + ww, y0 + wh], fill=col(wbg),
                    outline=col(_far(rng, wbg, 20)) if rng.random() < 0.5 else None)
        th = int(rng.integers(18, 40))
        tbg = _near(rng, wbg, 60)
        d.rectangle([x0, y0, x0 + ww, y0 + th], fill=col(tbg))
        d.text((x0 + 8, y0 + th // 6), _text(rng, 12), fill=col(_far(rng, tbg)),
               font=font(th * 0.6))
        cy = y0 + th + 4
        if rng.random() < 0.5:                        # sidebar
            sw = int(ww * rng.uniform(0.15, 0.3))
            sbg = _near(rng, wbg, 40)
            d.rectangle([x0, cy, x0 + sw, y0 + wh], fill=col(sbg))
            text_block(x0, cy, x0 + sw, y0 + wh, _far(rng, sbg), int(rng.integers(10, 20)))
            x0 += sw
        if rng.random() < 0.4:                        # list with alternating rows
            rh = int(rng.integers(16, 34))
            for i, y in enumerate(range(cy, y0 + wh - rh, rh)):
                if i % 2:
                    d.rectangle([x0, y, x0 + ww, y + rh], fill=col(_near(rng, wbg, 20)))
                d.text((x0 + 6, y + 2), _text(rng, 20), fill=col(wfg), font=font(rh * 0.6))
        else:
            text_block(x0, cy, x0 + ww, y0 + wh - 40, wfg, int(np.exp(rng.uniform(
                np.log(10), np.log(60)))))
        for _ in range(int(rng.integers(0, 4))):     # buttons
            bw, bh = int(rng.integers(50, 160)), int(rng.integers(20, 44))
            bx = int(rng.integers(x0, max(x0 + 1, x0 + ww - bw)))
            by = int(rng.integers(cy, max(cy + 1, y0 + wh - bh)))
            bc = _far(rng, wbg, 30)
            d.rectangle([bx, by, bx + bw, by + bh], fill=col(bc))
            d.text((bx + 8, by + bh // 5), _text(rng, 6), fill=col(_far(rng, bc)),
                   font=font(bh * 0.55))
    return np.asarray(im)
