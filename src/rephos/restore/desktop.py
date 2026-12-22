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


READER_CHARS = string.digits + string.ascii_uppercase + string.ascii_lowercase


class _Draw:
    """ImageDraw that also keeps, per pixel, which text string drew it last (0 = none), so the
    characters still visible after later windows cover them can be listed with their boxes."""

    def __init__(self, im, track: bool) -> None:
        from PIL import Image, ImageDraw

        self.d = ImageDraw.Draw(im)
        self.track = track
        if track:
            self.owner = Image.new("I", im.size, 0)      # last string drawn here (0 = none)
            self.ever = Image.new("I", im.size, 0)       # string strokes, never covered
            self.o, self.e = ImageDraw.Draw(self.owner), ImageDraw.Draw(self.ever)
            self.o.fontmode = self.e.fontmode = "1"
            self.glyphs: list[tuple[float, ...]] = []    # label, x0, y0, x1, y1, size, string
            self.sizes = [0.0]                           # font size per string id

    @property
    def fontmode(self):
        return self.d.fontmode

    @fontmode.setter
    def fontmode(self, m) -> None:
        self.d.fontmode = m

    def rectangle(self, xy, fill=None, outline=None, width: int = 1) -> None:
        self.d.rectangle(xy, fill=fill, outline=outline, width=width)
        if self.track:
            self.o.rectangle(xy, fill=0 if fill is not None else None,
                             outline=0 if outline is not None else None, width=width)

    def text(self, xy, s: str, fill=None, font=None) -> None:
        self.d.text(xy, s, fill=fill, font=font)
        if not self.track:
            return
        sid = len(self.sizes)
        size = float(getattr(font, "size", 10))
        self.sizes.append(size)
        self.o.text(xy, s, fill=sid, font=font)
        self.e.text(xy, s, fill=sid, font=font)
        x, y0 = float(xy[0]), float(xy[1])
        for c in s:                    # advances without kerning: boxes are a little loose
            adv, bb = _metrics(font, c)
            if c in READER_CHARS and bb[2] > bb[0] and bb[3] > bb[1]:
                self.glyphs.append((READER_CHARS.index(c), x + bb[0], y0 + bb[1],
                                    x + bb[2], y0 + bb[3], size, sid))
            x += adv

    def visible_glyphs(self, min_visible: float = 0.7) -> tuple[np.ndarray, np.ndarray]:
        """(n, 6) [label, x0, y0, x1, y1, font size] of the characters still mostly visible,
        and the per-pixel font size of visible text strokes (0 elsewhere)."""
        own = np.asarray(self.owner, np.int32)
        ever = np.asarray(self.ever, np.int32)
        if not self.glyphs:
            return np.zeros((0, 6), np.float32), np.asarray(self.sizes, np.float32)[own]
        g = np.asarray(self.glyphs, np.float64)
        h, w = own.shape
        keep = np.zeros(len(g), bool)
        for i, (_, x0, y0, x1, y1, _, sid) in enumerate(g):
            xa, ya = max(int(x0), 0), max(int(y0), 0)
            xb, yb = min(int(np.ceil(x1)), w), min(int(np.ceil(y1)), h)
            if xb <= xa or yb <= ya:
                continue
            tot = np.count_nonzero(ever[ya:yb, xa:xb] == sid)
            keep[i] = tot > 0 and np.count_nonzero(own[ya:yb, xa:xb] == sid) >= min_visible * tot
        return g[keep, :6].astype(np.float32), np.asarray(self.sizes, np.float32)[own]


_METRICS: dict = {}


def _metrics(font, c: str):
    key = (getattr(font, "path", id(font)), getattr(font, "size", 0), c)
    m = _METRICS.get(key)
    if m is None:
        if len(_METRICS) > 200_000:
            _METRICS.clear()
        m = _METRICS[key] = (font.getlength(c), font.getbbox(c))
    return m


def random_desktop(rng: np.random.Generator, h: int, w: int, glyphs: bool = False,
                   simple: float = 0.35):
    """(h, w, 3) uint8 screen. With glyphs=True also the visible characters and the per-pixel
    font size of their strokes (see _Draw.visible_glyphs). `simple` is the share of plain
    screens: full-screen patterns (a third of them) and big text without any windows."""
    from PIL import Image

    bg, fg = _theme(rng)
    im = Image.new("RGB", (w, h), (bg, bg, bg))
    d = _Draw(im, glyphs)
    d.fontmode = "1" if rng.random() < 0.5 else "L"

    def done():
        return (np.asarray(im), *d.visible_glyphs()) if glyphs else np.asarray(im)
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
    if kind < 0.34 * simple:                                   # full-screen pattern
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
        return done()
    if kind < simple:                                   # text ladder / big text, no boxes
        y = int(rng.integers(0, 20))
        size = int(rng.integers(max(20, h // 8), max(21, h // 3)))
        while y < h:
            d.text((int(rng.integers(0, 20)), y), _text(rng, int(rng.integers(4, 12))),
                   fill=col(fg), font=font(size))
            y += int(size * 1.1)
            size = max(8, int(size * rng.uniform(0.6, 0.9)))
        return done()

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
    return done()
