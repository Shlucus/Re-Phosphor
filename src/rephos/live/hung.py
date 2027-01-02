"""Says "Hung" on a window that no longer answers.

A window that is stuck can't draw its own text any more. So a thread of its own watches the sign of life
it gives, and when that stays away draws straight on its pixels, past the toolkit: through GDI on Windows
and a second connection to the screen on X11. Neither brings the window to the front or takes the
keyboard, and where another window covers it nothing is drawn. Elsewhere (macOS) it can't be shown.

It can't help while something keeps all of Python from running."""

from __future__ import annotations

import ctypes
import sys
import threading
import time
from collections.abc import Callable

HUNG_S = 2.0                    # without a sign of life
LOOK_S = 0.5
RED, WHITE = 0xD92D2D, 0xFFFFFF

Draw = Callable[[int, int, list[tuple[int, int, int]]], None]


def letters(text: str, height: int) -> list[tuple[int, int, int]]:
    """The text as rows of pixels: (x, y, how many)."""
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.load_default()
    left, top, right, bottom = font.getbbox(text)
    im = Image.new("L", (int(right - left) + 1, int(bottom - top) + 1))
    ImageDraw.Draw(im).text((-left, -top), text, fill=255, font=font)
    rows, down = [], max(0, (height - im.height) // 2)
    data = im.tobytes()
    for y in range(im.height):
        x = 0
        line = data[y * im.width:(y + 1) * im.width]
        while x < im.width:
            n = 0
            while x + n < im.width and line[x + n] > 110:
                n += 1
            if n:
                rows.append((x, y + down, n))
            x += n + 1
    return rows


def _gdi(window: int) -> tuple[Draw, Callable[[], None]]:
    user, gdi, handle = ctypes.windll.user32, ctypes.windll.gdi32, ctypes.c_void_p
    user.GetDC.argtypes, user.GetDC.restype = [handle], handle
    user.ReleaseDC.argtypes = [handle, handle]
    gdi.CreateSolidBrush.argtypes, gdi.CreateSolidBrush.restype = [ctypes.c_uint32], handle
    user.FillRect.argtypes = [handle, handle, handle]
    gdi.DeleteObject.argtypes = [handle]
    # Windows counts colours the other way round
    red, white = (gdi.CreateSolidBrush((c & 255) << 16 | c & 0xFF00 | c >> 16) for c in (RED, WHITE))

    def draw(w: int, h: int, rows: list[tuple[int, int, int]]) -> None:
        dc = user.GetDC(window)
        if not dc:
            return
        for brush, parts in ((red, [(0, 0, w, h)]), (white, [(x, y, n, 1) for x, y, n in rows])):
            for x, y, wide, high in parts:
                user.FillRect(dc, (ctypes.c_long * 4)(x, y, x + wide, y + high), brush)
        user.ReleaseDC(window, dc)

    return draw, lambda: [gdi.DeleteObject(b) for b in (red, white)]


class _Rectangle(ctypes.Structure):
    _fields_ = [("x", ctypes.c_short), ("y", ctypes.c_short), ("w", ctypes.c_ushort),
                ("h", ctypes.c_ushort)]


def _x11(window: int) -> tuple[Draw, Callable[[], None]]:
    x = ctypes.CDLL("libX11.so.6")
    handle, number = ctypes.c_void_p, ctypes.c_ulong
    x.XOpenDisplay.argtypes, x.XOpenDisplay.restype = [ctypes.c_char_p], handle
    x.XCreateGC.argtypes, x.XCreateGC.restype = [handle, number, number, handle], handle
    x.XSetForeground.argtypes = [handle, handle, number]
    x.XFillRectangles.argtypes = [handle, number, handle, handle, ctypes.c_int]
    x.XFlush.argtypes = x.XCloseDisplay.argtypes = [handle]
    screen = x.XOpenDisplay(None)               # a connection of its own: Tk's is stuck
    if not screen:
        raise OSError("no screen")
    gc = x.XCreateGC(screen, window, 0, None)

    def draw(w: int, h: int, rows: list[tuple[int, int, int]]) -> None:
        for colour, parts in ((RED, [(0, 0, w, h)]), (WHITE, [(a, b, n, 1) for a, b, n in rows])):
            x.XSetForeground(screen, gc, colour)
            x.XFillRectangles(screen, window, gc, (_Rectangle * len(parts))(*parts), len(parts))
        x.XFlush(screen)

    return draw, lambda: x.XCloseDisplay(screen)


class Watcher:
    """beat() as the sign of life. While that stays away, the window says "Hung" and for how long."""

    def __init__(self, window: int, width: int, height: int, hung_s: float = HUNG_S) -> None:
        self.window, self.size, self.hung_s = window, (width, height), hung_s
        self.painted = False                    # over what the window had there: it has to draw again
        self.last = time.monotonic()
        self._over = threading.Event()
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()

    def beat(self) -> None:
        self.last = time.monotonic()

    def _work(self) -> None:
        draw = close = None
        while not self._over.wait(LOOK_S):
            still = time.monotonic() - self.last
            if still < self.hung_s:
                continue
            try:
                if draw is None:
                    draw, close = (_gdi if sys.platform == "win32" else _x11)(self.window)
                self.painted = True
                draw(*self.size, [(x + 4, y, n) for x, y, n in letters(f"Hung {still:.0f} s",
                                                                       self.size[1])])
            except (OSError, AttributeError):
                return                          # no way to draw there
        if close is not None:
            close()

    def stop(self) -> None:
        """Before the window goes: drawing on one that is gone would end the program."""
        self._over.set()
        self._thread.join()
