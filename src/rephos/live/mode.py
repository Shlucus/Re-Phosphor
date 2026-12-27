"""Common video timings, so `rephos live --mode 1920x1080@60` needs no totals.

Everything downstream works from (width, height, h_total, v_total, refresh): the line rate
is refresh * v_total (then measured and tracked from the signal), the raster is v_total rows
of fs / line_rate bins, and the crop keeps width/h_total by height/v_total of it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

CLEAR = 0.8             # detail x seconds of averaging at which big text reads well


@dataclass(frozen=True)
class Timing:
    width: int
    height: int
    h_total: int
    v_total: int
    refresh_hz: float

    @property
    def line_rate(self) -> float:
        return self.refresh_hz * self.v_total

    @property
    def pixel_clock_hz(self) -> float:
        return self.line_rate * self.h_total


# VESA DMT / CEA-861 timings (name -> width, height, h_total, v_total, refresh)
COMMON_MODES: dict[str, Timing] = {
    "640x480@60": Timing(640, 480, 800, 525, 59.94),
    "640x480@75": Timing(640, 480, 840, 500, 75.0),
    "720x480@60": Timing(720, 480, 858, 525, 59.94),
    "720x576@50": Timing(720, 576, 864, 625, 50.0),
    "800x600@56": Timing(800, 600, 1024, 625, 56.25),
    "800x600@60": Timing(800, 600, 1056, 628, 60.317),
    "800x600@72": Timing(800, 600, 1040, 666, 72.188),
    "800x600@75": Timing(800, 600, 1056, 625, 75.0),
    "1024x768@60": Timing(1024, 768, 1344, 806, 60.004),
    "1024x768@70": Timing(1024, 768, 1328, 806, 70.069),
    "1024x768@75": Timing(1024, 768, 1312, 800, 75.029),
    "1280x720@50": Timing(1280, 720, 1980, 750, 50.0),
    "1280x720@60": Timing(1280, 720, 1650, 750, 60.0),
    "1280x800@60": Timing(1280, 800, 1680, 831, 59.81),
    "1280x960@60": Timing(1280, 960, 1800, 1000, 60.0),
    "1280x1024@60": Timing(1280, 1024, 1688, 1066, 60.02),
    "1280x1024@75": Timing(1280, 1024, 1688, 1066, 75.025),
    "1366x768@60": Timing(1366, 768, 1792, 798, 59.79),
    "1440x900@60": Timing(1440, 900, 1904, 934, 59.887),
    "1600x900@60": Timing(1600, 900, 1800, 1000, 60.0),
    "1600x1200@60": Timing(1600, 1200, 2160, 1250, 60.0),
    "1680x1050@60": Timing(1680, 1050, 2240, 1089, 59.954),
    "1920x1080@24": Timing(1920, 1080, 2750, 1125, 24.0),
    "1920x1080@25": Timing(1920, 1080, 2640, 1125, 25.0),
    "1920x1080@30": Timing(1920, 1080, 2200, 1125, 30.0),
    "1920x1080@50": Timing(1920, 1080, 2640, 1125, 50.0),
    "1920x1080@60": Timing(1920, 1080, 2200, 1125, 60.0),
    "1920x1200@60": Timing(1920, 1200, 2080, 1235, 59.95),
    "2560x1440@60": Timing(2560, 1440, 2720, 1481, 59.951),
    "3840x2160@30": Timing(3840, 2160, 4400, 2250, 30.0),
}


class Porches(NamedTuple):
    """Where the syncs sit in the blanking, in pixels and lines after the picture. The back porches
    are what is left of the blanking."""
    h_front: int
    h_sync: int
    v_front: int
    v_sync: int


# VESA DMT / CEA-861, for the modes above. A twin at 1000/1001 has the same ones
PORCHES: dict[str, Porches] = {
    "640x480@60": Porches(16, 96, 10, 2),
    "640x480@75": Porches(16, 64, 1, 3),
    "720x480@60": Porches(16, 62, 9, 6),
    "720x576@50": Porches(12, 64, 5, 5),
    "800x600@56": Porches(24, 72, 1, 2),
    "800x600@60": Porches(40, 128, 1, 4),
    "800x600@72": Porches(56, 120, 37, 6),
    "800x600@75": Porches(16, 80, 1, 3),
    "1024x768@60": Porches(24, 136, 3, 6),
    "1024x768@70": Porches(24, 136, 3, 6),
    "1024x768@75": Porches(16, 96, 1, 3),
    "1280x720@50": Porches(440, 40, 5, 5),
    "1280x720@60": Porches(110, 40, 5, 5),
    "1280x800@60": Porches(72, 128, 3, 6),
    "1280x960@60": Porches(96, 112, 1, 3),
    "1280x1024@60": Porches(48, 112, 1, 3),
    "1280x1024@75": Porches(16, 144, 1, 3),
    "1366x768@60": Porches(70, 143, 3, 3),
    "1440x900@60": Porches(80, 152, 3, 6),
    "1600x900@60": Porches(24, 80, 1, 3),
    "1600x1200@60": Porches(64, 192, 1, 3),
    "1680x1050@60": Porches(104, 176, 3, 6),
    "1920x1080@24": Porches(638, 44, 4, 5),
    "1920x1080@25": Porches(528, 44, 4, 5),
    "1920x1080@30": Porches(88, 44, 4, 5),
    "1920x1080@50": Porches(528, 44, 4, 5),
    "1920x1080@60": Porches(88, 44, 4, 5),
    "1920x1200@60": Porches(48, 32, 3, 6),
    "2560x1440@60": Porches(48, 32, 3, 5),
    "3840x2160@30": Porches(176, 88, 8, 10),
}


def porches(width: int, height: int, h_total: int, v_total: int, refresh_hz: float
            ) -> Porches | None:
    """The syncs' places for a known mode (or its 1000/1001 twin), else None."""
    for name, t in COMMON_MODES.items():
        if (t.width, t.height, t.h_total, t.v_total) == (width, height, h_total, v_total) and \
                abs(refresh_hz / t.refresh_hz - 1) < 0.01 and name in PORCHES:
            return PORCHES[name]
    return None


def lookup(name: str) -> Timing:
    key = name.lower().replace(" ", "")
    if key in COMMON_MODES:
        return COMMON_MODES[key]
    known = ", ".join(COMMON_MODES)
    raise ValueError(f"unknown mode {name!r}; known: {known} "
                     "(or give --width/--height/--h-total/--v-total/--refresh)")


def _cta(name: str, timing: Timing) -> dict[str, Timing]:
    """A TV timing and its 1000/1001 twin (59.94 Hz and friends): most sources can send either."""
    t = timing
    slow = Timing(t.width, t.height, t.h_total, t.v_total, t.refresh_hz * 1000 / 1001)
    return {name: t, f"{t.width}x{t.height}@{slow.refresh_hz:.2f}": slow}


def cvt_reduced(width: int, height: int, refresh: float, version: int = 1) -> Timing:
    """VESA CVT reduced-blanking timing: what a graphics card makes up for a flat panel."""
    vbi = int(460.0 / ((1e6 / refresh - 460.0) / height)) + 1       # at least 460 us of blanking
    if version == 1:
        ratio = width / height
        vsync = next((v for r, v in ((4 / 3, 4), (16 / 9, 5), (16 / 10, 6), (5 / 4, 7), (15 / 9, 7))
                      if abs(ratio - r) < 0.01), 10)
        h_total, v_total, step = width + 160, height + max(vbi, 9 + vsync), 0.25e6
    else:
        h_total, v_total, step = width + 80, height + max(vbi, 15), 1e3
    clock = int(refresh * v_total * h_total / step) * step
    return Timing(width, height, h_total, v_total, clock / (h_total * v_total))


MAX_CLOCK_HZ = 340e6   # above this HDMI scrambles what it sends: no picture to find


def known_timings() -> dict[str, Timing]:
    """Everything worth looking for when nobody says what the screen is: the common modes, TV
    timings at both 60 and 59.94 Hz, and reduced-blanking timings up to 165 Hz."""
    out = dict(COMMON_MODES)
    for w, h, ht, vt, hz in ((1280, 720, 1650, 750, 60), (1920, 1080, 2200, 1125, 60),
                             (1920, 1080, 2200, 1125, 30), (1920, 1080, 2750, 1125, 24),
                             (3840, 2160, 4400, 2250, 30), (3840, 2160, 5500, 2250, 24)):
        for name, t in _cta(f"{w}x{h}@{hz}", Timing(w, h, ht, vt, float(hz))).items():
            out.setdefault(name, t)
    for w, h, ht, vt, hz in ((1920, 1080, 2640, 1125, 100), (1920, 1080, 2200, 1125, 120),
                             (1280, 720, 1980, 750, 100), (1280, 720, 1650, 750, 120),
                             (3840, 2160, 5280, 2250, 25), (2560, 1080, 3000, 1100, 60)):
        out.setdefault(f"{w}x{h}@{hz}", Timing(w, h, ht, vt, float(hz)))
    for w, h in ((1280, 720), (1280, 800), (1366, 768), (1440, 900), (1600, 900), (1680, 1050),
                 (1920, 1080), (1920, 1200), (2560, 1080), (2560, 1440), (2560, 1600),
                 (3440, 1440), (3840, 2160)):
        for hz in (30, 50, 60, 75, 100, 120, 144, 165):
            if hz == 30 and w < 2560:
                continue                 # only screens too big for 60 Hz fall back to 30
            for version in (1, 2):
                t = cvt_reduced(w, h, hz, version)
                same = any((t.h_total, t.v_total) == (o.h_total, o.v_total)
                           and abs(t.refresh_hz / o.refresh_hz - 1) < 2e-5 for o in out.values())
                if t.pixel_clock_hz <= MAX_CLOCK_HZ and not same:
                    out[f"{w}x{h}@{hz}-rb{version if version > 1 else ''}"] = t
    return out
