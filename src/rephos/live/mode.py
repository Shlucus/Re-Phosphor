"""Common video timings, so `rephos live --mode 1920x1080@60` needs no totals.

Everything downstream works from (width, height, h_total, v_total, refresh): the line rate
is refresh * v_total (then measured and tracked from the signal), the raster is v_total rows
of fs / line_rate bins, and the crop keeps width/h_total by height/v_total of it.
"""

from __future__ import annotations

from dataclasses import dataclass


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


def lookup(name: str) -> Timing:
    key = name.lower().replace(" ", "")
    if key in COMMON_MODES:
        return COMMON_MODES[key]
    known = ", ".join(COMMON_MODES)
    raise ValueError(f"unknown mode {name!r}; known: {known} "
                     "(or give --width/--height/--h-total/--v-total/--refresh)")
