"""How the grey picture is coloured on its way to the window.

Two colour settings that never get in each other's way: `invert` turns the brightness round, and only
then `heat` gives every brightness its colour, dark purple to bright yellow. So together they give a
heat picture with the dark parts of the screen glowing. The picture itself stays grey underneath, and
any setting can be changed on it at once, also while it stands still.

`phase` says which grey picture that is: how strong the signal is, or rephos.live.phase. The second
is the usual one: more of its contrast is the page's, above all on dark pages."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

# brightness and its colour; brighter is always lighter too, so shapes stay what they are
HEAT = ((0, (36, 8, 78)), (64, (112, 22, 138)), (128, (204, 50, 96)), (192, (250, 130, 24)),
        (255, (255, 232, 92)))


@dataclass(frozen=True)
class Look:
    invert: bool = False
    heat: bool = False
    phase: bool = True

    def paint(self, grey):
        """A PIL picture of mode L, coloured. The one given is left as it is."""
        if self.heat:
            out = grey.copy()
            out.putpalette(_palette(self.invert))
            return out.convert("RGB")
        return grey.point(_TURNED) if self.invert else grey


_TURNED = list(range(255, -1, -1))


@lru_cache
def _palette(invert: bool) -> bytes:
    at, colours = zip(*HEAT, strict=True)
    level = np.arange(256)[::-1] if invert else np.arange(256)
    table = [np.interp(level, at, c) for c in zip(*colours, strict=True)]
    return np.stack(table, 1).round().astype(np.uint8).tobytes()
