"""Real screenshots as training screens for the restore simulator.

Drawn desktops (rephos.restore.desktop) never look quite like real apps: tinted greys, icons,
thin separators, syntax colours, photos. A folder of real screenshots fills that gap. Name each
file `<app>__<anything>.png`: apps are drawn equally often however many files they have, and
whole apps can be held out, so a score is always on apps the model has not seen.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np

_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")


def app_of(path: str | Path) -> str:
    return Path(path).name.split("__")[0]


def held_out(app: str, share: float = 0.2) -> bool:
    """Stable per-app split: the same apps are held out on every machine."""
    return int(hashlib.md5(app.encode()).hexdigest(), 16) % 1000 < 1000 * share


@lru_cache(maxsize=32)     # per worker: a 4K screenshot is 25 MB
def _read(path: str) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


class ScreenLibrary:
    """Screenshots in `folder` (searched recursively), grouped by app.

    split: "train" leaves out the held-out apps, "test" has only those, "all" has every app."""

    def __init__(self, folder: str | Path, split: str = "train", test_share: float = 0.2) -> None:
        if split not in ("train", "test", "all"):
            raise ValueError(f"split must be train, test or all, not {split!r}")
        self.apps: dict[str, list[str]] = {}
        for f in sorted(Path(folder).rglob("*")):
            if f.suffix.lower() not in _SUFFIXES:
                continue
            app = app_of(f)
            if split == "all" or held_out(app, test_share) == (split == "test"):
                self.apps.setdefault(app, []).append(str(f))
        if not self.apps:
            raise ValueError(f"no {split} screenshots in {folder}")
        self._names = list(self.apps)

    def __len__(self) -> int:
        return sum(map(len, self.apps.values()))

    def draw(self, rng: np.random.Generator, h: int, w: int, augment: bool = True) -> np.ndarray:
        """(h, w, 3) uint8: a random app, a random screenshot of it, cropped at native scale
        when it is larger than the screen and scaled up when it is smaller."""
        import cv2

        files = self.apps[self._names[int(rng.integers(len(self._names)))]]
        im = _read(files[int(rng.integers(len(files)))])
        scale = max(h / im.shape[0], w / im.shape[1])
        if scale > 1:
            im = cv2.resize(im, (max(w, round(im.shape[1] * scale)),
                                 max(h, round(im.shape[0] * scale))),
                            interpolation=cv2.INTER_LINEAR)
        y = int(rng.integers(0, im.shape[0] - h + 1))
        x = int(rng.integers(0, im.shape[1] - w + 1))
        im = im[y:y + h, x:x + w]
        return recolour(rng, im) if augment else im.copy()


def recolour(rng: np.random.Generator, rgb: np.ndarray, invert: float = 0.25,
             turn: float = 0.5) -> np.ndarray:
    """The same screen in other colours: light and dark swapped, all hues turned. Greys stay
    grey under a hue turn, so the layout keeps its look while the TMDS words change."""
    import cv2

    out = 255 - rgb if rng.random() < invert else rgb.copy()
    if rng.random() < turn:
        hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV_FULL)
        hsv[..., 0] += np.uint8(rng.integers(256))        # wraps around the hue circle
        out = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB_FULL)
    return out
