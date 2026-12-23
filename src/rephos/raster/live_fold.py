"""A recording -> one clear picture, with the lock and the averaging of the live view
(`raster.method: live`, see rephos.live.clear).

The frame rate comes from the tone that the pixel clock leaves in the signal, not from comparing
frames: steady signals of other devices repeat too and win that comparison. Frames are added up in
step, waves included, which shows leaks far below the noise. The result is the picture at the end of
the recording; what stood still counts for up to `raster.average_s` seconds.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np

from rephos.config import Config
from rephos.io_utils import magnitude
from rephos.live.clear import ClearFolder
from rephos.live.still import CarrierFinder, Notch, find_steady_blanking

FIND_S = 3            # seconds in which the tone is looked for
CLEAR_TONE = 12       # score below which the tone may be chance


class NoPicture(RuntimeError):
    """The recording holds no picture that can be told from noise."""


class LiveRaster:
    def __init__(self, cfg: Config, sample_rate: float, freq_hz: float) -> None:
        self.cfg, self.fs, self.freq = cfg, sample_rate, freq_hz
        self.measured: dict = {}

    def run(self, blocks: Iterable[np.ndarray]) -> Iterator[tuple[int, np.ndarray]]:
        """blocks: the samples in pieces of any size. Yields one (0, frame)."""
        t, r = self.cfg.target, self.cfg.raster
        finder = CarrierFinder(self.fs, self.freq, t.pixel_clock, t.h_total, t.v_total)
        blocks = _even(blocks, round(self.fs))
        heard = []
        for x in blocks:
            if len(x) == round(self.fs):          # the finder needs equal blocks
                finder.push(x)
            heard.append(x)
            if finder.count >= FIND_S:
                break
        if finder.power is None:
            raise NoPicture("the recording is shorter than a second")
        tone, score = finder.find()
        clock = (self.freq + tone) / finder.harmonic
        notch = Notch(self.fs, finder.others(tone))
        self.measured = {
            "pixel_clock_hz": round(clock, 3),
            "pixel_clock_ppm": round((clock / t.pixel_clock - 1) * 1e6, 3),
            "refresh_hz": round(clock / t.h_total / t.v_total, 6),
            "harmonic": finder.harmonic,
            "tone_hz": round(tone, 2),
            "tone_score": round(score, 1),
            "other_tones_removed": len(notch.tones),
        }
        folder = ClearFolder(self.fs, self.freq, tone, finder.harmonic, t.h_total, t.v_total,
                             r.average_s)
        while heard:
            folder.push(notch.clean(heard.pop(0), keep=False))
        for x in blocks:
            folder.push(notch.clean(x))
        if not folder.locked:
            raise NoPicture(
                f"no picture found in the recording ({'a' if score >= CLEAR_TONE else 'no'} clear "
                f"tone near {finder.harmonic} x the pixel clock). Check that capture.center_freq_hz "
                f"is what the radio was tuned to ({self.freq / 1e6:g} MHz), that target is the "
                "screen's mode, and that the recording is longer than a few seconds.")
        picture = folder.picture()
        origin = find_steady_blanking(picture, 1 - t.resolution[0] / t.h_total,
                                      t.v_total - t.resolution[1])
        self.measured |= {
            "averaged_s": round(folder.seconds, 2),
            "sure": round(folder.quality, 3),
            "columns_received": picture.shape[1],
            "active_start": list(origin),
        }
        out = self._to_pixels(picture, origin)
        frame = np.stack([out.real, out.imag]).astype(np.float32)
        yield 0, frame if r.output == "complex" else magnitude(frame)

    def _to_pixels(self, picture: np.ndarray, origin: tuple[int, int]) -> np.ndarray:
        """The raster (v_total rows, a column per received detail), turned to start at `origin`, on
        the pixel grid."""
        t, r = self.cfg.target, self.cfg.raster
        w, h = (t.h_total, t.v_total) if r.full_frame else t.resolution
        cols = w if r.full_frame else r.width or w
        nc = picture.shape[1]
        x = ((np.arange(cols) + 0.5) * w / cols + r.h_offset_px) * nc / t.h_total - 0.5 + origin[1]
        left = np.floor(x).astype(int)
        part = (x - left).astype(np.float32)
        # one line runs on into the next, so columns past the end belong to the row below
        flat, rows = picture.ravel(), np.arange(h)[:, None] + origin[0] + r.v_offset_lines
        at = rows * nc + left
        return flat[at % flat.size] * (1 - part) + flat[(at + 1) % flat.size] * part


def _even(blocks: Iterable[np.ndarray], n: int) -> Iterator[np.ndarray]:
    """The same samples in blocks of n; the last one may be shorter."""
    kept, have = [], 0
    for b in blocks:
        kept.append(b)
        have += len(b)
        if have >= n:
            x = np.concatenate(kept)
            whole = have - have % n
            yield from np.split(x[:whole], whole // n)
            kept, have = [x[whole:]], have - whole
    if have:
        yield np.concatenate(kept)
