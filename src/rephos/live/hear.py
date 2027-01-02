"""First stage of the live view: from the radio's bytes to pieces of signal that stand still.

Hearing finds the screen's tone, takes out other devices and rides on the tone. Everything here but the
start runs on the radio's side, ahead of the picture (rephos.live.lanes.ahead)."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from typing import NamedTuple

import numpy as np

from rephos.live.folder import cu8_to_complex
from rephos.live.sidebar import BINS, PIECES
from rephos.live.still import CarrierFinder, Notch, Piece


class Heard(NamedTuple):
    """One stretch of the radio's signal."""

    pieces: list[Piece]
    took: float         # seconds of signal, with what was lost before it
    gone: float         # seconds of that that were lost
    came: float         # when it came from the radio


class Hearing:
    """search() for the tone, then stretches() for the picture."""

    SEARCH_S = 1.0                  # each look at the spectrum
    SURE, FAINT = 18, 12            # how far the tone stands out

    def __init__(self, cfg, source, freq_hz: float, piece_s: float, log: Callable[[str], None]) -> None:
        self.cfg, self.source, self.freq, self.log = cfg, source, freq_hz, log
        self.finder = CarrierFinder(cfg.rate_sps, freq_hz, cfg.pixel_clock_hz, cfg.h_total, cfg.v_total)
        self.piece_s = piece_s
        self.chunks = source.chunks(2 * int(round(cfg.rate_sps * piece_s)))
        self.tone = 0.0
        self.unsure = False             # nothing stands out enough to be sure of the tone
        self.harmonic = self.finder.harmonic
        self.newest = b""               # the start of the last stretch, for the graph of the band
        self.first: list[np.ndarray] = []       # what the tone was found in

    def search(self, start: tuple[float, np.ndarray] | None, alive: Callable[[], bool]) -> bool:
        """start: (tone, samples) if somebody just heard it. False if there is nothing to go on with."""
        cfg, finder, score = self.cfg, self.finder, 0.0
        if start is not None:
            self.tone, self.first = start[0], [start[1]]
            finder.push(start[1])
        else:
            block, need = [], max(1, round(self.SEARCH_S / self.piece_s))
            for b in self.chunks:
                if getattr(self.source, "last_gap_bytes", 0):
                    block, self.first = [], []      # a look at the spectrum needs unbroken samples
                block.append(cu8_to_complex(b))
                if not alive():
                    return False
                if len(block) >= need:
                    self.first += block
                    finder.push(np.concatenate(block))
                    block = []
                    self.tone, score = finder.find()
                    if score >= self.SURE or finder.count >= cfg.acquire_s:
                        break
        if finder.power is None:
            self.log("no samples from source")
            return False
        clock = (self.freq + self.tone) / self.harmonic
        self.log(f"tone at {(self.freq + self.tone) / 1e6:.6f} MHz, {self.harmonic} x the pixel clock "
                 f"({(clock / cfg.pixel_clock_hz - 1) * 1e6:+.1f} ppm)"
                 + (f", stands out {score:.0f}x" if start is None else ""))
        self.unsure = start is None and score < self.FAINT
        if self.unsure:
            self.log("WARNING: no clear leak here. Check the frequency, the antenna and the "
                     "screen mode.")
        own = self.source.own_tones(self.freq) if hasattr(self.source, "own_tones") else []
        self.notch = Notch(cfg.rate_sps, finder.others(self.tone), own, self.tone)
        if self.notch.wander:
            self.log(f"taking out {self.notch.wander} strong tone(s) of other devices")
        return True

    def begin(self, folder) -> float:
        """What the tone was found in counts for the picture too. Returns how many seconds that is."""
        for x in self.first:
            folder.push(self.notch.clean(x))
        seconds = sum(map(len, self.first)) / self.cfg.rate_sps
        self.first, self.finder = [], None      # a second and more of samples
        return seconds

    def stretches(self, folder, route: Callable[[bytes, int, int], bool]) -> Iterator[Heard]:
        """Everything up to the picture: read, decode, take out other devices, follow the tone.
        route: (samples, number of the first one, lost before it) -> whether the picture gets them, or
        slice joining listens beside the band."""
        fs = self.cfg.rate_sps
        at, away = 0, False
        for b in self.chunks:
            came = time.monotonic()
            n, gap = len(b) // 2, getattr(self.source, "last_gap_bytes", 0) // 2
            if gap:
                folder.skip(gap)
                if getattr(self.source, "roughly", False):  # the picture may be anywhere now
                    self.source.roughly = False
                    folder.expect_slip()
            at += gap
            mine = route(b, at, gap)
            at += n
            if not mine:
                folder.skip(n)
                away = True
                yield Heard([], (n + gap) / fs, gap / fs, came)
                continue
            if away:                            # back from beside the band
                folder.expect_slip()
                away = False
            self.newest = b[:2 * PIECES * BINS]
            yield Heard(folder.ride(self.notch.raw(b)), (n + gap) / fs, gap / fs, came)

    def sample(self) -> np.ndarray:
        """The newest few samples, for the graph of the band."""
        return cu8_to_complex(self.newest)
