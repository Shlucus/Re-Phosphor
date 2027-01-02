"""Third stage of the live view: from the folded raster to the grey picture for the window.

Drawer finds where the page sits in the raster, adds what slice joining heard, calculates the values
between the samples and turns it all into greys. It has a thread of its own (rephos.live.lanes.Lane)
and knows nothing of the radio or the window: a raster goes in, a Drawn comes out."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import numpy as np

from rephos.live.folder import active_view, finer, to_gray8
from rephos.live.lanes import Bell, Lane
from rephos.live.mode import porches
from rephos.live.phase import PhaseView
from rephos.live.still import BlankingFinder

FOLLOW_S = 0.24                 # the phase view looks for the background again this often
FINER = 4                       # bins shown for each bin of the raster, at most: 4 pixels each is enough
LEAST = 2                       # ... and at least: strength and phase of a signal hold detail twice as
                                # fine as the signal itself, which between two bins would be lost


def mode_porches(cfg) -> tuple:
    """(mode, porches) for BlankingFinder, or nothing for a mode whose syncs are not known."""
    mode = cfg.width, cfg.height, cfg.h_total, cfg.v_total
    p = porches(*mode, cfg.pixel_clock_hz / (cfg.h_total * cfg.v_total))
    return (mode, p) if p else ()


class Drawn(NamedTuple):
    grey: np.ndarray
    phase: bool                 # which of the two views it is
    fitted: list                # the same as each sink wants it, None where it takes the grey one
    sent: float = 0.0           # t of draw()


class Drawer:
    """detail: (raster, origin) -> the page with finer detail, or None when there is none to add.
    fits: for each sink (grey picture) -> that picture made ready for it, or None.
    inline: nothing beside the caller's thread, for the same pictures on every computer."""

    def __init__(self, cfg, bins: int, detail: Callable = lambda raster, origin: None,
                 fits: list[Callable | None] = (), inline: bool = False) -> None:
        self.cfg, self.detail, self.fits = cfg, detail, fits
        self.more = min(FINER, max(LEAST, math.ceil(cfg.h_total / bins / 4)))
        self.finder: BlankingFinder | None = None
        if cfg.crop:
            self._new_finder(bins)              # what it works out once, before the first picture waits
        self.looking = Lane(Bell(), inline)     # the finder's, once there is a place to go on with
        self.placed = False                     # found on a locked raster: it stays where it is
        self.due = 0.0
        self.watched: tuple[np.ndarray, bool, float] | None = None      # for the next look at it
        self.page: np.ndarray | None = None     # the complex page on show
        self.phases: PhaseView | None = None    # only while it is asked for
        self.followed = 0.0                     # when it last looked for the background
        self.lock = threading.Lock()            # redraw() comes from the window's thread

    @property
    def origin(self) -> tuple[int, int] | None:
        return self.finder.origin if self.finder is not None else None

    def cut(self, raster: np.ndarray, origin: tuple[int, int] | None = None) -> np.ndarray:
        """The active area of a raster, one value a bin."""
        cfg = self.cfg
        return active_view(raster, cfg.width, cfg.height, cfg.h_total, cfg.v_total,
                           origin=origin or self.origin)

    def watch(self, raster: np.ndarray, locked: bool, t: float) -> None:
        """The averaged raster at time t of the signal, to find the page in before the next picture is
        drawn. Costs nothing here: may be called for every one."""
        self.watched = raster, locked, t

    def _new_finder(self, bins: int) -> BlankingFinder:
        cfg = self.cfg
        return BlankingFinder((cfg.v_total, bins), 1 - cfg.width / cfg.h_total,
                              cfg.v_total - cfg.height, *mode_porches(cfg))

    def _place(self, raster: np.ndarray, locked: bool, t: float) -> None:
        """Looks where the page sits: about once a second, and all the time before the lock, when every
        raster may start elsewhere. The later looks only confirm the place or correct it, and one
        can take as long as several pictures: those don't wait for it."""
        cfg = self.cfg
        if not cfg.crop or (self.placed and locked and t < self.due):
            return
        if not self.placed:
            # one without a placer adds up its looks, which must all be of the same place
            if self.finder is None or self.finder.placer is None:
                self.finder = self._new_finder(raster.shape[1])
            self.finder.look(raster)
            self.placed = locked
        elif self.looking.idle:
            self.looking.take()                 # raises what went wrong in the last one
            self.looking.run(partial(self.finder.look, raster))
        self.due = t + cfg.crop_every_s

    def close(self) -> None:
        self.looking.close()

    def draw(self, raster: np.ndarray, t: float, phase: bool) -> Drawn:
        """A raster, averaged or one frame alone, as it goes to the window. t: when it was sent."""
        with self.lock:
            watched, self.watched = self.watched, None
            if watched is not None:
                self._place(*watched)
            at = self.origin
            page = None if at is None else self.detail(raster, at)
            if page is None:
                page = finer(raster, self.more)
                if at is not None:
                    page = self.cut(page, (at[0], at[1] * self.more - self.more // 2))
            self.page = page
            grey = self._grey(phase, t)
        return Drawn(grey, phase, [fit and fit(grey) for fit in self.fits], t)

    def redraw(self, phase: bool) -> np.ndarray:
        """The page on show the other way, also while it stands still."""
        with self.lock:
            return self._grey(phase)

    def _grey(self, phase: bool, t: float | None = None) -> np.ndarray:
        if not phase:
            self.phases = None
            return to_gray8(np.abs(self.page))
        # by the signal's clock: the background moves on as smoothly at sixty pictures a second as at
        # four, and only four of them pay for it
        if self.phases is None or (t is not None and abs(t - self.followed) >= FOLLOW_S):
            self.phases = self.phases or PhaseView()
            self.phases.follow(self.page)
            self.followed = self.followed if t is None else t
        return self.phases.draw(self.page)
