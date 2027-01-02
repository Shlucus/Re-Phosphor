"""Last stage of the live view: what the user sees, and when.

Sinks hands finished pictures to every window or file and keeps the windows answering. Playout says which
single frame is due, so that they come as evenly as the screen sent them. Report tells the strip beside
the picture how it is doing. All of it belongs to the window's own thread."""

from __future__ import annotations

import sys
import time
from collections import deque
from collections.abc import Callable

import numpy as np

from rephos.live.draw import Drawn
from rephos.live.scan import proven
from rephos.live.sidebar import Status
from rephos.live.stats import alike, estimate
from rephos.live.still import inside

POLL_S = 0.012                  # a click waits no longer than this for its answer
SILENT_S = 1.0                  # a live radio never pauses this long: say so


def sidebar_of(sinks: list):
    """The sidebar of the first window that has one."""
    return next((s.sidebar for s in sinks if getattr(s, "sidebar", None) is not None), None)


class Sinks:
    """Everything that takes pictures. Each needs show(); poll(), note(), fit() and redraw if it can."""

    def __init__(self, sinks: list, start_phase: bool = False) -> None:
        """start_phase: the view that suits the radio, until the user chooses one."""
        self.all, self.sidebar = sinks, sidebar_of(sinks)
        self.start_phase = start_phase
        if hasattr(self.sidebar, "suggest"):
            self.sidebar.suggest(start_phase)
        self.fits = [getattr(s, "fit", None) for s in sinks]
        self.shown = 0
        self.polled = 0.0

    @property
    def phase(self) -> bool:
        look = getattr(self.sidebar, "look", None)
        return self.start_phase if look is None else look.phase

    def poll(self) -> bool:
        """Lets the windows answer, as often as anyone could notice. False: one was closed."""
        now = time.monotonic()
        if now - self.polled < POLL_S:
            return True
        self.polled = now
        return all([not hasattr(s, "poll") or s.poll() for s in self.all])

    def show(self, d: Drawn) -> bool:
        self.shown += 1
        fitted = d.fitted or [None] * len(self.all)
        return all([s.show(d.grey) if f is None else s.show(d.grey, f)
                    for s, f in zip(self.all, fitted, strict=True)])

    def on_redraw(self, redraw: Callable[[bool], np.ndarray]) -> None:
        for s in self.all:
            if hasattr(s, "redraw"):
                s.redraw = redraw

    def live(self, late_s: float) -> None:
        """Something new is on the windows, this long after the radio heard it."""
        for s in self.all:
            if hasattr(s, "live"):
                s.live(late_s)

    def silent(self) -> None:
        """The picture that stays must not look as if it were live."""
        for s in self.all:
            if hasattr(s, "note"):
                s.note("nothing comes from the radio")
        if self.sidebar is not None:
            self.sidebar.say("nothing comes from the radio")


class Playout:
    """Single frames, each shown when its turn comes. The radio hands them over a few at a time; shown
    like that they would come in bursts. So each waits as long after it was sent as the latest ones
    did, and where drawing is too slow for all of them, those overtaken by a newer one are left out.
    Where all the work together is too much for the computer, drawing takes a rest: a picture less is
    hardly seen, but signal that is lost is missing from the average too."""

    CATCH_UP = 0.1              # how much faster than sent they may go after a hold-up
    LATE_S = 0.1                # later than usual by this much, and the averages come first ...
    REST_S = 0.1                # ... with a frame only this often until they are on time again
    DRIFT = 1e-3                # how fast what is usual may grow: the two clocks are not quite alike

    def __init__(self, paced: bool) -> None:
        self.paced = paced      # else every frame is shown, as fast as it goes
        self.waiting: deque[tuple[float, np.ndarray]] = deque()
        self.behind: float | None = None        # from sent to shown, on two different clocks
        self.usual: float | None = None         # from sent to averaged, at its best
        self.late = False
        self.last = 0.0                         # when a frame was handed out

    def add(self, frames: list[np.ndarray], since: float, until: float, now: float) -> None:
        """frames: sent evenly between these two moments of the signal."""
        if not frames:
            return
        each = (until - since) / len(frames)
        late = now - since
        self.behind = late if self.behind is None else \
            max(late, self.behind - self.CATCH_UP * (until - since))
        self.usual = late if self.usual is None else \
            min(late, self.usual + self.DRIFT * (until - since))
        self.late = late - self.usual > self.LATE_S
        self.waiting += [(since + i * each, f) for i, f in enumerate(frames)]

    def next(self, now: float) -> tuple[np.ndarray, float] | None:
        """The newest frame whose turn it is, and when it was sent."""
        out = None
        if self.paced and self.late and now - self.last < self.REST_S:
            return None
        while self.waiting and (not self.paced or self.waiting[0][0] + self.behind <= now):
            sent, frame = self.waiting.popleft()
            out = frame, sent
            if not self.paced:
                break
        if out is not None:
            self.last = now
        return out

    def wait_s(self, now: float, most: float) -> float:
        """Until the next one is due."""
        if not self.waiting:
            return most
        due = self.waiting[0][0] + self.behind
        return min(most, max(0.0, (max(due, self.last + self.REST_S) if self.late else due) - now))

    def clear(self) -> None:
        self.waiting.clear()
        self.behind = self.usual = None
        self.late = False


class Behind:
    """How long after the radio heard it a picture is on the window. The signal counts its own seconds.
    When those were heard is known from the piece that came through fastest: one that had to wait
    somewhere on the way came late."""

    DRIFT = 2e-4                # as Playout's, but a delay that stays must not be forgotten for an hour

    def __init__(self) -> None:
        self.zero: float | None = None          # second 0 of the signal, by the clock on the wall
        self.until = self.newest = 0.0          # of the signal: what came for the picture, what is shown

    def heard(self, until: float, came: float, mine: bool) -> None:
        """A piece that ends at this second of the signal. mine: the picture gets it."""
        self.zero = came - until if self.zero is None else \
            min(came - until, self.zero + self.DRIFT * max(0.0, until - self.until))
        if mine:
            self.until = until

    def showed(self, sent: float, now: float) -> float | None:
        """Seconds, or None for a picture with nothing new in it: the same is drawn again and again while
        the radio is elsewhere."""
        new = min(sent, self.until)
        if self.zero is None or new <= self.newest:
            return None
        self.newest = new
        return max(0.0, now - self.zero - new)


class Report:
    """How the picture is doing, a few times a second: for the strip, and as a line in the terminal."""

    EVERY_S = 0.25
    DETAIL_S = 1.5              # between two looks at how clear the picture is

    def __init__(self, sinks: Sinks, rate_sps: float, tone_hz: float) -> None:
        self.sinks, self.rate, self.tone = sinks, rate_sps, tone_hz
        self.lost = 0.0         # share of the last ten seconds
        self.behind = Behind()
        self.busy, self.began = 0.0, time.monotonic()
        self.due = self.due_detail = 0.0
        self.singles: deque[np.ndarray] = deque(maxlen=2)      # the last frames on their own
        self.single_clean: float | None = None                 # how free of noise those are

    def heard(self, took: float, gone: float) -> None:
        # what was missed before the first picture is no loss
        self.lost += (gone / took - self.lost) * min(1.0, took / 10) if self.sinks.shown else 0.0

    def showed(self, sent: float) -> None:
        late = self.behind.showed(sent, time.monotonic())
        if late is not None:
            self.sinks.live(late)

    def detail_due(self, t: float) -> bool:
        if self.sinks.sidebar is None or t < self.due_detail:
            return False
        self.due_detail = t + self.DETAIL_S
        return True

    def measure(self, folder, cut: Callable[[np.ndarray], np.ndarray]) -> None:
        """How clear the picture is. Belongs to the folder's lane, like everything that reads it."""
        folder.look(cut)
        options = getattr(self.sinks.sidebar, "options", None)
        two = tuple(self.singles)           # the window's thread may add to them meanwhile
        if folder.max_n < 1 and len(two) == 2 and options is not None and options.stats:
            self.single_clean = alike(*(inside(cut(np.abs(f))) for f in two)) or None

    def tell(self, t: float, folder, newest: Callable[[], np.ndarray], joining: str, dropped_s: float
             ) -> None:
        if t < self.due:
            return
        self.due = t + self.EVERY_S
        if self.sinks.sidebar is not None and self.sinks.shown:
            self._strip(folder, newest(), joining)
        cpu = 100 * self.busy / max(time.monotonic() - self.began, 1e-9)
        sys.stderr.write(f"\r[{t:6.1f}s] {'locked   ' if folder.locked else 'searching'}  "
                         f"sure {100 * folder.quality:3.0f}%  averaging {folder.seconds:4.1f} s  "
                         f"dropped {dropped_s:.1f}s  cpu {cpu:4.0f}%  views {self.sinks.shown}   ")
        sys.stderr.flush()

    def _strip(self, folder, newest: np.ndarray, joining: str) -> None:
        sidebar = self.sinks.sidebar
        detail = proven(folder.detail, folder.looked_s) if folder.looks else None
        if not detail or not folder.locked:
            clean = None
        elif folder.max_n < 1:
            clean = self.single_clean
        else:
            clean = estimate(detail, folder.seconds)
        sidebar.status(Status(folder.locked, folder.quality, folder.seconds, self.lost, self.rate,
                              self.tone, newest, None if detail is None else detail > 0, clean))
        if hasattr(sidebar, "joining"):
            sidebar.joining(joining)
