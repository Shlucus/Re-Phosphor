"""`rephos live` with nothing typed in: find the screens, pick one, stay with it.

The finder (rephos.live.scan) lists every screen it can hear. The chosen one is measured at each
multiple of its clock and shown where its picture is best. While it is shown, its signal is watched:
when it fades, as it does when the antenna moves, the frequency and gain are picked again for the
same screen, recognised by its clock."""

from __future__ import annotations

import math
import queue
import sys
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Sequence
from dataclasses import replace

import numpy as np

from rephos.live.mode import Timing
from rephos.live.radio import RadioStopped
from rephos.live.run import LiveConfig, run_clear
from rephos.live.scan import (
    BESIDE,
    FAINT,
    READS,
    SAME_PPM,
    SURE,
    Finder,
    Screen,
    Sighting,
    multiples,
    proven,
)
from rephos.live.show import sidebar_of
from rephos.live.sidebar import Mark, Request, Tuning

SLOWER = "slower"
STEADY = 10e6                   # samples per second that any USB port keeps up with ...
TRY_S = 2.5                     # ... and how long a higher rate is tried before it is trusted
FEW = 3                         # losses in that time that are too many
NOTHING = 0.3                   # picture quality below which there is none
LOOK_AGAIN_S = 20.0             # without a picture, where no tone stood out: then look for it again
RETRY_S = 0.5                   # between two tries to start a radio that stopped
FOLLOW_PPM = 100.0              # the most the screens' clock may move at once when followed

def describe(s: Screen) -> str:
    t = s.timing
    where = f"{s.best.freq_hz / 1e6:.1f} MHz"
    size = " or ".join([s.name, *s.others])
    text = f"{size}  {t.refresh_hz:.2f} Hz  clock {s.ppm:+.1f} ppm  signal {s.score:.0f}  at {where}"
    if s.best.detail is not None:
        wait = s.seconds_to_clear
        clear = f"clear in about {max(1, wait):.0f} s"
        if wait > 120:
            clear = "too weak here" if s.score < SURE else \
                "not found: too weak, an empty page or copy-protected video"
        elif s.best.detail < 1:             # little enough to be the frame around an empty page
            clear = "maybe " + clear
        text += f"  picture {clear}"
    return text


class Watch:
    """Decides from the strength of the leak's tone when it is time to pick again."""

    FADE = 0.4          # of its usual strength
    PATIENCE_S = 4.0    # noise bursts pass by themselves
    BLACK_S = 15.0      # the tone is as strong as ever: maybe a black page, which doesn't stay either
    GOOD = 0.5          # picture quality worth staying for: looking elsewhere makes it stand still
    GONE = 0.15         # of its usual strength: what is on show is only the average from before
    FADED = "the signal faded"
    WORSE = "the picture got lost"
    STRONGER = "the signal is much stronger now"
    JUMPS = "the picture won't hold still here"
    MANY, WITHIN_S = 8, 20.0    # jumps, and in how long. Lost samples: fewer than that in minutes
    LOST = 0.25         # of the clearest this picture was
    RISEN = 4.0         # times the strength it was picked at
    LOCK_S = 20.0       # long enough for a lock on anything that can be shown

    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        self.clock = clock or time.monotonic
        self.promised = 0.0             # the detail it was picked for
        self.hold = 10.0                # seconds between two picks, doubled when picking didn't help
        self.start()

    def start(self) -> None:
        self.began = self.locked = self.clock()
        self.usual = self.first = 0.0
        self.clear = 0.0                # the most detail the picture had here
        self.dipped = False
        self.faint_since: float | None = None
        self.poor_since: float | None = None
        self.jumped, self.jumps = 0, deque()    # how often the picture did, and when lately

    def _poor(self, folder, strength: float) -> str:
        """The tone alone does not tell: with the antenna at another place it can be as strong as
        before, and the picture be at other frequencies. Without a fade only a picture that is gone
        altogether counts, as a darker page has less detail too."""
        if folder.looks < 3:
            return ""
        detail = proven(folder.detail, folder.looked_s)
        self.clear = max(self.clear, detail)
        if detail >= FAINT:
            return ""
        if not self.clear and self.promised >= READS / 2:
            return self.WORSE               # something else looked like a picture for a moment
        if self.clear and detail < (self.LOST * self.clear if self.dipped else 1e-9):
            return self.WORSE
        return self.STRONGER if strength > self.RISEN * self.first else ""

    def again(self, folder) -> str:
        """Why to pick again, or an empty string."""
        now = self.clock()
        if not folder.locked:
            late = now - self.locked > max(self.LOCK_S, self.hold)
            return "no picture yet" if late else ""
        self.locked = now
        jumps = getattr(folder, "jumps", 0)
        self.jumps.extend([now] * (jumps - self.jumped))
        self.jumped = jumps
        while self.jumps and self.jumps[0] < now - self.WITHIN_S:
            self.jumps.popleft()
        if len(self.jumps) >= self.MANY and now - self.began > self.hold:
            return self.JUMPS
        if now < getattr(folder, "quiet_until", 0.0):   # the radio was listening beside the band
            self.faint_since = self.poor_since = None
            return ""
        rider = folder.start.rider
        strength = max(rider.level, 0.0) / max(rider.noise, 1e-30)
        if now - self.began < 3.0 or self.usual == 0.0:
            self.usual = self.first = max(self.usual, strength)
            return ""
        if strength <= self.FADE * self.usual:
            self.dipped = True
        elif why := self._poor(folder, strength):
            self.poor_since = self.poor_since or now
            black = why == self.WORSE and self.clear and not self.dipped
            wait_s = self.BLACK_S if black else self.PATIENCE_S
            if now - self.poor_since > wait_s and now - self.began > self.hold:
                return why
        else:
            self.poor_since = None
        if folder.quality > self.GOOD and self.GONE < strength / self.usual <= self.FADE:
            self.faint_since = None
            return ""
        if strength > self.FADE * self.usual:
            self.faint_since = None
            self.usual += (strength - self.usual) * 0.02
            return ""
        if self.faint_since is None:
            self.faint_since = now
        if now - self.faint_since > self.PATIENCE_S and now - self.began > self.hold:
            return self.FADED
        return ""

    def picked(self, better: bool, promised: float = 0.0) -> None:
        self.promised = promised
        self.hold = 10.0 if better else min(120.0, 2 * self.hold)
        self.start()


class Keys:
    """Lines typed in the terminal, without waiting for them."""

    def __init__(self) -> None:
        self.lines: queue.Queue[str] = queue.Queue()
        self.typed = sys.stdin is not None and sys.stdin.isatty()
        if self.typed:
            threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in sys.stdin:
            self.lines.put(line.strip())

    def number(self, wait_s: float = 0.0) -> int | None:
        try:
            line = self.lines.get(timeout=wait_s) if wait_s else self.lines.get_nowait()
        except queue.Empty:
            return None
        return int(line) if line.isdigit() else None


def choose(screens: list[Screen], keys: Keys, log, wait_s: float = 15.0) -> int | None:
    """The list, and the place in it that the user typed. None: nothing typed."""
    log(f"{len(screens)} screen{'s' if len(screens) > 1 else ''} in reach:")
    for i, s in enumerate(screens, 1):
        log(f"  {i}  {describe(s)}")
    if keys.typed and len(screens) > 1:
        log(f"type a number and Enter, or wait {wait_s:.0f} s for the first one with a picture. "
            "Later too, to change to another screen")
        n = keys.number(wait_s)
        if n and n <= len(screens):
            return n - 1
    return None


def same(a: Screen, b: Screen) -> bool:
    return a.name == b.name and abs(a.ppm - b.ppm) < SAME_PPM


def number(screens: list[Screen], before: Sequence[Screen] = ()) -> None:
    """Tells screens of the same mode apart. Who had a number keeps it, however the list is sorted."""
    taken: dict[str, set[int]] = {}
    new = []
    for s in screens:
        old = next((o for o in before if same(o, s)), None)
        if old is None or old.number in taken.setdefault(s.name, set()):
            new.append(s)
        else:
            s.number = old.number
            taken[s.name].add(s.number)
    for s in new:
        used = taken.setdefault(s.name, set())
        s.number = next(n for n in range(1, len(screens) + 1) if n not in used)
        used.add(s.number)


def names(screens: list[Screen]) -> list[str]:
    """For the window: with a number where the name alone fits several."""
    many = Counter(s.name for s in screens)
    return [f"{s.name} #{s.number}" if many[s.name] > 1 else s.name for s in screens]


def nearest(finder: Finder, log) -> tuple[list[Screen], bool]:
    """The first screen with a clear picture. Where none is clear, the clearest of those that turn up
    while every common mode gets its turn: the first one found may be a monitor further away or no
    screen at all. Without any picture all there are, the likeliest first. And: is one chosen."""
    seen: list[Screen] = []
    while True:
        faint: list[Screen] = []
        while (s := finder.another(pause=bool(faint))) is not None:
            log(f"\nfound {s.name} ({s.ppm:+.1f} ppm)")
            if finder.survey(s, hasty=True) and finder.is_clear(s):
                return [s], True
            faint.append(s)
        for s in faint:
            if len(faint) > 1 or not s.has_picture:
                finder.closer(s)
        good = [s for s in faint if s.has_picture]
        if good:
            return [max(good, key=lambda s: s.best.detail)], True
        for s in faint:
            log(f"\nno clear picture on {s.name}, looking further")
        seen += faint
        if not finder.unfinished:
            return sorted(seen, key=lambda s: (s.seconds_to_clear, -(s.best.detail or 0.0))), False


def with_a_picture(finder: Finder, screens: list[Screen], log) -> int:
    """The first screen with a clear picture, or else the clearest. The strongest signal
    can be an empty page, a protected video or a device that is no screen at all."""
    for i, s in enumerate(screens):
        if finder.survey(s) and s.has_picture:
            return i
        if i + 1 < len(screens):
            log(f"\nno clear picture on {s.name}, trying {screens[i + 1].name}")
    return min(range(len(screens)), key=lambda i: screens[i].seconds_to_clear)


def config_for(s: Screen, base: LiveConfig, rate_sps: float) -> LiveConfig:
    t = s.timing
    return replace(base, rate_sps=rate_sps, pixel_clock_hz=s.pixel_clock_hz, width=t.width,
                   height=t.height, h_total=t.h_total, v_total=t.v_total)


def fit(sinks: list, s: Screen) -> None:
    """Windows and pictures in the shape of the screen, which nobody knew when they were opened."""
    shape = s.timing.height / s.timing.width
    for sink in sinks:
        if getattr(sink, "scale_w", None):
            sink.scale_h = round(sink.scale_w * shape)
        elif isinstance(getattr(sink, "size", None), tuple) and hasattr(sink, "root"):
            sink.size = (sink.size[0], round(sink.size[0] * shape))


class Pace:
    """Tells when the computer can't follow the radio: signal that is missed is missing from the average,
    so a lower rate shows more. A hold-up of a few seconds is no reason (a new start, slice joining)."""

    SPAN_S, SPANS, SHARE = 4.0, 3, 0.08

    def __init__(self) -> None:
        self.began = self.before = None
        self.bad = 0

    def late(self, dropped_s: float) -> bool:
        """dropped_s: missed so far. True when a good part was in each of the last few spans."""
        now = time.monotonic()
        if self.began is None:
            self.began, self.before = now, dropped_s
        took = now - self.began
        if took < self.SPAN_S:
            return False
        self.bad = self.bad + 1 if dropped_s - self.before > self.SHARE * took else 0
        self.began, self.before = now, dropped_s
        return self.bad >= self.SPANS


def slowed(rate: float, lower: float, torn: bool) -> str:
    why = "the radio's own buffer runs over" if torn else "this computer misses signal"
    return (f"{why} at {rate / 1e6:g} MS/s: going on at {lower / 1e6:g} MS/s"
            + ("" if torn else ". --rate keeps it as it is"))


def steady(radio, log: Callable[[str], None]) -> None:
    """Before anything is looked for: a rate at which the radio loses nothing on this computer. What it
    loses by itself tears every picture apart, so that no screen would be found."""
    while radio.rate_sps > STEADY and (lower := radio.lower_rates(radio.rate_sps)):
        radio.tune(radio.freq_hz or 300e6, 24.0)
        end = time.monotonic() + TRY_S
        while time.monotonic() < end and not radio.torn(FEW):
            radio.read(0.1)
        if not radio.torn(FEW):
            return
        log(slowed(radio.rate_sps, lower[0], True))
        radio.change_rate(lower[0])


class Interrupted(Exception):
    """The user wants something else than what the radio is busy with."""


class Shown:
    """The screen on show: where the radio listens to it, and how it was heard elsewhere."""

    FEW = 4

    def __init__(self, finder: Finder, screen: Screen) -> None:
        self.finder, self.screen = finder, screen
        self.by_hand: Sighting | None = None     # harmonic and gain set by the user: no picking then
        self.heard: dict[int, Sighting] = {}     # at each multiple, when it was last measured
        self.old: dict[int, Sighting] = {}       # the same from before the signal changed
        self.silent: set[int] = set()            # listened there, nothing
        self.checked: list[int] = []             # multiples, those checked last at the end

    @property
    def at(self) -> Sighting:
        return self.by_hand or self.screen.best

    def a_few(self) -> list[int]:
        """This multiple and the ones not checked for longest, for a look around that is over soon."""
        others = [h for h in self.multiples() if h % 5 and h != self.at.harmonic]
        clear = {h: -(s.detail or 0.0) for h, s in self.heard.items()}
        last = {h: i for i, h in enumerate(self.checked)}
        others.sort(key=lambda h: (last.get(h, -1), clear.get(h, 0.0)))
        few = [self.at.harmonic, *others[:self.FEW - 1]]
        self.checked = [h for h in self.checked if h not in few] + few
        return few

    def survey(self, moved: bool = False, everything: bool = False, few: bool = False) -> bool:
        """Picks the best frequency. moved: what was heard before no longer counts. everything:
        listens at every multiple, also where a good one makes it needless. few: at some of them."""
        s = self.screen
        if moved:
            self.old, self.heard = {**self.old, **self.heard}, {}
        clock, before = s.timing.pixel_clock_hz, {} if moved else {**s.sightings, **self.heard}
        ok = self.finder.survey(s, everything, self.a_few() if few else None)
        if s.timing.pixel_clock_hz != clock:     # another mode after all: its multiples differ
            before, self.old, self.silent, self.by_hand = {}, {}, set(), None
        if ok and everything:
            before, self.old = {}, {}
        self.heard = {**before, **s.sightings} if ok else before
        self.silent = set() if moved else self.silent - set(self.heard)
        if ok and everything:
            self.silent = set(self.multiples()) - set(self.heard)
        return ok

    def go(self, harmonic: int, gain_db: float | None = None) -> None:
        known = self.heard.get(harmonic) or self.old.get(harmonic)
        if known is None:
            fs = self.finder.radio.rate_sps
            known = Sighting(harmonic, harmonic * self.screen.pixel_clock_hz + BESIDE * fs, -BESIDE * fs,
                             0.0, gain_db=self.finder.gain)
        self.by_hand = known if gain_db is None else replace(known, gain_db=gain_db)

    def learn(self, detail: float, looked_s: float) -> None:
        """The picture on show tells how clear it is far better than a short listen."""
        h = self.at.harmonic
        self.heard[h] = replace(self.heard.get(h) or self.at, detail=detail, looked_s=looked_s)
        self.silent.discard(h)

    def multiples(self) -> list[int]:
        return multiples(self.screen.timing, self.finder.low, self.finder.high)

    def marks(self) -> list[Mark]:
        out = []
        for h in sorted({*self.multiples(), self.at.harmonic}):
            s, freq = self.heard.get(h) or self.old.get(h), h * self.screen.pixel_clock_hz
            if s is None:
                out.append(Mark(h, freq, 0.0 if h in self.silent else None))
            else:
                out.append(Mark(h, freq, max(0.0, 10 / math.log(10) * s.power),
                                None if s.detail is None else proven(s.detail, s.looked_s),
                                h not in self.heard))
        return out


def average_for(detail: float | None, rate_sps: float = 2.5e6) -> float:
    """Longest average (s) for a picture this clear. A faint one goes on getting clearer for minutes,
    and keeps what it has while the signal fades. So does the finer detail that a faster radio hears,
    of which `detail` tells nothing."""
    faint = 0.3 * max(1.0, rate_sps / 2.5e6)
    return 120.0 if detail is not None and detail < faint else 30.0


def run_auto(finder: Finder, sinks: list, base: LiveConfig | None = None, max_s: float | None = None,
             max_seconds: float | None = None, pick: int | None = None, log=None,
             everything: bool = False, first: bool = False) -> Screen | None:
    """pick: number of the screen in the list, from 1 (default: ask, or take the first one with a
    picture). first: show the first screen found at once, without a search for the others. max_s: longest
    average (default: by how faint the picture is)."""
    said = log or (lambda m: print(m, flush=True))
    radio, base, keys = finder.radio, base or LiveConfig(), Keys()
    sidebar, mine = sidebar_of(sinks), threading.current_thread()

    def alive() -> bool:
        return all([not hasattr(s, "poll") or s.poll() for s in sinks])

    def tell_sinks(m: str) -> None:
        for s in sinks:
            if hasattr(s, "tell"):
                s.tell(m)

    def log(m: str) -> None:
        said(m)
        tell_sinks(m)

    def progress(m: str) -> None:
        sys.stderr.write(f"\r{m:70s}")
        sys.stderr.flush()
        tell_sinks(m)
        if threading.current_thread() is not mine:
            return                           # a window can only be touched by the thread that made it
        if sidebar is not None:
            sidebar.looking(m, radio.freq_hz)
        for s in sinks:
            if hasattr(s, "note"):
                s.note(f"{shown.screen.name} is gone: too far away, switched off or changed\n{m}"
                       if lost else m)
        idle()

    def idle() -> None:
        """Keeps the window alive while the radio is busy with something else than the picture."""
        if threading.current_thread() is not mine:
            return
        if not alive():
            raise KeyboardInterrupt          # window closed while looking around
        asked = getattr(sidebar, "asked", None)
        if shown is not None and asked is not None and asked.what != "average":
            raise Interrupted

    lost, shown = False, None
    finder.log, radio.idle = progress, idle
    partial = False                          # stopped at the first screen: there may be more

    def search() -> list[Screen]:
        nonlocal partial

        def found(s: Screen) -> None:
            log(f"\nfound {s.name} ({s.ppm:+.1f} ppm)")

        log("looking for screens...")
        out = finder.more(found) if finder.unfinished else \
            finder.sweep(everything=everything, found=found)
        partial = finder.unfinished
        sys.stderr.write("\n")
        return out

    steady(radio, log)
    known = first and not pick and not everything       # known: it was just measured
    if known:
        log("looking for screens...")
        screens, partial = nearest(finder, log)
        if partial:
            log("\nthere may be more screens: "
                + ("press More screens" if sidebar else "--full-search lists them all first"))
        if screens and not screens[0].has_picture:
            log("no clear picture anywhere: an empty page, copy-protected video, a device that is no "
                "screen, or too faint from here. Showing the likeliest one")
    else:
        screens = search()
    number(screens)
    while not screens:
        known = False
        log("no screen found. Move the antenna closer to the screen's cable, or say what it is "
            "with --mode and where it leaks with --freq.")
        if sidebar is None or max_seconds is not None:
            return None
        sidebar.say("no screen found: move the\nantenna, then Find screens")
        for s in sinks:
            if hasattr(s, "nothing"):
                s.nothing()
        while not ((asked := sidebar.take()) and asked.what == "search"):
            if not alive():
                return None                  # window closed
            time.sleep(0.05)
        screens = search()
        number(screens)
    at = 0 if known else min(pick, len(screens)) - 1 if pick else choose(screens, keys, log)
    if at is None and len(screens) > 1:
        at, known = with_a_picture(finder, screens, log), True
    at = at or 0
    shown = Shown(finder, screens[at])
    if known:
        shown.heard = dict(shown.screen.sightings)

    end = None if max_seconds is None else time.monotonic() + max_seconds
    watch = Watch()
    before: tuple[int, float] | None = None
    moved = few = False
    todo: Request | None = None
    gone: list[Screen] = []                  # in the list, but silent when last listened for
    ppm_ok: list[tuple[Screen, float]] = []  # the screens' clocks when a band last worked
    hand_ok = None                           # and the band then, if set by hand

    def longest() -> float:
        return max_s or average_for(shown.at.detail, radio.rate_sps)

    def tell() -> None:
        if sidebar is not None:
            sidebar.tuned(Tuning(
                radio.freq_hz, shown.at.harmonic, shown.at.gain_db, shown.marks(), finder.low,
                finder.high, radio.max_gain_db, longest(), names(screens), at,
                automatic=shown.by_hand is None, partial=partial))

    def act(asked: Request) -> None:
        """Does what the user wants, up to showing the picture again."""
        nonlocal screens, at, shown, watch, before, known
        known = asked.what == "measure"
        if asked.what == "harmonic":
            shown.go(int(asked.value))
        elif asked.what == "gain":
            shown.go(shown.at.harmonic, asked.value)
        elif asked.what == "automatic":
            shown.by_hand = None
        elif asked.what == "measure":
            shown.survey(everything=True)
        elif asked.what in ("screen", "search"):
            place = int(asked.value)
            if asked.what == "search":       # stays with the screen on show, if it is still there
                old, listed = shown.screen, screens
                screens = search() or screens
                number(screens, listed)
                place = next((i for i, s in enumerate(screens) if same(s, old)), 0)
            at = place
            shown = Shown(finder, screens[at])
        if asked.what in ("harmonic", "gain"):
            shown.by_hand = finder.visit(shown.screen, shown.by_hand)
        watch, before = Watch(), None

    def look_again() -> bool:
        """The screen on show is silent: a new search, in case it was switched off or changed to
        another mode. Back to it as soon as it is heard. Otherwise on to one that was not there before,
        or was gone too: a monitor may change its mode back. The first with a clear picture, or else
        the clearest. Is one of them there."""
        nonlocal screens, at, shown, partial
        old, new = shown.screen, []
        log(f"{old.name} is gone, looking for all screens")
        gone[:] = [o for o in gone if any(o is s for s in screens) and o is not old]
        stayed = [o for o in screens if not any(o is g for g in gone)]
        for s in finder.again(old):
            if s is old:
                return shown.survey(True)
            if not any(same(s, o) for o in stayed) and finder.survey(s, hasty=True):
                new.append(s)
                if finder.is_clear(s):
                    break
        else:
            for s in new:
                finder.closer(s)
            new = [s for s in new if s.has_picture]
        # a neighbour's screen may be clear too: only leave once the old one is silent everywhere
        if new and shown.survey(True):
            return True
        partial = finder.unfinished
        if not new:
            return False
        listed = screens
        screens = [*(o for o in listed if o is not old and not any(same(s, o) for s in new)), *new, old]
        gone.append(old)
        number(screens, listed)
        at = screens.index(max(new, key=lambda s: s.best.detail))
        shown = Shown(finder, screens[at])
        shown.heard = dict(shown.screen.sightings)
        return True

    def follow(tone_hz: float, harmonic: int, centre_hz: float) -> None:
        """The clock of the radio drifts while it warms up, and all screens seem to drift with it.
        centre_hz: where the picture's tone was heard. Not radio.freq_hz: while slices are joined
        the radio is beside it, and the screens took a clock that far off (ppm in the thousands)."""
        clock = (centre_hz + tone_hz) / harmonic
        by = (clock / shown.screen.timing.pixel_clock_hz - 1) * 1e6 - shown.screen.ppm
        if abs(by) > FOLLOW_PPM:
            return                          # no warming radio jumps like that: a wrong tone
        for s in {id(s): s for s in (*screens, *finder.screens)}.values():
            s.ppm += by

    def wish() -> Request | None:
        """What the user typed or clicked, but for what needs no new start."""
        nonlocal max_s
        n = keys.number()
        if n and n <= len(screens) and n - 1 != at:
            return Request("screen", n - 1)
        asked = sidebar.take() if sidebar is not None else None
        if asked and asked.what == "average":
            max_s = asked.value
            tell()
            return None
        return asked

    while True:
        try:
            asked, todo = todo, None
            if asked:
                act(asked)
            s = shown.screen
            heard = shown.by_hand is not None or known or shown.survey(moved, few=few)
            if not heard:
                lost = True
                heard = look_again()
                s = shown.screen
        except Interrupted:
            sys.stderr.write("\n")
            known, todo = False, wish()
            continue
        sys.stderr.write("\n")
        few, lost = False, not heard
        if lost:
            log(f"can't hear {s.name} any more, looking again")
            if end is not None and time.monotonic() > end:
                return s
            todo = wish()
            continue
        moved = known = False
        best = shown.at
        now = (best.harmonic, best.gain_db)
        watch.picked(better=now != before, promised=best.detail or 0.0)
        before = now
        log(f"showing {describe(s)}, gain {best.gain_db:.0f}" if shown.by_hand is None else
            f"showing {s.name} at {best.freq_hz / 1e6:.1f} MHz, gain {best.gain_db:.0f} (set by hand)")
        fit(sinks, s)
        start = None
        if finder.last is not None and finder.last[0] is best and radio.freq_hz == best.freq_hz:
            start = best.tone_hz, finder.last[1]        # still tuned in: carry on from there
        else:
            radio.tune(best.freq_hz, best.gain_db)
        finder.last = None
        tell()
        why: list[Request | str | bool] = []
        learnt: list[float | None] = [None]
        pace = Pace()

        def stop(folder, why=why, learnt=learnt, watch=watch, pace=pace,
                 by_hand=shown.by_hand is not None, harmonic=best.harmonic) -> bool:
            asked = wish()
            folder.max_n = longest() / folder.beat_s
            # only while it is surely this screen: noise would lead anywhere
            if folder.locked and (proven(folder.detail, folder.looked_s) if folder.looks else
                                  watch.usual and watch.faint_since is None):
                follow(folder.start.rider.tone, harmonic, folder.freq)
            if folder.looks and folder.detail != learnt[0]:
                learnt[0] = folder.detail
                shown.learn(folder.detail, folder.looked_s)
                tell()
            reason = asked or ("" if by_hand else watch.again(folder))
            if not reason and radio.lower_rates(radio.rate_sps) and (
                    radio.torn() or (radio.own_rate and pace.late(radio.dropped_s))):
                reason = SLOWER
            if reason:
                why[:] = [reason, folder.locked]
            return bool(why)

        left = None if end is None else max(0.0, end - time.monotonic())
        try:
            run_clear(config_for(s, base, radio.rate_sps), radio, sinks, radio.freq_hz,
                      max_s=longest(), max_seconds=left, log=log, stop=stop, start=start)
        except ValueError as e:              # a band the screen's clock no longer fits: never close
            log(f"can't show {best.freq_hz / 1e6:.1f} MHz ({e}): back to the last one that worked")
            for o, ppm in ppm_ok:
                o.ppm = ppm
            shown.by_hand, known = hand_ok, hand_ok is not None
            continue
        ppm_ok = [(o, o.ppm) for o in {id(o): o for o in (*screens, *finder.screens)}.values()]
        hand_ok = shown.by_hand
        if not why and radio.stopped and alive() and (left is None or time.monotonic() < end):
            if time.monotonic() - watch.began < 10:
                raise RadioStopped
            known = True                     # once it may have been a hiccup
            continue
        if not why:
            return s                         # window closed or time is up
        if isinstance(why[0], Request):
            todo = why[0]
        elif why[0] == SLOWER:
            rate, known = radio.lower_rates(radio.rate_sps)[0], True
            log(slowed(radio.rate_sps, rate, radio.torn()))
            radio.change_rate(rate)
            seen = [v for s in (*screens, *finder.screens) for v in s.sightings.values()]
            seen += [*shown.heard.values(), *shown.old.values(), *filter(None, [shown.by_hand])]
            for v in {id(v): v for v in seen}.values():     # as far beside the tone as suits the rate
                v.freq_hz, v.tone_hz = v.freq_hz + v.tone_hz + BESIDE * rate, -BESIDE * rate
        else:
            log(f"{why[0]}: picking the frequency again")
            if why[0] == Watch.JUMPS:
                s.restless.add(best.harmonic)
            moved = why[0] in (Watch.FADED, Watch.WORSE, Watch.STRONGER, Watch.JUMPS)
            few = bool(why[1]) and why[0] == Watch.FADED


def waited(sinks: list, seconds: float, why: str) -> bool:
    """Says why on the windows and keeps them answering meanwhile. False: one was closed."""
    end = time.monotonic() + seconds
    while True:
        for s in sinks:
            if hasattr(s, "note"):
                s.note(why)
        if not all([not hasattr(s, "poll") or s.poll() for s in sinks]):
            return False
        if time.monotonic() >= end:
            return True
        time.sleep(0.05)


def run_fixed(cfg: LiveConfig, open_source: Callable, sinks: list, freq_hz: float,
              gain_db: float | None, max_s: float = 30.0, max_seconds: float | None = None,
              log=None, rates: tuple[float, ...] = (), keep: bool = False) -> None:
    """One frequency, said by the user, who can go to other multiples and gains in the sidebar.
    open_source: (freq_hz, gain_db, rate) -> source. gain_db None: a recording, which stays where it is.
    rates: the lower ones to go to, one by one, when the radio loses signal by itself or, unless the
    user chose the rate (keep), when the computer can't follow."""
    sidebar, clock = sidebar_of(sinks), cfg.pixel_clock_hz
    timing = Timing(cfg.width, cfg.height, cfg.h_total, cfg.v_total, clock / cfg.h_total / cfg.v_total)
    name = f"{cfg.width}x{cfg.height}@{timing.refresh_hz:.0f}"
    low, high = min(100e6, freq_hz), max(1000e6, freq_hz)
    clear: dict[int, float] = {}         # detail of the picture at each multiple shown so far
    end = None if max_seconds is None else time.monotonic() + max_seconds
    say = log or (lambda m: print(m, flush=True))
    worked = lost = False                # the radio gave a picture once, and then stopped by itself
    patience = LOOK_AGAIN_S
    while True:
        harmonic = max(1, round(freq_hz / clock))

        def tell(harmonic=harmonic, freq_hz=freq_hz, gain_db=gain_db) -> None:
            if sidebar is not None:
                every = sorted({*multiples(timing, low, high), harmonic})
                marks = [Mark(h, h * clock, detail=clear.get(h)) for h in every]
                sidebar.tuned(Tuning(freq_hz, harmonic, gain_db, marks,
                                     low, high, longest_s=max_s,
                                     screens=[name]))

        asked: list[Request] = []
        again: list[str] = []
        opened: list = []
        pace, began = Pace(), time.monotonic()

        def stop(folder, asked=asked, tell=tell, harmonic=harmonic, again=again, pace=pace, began=began,
                 opened=opened, lower=rates, waits=patience, live=gain_db is not None) -> bool:
            nonlocal max_s
            if folder.looks and proven(folder.detail, folder.looked_s) != clear.get(harmonic):
                clear[harmonic] = proven(folder.detail, folder.looked_s)
                tell()
            wish = sidebar.take() if sidebar is not None else None
            if wish and wish.what == "average":
                max_s = wish.value
                folder.max_n = max_s / folder.beat_s
                tell()
            elif wish:
                asked[:] = [wish]
            elif lower and opened[0].torn():
                again[:] = [SLOWER, "torn"]
            elif lower and not keep and pace.late(opened[0].dropped_s):
                again[:] = [SLOWER]
            elif folder.unsure and not folder.locked and folder.quality < NOTHING \
                    and live and time.monotonic() - began > waits:
                again[:] = ["no picture yet: looking for the screen's tone again"]
            return bool(asked or again)

        tell()
        try:
            source = open_source(freq_hz, gain_db, cfg.rate_sps)
        except ConnectionError:
            if not lost:
                raise                        # it never worked
            if not waited(sinks, RETRY_S, "the radio stopped. Is it still plugged in?"):
                return
            continue
        opened.append(source)
        try:
            # a recording read flat out counts its own seconds, not ours
            left = max_seconds if gain_db is None or end is None else max(0.0, end - time.monotonic())
            worked |= run_clear(cfg, source, sinks, freq_hz, max_s=max_s, max_seconds=left, log=log,
                                stop=stop) is not None
        finally:
            source.close()
        if again:
            if again[0] == SLOWER:
                say(slowed(cfg.rate_sps, rates[0], len(again) > 1))
                cfg = replace(cfg, rate_sps=rates[0])
                freq_hz = harmonic * clock + BESIDE * rates[0]
                rates = rates[1:]
            else:
                patience *= 2                    # a faint picture needs a long average: less often
                say(again[0])
            continue
        if not asked:
            # with a window only: without one nobody can see that it waits
            lost = worked and getattr(source, "stopped", False) \
                and any(hasattr(s, "poll") for s in sinks)
            if not lost or (end is not None and time.monotonic() >= end):
                return
            say("the radio stopped: starting it again")
            if not waited(sinks, RETRY_S, "the radio stopped: starting it again"):
                return
            continue
        lost = False
        if asked[0].what == "harmonic":
            freq_hz = asked[0].value * clock + BESIDE * cfg.rate_sps
        elif asked[0].what == "gain":
            gain_db = asked[0].value


def previews(finder: Finder, screens: list[Screen], seconds: float = 4.0) -> list[np.ndarray]:
    """A small picture of each screen, from its best frequency, to tell them apart by eye."""
    out = []
    for s in screens:
        keep: list[np.ndarray] = []

        class Last:
            def show(self, g: np.ndarray, keep=keep) -> bool:
                keep[:] = [g]
                return True

        finder.radio.tune(s.best.freq_hz, s.best.gain_db)
        run_clear(config_for(s, LiveConfig(), finder.radio.rate_sps), finder.radio, [Last()],
                  finder.radio.freq_hz, max_seconds=seconds, log=lambda m: None)
        out.append(keep[0] if keep else np.zeros((s.timing.height, 8), np.uint8))
    return out
