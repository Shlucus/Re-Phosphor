"""Finds the screens that leak within reach, without being told what they are.

A leak is an exact multiple of the screen's pixel clock, so near every multiple there is a steady
tone (the average of the picture) with copies one line rate apart. Both are far easier to find than
the picture: a third of a second is enough where the picture itself takes many. For every video
timing we know, the finder adds up the spectrum where the tone and its copies would be, over the few
ppm that crystals differ by. Those few ppm are also what tells two screens of the same kind apart,
and what recognises a screen again after moving.

A strong tone does not mean a visible picture: at some multiples hardly more than the blanking leaks.
So the best frequency is chosen by folding half a second at each and measuring how much detail inside
the picture two independent halves agree on, against the noise.

Most of the time goes into changing frequency and listening, so the sums for one frequency always run
while the radio is already at the next, and nothing is listened to twice that was kept."""

from __future__ import annotations

import math
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
from typing import NamedTuple

import numpy as np
from scipy.fft import fft, ifft, next_fast_len
from scipy.ndimage import convolve1d

from rephos.live.folder import active_view, cu8_to_complex
from rephos.live.mode import CLEAR, COMMON_MODES, Timing, known_timings
from rephos.live.still import (
    CarrierFinder,
    Notch,
    StillFolder,
    find_steady_blanking,
    hann,
    inside,
)

COPIES = 4              # line-rate copies looked at on either side of the tone
SURE = 8.0              # tone scores: chance and other devices nearly always stay below this
MAYBE = 6.0             # worth remembering: two of these at the same clock are not chance
SAME_PPM = 1.5          # sightings closer than this are one screen
EDGE = 0.46             # part of the sample rate, either side, that radios pass well
GHOST = 4.6             # nepers of power (20 dB): so much weaker right beside a tone is its own skirt
PLENTY = 4.0            # detail that makes a better frequency not worth looking for
BESIDE = 0.08           # radios are noisy at their exact centre: tune this far next to a tone
THROUGH = 0.8, 0.25     # share of the multiples that come through close by, and far away
MIDDLE_HZ = 420e6       # a leak is most likely to carry far around here
TONE_S = 0.3            # a tone and its copies stand out in this much signal
LOOK_S = 0.5            # and the detail of the picture is known to about 0.05 in this much
ROUGH = 0.025           # / seconds of listening: how far chance moves the detail
COMPARED_HZ = 1.5e6     # either side of the tone: see compared()
PICTURE = 0.12          # detail that says picture even after a short look
FAINT = 1.0             # below this detail that is too rough to choose by, so the best ones get
SURE_OF = 5.0           # times what chance does: fewer is no picture yet, see believed()
LOUD = 2.0              # times the power of the terms further in: another transmitter, see alone()
RESTLESS = 0.25         # what it is worth where the picture could not be held still
FIFTH = 0.3             # what detail at every fifth multiple is worth
READS = 0.4             # detail that is readable within seconds: enough to show a screen at once
CLOSER = ((2.0, 6), (5.0, 2))       # (seconds, how many): longer looks, until one is clearly best


@dataclass
class Sighting:
    """One screen at one multiple of its pixel clock."""

    harmonic: int
    freq_hz: float                  # where the radio was tuned
    tone_hz: float                  # from there
    score: float
    power: float = 0.0              # of the tone over the noise, in nepers
    gain_db: float = 0.0
    detail: float | None = None     # picture against noise after one second; None: not measured
    looked_s: float = 0.0           # how long that was measured, 0: not known


@dataclass
class Screen:
    name: str
    timing: Timing
    ppm: float                      # of its pixel clock as this radio sees it: its fingerprint
    sightings: dict[int, Sighting] = field(default_factory=dict)
    others: list[str] = field(default_factory=list)     # modes with the same totals
    twice: bool = False             # still there on a second listen
    chased: bool = False            # looked for at other multiples after one clear tone
    number: int = 1                 # among those with the same name
    restless: set[int] = field(default_factory=set)     # multiples where the picture kept jumping

    @property
    def pixel_clock_hz(self) -> float:
        return self.timing.pixel_clock_hz * (1 + self.ppm * 1e-6)

    @property
    def score(self) -> float:
        return max((s.score for s in self.sightings.values()), default=0.0)

    @property
    def best(self) -> Sighting:
        """Most picture detail; where none was measured, the clearest tone. Every fifth multiple leaks
        little more than the frame around the picture, which rings into it and passes for detail."""
        def worth(s: Sighting) -> float:
            return (s.detail or 0.0) * (1.0 if s.harmonic % 5 else FIFTH) \
                * (RESTLESS if s.harmonic in self.restless else 1.0)

        return max(self.sightings.values(), key=lambda s: (s.detail is not None, worth(s), s.score))

    @property
    def has_picture(self) -> bool:
        """Other devices and empty pages mostly stay under this, the more so the longer the look."""
        s = self.best
        return (s.detail or 0.0) >= min(PICTURE, 3 * ROUGH / (s.looked_s or LOOK_S))

    @property
    def seconds_to_clear(self) -> float:
        """Infinite where the detail is no more than chance: with no picture it falls on either side
        of zero, so the lowest one shows how far chance goes."""
        d = self.best.detail or 0.0
        chance = -min((s.detail for s in self.sightings.values() if s.detail is not None), default=0.0)
        if self.best.looked_s > LOOK_S:
            chance = ROUGH / self.best.looked_s
        return CLEAR / d if d > max(0.0, 2 * chance) else math.inf


class Tone(NamedTuple):
    hz: float                       # from the tuned frequency
    ppm: float
    score: float                    # how surely it is a leak; the same for all strong ones
    power: float                    # over the noise, in nepers


class Spectrum:
    """Log power over the local noise floor, for looking up many tones at once."""

    def __init__(self, x: np.ndarray, fs: float) -> None:
        n = next_fast_len(len(x))
        z = fft(x * hann(len(x)), n)
        p = z.real ** 2 + z.imag ** 2
        self.fs, self.n, self.df = fs, n, fs / n
        self.plain = p
        wide = max(1, round(6 / self.df) | 1)      # a tone may wander a little while we listen
        if wide > 1:
            p = convolve1d(p, np.full(wide, 1 / wide, np.float32), mode="wrap")
        cell = max(64, int(3000 / self.df))
        cells = n // cell
        # with neighbours averaged already, every second one says the same
        floor = np.median(p[:cells * cell].reshape(cells, cell)[:, ::min(2, wide)], axis=1)
        floor = convolve1d(floor, np.ones(5) / 5, mode="wrap") + 1e-30
        # and straight lines from the middle of one cell to the next
        at = np.arange(cell, dtype=np.float32) / cell
        lines = floor[:-1, None] + np.diff(floor)[:, None] * at
        first = cell // 2
        ratio = np.empty(n, np.float32)
        ratio[:first] = p[:first] / floor[0]
        middle = slice(first, first + lines.size)
        np.divide(p[middle], lines.ravel(), out=ratio[middle], casting="same_kind")
        ratio[middle.stop:] = p[middle.stop:] / floor[-1]
        ratio += 1e-9
        # one very strong tone must not pass for a row of copies
        self.power = np.log(ratio, out=ratio)
        self.level = np.minimum(self.power, 4.0)

    def tones(self, freq_hz: float, timing: Timing, harmonic: int, ppm: float, span_ppm: float,
              only: float | None = None) -> list[Tone]:
        """The leaks of this timing, one per screen, best first.
        only: just the best one within this many ppm of the middle."""
        carrier = harmonic * timing.pixel_clock_hz
        middle = carrier * (1 + ppm * 1e-6) - freq_hz
        span = min(span_ppm * 1e-6 * carrier, 0.48 * timing.line_rate)
        half = max(8, int(span / self.df))
        tone = middle + np.arange(-half, half + 1) * self.df
        line = timing.line_rate * (freq_hz + tone) / carrier
        total, used = np.zeros(len(tone), np.float32), 0
        for m in range(-COPIES, COPIES + 1):
            f = tone + m * line
            if f[0] < -EDGE * self.fs or f[-1] > EDGE * self.fs:
                continue
            total += self.level[np.rint(f / self.df).astype(np.intp)]       # below 0: from the end
            used += 1
        if used < 4:
            return []
        mid = np.median(total)
        # a narrow span around a known screen has too few places to know the spread from
        spread = max(1.4826 * float(np.median(np.abs(total - mid))), 0.8 * math.sqrt(used))
        score = (total - mid) / spread
        if only is not None:
            score[np.abs(tone - middle) > max(only * 1e-6 * carrier, 2 * self.df)] = -np.inf
        power = self.power[np.rint(tone / self.df).astype(np.intp)]
        out: list[Tone] = []
        # the frame rate puts weaker copies beside every tone: they are not other screens
        beside = 25 * timing.refresh_hz
        while len(out) < (4 if only is None else 1):
            top = float(score.max())
            if top < MAYBE:
                break
            # up close everything around the tone scores well: the tone itself is the strongest
            i = int(np.where(score > 0.7 * top, power, -np.inf).argmax())
            out.append(Tone(float(tone[i]), ((freq_hz + float(tone[i])) / carrier - 1) * 1e6,
                            float(score[i]), float(power[i])))
            near = np.abs(tone - tone[i])
            off = np.abs(near / timing.refresh_hz - np.rint(near / timing.refresh_hz))
            copy = off * timing.refresh_hz < 4 + 2 * self.df
            weak = (score < 0.7 * score[i]) | (power < power[i] - GHOST)
            score[(near < 12) | (near < beside) & (copy | weak)] = -np.inf
        return out


def _promise(s: Sighting) -> tuple:
    """Order to measure in. With 10 bits per pixel, every fifth multiple of the pixel clock has a
    strong steady tone and hardly any picture."""
    return s.harmonic % 5 == 0, -(s.detail or 0.0), -s.power


def _total(s: Screen) -> float:
    return sum(x.score for x in s.sightings.values())


def _echo(s: Screen, of: Screen) -> bool:
    """Only ever seen right beside a far stronger screen, or whole frame-rate steps away from a
    stronger one: the picture itself puts tones there. Another screen may sit on such a step at one
    multiple, hardly at all of them."""
    def beside(a: Sighting, b: Sighting) -> bool:
        off = abs(a.freq_hz + a.tone_hz - b.freq_hz - b.tone_hz)
        frames = off / of.timing.refresh_hz
        step = off < of.timing.line_rate / 2 and abs(frames - round(frames)) * of.timing.refresh_hz < 10
        return off < 1500 and b.power > a.power + GHOST or step and b.power > a.power + 2
    return s is not of and all(any(beside(a, b) for b in of.sightings.values())
                               for a in s.sightings.values())


def _double(s: Screen, of: Screen) -> bool:
    """The same tones at a whole fraction of the line rate, and that rate explains them too. A
    screen with the fast lines would leave its slow reading without every second copy."""
    if _whole(s.timing.line_rate / of.timing.line_rate) < 2:
        return False
    tones = [(b.freq_hz + b.tone_hz, b.score) for b in of.sightings.values()]
    return all(any(abs(a.freq_hz + a.tone_hz - f) < SAME_PPM * 1e-6 * f and score > 0.8 * a.score
                   for f, score in tones) for a in s.sightings.values())


@dataclass(frozen=True)
class Hop:
    freq_hz: float
    targets: tuple[tuple[str, int], ...]     # (mode, multiple) inside this window


def reach(timing: Timing, fs: float, edge: float = EDGE) -> float:
    """How far the tone may sit from the tuned frequency with enough of its copies in view."""
    return edge * fs - 2.2 * timing.line_rate


def _whole(ratio: float) -> int:
    """The whole number that `ratio` is, 0 if it is not one."""
    return round(ratio) if abs(ratio / max(1, round(ratio)) - 1) < 1e-4 else 0


def multiples(timing: Timing, low_hz: float, high_hz: float) -> list[int]:
    """Usable multiples of the pixel clock. The data's own spectrum is empty at every tenth."""
    clock = timing.pixel_clock_hz
    return [h for h in range(max(1, math.ceil(low_hz / clock)), int(high_hz / clock) + 1) if h % 10]


def _by_promise(timing: Timing, low_hz: float, high_hz: float) -> list[int]:
    """The multiples to look at first. Low ones leak little and need a long antenna, high ones fade
    in cables and walls; every fifth has a tone at best."""
    clock = timing.pixel_clock_hz
    return sorted(multiples(timing, low_hz, high_hz),
                  key=lambda h: (h % 5 == 0, abs(math.log(h * clock / MIDDLE_HZ))))


def plan(timings: dict[str, Timing], fs: float, low_hz: float, high_hz: float,
         edge: float = EDGE) -> list[Hop]:
    """The frequencies that show every multiple of every timing, in the order in which a screen
    turns up soonest. Close by most multiples come through and one look at every timing is best,
    far away few do and it takes many: as likely both, so what one of them has little left to
    gain from, the other decides."""
    keys = [(n, h) for n, t in timings.items() if reach(t, fs, edge) > 0
            for h in multiples(t, low_hz, high_hz)]
    if not keys:
        return []
    at = np.array([h * timings[n].pixel_clock_hz for n, h in keys])
    near = np.array([reach(timings[n], fs, edge) for n, _ in keys])
    names = {n: i for i, n in enumerate(dict.fromkeys(n for n, _ in keys))}
    of = np.zeros((len(keys), len(names)), np.float32)
    of[np.arange(len(keys)), [names[n] for n, _ in keys]] = 1
    weight = np.array([1.0 if n in COMMON_MODES else 0.25 for n in names])
    centres = np.unique(np.rint(np.concatenate([at + BESIDE * fs, at - BESIDE * fs]) / 1e4) * 1e4)
    off = np.abs(centres[:, None] - at[None])
    inside = (off < near[None]) & (off > 2e4)                  # not on the radio's own centre
    # low multiples leak little and need a long antenna, high ones fade in cables and walls
    good = np.array([0.3 if h % 5 == 0 else 1.0 for _, h in keys]) / (1 + np.log(at / MIDDLE_HZ) ** 2)
    ways = [np.log1p(-share * good) for share in THROUGH]      # that a look shows nothing
    gains = [(inside * w).astype(np.float32) @ of for w in ways]        # (centres, timings)
    missed = [np.zeros(len(names)) for _ in ways]
    left = np.ones(len(keys), bool)
    owner = np.array([names[n] for n, _ in keys])
    # what each centre adds for each timing. A hop changes that for its own few timings only
    adds = [(1 - np.exp(g)) * weight for g in gains]
    hops: list[Hop] = []
    while left.any():
        i = int(sum(a.sum(1) for a in adds).argmax())
        hit = inside[i] & left
        if not hit.any():
            break
        left[hit] = False
        mine = np.unique(owner[hit])
        for w, g, m, a in zip(ways, gains, missed, adds, strict=True):
            m += w[hit] @ of[hit]
            g[:, mine] -= (inside[:, hit] * w[hit]).astype(np.float32) @ of[np.ix_(hit, mine)]
            a[:, mine] = (1 - np.exp(g[:, mine])) * (weight[mine] * np.exp(m[mine]))
        hops.append(Hop(float(centres[i]), tuple(keys[j] for j in np.flatnonzero(inside[i]))))
    return hops


def _new_looks(hops: list[Hop]) -> list[int]:
    """For every hop: how many looks every timing has had after it, where that just went up, or 0."""
    total = Counter(n for hop in hops for n in {n for n, _ in hop.targets})
    seen: Counter[str] = Counter()
    out, before = [], 0
    for hop in hops:
        seen.update({n for n, _ in hop.targets})
        now = min((seen[n] for n in total if seen[n] < total[n]), default=max(total.values(), default=0))
        out.append(now if now > before else 0)
        before = max(now, before)
    return out


def tune_clear(radio, freq_hz: float, gain_db: float, seconds: float = 0.1) -> tuple[bytes, float]:
    """Tunes to freq_hz, with less gain than that if the radio is overloaded there. Gives the samples
    it was told by, and the gain."""
    while True:
        radio.tune(freq_hz, gain_db)
        start = radio.read(seconds)
        b = np.frombuffer(start, np.uint8)
        if gain_db <= 10 or len(b) == 0 or np.mean((b == 0) | (b == 255)) < 0.003:
            return start, gain_db
        gain_db = max(10.0, gain_db - 8)


def _listen(radio, freq_hz: float, gain_db: float, seconds: float) -> tuple[np.ndarray, float]:
    """Samples at freq_hz, with less gain if the radio is overloaded there."""
    start, gain_db = tune_clear(radio, freq_hz, gain_db, min(seconds, 0.1))
    rest = radio.read(seconds - 0.1) if seconds > 0.1 else b""
    return cu8_to_complex(start + rest), gain_db


class Finder:
    def __init__(self, radio, timings: dict[str, Timing] | None = None, gain_db: float | None = None,
                 ppm: float = 100.0, low_hz: float = 100e6, high_hz: float = 1000e6,
                 log: Callable[[str], None] | None = None) -> None:
        self.radio = radio
        self.timings = timings or known_timings()
        self.gain = radio.max_gain_db if gain_db is None else gain_db
        self.ppm = ppm
        self.edge = min(EDGE, getattr(radio, "edge", EDGE))
        self.low = max(low_hz, getattr(radio, "low_hz", 0))
        self.high = min(high_hz, getattr(radio, "high_hz", math.inf))
        self.log = log or (lambda m: None)
        if radio is not None and not any(multiples(t, self.low, self.high) for t in self.timings.values()
                                         if reach(t, radio.rate_sps, self.edge) > 0):
            raise ValueError("nothing can be found between "
                             f"{self.low / 1e6:.0f} and {self.high / 1e6:.0f} MHz "
                             f"with {radio.rate_sps / 1e6:g} MS/s")
        self.screens: list[Screen] = []
        self.last: tuple[Sighting, np.ndarray] | None = None    # the newest look at a best frequency
        self._going: Iterator[None] | None = None       # a sweep that stopped at a screen
        self._over = False                  # it ended, but another() has not said so yet
        self._looks = 0                     # that every common mode has had
        self._offered: list[Screen] = []
        self._duds: list[Screen] = []       # offered, but no picture
        self.roots = {n: self._root(t) for n, t in self.timings.items()}
        # Kept, not opened where it is used: a sweep that stopped half way may be thrown away at any
        # moment, and must not wait for threads then
        self._beside = ThreadPoolExecutor(2)

    def _wait(self, job: Future):
        """Its result. Whoever set the radio's idle() hears from us meanwhile."""
        while self.radio.idle is not None and not job.done():
            self.radio.idle()
            wait([job], 0.03)
        return job.result()

    def _root(self, t: Timing) -> str | None:
        """The mode with the same lines and a clock 2 to 4 times slower. Every tone of `t` is one
        of its tones too, so that one is assumed until its own tones turn out to be missing."""
        slow = [(o.pixel_clock_hz, n) for n, o in self.timings.items()
                if abs(o.line_rate / t.line_rate - 1) < 2e-5
                and _whole(t.pixel_clock_hz / o.pixel_clock_hz) in (2, 3, 4)]
        return min(slow)[1] if slow else None

    # -- which screens are there -------------------------------------------------------------------

    def sweep(self, seconds: float = TONE_S, each: int = 4,
              found: Callable[[Screen], None] | None = None, everything: bool = False) -> list[Screen]:
        """The screens in reach, from a new search. The rarer modes are only looked for when no
        common one is there, or with `everything`."""
        self._restart(seconds, each, everything)
        while self._going is not None:
            self.more(found, thorough=True)
        self.screens = self.confirmed()
        return self.screens

    def _restart(self, seconds: float = TONE_S, each: int = 4, everything: bool = False) -> None:
        self.screens, self._duds, self._looks, self._over = [], [], 0, False
        self._going = self._hops(seconds, each, everything)

    def again(self, gone: Screen) -> Iterator[Screen]:
        """A new search because `gone` can't be heard any more: the screens as they turn up, `gone`
        itself when it is there again. It is listened for in between, so that it need not wait for
        its turn. Ends once every common mode was looked at twice."""
        likely = sorted(gone.sightings.values(), key=_promise)[:3]
        self._restart()
        told: list[Screen] = []
        n, more = 0, True
        while more:
            more = self._looks < 2 and self._next() is not None
            n += 1
            back = False
            if likely and n % 8 == 0:
                heard: dict[int, Sighting] = {}
                self._hear(likely[n // 8 % len(likely)].harmonic, gone, heard)
                back = any(s.score > SURE for s in heard.values())
            for s in self.confirmed():
                if any(s is o for o in told) or more and self._undecided(s):
                    continue
                told.append(s)
                if s.name == gone.name and abs(s.ppm - gone.ppm) < SAME_PPM:
                    back = True
                else:
                    yield s
            if back:
                yield gone
                return

    @property
    def unfinished(self) -> bool:
        """A search stopped before its end: more() goes on with it."""
        return self._going is not None

    def more(self, found: Callable[[Screen], None] | None = None, thorough: bool = False
             ) -> list[Screen]:
        """The screens in reach, going on with the search that another() began. It stops once every
        common mode was looked at twice, which shows nearly all screens; calling it again, or
        `thorough`, looks at the rest."""
        told = {id(s) for s in self.confirmed()}
        while (looks := self._next()) is not None:
            for s in self.confirmed():
                if found and id(s) not in told:
                    told.add(id(s))
                    found(s)
            if looks == 2 and self.confirmed() and not thorough:
                break
        return self.confirmed()

    def _next(self) -> int | None:
        """One frequency further. The number of looks every common mode has now had, only when it
        just went up (0: it did not); None at the end of the search."""
        going, self._going = self._going, None      # a search broken off in here can't go on
        looks = next(going, None) if going is not None else None
        if looks is not None:
            self._going = going
            self._looks = max(self._looks, looks)
        return looks

    def another(self, pause: bool = False) -> Screen | None:
        """The next screen, sweeping no further than it takes to find one. None: that was all, or
        with pause, every common mode was looked at twice and the search is still `unfinished`."""
        if self._going is None and not self._over:
            self._going, self._offered, self._looks = self._hops(TONE_S, 4, False), [], 0
        self._duds = list(self._offered)
        while True:
            if pause and self._looks >= 2:
                return None
            swept = self._over or self._next() is None
            new = [s for s in self.confirmed()
                   if not any(s is o or s.name == o.name and abs(s.ppm - o.ppm) < SAME_PPM
                              for o in self._offered) and (swept or not self._undecided(s))]
            self._over = swept and bool(new)
            if new:
                self._offered.append(max(new, key=lambda s: max(x.power for x in s.sightings.values())))
                return self._offered[-1]
            if swept:
                return None

    def _undecided(self, s: Screen) -> bool:
        """The mode with only every second (third, ...) line may turn out to fit just as well."""
        return any(_whole(s.timing.line_rate / o.timing.line_rate) > 1
                   and abs(o.ppm - s.ppm) < SAME_PPM and o.score > 0.7 * s.score for o in self.screens)

    def _hops(self, seconds: float, each: int, everything: bool) -> Iterator[int]:
        """Works through the plan and stops after every frequency, with what it showed in
        `screens`. The radio may be used for something else before going on. See _next()."""
        common = {n: t for n, t in self.timings.items() if n in COMMON_MODES or "-rb" not in n}
        rest = {n: t for n, t in self.timings.items() if n not in common}
        been: set[float] = set()
        for group, enough in ((common, each), (rest, max(2, each // 2))):
            hops = plan(group, self.radio.rate_sps, self.low, self.high, self.edge)
            new = _new_looks(hops)
            job, looks = None, 0
            for i, hop in enumerate(hops):
                self.log(f"looking at {hop.freq_hz / 1e6:.1f} MHz ({i + 1} of {len(hops)})")
                x, gain = _listen(self.radio, hop.freq_hz, self.gain, seconds)
                freq = self.radio.freq_hz
                if job is not None:
                    self._wait(job)
                    self._chase(been)
                    looks = max(looks, new[i - 1])
                    yield new[i - 1]
                    # far away only a few multiples get through: all the others too, before giving up
                    if looks >= enough and (group is rest or self._settled(everything)):
                        job = None
                        break
                been.add(hop.freq_hz)
                job = self._beside.submit(self.look, x, freq, gain, hop.targets)
            if job is not None:
                self._wait(job)
                self._chase(been)
                yield new[-1]
            self._again()
            yield 0
            # a rare mode is less likely than a picture that is too faint to be sure of
            if self.confirmed() and not everything:
                return

    def _settled(self, everything: bool) -> bool:
        """There is a screen, and not only ones without a picture."""
        return any(everything or all(s is not o for o in self._duds) for s in self.confirmed())

    def confirmed(self) -> list[Screen]:
        """Seen at several multiples, once so clearly that chance is out, or twice in a row."""
        ok = [s for s in self.screens if s.twice or s.score > 1.5 * SURE or
              len(s.sightings) > 1 and _total(s) > 2.4 * SURE]
        return sorted((s for s in ok if not any(_echo(s, o) or _double(s, o) for o in ok)),
                      key=lambda s: -s.score)

    def _chase(self, been: set[float]) -> None:
        """A clear tone seen only once so far: the likeliest other multiples of its clock tell
        right away whether it is a screen. Far away few get through, and the plan has them late."""
        clear = {id(s) for s in self.confirmed()}
        for s in [s for s in self.screens if s.score > SURE and not s.chased and id(s) not in clear]:
            s.chased = True
            new = [h for h in _by_promise(s.timing, self.low, self.high) if h not in s.sightings and
                   not any(abs(h * s.pixel_clock_hz - f) < self.radio.rate_sps / 2 for f in been)]
            for h in new[:8]:
                self._hear(h, s, s.sightings)
                if any(s is o for o in self.confirmed()):
                    break

    def _again(self) -> None:
        """A second listen for what one sweep leaves open: chance does not come back at the same
        clock. It is the only way to be sure of a mode with a single multiple in range."""
        clear = {id(s) for s in self.confirmed()}
        for s in list(self.screens):
            seen = sorted(s.sightings.values(), key=lambda x: -x.score)[:2]
            alone = len(multiples(s.timing, self.low, self.high)) == 1
            if id(s) in clear or not (alone or len(seen) > 1 and _total(s) > 1.8 * SURE):
                continue
            heard: dict[int, Sighting] = {}
            for x in seen:
                self._hear(x.harmonic, s, heard)
            s.twice = len(heard) == len(seen)

    def _hear(self, h: int, screen: Screen, into: dict[int, Sighting]) -> None:
        fs, f = self.radio.rate_sps, h * screen.pixel_clock_hz
        self.log(f"measuring {screen.name} near {f / 1e6:.0f} MHz")
        x, gain = _listen(self.radio, f + BESIDE * fs, self.gain, TONE_S)
        for t in Spectrum(x, fs).tones(self.radio.freq_hz, screen.timing, h, screen.ppm, 50.0,
                                       SAME_PPM) if len(x) else []:
            into[h] = Sighting(h, self.radio.freq_hz, t.hz, t.score, t.power, gain)

    def look(self, x: np.ndarray, freq_hz: float, gain_db: float,
             targets: Iterable[tuple[str, int]], fs: float | None = None) -> None:
        """Adds what one piece of signal shows to `screens`."""
        spec = Spectrum(x, fs or self.radio.rate_sps)
        hits = sorted(((tone.score, name, h, tone) for name, h in targets
                       for tone in spec.tones(freq_hz, self.timings[name], h, 0.0, self.ppm)),
                      reverse=True)
        hits = [hits[i] for i in self._finest(hits)]
        taken: list[tuple[Tone, Screen]] = []
        for _, name, h, tone in hits:
            if self.roots[name]:
                root = self.timings[self.roots[name]]
                h *= _whole(self.timings[name].pixel_clock_hz / root.pixel_clock_hz)
                name = self.roots[name]
            t = self.timings[name]
            twin = next((s for f, s in taken if abs(f.hz - tone.hz) < 12
                         or abs(f.hz - tone.hz) < 1500 and f.power > tone.power + GHOST), None)
            if twin is not None:             # one tone is one screen: the timing that fits it best
                if (t.h_total, t.v_total) == (twin.timing.h_total, twin.timing.v_total) \
                        and _whole(t.pixel_clock_hz / twin.timing.pixel_clock_hz) == 1 \
                        and name != twin.name and name not in twin.others:
                    twin.others.append(name)
                continue
            s = self._known(name, tone.ppm)
            faster = next((o for o in self.screens if self.roots[o.name] == name
                           and abs(o.ppm - tone.ppm) < SAME_PPM), None)
            if faster is not None:           # known already, by the clock it turned out to have
                taken.append((tone, faster))
                continue
            if s is None:
                s = Screen(name, t, tone.ppm)
                self.screens.append(s)
            old = s.sightings.get(h)
            if old is None or tone.score > old.score:
                s.sightings[h] = Sighting(h, freq_hz, tone.hz, tone.score, tone.power, gain_db)
                if s.score == tone.score:
                    s.ppm = tone.ppm
            taken.append((tone, s))

    def _finest(self, hits: list[tuple]) -> list[int]:
        """Best first, but where every second line-rate copy would do nearly as well, the mode that
        also explains the ones in between is the right one."""
        order = list(range(len(hits)))
        for i, (score, name, _, tone) in enumerate(hits):
            line = self.timings[name].line_rate
            for j in range(i + 1, len(hits)):
                other = self.timings[hits[j][1]].line_rate
                if abs(hits[j][3].hz - tone.hz) < 12 and hits[j][0] > 0.8 * score \
                        and _whole(line / other) > 1:
                    order.remove(j)
                    order.insert(order.index(i), j)
        return order

    def _known(self, name: str, ppm: float) -> Screen | None:
        return next((s for s in self.screens if (s.name == name or name in s.others)
                     and abs(s.ppm - ppm) < SAME_PPM), None)

    # -- where a screen is best seen ---------------------------------------------------------------

    def survey(self, screen: Screen, everything: bool = False, only: list[int] | None = None,
               hasty: bool = False) -> bool:
        """Measures the picture itself at the multiples of the screen's clock. Also the way to pick
        again after moving: only this screen's own multiples, near its own clock. False if it is
        gone. everything: also those that a good one makes needless. only: just these multiples.
        hasty: leaves a faint picture to closer()."""
        every = multiples(screen.timing, self.low, self.high)
        # the strongest ones known so far first: up close one of them is good enough
        known = [s.harmonic for s in sorted(screen.sightings.values(), key=_promise)
                 if s.harmonic in every and s.harmonic % 5][:3]
        order = only or known + sorted((h for h in every if h not in known), key=lambda h: h % 5 == 0)
        found: dict[int, Sighting] = {}
        clearest = np.zeros(0, np.complex64)
        done = 0

        def take(job: Future) -> None:
            nonlocal clearest
            s, x = self._wait(job)
            if s is not None:
                self.log(f"{s.freq_hz / 1e6:.1f} MHz: tone {s.score:.0f}, picture {s.detail:.2f}")
                if s.score > max((o.score for o in found.values()), default=0.0):
                    clearest = x
                found[s.harmonic] = s

        # the sums take longer than the listening on a small computer, and it has cores to spare
        jobs: deque[Future] = deque()
        try:
            for i, h in enumerate(order, 1):
                f = h * screen.pixel_clock_hz
                self.log(f"measuring {screen.name} near {f / 1e6:.0f} MHz ({i} of {len(order)})")
                x, gain = _listen(self.radio, f + BESIDE * self.radio.rate_sps, self.gain, LOOK_S)
                freq = self.radio.freq_hz
                while jobs and (jobs[0].done() or len(jobs) > 1):
                    take(jobs.popleft())
                    done += 1
                best = max(s.detail for s in found.values()) if found else 0.0
                if not everything and (best > 3 * PLENTY or done >= max(2, len(known))
                                       and self._enough(best, len(order) - done - len(jobs))):
                    break
                if len(x):
                    jobs.append(self._beside.submit(self._probe, x, h, freq, gain, screen))
            while jobs:
                take(jobs.popleft())
        finally:
            wait([j for j in jobs if not j.cancel()])       # stopped half way: they work on `screen`
        if not found or max(s.score for s in found.values()) < SURE:
            return False
        old, screen.sightings = screen.sightings, found
        if self._faster(screen, clearest):
            return self.survey(screen, everything, hasty=hasty)     # other multiples now: not `only`
        if screen.best.detail < (READS if hasty else FAINT):
            for h, s in old.items():        # a weak tone is not heard every time
                if h % 5 and s.detail is None and h not in found:
                    found[h] = replace(s, detail=0.0)
            if hasty:
                self._retime(screen)
            else:
                self.closer(screen)
            return True
        # a burst from something else can look like a picture once: the winner has to win twice
        checked: set[int] = set()
        while screen.best.harmonic not in checked:
            s = screen.best
            checked.add(s.harmonic)
            self.radio.tune(s.freq_hz, s.gain_db)
            before = s.detail
            x = cu8_to_complex(self.radio.read(LOOK_S))
            self.last = s, x
            self._wait(self._beside.submit(self._judge, x, s, screen))
            s.detail = min(s.detail, before)
        self._retime(screen)
        return True

    def _retime(self, screen: Screen) -> None:
        best = screen.best
        screen.ppm = ((best.freq_hz + best.tone_hz) / best.harmonic
                      / screen.timing.pixel_clock_hz - 1) * 1e6

    def is_clear(self, screen: Screen) -> bool:
        """After a hasty survey: is the picture good enough to show it without looking for better
        ones. Where the short looks only say that there is one, longer looks at the best few decide."""
        # a faster radio shows finer detail, so that it reads well though each part of it is fainter.
        # Live, on one page: 0.1 at 16 MS/s read far better than 1.7 at 2.5
        reads = READS * min(1.0, 2.5e6 / self.radio.rate_sps)
        found = screen.best.detail or 0.0
        if not reads / 2 <= found < READS:
            # two that are as good as far as a short look can tell: one of them may hardly hold a picture
            # (live, 720p: 0.45 at 595 MHz, 0.38 at 298, which was far better). At 2.5 MS/s any is fine
            if found >= READS > reads and sum((s.detail or 0.0) > found - 3 * ROUGH / LOOK_S
                                      for s in screen.sightings.values()) > 1:
                self._compare(screen, ((CLOSER[0][0], 2),))
                self._retime(screen)
            return found >= READS
        # the short look is good to ROUGH / LOOK_S only, and bands this faint may all be within that
        self._compare(screen, ((CLOSER[0][0], 3),) if screen.best.detail > 4 * ROUGH / LOOK_S else
                      ((CLOSER[0][0] / 2, 6), (CLOSER[0][0], 2)))
        self._retime(screen)
        return screen.best.detail >= reads

    def closer(self, screen: Screen) -> None:
        """Listens longer at the frequencies that could be the best one, and stays there. Far away
        the picture is fainter than what chance adds to a short look."""
        self._compare(screen)
        s = screen.best
        self.radio.tune(s.freq_hz, s.gain_db)
        x = cu8_to_complex(self.radio.read(LOOK_S))
        self.last = s, x
        self._follow(x, s, screen)
        self._retime(screen)

    def _compare(self, screen: Screen, looks: tuple[tuple[float, int], ...] = CLOSER) -> None:
        rough = ROUGH / LOOK_S
        for s in screen.sightings.values():
            if s.detail is None:             # heard by the sweep since
                s.detail = 0.0
        for seconds, most in looks:
            best = screen.best.detail
            close = sorted((s for s in screen.sightings.values() if s.detail > best - 3 * rough),
                           key=lambda s: -s.detail)[:most]
            if len(close) < 2 and screen.has_picture and looks is CLOSER:
                return
            known = {s.harmonic: (s.detail, s.looked_s) for s in close if s.looked_s > LOOK_S}
            jobs = []
            try:
                for i, s in enumerate(close, 1):
                    self.log(f"faint, a longer look at {s.freq_hz / 1e6:.0f} MHz ({i} of {len(close)})")
                    self.radio.tune(s.freq_hz, s.gain_db)
                    x = cu8_to_complex(self.radio.read(seconds))
                    if len(x):
                        jobs.append((s, self._beside.submit(self._judge, x, s, screen)))
                for s, job in jobs:
                    self._wait(job)
                    if s.harmonic in known:                 # both looks together say the most
                        (d, t), now = known[s.harmonic], s.looked_s
                        s.detail, s.looked_s = (s.detail * now + d * t) / (now + t), now + t
                    self.log(f"{s.freq_hz / 1e6:.1f} MHz: picture {s.detail:.3f}")
            finally:
                wait([j for _, j in jobs if not j.cancel()])
            looked = [s for s, _ in jobs]
            best = max((s.detail for s in looked), default=best)
            for s in screen.sightings.values():
                if all(s is not o for o in looked):     # luck in a short look must not win now
                    s.detail = min(s.detail, best - rough)
            rough = ROUGH / seconds
            if best < rough / 2:
                return                          # nothing to see at any of them

    def visit(self, screen: Screen, s: Sighting) -> Sighting:
        """Goes there, with that gain, and finds the tone again."""
        self.log(f"going to {s.freq_hz / 1e6:.1f} MHz, gain {s.gain_db:.0f}")
        self.radio.tune(s.freq_hz, s.gain_db)
        x = cu8_to_complex(self.radio.read(LOOK_S))
        fs, freq = self.radio.rate_sps, self.radio.freq_hz
        for t in Spectrum(x[:int(TONE_S * fs)], fs).tones(freq, screen.timing, s.harmonic, screen.ppm,
                                                       50.0, SAME_PPM) if len(x) else []:
            s = replace(s, freq_hz=freq, tone_hz=t.hz, score=t.score, power=t.power)
            self.last = s, x
        return s

    def _enough(self, detail: float, left: int) -> bool:
        """Averaging at a frequency with this much detail gives a clear picture in less time than
        listening at those that are left would take, with some to spare for smaller print."""
        return detail >= PLENTY or 6 * CLEAR < detail * left * (LOOK_S + self.radio.settle_s)

    def _probe(self, x: np.ndarray, h: int, freq_hz: float, gain_db: float, screen: Screen
               ) -> tuple[Sighting | None, np.ndarray]:
        fs = self.radio.rate_sps
        heard = Spectrum(x[:int(TONE_S * fs)], fs)
        tones = heard.tones(freq_hz, screen.timing, h, screen.ppm, 50.0, SAME_PPM)
        if not tones:
            return None, x
        s = Sighting(h, freq_hz, tones[0].hz, tones[0].score, tones[0].power, gain_db)
        self._judge(x, s, screen, heard)
        return s, x

    def _faster(self, screen: Screen, x: np.ndarray) -> bool:
        """Only every second (third, ...) tone is there: it may be the mode with the faster clock.
        Then one frame of that mode is not just the same picture two (three, ...) times over.
        x: the signal of its clearest tone. True if it is the faster mode after all."""
        for name, root in self.roots.items():
            if root != screen.name:
                continue
            q = _whole(self.timings[name].pixel_clock_hz / screen.timing.pixel_clock_hz)
            if any(h % q for h in screen.sightings):
                continue
            s = max(screen.sightings.values(), key=lambda s: s.score)
            as_fast = replace(s, harmonic=s.harmonic // q)
            folder = _fold(x, self.radio.rate_sps, as_fast, self.timings[name],
                           own=self.radio.own_tones(s.freq_hz))
            if folder is None:
                return False
            a, b = folder.half
            both = a * np.conj(b)
            down = folder.k % folder.vt != 0            # terms that change down the screen
            repeats = float(both.real[down & (folder.k % q == 0)].sum())
            between = both[down & (folder.k % q != 0)]
            differs, chance = float(between.real.sum()), float(np.linalg.norm(between.imag))
            if differs > max(0.2 * repeats, 4 * chance):
                screen.sightings = {h // q: replace(s, harmonic=h // q, detail=None)
                                    for h, s in screen.sightings.items()}
                screen.name, screen.timing, screen.others = name, self.timings[name], []
                return True
        return False

    def _follow(self, x: np.ndarray, s: Sighting, screen: Screen) -> Spectrum | None:
        """A radio that warms up moves by a frame-rate step within seconds, and one step beside the
        tone an empty screen looks full of detail."""
        if len(x) == 0:
            return None
        fs = self.radio.rate_sps
        ppm = ((s.freq_hz + s.tone_hz) / s.harmonic / screen.timing.pixel_clock_hz - 1) * 1e6
        heard = Spectrum(x[:int(TONE_S * fs)], fs)
        for t in heard.tones(s.freq_hz, screen.timing, s.harmonic, ppm, 50.0, SAME_PPM):
            s.tone_hz = t.hz
        return heard

    def _judge(self, x: np.ndarray, s: Sighting, screen: Screen, heard: Spectrum | None = None) -> None:
        """heard: the spectrum of the start of x, if its tone was just read off that."""
        heard = heard or self._follow(x, s, screen)
        s.detail, name = measure(x, self.radio.rate_sps, s, screen,
                                 {n: self.timings[n] for n in (screen.name, *screen.others)}, heard,
                                 self.radio.own_tones(s.freq_hz))
        s.looked_s = len(x) / self.radio.rate_sps
        if s.detail > 0.1 and name != screen.name:       # same clock, other picture size
            screen.others = [n for n in (screen.name, *screen.others) if n != name]
            screen.name, screen.timing = name, self.timings[name]


def _fold(x: np.ndarray, fs: float, s: Sighting, t: Timing, heard: Spectrum | None = None,
          own: Sequence[float] = ()) -> StillFolder | None:
    """The picture of one screen from a second or so of signal, other devices' tones taken out.
    heard: the spectrum of its first TONE_S, if there is one already. own: the radio's own tones."""
    if len(x) < 0.4 * fs:
        return None
    finder = CarrierFinder(fs, s.freq_hz, (s.freq_hz + s.tone_hz) / s.harmonic, t.h_total, t.v_total)
    if heard is None:
        finder.push(x[:int(TONE_S * fs)])
    else:
        finder.power = heard.plain
    folder = StillFolder(fs, s.freq_hz, s.tone_hz, s.harmonic, t.h_total, t.v_total, 60.0)
    folder.push(Notch(fs, finder.others(s.tone_hz), own, s.tone_hz).clean(x))
    if len(folder.z) < 8:
        return None
    folder.solve()
    # a screen spreads over many terms. One that holds most of the rest is a tone of another device
    a, b = folder.half
    both = (a * np.conj(b)).real * (folder.k % folder.vt != 0)
    for _ in range(3):
        i = np.unravel_index(int(both.argmax()), both.shape)
        if both[i] < 0.4 * both.sum():
            break
        both[i] = a[i] = b[i] = folder.sum[i] = 0
    return folder


def proven(detail: float, looked_s: float) -> float:
    """The detail of a picture as far as it is not chance."""
    return detail if detail > 2 * ROUGH / (looked_s or LOOK_S) else 0.0


def alone(k: np.ndarray, a: np.ndarray, b: np.ndarray, v_total: int) -> np.ndarray:
    """Which terms k are as strong as those of a picture can be. a, b: their values in the two halves.
    What a picture has beside a copy of the tone gets weaker with every copy further out. A narrow
    transmitter (a phone mast, 892 MHz) fills the terms around a few copies far out, alike in both
    halves: a "picture" ten times as clear as the real ones."""
    copy = np.round(k / v_total).astype(int)
    far = np.abs(copy)
    power = a.real ** 2 + a.imag ** 2 + b.real ** 2 + b.imag ** 2
    usual = {m: float(power[copy == m].mean()) for m in np.unique(copy)}
    bad, limit = [], np.inf
    for m in range(int(far.max()) + 1):
        both = [usual[c] for c in {m, -m} if c in usual]
        bad += [c for c in {m, -m} if usual.get(c, 0.0) > LOUD * limit]
        limit = min(limit, *both)
    return ~np.isin(copy, bad)


def believed(detail: float, a: np.ndarray, b: np.ndarray, seconds: float) -> float:
    """The detail as far as it can come from a picture. a, b: its terms in the two halves, without the
    copies of the tone. In a picture they agree in phase, and the imaginary part of a b* is only noise.
    Live, in half a second: 6.6 times that noise or more on the bands of a screen, 4.4 or less on two
    with other transmitters, where the detail alone was as large."""
    both = a * np.conj(b)
    sure = float(both.real.sum()) / (float(np.linalg.norm(both.imag)) + 1e-30)
    return detail if sure >= SURE_OF else min(detail, max(0.0, sure) * ROUGH / seconds)


def compared(k: np.ndarray, v_total: int, line_hz: float) -> np.ndarray:
    """Which terms of a picture count when its detail is measured: those that the narrowest radio hears
    too. A faster one hears more noise, spread over ever smaller spots, and little more of the picture:
    with all of it the same screen came out 50 times as faint at 16 MS/s as at 2.5, as good as none."""
    return np.abs(k) * (line_hz / v_total) < COMPARED_HZ


def measure(x: np.ndarray, fs: float, s: Sighting, screen: Screen,
            sizes: dict[str, Timing] | None = None, heard: Spectrum | None = None,
            own: Sequence[float] = ()) -> tuple[float, str]:
    """(detail inside the picture against the noise, both as they are after one second; the mode
    among `sizes` whose blanking fits). The two halves of the signal share no noise, so only what
    is really on the screen survives."""
    t = screen.timing
    folder = _fold(x, fs, s, t, heard, own)
    if folder is None:
        return 0.0, screen.name
    picture = folder.picture()
    fits = []
    for name, size in (sizes or {screen.name: t}).items():
        where = find_steady_blanking(picture, 1 - size.width / t.h_total, t.v_total - size.height)
        fits.append((_misfit(picture, where, size), name, size, where))
    _, name, size, where = min(fits, key=lambda f: f[0])
    halves, near = [], compared(folder.k, t.v_total, t.line_rate)
    near &= alone(folder.k, *folder.half, folder.vt)
    for h in folder.half:
        full = np.zeros(folder.n, np.complex64)
        full[folder.k % folder.n] = h * near
        img = active_view(ifft(full).reshape(folder.vt, folder.nc), size.width, size.height,
                          t.h_total, t.v_total, origin=where)
        halves.append(inside(img))
    a, b = halves
    noise = float((np.abs(a - b) ** 2).mean()) / 4 * folder.used * folder.PIECE_S
    near &= folder.k % folder.vt != 0
    return believed(float(np.vdot(a, b).real / a.size / (noise + 1e-30)),
                    *(h[near] for h in folder.half), folder.used * folder.PIECE_S), name


def _misfit(picture: np.ndarray, where: tuple[int, int], size: Timing) -> float:
    """How badly one steady level describes everything outside the picture area."""
    vt, nc = picture.shape
    img = np.roll(picture, (-where[0], -where[1]), axis=(0, 1))
    blank = np.ones((vt, nc), bool)
    blank[:size.height, :max(1, round(nc * size.width / size.h_total))] = False
    out, inside = img[blank], img[~blank]
    return float(out.size * np.log(out.var() + 1e-30) + inside.size * np.log(inside.var() + 1e-30))
