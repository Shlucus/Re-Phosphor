"""Finds the screens that leak within reach, without being told what they are.

A leak is an exact multiple of the screen's pixel clock, so near every multiple there is a steady
tone (the average of the picture) with copies one line rate apart. Both are far easier to find than
the picture: a third of a second is enough where the picture itself takes many. For every video
timing we know, the finder adds up the spectrum where the tone and its copies would be, over the few
ppm that crystals differ by. Those few ppm are also what tells two screens of the same kind apart,
and what recognises a screen again after moving.

A strong tone does not mean a visible picture: at some multiples hardly more than the blanking leaks.
So the best frequency is chosen by folding a couple of seconds at each and measuring how much detail
inside the picture two independent halves agree on, against the noise."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.fft import fft, ifft, next_fast_len
from scipy.ndimage import convolve1d

from rephos.live.folder import active_view, cu8_to_complex
from rephos.live.mode import COMMON_MODES, Timing, known_timings
from rephos.live.still import CarrierFinder, Notch, StillFolder, find_steady_blanking

COPIES = 4              # line-rate copies looked at on either side of the tone
SURE = 8.0              # tone scores: chance and other devices nearly always stay below this
MAYBE = 6.0             # worth remembering: two of these at the same clock are not chance
SAME_PPM = 1.5          # sightings closer than this are one screen
EDGE = 0.46             # part of the sample rate, either side, that radios pass well
BESIDE = 0.08           # radios are noisy at their exact centre: tune this far next to a tone
CLEAR = 1.2             # detail x seconds of averaging at which big text reads well


@dataclass
class Sighting:
    """One screen at one multiple of its pixel clock."""

    harmonic: int
    freq_hz: float                  # where the radio was tuned
    tone_hz: float                  # from there
    score: float
    gain_db: float = 0.0
    detail: float | None = None     # picture against noise after one second; None: not measured


@dataclass
class Screen:
    name: str
    timing: Timing
    ppm: float                      # of its pixel clock as this radio sees it: its fingerprint
    sightings: dict[int, Sighting] = field(default_factory=dict)
    others: list[str] = field(default_factory=list)     # modes with the same totals

    @property
    def pixel_clock_hz(self) -> float:
        return self.timing.pixel_clock_hz * (1 + self.ppm * 1e-6)

    @property
    def score(self) -> float:
        return max((s.score for s in self.sightings.values()), default=0.0)

    @property
    def best(self) -> Sighting:
        """Most picture detail; where none was measured, the clearest tone."""
        return max(self.sightings.values(),
                   key=lambda s: (s.detail is not None, s.detail or 0.0, s.score))

    @property
    def seconds_to_clear(self) -> float:
        d = self.best.detail
        return CLEAR / d if d and d > 0 else math.inf


class Spectrum:
    """Log power over the local noise floor, for looking up many tones at once."""

    def __init__(self, x: np.ndarray, fs: float) -> None:
        n = next_fast_len(len(x))
        z = fft(x * np.hanning(len(x)).astype(np.float32), n)
        p = z.real ** 2 + z.imag ** 2
        self.fs, self.n, self.df = fs, n, fs / n
        wide = max(1, round(6 / self.df) | 1)      # a tone may wander a little while we listen
        if wide > 1:
            p = convolve1d(p, np.full(wide, 1 / wide, np.float32), mode="wrap")
        cell = max(64, int(3000 / self.df))
        cells = n // cell
        floor = np.median(p[:cells * cell].reshape(cells, cell), axis=1)
        floor = convolve1d(floor, np.ones(5) / 5, mode="wrap") + 1e-30
        floor = np.interp(np.arange(n), (np.arange(cells) + 0.5) * cell, floor)
        # one very strong tone must not pass for a row of copies
        self.level = np.minimum(np.log(p / floor + 1e-9), 4.0).astype(np.float32)

    def tones(self, freq_hz: float, timing: Timing, harmonic: int, ppm: float, span_ppm: float,
              only: float | None = None) -> list[tuple[float, float, float]]:
        """[(tone from the tuned frequency in Hz, ppm, score)], best first, one per screen.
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
            total += self.level[np.rint(f / self.df).astype(np.int64) % self.n]
            used += 1
        if used < 4:
            return []
        mid = np.median(total)
        # a narrow span around a known screen has too few places to know the spread from
        spread = max(1.4826 * float(np.median(np.abs(total - mid))), 0.8 * math.sqrt(used))
        score = (total - mid) / spread
        if only is not None:
            score[np.abs(tone - middle) > max(only * 1e-6 * carrier, 2 * self.df)] = -np.inf
        out: list[tuple[float, float, float]] = []
        # the frame rate puts weaker copies beside every tone: they are not other screens
        beside = 25 * timing.refresh_hz
        while len(out) < (4 if only is None else 1):
            i = int(score.argmax())
            if score[i] < MAYBE:
                break
            f = float(tone[i])
            out.append((f, ((freq_hz + f) / carrier - 1) * 1e6, float(score[i])))
            near = np.abs(tone - f)
            off = np.abs(near / timing.refresh_hz - np.rint(near / timing.refresh_hz))
            copy = off * timing.refresh_hz < 4 + 2 * self.df
            score[(near < 12) | (near < beside) & (copy | (score < 0.7 * score[i]))] = -np.inf
        return out


@dataclass(frozen=True)
class Hop:
    freq_hz: float
    targets: tuple[tuple[str, int], ...]     # (mode, multiple) inside this window


def reach(timing: Timing, fs: float) -> float:
    """How far the tone may sit from the tuned frequency with enough of its copies in view."""
    return EDGE * fs - 2.2 * timing.line_rate


def _whole(ratio: float) -> int:
    """The whole number that `ratio` is, 0 if it is not one."""
    return round(ratio) if abs(ratio / max(1, round(ratio)) - 1) < 1e-4 else 0


def multiples(timing: Timing, low_hz: float, high_hz: float) -> list[int]:
    """Usable multiples of the pixel clock. The data's own spectrum is empty at every tenth."""
    clock = timing.pixel_clock_hz
    return [h for h in range(max(1, math.ceil(low_hz / clock)), int(high_hz / clock) + 1) if h % 10]


def plan(timings: dict[str, Timing], fs: float, low_hz: float, high_hz: float, each: int = 4
         ) -> list[Hop]:
    """Few frequencies that together show every timing at `each` of its multiples."""
    want = {}
    for name, t in timings.items():
        if reach(t, fs) <= 0:
            continue
        for h in multiples(t, low_hz, high_hz)[:3 * each]:
            want[name, h] = (h * t.pixel_clock_hz, reach(t, fs))
    left = {n: each for n, _ in want}
    hops: list[Hop] = []
    keys = list(want)
    at = np.array([want[k][0] for k in keys])
    near = np.array([want[k][1] for k in keys])
    seen = np.zeros(len(keys), bool)
    centres = np.unique(np.rint(np.concatenate([at + BESIDE * fs, at - BESIDE * fs]) / 1e4) * 1e4)
    inside = np.abs(centres[:, None] - at[None]) < near[None]
    inside &= np.abs(centres[:, None] - at[None]) > 2e4        # not on the radio's own centre
    while True:
        worth = np.array([left[k[0]] > 0 for k in keys]) & ~seen
        gain = (inside & worth).sum(1)
        i = int(gain.argmax()) if len(gain) else 0
        if not len(gain) or gain[i] == 0:
            break
        hit = np.flatnonzero(inside[i] & ~seen)
        seen[hit] = True
        for name in {keys[j][0] for j in hit}:
            left[name] -= 1
        hops.append(Hop(float(centres[i]), tuple(keys[j] for j in hit)))
    return hops


def _listen(radio, freq_hz: float, gain_db: float, seconds: float) -> tuple[np.ndarray, float]:
    """Samples at freq_hz, with less gain if the radio is overloaded there."""
    while True:
        radio.tune(freq_hz, gain_db)
        b = np.frombuffer(radio.read(min(seconds, 0.1)), np.uint8)
        if gain_db <= 10 or len(b) == 0 or np.mean((b == 0) | (b == 255)) < 0.003:
            break
        gain_db = max(10.0, gain_db - 8)
    return cu8_to_complex(radio.read(seconds)), gain_db


class Finder:
    def __init__(self, radio, timings: dict[str, Timing] | None = None, gain_db: float | None = None,
                 ppm: float = 100.0, low_hz: float = 100e6, high_hz: float = 1000e6,
                 log: Callable[[str], None] | None = None) -> None:
        self.radio = radio
        self.timings = timings or known_timings()
        self.gain = radio.max_gain_db if gain_db is None else gain_db
        self.ppm = ppm
        self.low = max(low_hz, getattr(radio, "low_hz", 0))
        self.high = min(high_hz, getattr(radio, "high_hz", math.inf))
        self.log = log or (lambda m: None)
        self.screens: list[Screen] = []
        self.roots = {n: self._root(t) for n, t in self.timings.items()}

    def _root(self, t: Timing) -> str | None:
        """The mode with the same lines and a clock 2 to 4 times slower. Every tone of `t` is one
        of its tones too, so that one is assumed until its own tones turn out to be missing."""
        slow = [(o.pixel_clock_hz, n) for n, o in self.timings.items()
                if abs(o.line_rate / t.line_rate - 1) < 2e-5
                and _whole(t.pixel_clock_hz / o.pixel_clock_hz) in (2, 3, 4)]
        return min(slow)[1] if slow else None

    # -- which screens are there -------------------------------------------------------------------

    def sweep(self, seconds: float = 0.3, each: int = 4,
              found: Callable[[Screen], None] | None = None, everything: bool = False
              ) -> list[Screen]:
        """The screens in reach. The rarer modes are only looked for when no common one is there,
        or with `everything`."""
        common = {n: t for n, t in self.timings.items() if n in COMMON_MODES or "-rb" not in n}
        rest = {n: t for n, t in self.timings.items() if n not in common}
        told: set[int] = set()

        def tell() -> None:
            for s in self.confirmed():
                if found and id(s) not in told:
                    told.add(id(s))
                    found(s)

        for group, times in ((common, each), (rest, max(2, each // 2))):
            hops = plan(group, self.radio.rate_sps, self.low, self.high, times) if group else []
            # the sums for one frequency run while the radio already listens at the next
            with ThreadPoolExecutor(1) as beside:
                job = None
                for i, hop in enumerate(hops):
                    self.log(f"looking at {hop.freq_hz / 1e6:.1f} MHz ({i + 1} of {len(hops)})")
                    x, gain = _listen(self.radio, hop.freq_hz, self.gain, seconds)
                    if job is not None:
                        job.result()
                        tell()
                    if len(x) == 0:
                        return self.confirmed()
                    job = beside.submit(self.look, x, self.radio.freq_hz, gain, hop.targets)
                if job is not None:
                    job.result()
                    tell()
            if self.confirmed() and not everything:
                break
        self.screens = self.confirmed()
        return self.screens

    def confirmed(self) -> list[Screen]:
        """Seen at two multiples, or once so clearly that chance is out."""
        ok = [s for s in self.screens if s.score > 1.5 * SURE or
              len(s.sightings) > 1 and sum(x.score for x in s.sightings.values()) > 1.8 * SURE]
        return sorted(ok, key=lambda s: -s.score)

    def look(self, x: np.ndarray, freq_hz: float, gain_db: float,
             targets: Iterable[tuple[str, int]], fs: float | None = None) -> None:
        """Adds what one piece of signal shows to `screens`."""
        spec = Spectrum(x, fs or self.radio.rate_sps)
        hits = []
        for name, h in targets:
            for tone, ppm, score in spec.tones(freq_hz, self.timings[name], h, 0.0, self.ppm):
                hits.append((score, name, h, tone, ppm))
        hits.sort(reverse=True)
        hits = [hits[i] for i in self._finest(hits)]
        taken: list[tuple[float, Screen]] = []
        for score, name, h, tone, ppm in hits:
            if self.roots[name]:
                root = self.timings[self.roots[name]]
                h *= _whole(self.timings[name].pixel_clock_hz / root.pixel_clock_hz)
                name = self.roots[name]
            t = self.timings[name]
            twin = next((s for f, s in taken if abs(f - tone) < 12), None)
            if twin is not None:             # one tone is one screen: the timing that fits it best
                if (t.h_total, t.v_total) == (twin.timing.h_total, twin.timing.v_total) \
                        and _whole(t.pixel_clock_hz / twin.timing.pixel_clock_hz) == 1 \
                        and name != twin.name and name not in twin.others:
                    twin.others.append(name)
                continue
            s = self._known(name, ppm)
            if s is None:
                s = Screen(name, t, ppm)
                self.screens.append(s)
            old = s.sightings.get(h)
            if old is None or score > old.score:
                s.sightings[h] = Sighting(h, freq_hz, tone, score, gain_db)
                if s.score == score:
                    s.ppm = ppm
            taken.append((tone, s))

    def _finest(self, hits: list[tuple]) -> list[int]:
        """Best first, but where every second line-rate copy would do nearly as well, the mode that
        also explains the ones in between is the right one."""
        order = list(range(len(hits)))
        for i, (score, name, _, tone, _) in enumerate(hits):
            line = self.timings[name].line_rate
            for j in range(i + 1, len(hits)):
                other = self.timings[hits[j][1]].line_rate
                if abs(hits[j][3] - tone) < 12 and hits[j][0] > 0.8 * score \
                        and _whole(line / other) > 1:
                    order.remove(j)
                    order.insert(order.index(i), j)
        return order

    def _known(self, name: str, ppm: float) -> Screen | None:
        return next((s for s in self.screens if (s.name == name or name in s.others)
                     and abs(s.ppm - ppm) < SAME_PPM), None)

    # -- where a screen is best seen ---------------------------------------------------------------

    def survey(self, screen: Screen, top: int = 6, seconds: float = 1.2) -> bool:
        """Measures the picture itself where the tone is clearest. Also the way to pick again
        after moving: only this screen's own multiples, near its own clock. False if it is gone."""
        fs, t = self.radio.rate_sps, screen.timing
        sightings: dict[int, Sighting] = {}
        for h in multiples(t, self.low, self.high):
            self.log(f"measuring {screen.name} near {h * screen.pixel_clock_hz / 1e6:.0f} MHz")
            x, gain = _listen(self.radio, h * screen.pixel_clock_hz + BESIDE * fs, self.gain, 0.3)
            if len(x) == 0:
                break
            seen = Spectrum(x, fs).tones(self.radio.freq_hz, t, h, screen.ppm, 50.0, SAME_PPM)
            if seen:
                tone, _, score = seen[0]
                sightings[h] = Sighting(h, self.radio.freq_hz, tone, score, gain)
        if not sightings or max(s.score for s in sightings.values()) < SURE:
            return False
        screen.sightings = sightings
        self._faster(screen, seconds)
        left = sorted(screen.sightings.values(), key=lambda s: -s.score)[:top]
        for s in left:
            self._measure(s, seconds, screen)
        # a burst from something else can look like a picture once: the winner has to win twice
        checked: set[int] = set()
        while screen.best.detail is not None and screen.best.harmonic not in checked:
            s = screen.best
            checked.add(s.harmonic)
            before = s.detail
            self._measure(s, seconds, screen)
            s.detail = min(s.detail, before)
        best = screen.best
        screen.ppm = ((best.freq_hz + best.tone_hz) / best.harmonic
                      / screen.timing.pixel_clock_hz - 1) * 1e6
        return True

    def _faster(self, screen: Screen, seconds: float) -> None:
        """Only every second (third, ...) tone is there: it may be the mode with the faster clock.
        Then one frame of that mode is not just the same picture two (three, ...) times over."""
        for name, root in self.roots.items():
            if root != screen.name:
                continue
            q = _whole(self.timings[name].pixel_clock_hz / screen.timing.pixel_clock_hz)
            if any(h % q for h in screen.sightings):
                continue
            s = max(screen.sightings.values(), key=lambda s: s.score)
            self.radio.tune(s.freq_hz, s.gain_db)
            x = cu8_to_complex(self.radio.read(seconds))
            as_fast = replace(s, harmonic=s.harmonic // q)
            folder = _fold(x, self.radio.rate_sps, as_fast, self.timings[name])
            if folder is None:
                return
            a, b = folder.half
            both = (a * np.conj(b)).real
            down = folder.k % folder.vt != 0            # terms that change down the screen
            repeats = float(both[down & (folder.k % q == 0)].sum())
            differs = float(both[down & (folder.k % q != 0)].sum())
            if differs > 0.2 * max(repeats, 0.0):
                screen.sightings = {h // q: replace(s, harmonic=h // q)
                                    for h, s in screen.sightings.items()}
                screen.name, screen.timing, screen.others = name, self.timings[name], []
                return

    def _measure(self, s: Sighting, seconds: float, screen: Screen) -> None:
        self.radio.tune(s.freq_hz, s.gain_db)
        x = cu8_to_complex(self.radio.read(seconds))
        s.detail, name = measure(x, self.radio.rate_sps, s, screen,
                                 {n: self.timings[n] for n in (screen.name, *screen.others)})
        if s.detail > 0.1 and name != screen.name:       # same clock, other picture size
            screen.others = [n for n in (screen.name, *screen.others) if n != name]
            screen.name, screen.timing = name, self.timings[name]
        self.log(f"{s.freq_hz / 1e6:.1f} MHz: tone {s.score:.0f}, picture {s.detail:.2f}")


def _fold(x: np.ndarray, fs: float, s: Sighting, t: Timing) -> StillFolder | None:
    """The picture of one screen from a second or so of signal, other devices' tones taken out."""
    if len(x) < 0.8 * fs:
        return None
    finder = CarrierFinder(fs, s.freq_hz, (s.freq_hz + s.tone_hz) / s.harmonic, t.h_total, t.v_total)
    finder.push(x[:int(0.8 * fs)])
    folder = StillFolder(fs, s.freq_hz, s.tone_hz, s.harmonic, t.h_total, t.v_total, 60.0)
    folder.push(Notch(fs, finder.others(s.tone_hz)).clean(x))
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


def measure(x: np.ndarray, fs: float, s: Sighting, screen: Screen,
            sizes: dict[str, Timing] | None = None) -> tuple[float, str]:
    """(detail inside the picture against the noise, both as they are after one second; the mode
    among `sizes` whose blanking fits). The two halves of the signal share no noise, so only what
    is really on the screen survives."""
    t = screen.timing
    folder = _fold(x, fs, s, t)
    if folder is None:
        return 0.0, screen.name
    picture = folder.picture()
    fits = []
    for name, size in (sizes or {screen.name: t}).items():
        where = find_steady_blanking(picture, 1 - size.width / t.h_total, t.v_total - size.height)
        fits.append((_misfit(picture, where, size), name, size, where))
    _, name, size, where = min(fits, key=lambda f: f[0])
    halves = []
    for h in folder.half:
        full = np.zeros(folder.n, np.complex64)
        full[folder.k % folder.n] = h
        img = active_view(ifft(full).reshape(folder.vt, folder.nc), size.width, size.height,
                          t.h_total, t.v_total, origin=where)
        halves.append(img - img.mean())
    a, b = halves
    noise = float((np.abs(a - b) ** 2).mean()) / 4 * folder.used * folder.PIECE_S
    return float(np.vdot(a, b).real / a.size / (noise + 1e-30)), name


def _misfit(picture: np.ndarray, where: tuple[int, int], size: Timing) -> float:
    """How badly one steady level describes everything outside the picture area."""
    vt, nc = picture.shape
    img = np.roll(picture, (-where[0], -where[1]), axis=(0, 1))
    blank = np.ones((vt, nc), bool)
    blank[:size.height, :max(1, round(nc * size.width / size.h_total))] = False
    out, inside = img[blank], img[~blank]
    return float(out.size * np.log(out.var() + 1e-30) + inside.size * np.log(inside.var() + 1e-30))


def identify(x: np.ndarray, fs: float, freq_hz: float, timings: dict[str, Timing] | None = None,
             ppm: float = 100.0) -> Screen | None:
    """The clearest screen in a piece of signal from one known frequency."""
    timings = timings or known_timings()
    finder = Finder(None, timings, gain_db=0.0, ppm=ppm, low_hz=0, high_hz=math.inf)
    targets = [(n, h) for n, t in timings.items()
               for h in {max(1, round(freq_hz / t.pixel_clock_hz))}
               if abs(h * t.pixel_clock_hz - freq_hz) < reach(t, fs)]
    finder.look(x, freq_hz, 0.0, targets, fs)
    return max(finder.screens, key=lambda s: s.score, default=None)
