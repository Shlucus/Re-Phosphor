"""One live view for a screen that stands still and for one that moves, close by or far away.

Two things make a leak visible: adding the waves up in step (see rephos.live.still) and adding up
for long enough. Being in step belongs to the display's clock, not to what is on the screen: the
blanking and everything that did not just change keep it. So the whole raster shares one lock, while
every spot of the picture has its own averaging time:

  * a spot that stays the same is averaged on and on, up to max_s;
  * a spot whose last moments differ from its own average by more than the noise can explain starts
    again from the moment it changed. The last 0.1 s up to 1.6 s are all tried, so a strong leak
    follows at once and a weak one as soon as the change can be told from noise at all;
  * a spot with little averaging behind it is shown coarser, not noisier.

Everything is a running update on one raster, so it costs far less than solving a window again."""

from __future__ import annotations

import cmath
import math
from collections import deque
from collections.abc import Callable

import numpy as np
from scipy.fft import fft, fft2, ifft, next_fast_len
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from rephos.live.scan import ROUGH, alone, believed, compared
from rephos.live.still import Piece, StillFolder, compiled, inside


class ClearFolder:
    """push() complex samples, then picture() at any time once locked()."""

    BEAT = 6                       # frames per update of the picture
    TWICE = 4, 8                   # beats that _new_page() takes for each of its two looks
    SPANS = (1, 2, 4, 8, 16)       # beats: how far back a change is looked for
    TILE = 4                       # rows that are judged together
    LOOKS = 20                     # at how clear the picture is, that count: about as long as
                                   # a faint one is averaged
    STAYS, SAME = 0.9, 0.7        # how alike a beat and the picture are where they fit
    PARTS = 10, 16                 # of the raster, down and across, that _new_page() judges
    CLEAR = 20                     # detail this far above the noise needs no longer average

    def __init__(self, fs: float, freq_hz: float, tone_hz: float, harmonic: int, h_total: int,
                 v_total: int, max_s: float = 30.0) -> None:
        self.start = StillFolder(fs, freq_hz, tone_hz, harmonic, h_total, v_total, max_s)
        self.start.full = deque(maxlen=int(4 / StillFolder.PIECE_S))
        self.fs, self.freq = fs, freq_hz
        self.vt, self.nc, self.n = v_total, self.start.nc, self.start.n
        self.per_cycle = self.start.per_cycle
        self.beat_s = self.BEAT * h_total * v_total * harmonic / (freq_hz + tone_hz)
        self.max_n = max_s / self.beat_s
        self.locked = False
        self.next = 20                 # pieces until the first look for the lock
        self.unsure = False            # nothing stood out where this began: perhaps the wrong tone
        px = h_total / self.nc
        self.wide = Wide(px) if px < FINE and self.nc > MANY else None
        # a wide radio's bins are added up in step before they are judged, as a narrow one does by
        # itself: what changes is seldom thinner, and one bin alone holds too little of it
        many = round(h_total / SPOT) if self.wide else self.nc
        edges = np.linspace(0, self.nc, many + 1).round().astype(int)
        self.cells, self.cell = edges[:-1], np.diff(edges).astype(np.float32)
        self.cell_of = np.repeat(self.cell, np.diff(edges))
        self.fast = _smooth_below(self.vt)     # rows the search for movement looks at
        self.tiles = np.arange(0, self.vt, self.TILE)
        self.tile_rows = np.diff(np.append(self.tiles, self.vt))[:, None].astype(np.float32)
        self.tile_of = np.repeat(np.arange(len(self.tiles)), self.tile_rows[:, 0].astype(int))
        self.noise = self.usual = 0.0
        self.beats = 0
        self.resets = 0.0
        self.slips, self.doubt = 0, -99         # samples lost without a word; beat it last seemed so
        self.jumps = 0                 # those among them that nobody expected
        self.expect = -1                        # up to this beat a jump of the raster is lost samples
        self.wrong = WRONG[0]          # of the changes that are found, how many may be noise
        self.detail = self.looked_s = 0.0       # what look() found, and in how much signal
        self.looks = 0
        self.follow = True             # follow what moves and changes; off: one long average
        self.keep_frames = False       # also keep every frame on its own (Average Disabled)
        self.frames: deque[np.ndarray] = deque(maxlen=64)
        self._seconds = self._quality = (-1, 0.0)       # beat that it was worked out at, and that
        self.pictures = 0              # goes up whenever picture() has a new one

    @property
    def seconds(self) -> float:
        """How long the picture has been averaged where it stood still."""
        if not self.locked:
            return self.start.seconds
        if self._seconds[0] != self.beats:      # asked for several times between two beats
            self._seconds = self.beats, float(np.median(self.known[::4])) * self.usual * self.beat_s
        return self._seconds[1]

    @property
    def quality(self) -> float:
        """How sure the picture is, 0..1: before the lock, how alike two halves of the signal
        are; then the share of its detail that is not noise, seen over areas as high as wide."""
        if not self.locked:
            return self.start.agreement() if self.start.half else 0.0
        if self._quality[0] != self.beats:
            detail = self.contrast
            self._quality = self.beats, detail / (detail + float(np.mean(1 / self.known)) / 12)
        return self._quality[1]

    def look(self, view: Callable[[np.ndarray], np.ndarray]) -> None:
        """Measures how clear the picture is, as scan.measure does, in the last few beats. The halves
        share no noise, so an empty picture gives about 0. view: cuts the active area out of a
        raster."""
        if not self.locked or len(self.ring) < self.ring.maxlen:
            return
        beats, halves = [b for b, _ in self.ring], []
        k = self.start.k.ravel()
        k = k[compared(k, 1, self.fs / self.n)]      # of the terms that a picture has
        keep = k % self.n
        terms = [fft(sum(beats[i::2]).ravel())[keep] for i in (0, 1)]
        good = alone(k, *terms, self.vt)
        for one in terms:
            full = np.zeros(self.n, np.complex64)
            full[keep] = one * good
            halves.append(inside(view(ifft(full).reshape(self.vt, self.nc))))
        a, b = halves
        seconds = len(beats) * self.beat_s
        noise = float((np.abs(a - b) ** 2).mean()) / 4 * seconds
        good &= k % self.vt != 0
        now = believed(float(np.vdot(a, b).real) / a.size / (noise + 1e-30),
                       *(one[good] for one in terms), seconds)
        if abs(now - self.detail) > 0.5 * self.detail + 4 * ROUGH / seconds:
            self.looks = 0                       # more than chance: the signal has changed
        self.looks = min(self.looks + 1, self.LOOKS)
        self.detail += (now - self.detail) / self.looks
        self.looked_s = seconds * self.looks ** 0.5     # one listen this long would be as sure

    # ---- lock

    def _begin(self) -> None:
        """Take over the lock found by the still-picture solver, and its pieces of signal."""
        s = self.start
        self.rider = s.rider
        self.rider.steps = round(self.rider.frame)      # from here on frame by frame
        self.layer: tuple[np.ndarray, np.ndarray] | None = None
        self.lost = 0
        self.fit: float | None = None       # of a beat to the picture where it stands, usually
        self.seen: tuple = (-99, None, None)        # the picture's spectrum, and when it was taken
        self.contrast = 0.0
        self.speed = np.zeros(2)       # of what moves on the screen, rows and bins per frame
        self.slide, self.offset = s.slide, 0.0
        self.sum = np.zeros((self.vt, self.nc), np.complex64)
        self.loud = np.ones((len(self.tiles), 1), np.float32)      # noise per tile row, for seconds
        self.bursts: deque[np.ndarray] = deque(maxlen=max(self.SPANS))      # and in each beat
        self.loud_spots = self.loud.copy()      # the same for bins added up, with a wide radio
        self.burst_spots: deque[np.ndarray] = deque(maxlen=max(self.SPANS))
        self.known = np.zeros((self.vt, self.nc), np.float32)    # 1 / power of its noise
        self.match, self.hold = 0j, 0.0
        self.ring: deque[tuple[np.ndarray, float]] = deque(maxlen=max(self.SPANS))
        self.held: list[np.ndarray] = []
        self.calm = np.ones((self.vt, self.nc), np.float32)      # 0 where it just changed
        self.all_calm = True
        self.moving = 0.0                                         # share of the page changing now
        m = min(len(s.phase), len(s.full))
        full = list(s.full)[-m:]
        k = np.fft.fftfreq(self.n, 1 / self.n)
        t0 = s.t[-1]
        for z, t, phase, moved in zip(full, list(s.t)[-m:], s.phase[-m:], s.moved[-m:], strict=True):
            turn = np.exp(-1j * (phase + 2 * np.pi / self.n * k * (self.slide * (t - t0) + moved)))
            self._piece(ifft(z * turn).reshape(self.vt, self.nc).astype(np.complex64), 2)
        self.held = []
        # the next piece starts where the last one, moved by the solver, ends
        self.offset = float(s.moved[-1]) + self.slide * s.PIECE_S / 2
        self.turned = float(s.phase[-1])
        s.full, s.sum, s.half = None, None, []          # tens of MB that nobody needs any more
        s.z.clear()
        s.t.clear()
        self.locked = True

    def skip(self, samples: int) -> None:
        self.start.skip(samples)

    def expect_slip(self, beats: int = 30) -> None:
        """The radio was just retuned and back: it often loses samples then without a word, so for
        the next few beats a jump of the whole raster is that, even by whole lines, where it would
        otherwise be taken for a page that scrolls."""
        self.expect = self.beats + beats

    def push(self, x: np.ndarray) -> None:
        self.take(self.ride(x))

    def ride(self, x: np.ndarray) -> list[Piece]:
        """First half of push(): the samples, turned to stand still. May run beside take()."""
        return self.start.rider.push(x)

    def take(self, pieces: list[Piece]) -> None:
        """Second half of push(): the picture."""
        for p in pieces:
            if self.locked:
                self.offset += self.slide * (p.at - self.at) / self.fs
                self.at = p.at
                y = self.start.raster(p, self.slide, self.offset)
                self._piece(y.reshape(self.vt, self.nc), turn=self.turned)
                continue
            s = self.start
            s.take(p)
            if s.fresh >= self.next:
                before = s.agreement() if s.half else 0.0
                s.solve()
                now = s.agreement()
                # a longer look takes longer to work out: only once it can tell more
                self.next = s.fresh + max(10, min(s.fresh // 4, 40))
                self.pictures += 1
                if now > ALIKE or (s.fresh >= 60 and min(now, before) > FAINT):
                    self._begin()
                    self.at = p.at + len(p.y)

    # ---- picture

    def _piece(self, y: np.ndarray, beat: int = 0, turn: float = 0.0) -> None:
        """turn: how far to turn all of it back, in radians."""
        lock = not beat
        beat = beat or self.BEAT
        if self.beats:
            # the tone's phase is also the mean colour of the screen: hold on to the picture
            # itself, where that is not changing. A weak one needs a few pieces for that
            self.match = self.match * self.hold + complex(np.vdot(self.ref, y)) * cmath.exp(-1j * turn)
            off = cmath.phase(self.match)
            turn += off
            if lock:
                self.turned += 0.3 * off
                self.match *= cmath.exp(-0.3j * off)
        if turn:
            y *= np.complex64(cmath.exp(-1j * turn))
        self.held.append(y)
        if self.keep_frames and lock:
            self.frames.append(y)          # one frame, turned like the rest: shown as it is
        if len(self.held) == beat:
            mean, loud, middle = self._halves()
            self._listen(loud)
            self._beat(mean, float(middle / np.log(2)) / beat ** 2, lock)
            self.held = []

    def _halves(self) -> tuple[np.ndarray, np.ndarray, float]:
        """Mean of the frames of this beat, and the power of the difference between its first and
        second half, which is noise and what just moved: per tile, and the median of all."""
        half = len(self.held) // 2
        if compiled is None:
            first, last = _total(self.held[:half]), _total(self.held[half:])
            d = first - last
            return (first + last) / len(self.held), self._tile(power(d)), np.median(power(d[::4]))
        mean = np.empty((self.vt, self.nc), np.complex64)
        loud = np.empty((len(self.tiles), self.nc), np.float32)
        return mean, loud, compiled.beat(tuple(self.held), mean, loud, self.vt, self.nc, self.TILE, 4)

    def _settled(self) -> bool:
        """Nothing has moved or changed for a few seconds."""
        return self.all_calm and self.layer is None and self.beats > 2 * self.LOOKS

    def _listen(self, loud: np.ndarray) -> None:
        """How loud the noise is in each few rows, against the rest: usually, as what a display's own
        power supply sends out goes with the brightness of the lines on it, and in this beat, as
        interference also comes in bursts. Either would look like a change. loud: power of the noise
        and of what just moved, per tile. What moves is seldom three quarters of a line wide, and is
        let through if it is."""
        k = self.nc // 4
        quiet = np.partition(loud, k, axis=1)[:, k:k + 1]
        quiet = box(quiet, (3, 1))
        usual = np.median(quiet) + 1e-30
        quiet /= usual
        self.loud += (quiet - self.loud) / min(self.beats + 1, 40)
        self.bursts.append(np.minimum(quiet, 2.5 * self.loud))
        if self.wide:
            # another transmitter is narrow: lost in the noise of one bin, loud where bins are added up
            half = len(self.held) // 2
            d = power(self._cells(_total(self.held[:half]) - _total(self.held[half:])))
            spots = np.partition(self._tile(d) * self.cell, len(self.cells) // 4, axis=1)
            spots = box(spots[:, len(self.cells) // 4][:, None], (3, 1)) / usual
            self.loud_spots += (spots - self.loud_spots) / min(self.beats + 1, 40)
            self.burst_spots.append(np.maximum(spots, 0.5 * self.loud_spots))

    def _unheard(self) -> None:
        """The last beat does not count."""
        self.bursts.pop()
        if self.wide:
            self.burst_spots.pop()

    def _beat(self, b: np.ndarray, noise: float, lock: bool) -> None:
        """noise: power of it in one bin of b. Every beat counts by how quiet it was."""
        self.noise = noise
        self.usual += (noise - self.usual) * (0.02 if self.usual else 1.0)
        w = 1 / noise
        if self.beats >= 2:
            if lock:
                if self._slipped(b):
                    self._unheard()
                    return
                self._slide(b)
                # while nothing moves, every second look is soon enough to see it start
                if self.follow and (self.layer is not None or self.beats % 2):
                    b = self._carry(b, w)
            elif self.beats <= self.expect - 20:    # just back from a retune, the tone not yet held
                self._unheard()
                self.expect -= 1               # a few at most: then it is the picture as it is now
                return
            if self.follow:
                self._change(b, w)
            elif not self.all_calm:            # just turned off: all of it counts as still again
                self.calm[:] = 1
                self.all_calm, self.layer = True, None
        if self.max_n < 1:                 # averaging turned off: each update is its own beat alone
            self.sum[:] = 0
            self.known[:] = 0
            var = self._count(b, w, np.inf)
        else:
            var = self._count(b, w, self.max_n / self.usual)
        self.ring.append((b, w))
        self.beats += 1
        self.shown = self._clean(self.mean, var)
        self.pictures += 1
        self.contrast = float(np.var(self.shown))
        self.ref = self.shown if self.all_calm else self.shown * self.calm
        # one beat brings a strong picture back, a faint one loses half a minute of averaging
        self.wrong = float(np.clip(0.1 * self.contrast / self.usual, *WRONG))
        # pieces to look at for a phase good to about 0.1 radian
        sure = float(np.vdot(self.ref, self.ref).real) / (noise * len(self.held))
        self.hold = max(0.0, 1 - sure / 50)

    def _count(self, b: np.ndarray, w: float, most: float) -> np.ndarray:
        """Adds a beat of weight w to the picture, where no spot may count for more than `most`.
        Returns the power of the noise in its mean."""
        if compiled is None or not b.dtype == self.sum.dtype == np.complex64:
            self.sum += w * b
            self.known += w
            over = self.known > most
            if over.any():
                f = np.where(over, most / self.known, 1).astype(np.float32)
                self.sum *= f
                self.known *= f
            self.mean = self.sum / self.known
            return self.loud[self.tile_of] / self.known
        self.mean, var = np.empty_like(self.sum), np.empty_like(self.known)
        compiled.count(np.ascontiguousarray(b), self.sum, self.known, self.mean, var,
                       np.ascontiguousarray(self.loud, np.float32), *b.shape, self.TILE, w, most)
        return var

    def _slipped(self, b: np.ndarray) -> bool:
        """A receiver may lose a few samples without a word. The whole raster then sits somewhere else
        from one moment to the next, blanking included, which nothing on the screen can do. Moves it
        back; True if this beat should not count."""
        ref = self.shown - self.shown.mean()
        now = b - b.mean()
        energy = float(np.vdot(ref, ref).real)
        # too faint to tell, or still in its place
        if energy < 60 * self.noise:
            return False
        fit = abs(np.vdot(ref, now)) / energy
        chance = math.sqrt(self.noise / energy)
        usual, self.fit = self.fit, fit if self.fit is None else self.fit + 0.1 * (fit - self.fit)
        # a few samples lost move a page so little that most of it still fits
        if fit > self.STAYS and (usual is None or fit > usual - max(0.01, 6 * chance)):
            return False
        match = ifft(fft(now.ravel()) * np.conj(fft(ref.ravel())))
        by = int(np.abs(match).argmax())
        there, here = abs(match[by]), abs(match[0])
        side = (by + self.nc // 2) % self.nc - self.nc // 2
        # how much of a picture this beat holds: its halves share no noise. That taken off as measured
        # elsewhere, a tenth too little of it hid real jumps (live, 800x600: 15 times the picture)
        half = len(self.held) // 2
        one, two = _total(self.held[:half]) / half, _total(self.held[half:]) / (len(self.held) - half)
        heard = float(np.vdot(one - one.mean(), two - two.mean()).real)
        rough = self.noise * math.sqrt(2 * self.n)
        alike = there / math.sqrt(energy * max(heard, energy / 4, min(energy, rough)))
        # by whole lines it may be a page that scrolls
        clearly = 1 + min(0.2, max(0.01, 6 * chance))
        if (alike > self.SAME and there > clearly * here and (abs(side) > 1 or self.beats <= self.expect)
                and self._all_moved(now, ref, by, match[by])):
            # a whole number of samples, each a little wider than a bin
            wide = self.n * self.BEAT / (self.beat_s * self.fs)
            self.offset += round((self.n - by) / wide) * wide
            self.turned += float(np.angle(match[by]))
            self.match, self.fit = 0j, usual
            self.slips += 1
            self.jumps += self.beats > self.expect
            return True
        if self.beats <= self.expect - 20:  # just back: a beat that fits nowhere was cut by the hop
            # a few at most: live, a page changed while the radio was away was dropped for 50 s
            self.expect -= 1
            return True
        if (self.beats < self.doubt + 10 or alike < 0.4 or self.layer is not None
                or (not side and 2 * self.nc < by < self.n - 2 * self.nc)):
            return False
        self.doubt = self.beats        # it may have happened within this beat: the next one tells
        return True

    def _all_moved(self, now: np.ndarray, ref: np.ndarray, by: int, turn: complex) -> bool:
        """When only the page moved, the blanking beside it still fits better where it was."""
        turn = np.complex64(np.conj(turn) / abs(turn))
        there = power(now * turn - np.roll(ref.ravel(), by).reshape(ref.shape)).sum(0)
        gain = power(now * turn - ref).sum(0) - there
        return -float(gain[gain < 0].sum()) < 0.2 * float(gain[gain > 0].sum())

    def _slide(self, b: np.ndarray) -> None:
        """How far this beat sits beside the picture: the part of the difference that looks like
        the picture's own slope."""
        total, fits = slope(self.shown, self.calm, b)
        off = -fits / max(total, 1e-30)
        # as much trust as the slope stands out from the noise
        self.late = float(np.clip(off, -0.5, 0.5)) * total / (total + 200 * self.noise)
        self.offset -= 0.3 * self.late
        self.slide -= 0.02 * self.late / self.beat_s

    def _carry(self, b: np.ndarray, w: float) -> np.ndarray:
        """Scrolled text and dragged windows are not new, only somewhere else. A second layer of
        the averages rides along with whatever moves, and each spot of the picture changes over to
        it once that explains the signal better. Returns the beat, with its frames put on top of
        each other where they moved."""
        n = len(self.held)
        shown = self.shown if self.layer is None else self._clean(self.layer[0] / self.layer[1],
                                                                  1 / self.layer[1])
        if not self._settled() or self.beats >= self.seen[0] + 8:
            look = np.conj(fft2((shown - shown.mean())[:self.fast]))
            self.seen = self.beats, look, power(look)
        _, look, spectrum = self.seen
        energy = float(spectrum.sum()) / look.size ** 2
        # divided by the picture's own spectrum, as far as that is above the noise, the match is
        # a sharp point even for wide strokes and does not lean on what stands still
        noise = look.size / w
        look = look / (spectrum + noise)
        chance = np.sqrt(np.vdot(look, look).real * noise / 2) / look.size
        # clearly more than chance, and more than a trace of the picture
        chance = max(chance, 0.01 * float((spectrum / (spectrum + noise)).mean()))
        best, shift = 0.0, (0, 0)
        todo, tried = [self.speed], []
        while todo and len(tried) < 5:
            speed = todo.pop(0)
            if any(np.abs(speed - t).max() * n < 1 for t in tried):
                continue
            tried.append(speed)
            # what moved is missing where it was and extra where it is now
            x = self._along(speed) if speed.any() else b
            by, sure = self._shift(x - self.mean, look, speed * n + self.speed * n * self.lost,
                                   self.layer is not None and self.followed > 0)
            sure /= chance
            if sure > best * 1.02:
                best, shift, along, found = sure, by, x, speed
                if self.layer is not None and self.followed > 2 and np.abs(
                        np.array(by) - speed * n * (1 + self.lost)).max() <= 1:
                    break              # right where it was expected: no better guess to try
                by = by[0] - self.speed[0] * n * self.lost, by[1] - self.speed[1] * n * self.lost
                # moving all the time, or read off the middle of the beat, but for the part the
                # speed made up for
                by = np.array(by)
                todo = [by / n, (by - speed * (n - 1) / 2) / ((n + 1) / 2)]
            if sure < 7:
                break
        if best < 7:
            return self._rest(b)
        # a first guess of the speed may be well off, but not the direction
        off = np.abs(np.array(shift) - self.speed * n * (1 + self.lost))
        astray = self.layer is not None and np.any(off > (12, 3)) and not (
            self.followed < 3 and self.speed @ np.array(shift) > 0)
        if astray:
            return self._rest(b)
        if self.layer is None:
            self.layer = self.sum, self.known
            self.followed = 0
            self.moves = np.zeros((len(self.tiles), len(self.cells)), np.float32)
        self.speed = found + (0.3 if self.followed > 2 else 1) * (
            np.array(shift) / n / (1 + self.lost) - found)
        # never quite the right place: no more of the past than it takes to be clear of the noise
        total, known = (np.roll(x, shift, (0, 1)) for x in self.layer)
        keep = np.minimum(0.95, self.CLEAR / energy / known)
        edge = slice(0, shift[0]) if shift[0] > 0 else slice(self.vt + shift[0], self.vt)
        keep[edge] = 0.01                                  # comes in from outside
        total, known = total * keep, known * keep
        moved = total / known
        # who explains it better, spot by spot
        gain = self._rather(b, along, moved, known, w, shift)
        moves = np.clip(0.9 * self.moves + gain, -20, 20)
        spot, around = box(moves, (3, 3)) * 9, box(moves, (15, 9)) * 135
        take = (spot > 9) | ((around > 9) & (spot > -4))
        if gain[take].sum() < 30:                          # it came to rest
            return self._rest(b)
        self.lost, self.moves = 0, moves
        self.followed += 1
        take = self._wide(take)[self.tile_of]
        self.layer = total + w * along, known + w
        self.known = np.where(take, known, self.known)
        self.sum = np.where(take, total, self.sum)
        self.mean = np.where(take, moved, self.mean)
        self.shown = np.where(take, np.roll(shown, shift, (0, 1)), self.shown)
        for i, (x, v) in enumerate(self.ring):
            self.ring[i] = np.where(take, moved, x), v
        return np.where(take, along, b)

    def _clean(self, x: np.ndarray, var: np.ndarray) -> np.ndarray:
        return self.wide.clean(x, var) if self.wide else clean(x, var)

    def _rather(self, b: np.ndarray, along: np.ndarray, moved: np.ndarray, known: np.ndarray, w: float,
                shift: tuple[int, int]) -> np.ndarray:
        """How much better the layer that moves explains the beat than the picture does, per tile."""
        mean, before, shown = self.mean, self.known, self.shown
        if self.wide:
            b, along, moved, mean, shown = map(self._cells, (b, along, moved, mean, shown))
            known, before = (self.cell / self._cells(1 / x) for x in (known, before))
            many = self.nc / len(self.cells)
            w, shift = w * many, (shift[0], round(shift[1] / many))
        if compiled is not None:
            out = np.empty((len(self.tiles), b.shape[1]), np.float32)
            pics = (np.ascontiguousarray(x, t) for x, t in (
                (b, np.complex64), (mean, np.complex64), (before, np.float32),
                (along, np.complex64), (moved, np.complex64), (known, np.float32),
                (shown, np.complex64)))
            compiled.rather(*pics, out, self.vt, b.shape[1], self.TILE, 1 / w, *shift)
            return out
        own = 0.01 * power(shown)               # a tenth of the picture may be off
        var = 1 / w + 1 / before + own
        stay = power(b - mean) / var + np.log(var)
        var = 1 / w + 1 / known + np.roll(own, shift, (0, 1))
        return self._tile(stay - power(along - moved) / var - np.log(var)) * self.tile_rows

    def _rest(self, b: np.ndarray) -> np.ndarray:
        self.lost += 1
        if self.lost > 2 or self.layer is None:
            self.speed, self.layer, self.lost = np.zeros(2), None, 0
        return b

    def _shift(self, now: np.ndarray, look: np.ndarray, guess: np.ndarray, near_by: bool
               ) -> tuple[tuple[int, int], float]:
        """(rows, bins) by which the picture (its spectrum `look`) turns up in `now`, and how
        clearly. Among lines of text it is the one closest to the guess."""
        far, side = min(self.vt // 5, 120), max(2, self.nc // 8)
        # the inverse transform down the columns, then along the rows that are looked at only
        rows = ifft(fft2(now[:self.fast]) * look, axis=0, norm="forward")[np.arange(-far, far + 1)]
        rows *= np.float32(1 / look.size)
        near = np.roll(ifft(rows, axis=1, norm="forward").real, side, 1)[:, :2 * side + 1].copy()
        near[far, side] = 0
        lag = np.hypot(np.arange(-far, far + 1)[:, None] - guess[0],
                       (np.arange(-side, side + 1) - guess[1]) * far / side)
        # a page scrolls straight up or down, and few things are dragged at a slant
        near[:, :side] *= 0.8
        near[:, side + 1:] *= 0.8
        near[far] /= 0.8
        near = near * np.where(lag < 16, 1, 0.4) if near_by else near * (1 - 0.3 * lag / far)
        y, x = np.unravel_index(int(near.argmax()), near.shape)
        return (int(y) - far, int(x) - side), float(near[y, x])

    def _along(self, speed: np.ndarray) -> np.ndarray:
        """The frames of this beat, each moved to where the last one is."""
        n = len(self.held)
        total = np.zeros_like(self.held[0])
        for i, y in enumerate(self.held):
            by = [int(v) for v in np.rint(speed * (n - 1 - i))]
            if compiled is not None and y.dtype == np.complex64:
                compiled.pile(total, np.ascontiguousarray(y), *y.shape, *by)
            else:
                total += np.roll(y, by, (0, 1))
        return total / n

    def _change(self, b: np.ndarray, w: float) -> None:
        """Forget what no longer holds: per tile, the last n beats against all before them."""
        # what the lock's own small errors can do: a little of the level, a little of the slope
        shown, slope = self._energies(self.shown)
        own = 0.04 ** 2 * shown + 0.06 ** 2 * slope
        known = self._tile(self.known)
        best: np.ndarray | float = 0.0
        since = np.zeros(known.shape, np.int8)
        recent, weight = w * b, w
        total = self.sum + recent      # b itself is not in the sum yet
        for n in self.SPANS:
            # a longer look back changes slowly, so it is looked at less often
            if n > len(self.ring) + 1 or self.beats % max(1, n // 2):
                break
            for x, v in (self.ring[-i] for i in range(n // 2, n) if i):
                add(recent, x, v)
                weight += v
            before = known - (weight - w)
            old = before > 0.5 * w
            before = np.maximum(before, 0.5 * w)
            burst = sum(self.bursts[-i] for i in range(1, n + 1)) / n
            # recent / weight - (total - recent) / before, on tiles of equal age
            sure, enough = self._surprise(recent, total, 1 / weight + 1 / before, 1 / before,
                                          old / (burst / weight + self.loud / before + own))
            since = np.where((sure > enough) & (sure > best) & old, n, since)
            best = np.maximum(best, sure)
            if self.wide:
                burst = sum(self.burst_spots[-i] for i in range(1, n + 1)) / n
                sure, enough = self._surprise(
                    self._cells(recent), self._cells(total), self._cells(1 / weight + 1 / before),
                    self._cells(1 / before), self._cells(old.astype(np.float32), least=True)
                    / self._cells((burst / weight + self.loud_spots / before) / self.cell_of + own))
                sure = self._wide(sure) - SPOTS
                since = np.where((sure > enough) & (sure > best) & old, n, since)
                best = np.maximum(best, sure)
        for m in self.TWICE:
            if self.beats % m == 0:
                since = np.where((since == 0) & self._new_page(b, w, m), 2 * m, since)
        self.resets = float((since > 0).mean())
        if not self.resets:
            if not self.all_calm:
                self.calm += 0.3 * (1 - self.calm)
                self.all_calm = bool(self.calm.min() > 0.999)
                self.moving = float((self.calm < 0.5).mean())
            return
        self.all_calm = False
        self.calm += 0.3 * ((since == 0)[self.tile_of] - self.calm)
        self.moving = float((self.calm < 0.5).mean())
        since = since[self.tile_of]
        for n in self.SPANS:
            hit = since == n
            if hit.any():              # only the beats since then, b still to come
                past = [self.ring[-i] for i in range(1, n)]
                self.sum[hit] = sum(v * x[hit] for x, v in past)
                self.known[hit] = sum(v for _, v in past)

    def _new_page(self, b: np.ndarray, w: float, m: int) -> np.ndarray:
        """Which tiles lie in a large part of the picture that holds something else now. A wide radio has
        so much noise in each tile that no change stands out there, and another page was added to the one
        before for minutes. Summed over a large part it does: the old detail is missing in the last
        beats, and what two looks at them agree on, which share no noise, is new. m: beats per look."""
        none = np.zeros((len(self.tiles), self.nc), bool)
        if len(self.ring) < 2 * m or self.beats < 4 * m:
            return none
        last = [(b, w), *(self.ring[-i] for i in range(1, 2 * m))]
        looks = [sum(v * x for x, v in part) / sum(v for _, v in part) for part in (last[:m], last[m:])]
        before = self.known - sum(v for _, v in last[1:])
        then = self.sum - sum(v * x for x, v in last[1:])
        fine = before > 2 * m * w
        if not fine.any():
            return none
        then = np.where(fine, then / np.maximum(before, w), 0)
        down = np.linspace(0, self.vt, self.PARTS[0] + 1).astype(int)[:-1]
        across = np.linspace(0, self.nc, min(self.PARTS[1], self.nc // 3) + 1).astype(int)[:-1]

        def total(x: np.ndarray) -> np.ndarray:
            return np.add.reduceat(np.add.reduceat(x, down, 0), across, 1).astype(float)

        def sums(x: np.ndarray) -> np.ndarray:
            return total(x.real) + 1j * total(x.imag)

        def along(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            return sums(x * np.conj(y))

        count, level = total(fine), sums(then)
        power_then = total(power(then))
        off = self.loud[self.tile_of] / np.maximum(before, w) * fine     # noise in what was there before
        own = np.maximum(power_then - total(off), 1e-30)
        # a fade makes all of it weaker, and another page turns it a little, as both are measured against
        # the old one. What did not change, at least the blanking, tells by how much
        sure, rest, turned = own > 200 * self.noise / (2 * m), [], []
        for x in looks:
            kept = along(x, then)[sure] / own[sure]
            kept = kept[np.argsort(np.abs(kept))[-(kept.size // 5):]] if kept.size > 8 else np.ones(1)
            gain = complex(np.median(kept.real), np.median(kept.imag))
            gain *= float(np.clip(abs(gain), 0.3, 1.0)) / max(abs(gain), 1e-9)
            rest.append((x - np.complex64(gain) * then) * fine)
            turned.append(x * np.complex64(1 / gain) * fine)
        # the old detail, where there is enough of it: is it still there? What another transmitter adds
        # does not look like it, so that alone is no change
        count = np.maximum(count, 1)
        detail = np.maximum(own - np.abs(level) ** 2 / count, 1e-30)
        now = (turned[0] + turned[1]) / 2
        still = (along(now, then) - sums(now) * np.conj(level) / count).real / detail
        # the noise of the last beats along the old detail, and along the noise that is left in the old
        rough = np.sqrt(self.noise / (4 * m) * (detail + total(off))) / detail / max(abs(gain), 0.3)
        seen = rough < 0.2
        lost = seen & (still < 0.5) & (1 - still > 4 * rough)
        share = np.count_nonzero(lost) / max(1, np.count_nonzero(seen))
        if not lost.any():
            return none
        # where there was none: something new, next to what was lost
        new = total((rest[0] * np.conj(rest[1])).real) - abs(gain) ** 2 * total(off)
        new = (new > 2 * self.noise / m * np.sqrt(count / 2)) & (new > np.maximum(detail / 4, own / 50))
        near = maximum_filter1d(maximum_filter1d(lost, 3, 0), 3, 1) if share < 0.25 else True
        hit = lost | (new & near)
        if share > 0.4:                 # another page: what seems the same has just not stood out yet
            hit[:] = True               # (a film does not get here, as nothing in it grows old)
        row = np.searchsorted(down, self.tiles, side="right") - 1
        col = np.searchsorted(across, np.arange(self.nc), side="right") - 1
        return hit[row][:, col] & fine[self.tiles]

    def _tile(self, x: np.ndarray) -> np.ndarray:
        """Mean over each few rows."""
        return np.add.reduceat(x, self.tiles, axis=0, dtype=np.result_type(x, np.float32)
                               ) / self.tile_rows

    def _cells(self, x: np.ndarray, least: bool = False) -> np.ndarray:
        """Mean over each few bins, or the least of them."""
        if least:
            return np.minimum.reduceat(x, self.cells, axis=1)
        return np.add.reduceat(x, self.cells, axis=1) / self.cell

    def _wide(self, x: np.ndarray) -> np.ndarray:
        """Back from a value for each few bins to one for each bin."""
        return x if x.shape[1] == self.nc else np.repeat(x, self.cell.astype(int), 1)

    def _energies(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Power per tile, of x and of its slope along the line."""
        if compiled is None:
            return (self._tile(power(x)),
                    self._tile(power(np.roll(x, -1, 1) - np.roll(x, 1, 1))))
        out = np.empty((2, len(self.tiles), self.nc), np.float32)
        compiled.energies(np.ascontiguousarray(x, np.complex64), out[0], out[1], *x.shape, self.TILE)
        return out[0], out[1]

    def _surprise(self, x: np.ndarray, y: np.ndarray, a: np.ndarray, b: np.ndarray, sure: np.ndarray
                  ) -> tuple[np.ndarray, float]:
        """How unlikely the differences x * a - y * b are as noise (its power is 1 / sure; a, b and
        sure are per tile). Per tile: the most of a small strong change, a large faint one and a large
        even one, as -log10 of the chance. And how much is enough: where a lot has changed, less is
        needed to believe the next one."""
        if compiled is not None:
            out = np.empty(sure.shape, np.float32)
            x, y = (np.ascontiguousarray(v, np.complex64) for v in (x, y))
            a, b, sure = (np.ascontiguousarray(v, np.float32) for v in (a, b, sure))
            enough = compiled.surprise(x, y, a, b, sure, out, *x.shape,
                                       self.TILE, PATCHES, STEPS, self.wrong)
            return out, enough
        on = sure > 0
        if not on.any():
            return np.zeros(sure.shape, np.float32), 99.0
        d = x * a[self.tile_of] - y * b[self.tile_of]
        stats = (self._tile(power(d)) * sure,
                 power(box(self._tile(d) * np.sqrt(3 * self.tile_rows * sure), (3, 1))))
        out, found = np.zeros(sure.shape, np.float32), np.zeros(len(STEPS))
        # a few thousand values tell what is normal, taken so that they come from every column
        every = max(3, np.count_nonzero(on) // 3500)
        while every > 3 and math.gcd(every, self.nc) > 1:
            every += 1
        for which, *size, top, low, mid in PATCHES:
            z = box(stats[which], size)
            if size != [1, 1]:
                z = z / np.maximum(box(on.astype(np.float32), size), 0.3)
            # interference comes in stripes and bursts, so what is normal is read off the calmest
            # part: the blanking alone is more than that
            a, b = np.percentile(z[on][::every], (5, 15))
            z = 1 + (z - max(1.0, float(b) / mid)) / max(1.0, float(b - a) / (mid - low))
            z = np.maximum(z, 1)
            z = 6 / (top - 1 - np.log(top)) * (z - 1 - np.log(z)) * on
            # patches overlap: one that is found is found at all the tiles it covers
            found += [np.count_nonzero(z > t) / np.prod(size) for t in STEPS]
            # all of the patch is in doubt
            for axis, n in enumerate(size):
                if n > 1:
                    z = maximum_filter1d(z, n, axis, mode="wrap")
            out = np.maximum(out, z)
        chance = len(PATCHES) * np.count_nonzero(on) * 10.0 ** -np.array(STEPS)
        ok = np.flatnonzero(chance < self.wrong * found)
        return out, STEPS[ok[0]] if len(ok) else STEPS[-1]

    def picture(self) -> np.ndarray | None:
        """Complex (v_total, bins) raster, each spot as fine as its averaging allows."""
        if self.locked:
            return self.shown
        return self.start.picture() if self.start.half else None


def _smooth_below(n: int) -> int:
    """The largest number up to n that a Fourier transform is fast for."""
    return next(m for m in range(n, 0, -1) if next_fast_len(m) == m)


def power(x: np.ndarray) -> np.ndarray:
    return x.real ** 2 + x.imag ** 2


def add(total: np.ndarray, x: np.ndarray, by: float) -> None:
    """total += by * x"""
    if compiled is not None and total.dtype == x.dtype == np.complex64:
        compiled.lean(total, np.ascontiguousarray(x), by)
    else:
        total += by * x


def _total(xs: list[np.ndarray]) -> np.ndarray:
    out = xs[0].copy()
    for x in xs[1:]:
        out += x
    return out


def slope(shown: np.ndarray, calm: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Energy of the picture's slope along the lines, and how much b - shown looks like it."""
    if compiled is not None:
        x, b = (np.ascontiguousarray(v, np.complex64) for v in (shown, b))
        return compiled.slope(x, np.ascontiguousarray(calm, np.float32), b, *x.shape)
    g = np.roll(shown, -1, 1) - np.roll(shown, 1, 1)
    g *= 0.5 * calm
    return float(np.vdot(g, g).real), float(np.vdot(g, b - shown).real)


def box(x: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    for axis, n in enumerate(size):
        if n > 1:
            x = (uniform_filter1d(x.real, n, axis, mode="wrap")
                 + 1j * uniform_filter1d(x.imag, n, axis, mode="wrap")) if np.iscomplexobj(x) \
                else uniform_filter1d(x, n, axis, mode="wrap")
    return x


def clean(x: np.ndarray, var: np.ndarray, levels: tuple = ()) -> np.ndarray:
    """Take out what noise of the given power explains. The picture is split into ever coarser
    detail (a bin is as wide as about 16 rows, so rows first), and detail is kept as far as it
    stands out around that spot."""
    levels = levels or LEVELS
    out = np.zeros_like(x)
    if compiled is not None and x.dtype == np.complex64:
        compiled.clean(np.ascontiguousarray(x), np.ascontiguousarray(var, np.float32), out, *x.shape,
                       levels)
        return out
    for rows, bins, share, strict in levels:
        low = smooth(x, rows, bins)
        d = x - low
        # coarse detail is as strong a few rows on: one look for all of those
        step = max(1, rows // 4)
        p = box(power(d[::step]), (4 * rows // step + 1, 3))
        keep = np.maximum(0, 1 - strict * share * var[::step] / (p + 1e-30))
        out += d * np.repeat(keep, step, 0)[:len(d)]
        x = low
    return out + x


# rows and bins between the taps of each split, the share of white noise in its detail, and how
# many times that the detail has to be: single lines look like noise the most
LEVELS = ((2, 1, 0.375, 2.5), (4, 1, 0.110, 2.5), (8, 1, 0.045, 1.5), (16, 2, 0.0475, 1.5),
          (32, 4, 0.0079, 1.5))
FINE, MANY = 12, 100            # pixels in a bin, and bins in a line, from which the radio is a wide one
SPOT = 30                       # pixels that are judged together, about what a bin of 2.5 MS/s is
SPOTS = 6                       # how much surer than by chance a change in them has to be: others'
                                # signals are not chance, and restarted areas where nothing changed


class Wide:
    """clean() for a radio whose bins are a few pixels instead of thirty. What is wide, as lines of text
    and areas are, stands out of the noise only once its bins are added up in step, before anything is
    judged: that part is cleaned as a narrow radio's picture is. The thin rest is cleaned on its own, as
    far across as down. So the picture is never noisier than a narrow radio's, and finer where it can."""

    def __init__(self, px: float) -> None:
        self.steps: list[int] = []              # of the smoothing along the line: about SPOT wide
        while sum(s * s for s in self.steps) / 2 < 0.8 * (SPOT / 2.5 / px) ** 2:
            self.steps.append(len(self.steps) + 1)
        self.side = spot = round(SPOT / px)
        coarse = ((2, 0), (4, 0), (8, 0), (16, spot), (32, 2 * spot))
        fine = tuple((rows, round(rows / 2 / px) if rows > 4 else 0) for rows in (2, 4, 8, 16, 32))
        f = np.fft.fftfreq(512)
        low = np.prod([(1 + np.cos(2 * np.pi * f * s)) / 2 for s in self.steps], axis=0)
        self.coarse, self.fine = self._levels(coarse, low), self._levels(fine, 1 - low)

    @staticmethod
    def _levels(sizes: tuple, kept: np.ndarray) -> tuple:
        """As LEVELS, for noise of which only `kept` of each frequency along the line is there."""
        f = np.fft.fftfreq(512)
        left, out = np.ones((len(f), 1)) * kept, []
        for (rows, side), (*_, strict) in zip(sizes, LEVELS, strict=True):
            down, along = (1 + np.cos(np.pi * rows * f)) / 2, (1 + np.cos(2 * np.pi * side * f)) / 2
            low = left * down[:, None] * along
            out.append((rows, max(1, 2 * side), float(((left - low) ** 2).mean()), strict))
            left = low
        return tuple(out)

    def clean(self, x: np.ndarray, var: np.ndarray) -> np.ndarray:
        if float(var.max()) > 3 * float(var.min()):
            # noise from a spot that just started again must not pass for detail right beside it
            var = maximum_filter1d(var, 33, 0, mode="wrap")
            var = maximum_filter1d(var, 2 * self.side + 1, 1, mode="wrap")
        wide = x
        for s in self.steps:
            wide = smooth(wide, 0, 2 * s)
        return clean(wide, var, self.coarse) + clean(x - wide, var, self.fine)


# where a change is looked for: energy or even level, tiles, bins, the highest value white noise
# reaches about once in a million, and its 5 and 15 % points
PATCHES = ((0, 1, 1, 5.5, 0.34, 0.51), (0, 3, 3, 2.1, 0.74, 0.83), (1, 3, 3, 4.8, 0.43, 0.58),
           (1, 7, 5, 2.5, 0.65, 0.76))


# what may be enough for a change, and how many of those found may be noise: in a faint picture, and
# in a strong one. There are thousands of looks a minute
STEPS = (6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0)
ALIKE = 0.6                     # halves of the signal as alike as this: the lock is found ...
FAINT = 0.3                     # ... or this twice, in a few seconds of a faint one. Noise gets to 0.15
WRONG = 1e-4, 1e-2


def smooth(x: np.ndarray, rows: int, bins: int) -> np.ndarray:
    """[1 2 1] / 4 with holes, periodic."""
    for axis, by in ((0, rows // 2), (1, bins // 2)):
        if by:
            x = np.concatenate([x[-by:], x, x[:by]]) if axis == 0 else \
                np.concatenate([x[:, -by:], x, x[:, :by]], 1)
            n = x.shape[axis]
            y = x[:n - 2 * by] + x[2 * by:] if axis == 0 else x[:, :n - 2 * by] + x[:, 2 * by:]
            y *= 0.5
            y += x[by:n - by] if axis == 0 else x[:, by:n - by]
            y *= 0.5
            x = y
    return x
