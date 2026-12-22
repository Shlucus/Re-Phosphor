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

from collections import deque

import numpy as np
from scipy.fft import fft2, ifft, ifft2
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from rephos.live.still import StillFolder


class ClearFolder:
    """push() complex samples, then picture() at any time once locked()."""

    BEAT = 6                       # frames per update of the picture
    SPANS = (1, 2, 4, 8, 16)       # beats: how far back a change is looked for
    TILE = 4                       # rows that are judged together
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
        self.tiles = np.arange(0, self.vt, self.TILE)
        self.tile_rows = np.diff(np.append(self.tiles, self.vt))[:, None].astype(np.float32)
        self.tile_of = np.repeat(np.arange(len(self.tiles)), self.tile_rows[:, 0].astype(int))
        self.noise = self.usual = 0.0
        self.beats = 0
        self.resets = 0.0

    @property
    def seconds(self) -> float:
        """How long the picture has been averaged where it stood still."""
        if not self.locked:
            return self.start.seconds
        return float(np.median(self.known[::4])) * self.usual * self.beat_s

    @property
    def quality(self) -> float:
        """How sure the picture is, 0..1: before the lock, how alike two halves of the signal
        are; then the share of its detail that is not noise, seen over areas as high as wide."""
        if not self.locked:
            return self.start.agreement() if self.start.half else 0.0
        detail = float(np.var(self.shown))
        return detail / (detail + float(np.mean(1 / self.known)) / 12)

    # ---- lock

    def _begin(self) -> None:
        """Take over the lock found by the still-picture solver, and its pieces of signal."""
        s = self.start
        self.rider = s.rider
        self.rider.steps = round(self.rider.frame)      # from here on frame by frame
        self.layer: tuple[np.ndarray, np.ndarray] | None = None
        self.lost = 0
        self.speed = np.zeros(2)       # of what moves on the screen, rows and bins per frame
        self.slide, self.offset = s.slide, 0.0
        self.sum = np.zeros((self.vt, self.nc), np.complex64)
        self.known = np.zeros((self.vt, self.nc), np.float32)    # 1 / power of its noise
        self.match, self.hold = 0j, 0.0
        self.ring: deque[tuple[np.ndarray, float]] = deque(maxlen=max(self.SPANS))
        self.held: list[np.ndarray] = []
        self.calm = np.ones((self.vt, self.nc), np.float32)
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
        self.at = self.rider.at
        self.turned = float(s.phase[-1])
        self.locked = True

    def skip(self, samples: int) -> None:
        self.start.skip(samples)

    def push(self, x: np.ndarray) -> None:
        if self.locked:
            for p in self.rider.push(x):
                self.offset += self.slide * (p.at - self.at) / self.fs
                self.at = p.at
                y = self.start.raster(p, self.slide, self.offset) * np.exp(-1j * self.turned)
                self._piece(y.reshape(self.vt, self.nc).astype(np.complex64))
            return
        s = self.start
        before = s.fresh // 10
        s.push(x)
        if s.fresh >= 20 and s.fresh // 10 != before:
            s.solve()
            if s.agreement() > 0.6:
                self._begin()

    # ---- picture

    def _piece(self, y: np.ndarray, beat: int = 0) -> None:
        lock = not beat
        beat = beat or self.BEAT
        if self.beats:
            # the tone's phase is also the mean colour of the screen: hold on to the picture
            # itself, where that is not changing. A weak one needs a few pieces for that
            self.match = self.match * self.hold + complex(np.vdot(self.ref, y))
            turn = float(np.angle(self.match))
            y = y * np.complex64(np.exp(-1j * turn))
            if lock:
                self.turned += 0.3 * turn
                self.match *= np.exp(-0.3j * turn)
        self.held.append(y)
        if len(self.held) == beat:
            first, last = sum(self.held[:beat // 2]), sum(self.held[beat // 2:])
            d = first - last
            self._beat((first + last) / beat,
                       float(np.median(d.real ** 2 + d.imag ** 2)) / np.log(2) / beat ** 2, lock)
            self.held = []

    def _beat(self, b: np.ndarray, noise: float, lock: bool) -> None:
        """noise: power of it in one bin of b. Every beat counts by how quiet it was."""
        self.noise = noise
        self.usual += (noise - self.usual) * (0.02 if self.usual else 1.0)
        w = 1 / noise
        if self.beats >= 2:
            if lock:
                self._slide(b)
            if lock:
                b = self._carry(b, w)
            self._change(b, w)
        self.sum += w * b
        self.known += w
        most = self.max_n / self.usual
        over = self.known > most
        if over.any():
            f = np.where(over, most / self.known, 1).astype(np.float32)
            self.sum *= f
            self.known *= f
        self.ring.append((b, w))
        self.beats += 1
        self.mean = self.sum / self.known
        self.shown = clean(self.mean, 1 / self.known)
        self.ref = self.shown * self.calm
        # pieces to look at for a phase good to about 0.1 radian
        sure = float(np.vdot(self.ref, self.ref).real) / (noise * len(self.held))
        self.hold = max(0.0, 1 - sure / 50)

    def _slide(self, b: np.ndarray) -> None:
        """How far this beat sits beside the picture: the part of the difference that looks like
        the picture's own slope."""
        g = (np.roll(self.shown, -1, 1) - np.roll(self.shown, 1, 1)) / 2 * self.calm
        power = float(np.vdot(g, g).real)
        off = -float(np.vdot(g, b - self.shown).real) / max(power, 1e-30)
        # as much trust as the slope stands out from the noise
        self.late = float(np.clip(off, -0.5, 0.5)) * power / (power + 200 * self.noise)
        self.offset -= 0.1 * self.late
        self.slide -= 0.005 * self.late / self.beat_s

    def _carry(self, b: np.ndarray, w: float) -> np.ndarray:
        """Scrolled text and dragged windows are not new, only somewhere else. A second layer of
        the averages rides along with whatever moves, and each spot of the picture changes over to
        it once that explains the signal better. Returns the beat, with its frames put on top of
        each other where they moved."""
        n = len(self.held)
        shown = self.shown if self.layer is None else clean(self.layer[0] / self.layer[1],
                                                            1 / self.layer[1])
        look = np.conj(fft2(shown - shown.mean()))
        power = look.real ** 2 + look.imag ** 2
        energy = float(power.sum()) / look.size ** 2
        # divided by the picture's own spectrum, as far as that is above the noise, the match is
        # a sharp point even for wide strokes and does not lean on what stands still
        noise = look.size / w
        look = look / (power + noise)
        chance = np.sqrt(np.vdot(look, look).real * noise / 2) / look.size
        # clearly more than chance, and more than a trace of the picture
        chance = max(chance, 0.01 * float((power / (power + noise)).mean()))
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
                by = by[0] - self.speed[0] * n * self.lost, by[1] - self.speed[1] * n * self.lost
                # moving all the time, or read off the middle of the beat, but for the part the
                # speed made up for
                by = np.array(by)
                todo = [by / n, (by - speed * (n - 1) / 2) / ((n + 1) / 2)]
            if sure < 7:
                break
        # a first guess of the speed may be well off, but not the direction
        off = np.abs(np.array(shift) - self.speed * n * (1 + self.lost)) if best else 0
        astray = self.layer is not None and np.any(off > (12, 3)) and not (
            self.followed < 3 and self.speed @ np.array(shift) > 0)
        if best < 7 or astray:
            return self._rest(b)
        if self.layer is None:
            self.layer = self.sum, self.known
            self.followed = 0
            self.moves = np.zeros((len(self.tiles), self.nc), np.float32)
        self.speed = found + (0.3 if self.followed > 2 else 1) * (
            np.array(shift) / n / (1 + self.lost) - found)
        own = (0.1 * np.abs(self.shown)) ** 2
        # never quite the right place: no more of the past than it takes to be clear of the noise
        total, known = (np.roll(x, shift, (0, 1)) for x in self.layer)
        keep = np.minimum(0.95, self.CLEAR / energy / known)
        edge = slice(0, shift[0]) if shift[0] > 0 else slice(self.vt + shift[0], self.vt)
        keep[edge] = 0.01                                  # comes in from outside
        total, known = total * keep, known * keep
        moved = total / known
        # who explains it better, spot by spot
        d = b - self.mean
        var = 1 / w + 1 / self.known + own
        stay = (d.real ** 2 + d.imag ** 2) / var + np.log(var)
        d = along - moved
        var = 1 / w + 1 / known + np.roll(own, shift, (0, 1))
        go = (d.real ** 2 + d.imag ** 2) / var + np.log(var)
        gain = self._tile(stay - go) * self.tile_rows
        moves = np.clip(0.9 * self.moves + gain, -20, 20)
        spot, around = box(moves, (3, 3)) * 9, box(moves, (15, 9)) * 135
        take = (spot > 9) | ((around > 9) & (spot > -4))
        if gain[take].sum() < 30:                          # it came to rest
            return self._rest(b)
        self.lost, self.moves = 0, moves
        self.followed += 1
        take = take[self.tile_of]
        self.layer = total + w * along, known + w
        self.known = np.where(take, known, self.known)
        self.sum = np.where(take, total, self.sum)
        self.mean = np.where(take, moved, self.mean)
        self.shown = np.where(take, np.roll(shown, shift, (0, 1)), self.shown)
        for i, (x, v) in enumerate(self.ring):
            self.ring[i] = np.where(take, moved, x), v
        return np.where(take, along, b)

    def _rest(self, b: np.ndarray) -> np.ndarray:
        self.lost += 1
        if self.lost > 2 or self.layer is None:
            self.speed, self.layer, self.lost = np.zeros(2), None, 0
        return b

    def _shift(self, now: np.ndarray, look: np.ndarray, guess: np.ndarray, near_by: bool
               ) -> tuple[tuple[int, int], float]:
        """(rows, bins) by which the picture (its spectrum `look`) turns up in `now`, and how
        clearly. Among lines of text it is the one closest to the guess."""
        match = ifft2(fft2(now) * look).real
        far, side = min(self.vt // 5, 120), max(2, self.nc // 8)
        near = np.roll(match, (far, side), (0, 1))[:2 * far + 1, :2 * side + 1]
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
            by = np.rint(speed * (n - 1 - i)).astype(int)
            total += np.roll(y, tuple(by), (0, 1)) if by.any() else y
        return total / n

    def _change(self, b: np.ndarray, w: float) -> None:
        """Forget what no longer holds: per tile, the last n beats against all before them."""
        # what the lock's own small errors can do: a little of the level, a little of the slope
        slope = np.abs(np.roll(self.shown, -1, 1) - np.roll(self.shown, 1, 1))
        own = (0.04 * np.abs(self.shown)) ** 2 + (0.06 * slope) ** 2
        best: np.ndarray | float = 0.0
        since = np.zeros((len(self.tiles), self.nc), np.int8)
        recent, weight = np.zeros_like(self.sum), 0.0
        kept = []
        last = max(n for n in self.SPANS if self.beats % max(1, n // 2) == 0)
        for n, (x, v) in enumerate([(b, w), *reversed(self.ring)][:last], 1):
            recent = recent + v * x
            weight += v
            # a longer look back changes slowly, so it is looked at less often
            if n not in self.SPANS or (self.beats % max(1, n // 2)):
                continue
            # b itself is not in the sum yet
            kept.append((recent - w * b, weight - w))
            before = self.known - (weight - w)
            old = before > 0.5 * w
            before = np.maximum(before, 0.5 * w)
            d = recent / weight - (self.sum - (recent - w * b)) / before
            d = d * old / np.sqrt(1 / weight + 1 / before + own)
            sure = self._surprise(d) * (self._tile(old) > 0.5)
            since = np.where((sure > 1.3) & (sure > best), len(kept), since)
            best = np.maximum(best, sure)
        self.resets = float((since > 0).mean())
        self.calm += 0.3 * ((since == 0)[self.tile_of] - self.calm)
        if not self.resets:
            return
        since = since[self.tile_of]
        for i, (total, known) in enumerate(kept, 1):
            hit = since == i
            self.sum[hit] = total[hit]
            self.known[hit] = known

    def _tile(self, x: np.ndarray) -> np.ndarray:
        """Mean over each few rows."""
        return np.add.reduceat(x, self.tiles, axis=0, dtype=np.result_type(x, np.float32)
                               ) / self.tile_rows

    def _surprise(self, d: np.ndarray) -> np.ndarray:
        """How far the differences d (noise power 1) are above noise, per tile, 1 being more than
        noise ever does: the most of a small strong change, a large faint one and a large even one."""
        energy = self._tile(d.real ** 2 + d.imag ** 2)
        level = self._tile(d) * np.sqrt(self.tile_rows)
        level = box(level, (3, 1)) * np.sqrt(3)
        even = level.real ** 2 + level.imag ** 2
        out = None
        # highest value white noise reaches about once in a million, and its 5 and 15 % points
        for z, size, top, low, mid in ((energy, (1, 1), 5.5, 0.34, 0.51),
                                       (energy, (3, 3), 2.1, 0.74, 0.83),
                                       (even, (3, 3), 4.8, 0.43, 0.58),
                                       (even, (7, 5), 2.5, 0.65, 0.76)):
            z = box(z, size)
            # interference comes in stripes and bursts, so what is normal is read off the calmest
            # part: the blanking alone is more than that
            a, b = np.percentile(z.ravel()[::3], (5, 15))
            z = (z - max(1.0, float(b) / mid)) / (top - 1) / max(1.0, float(b - a) / (mid - low))
            # all of the patch is in doubt
            for axis, n in enumerate(size):
                if n > 1:
                    z = maximum_filter1d(z, n, axis, mode="wrap")
            out = z if out is None else np.maximum(out, z)
        return out

    def picture(self) -> np.ndarray | None:
        """Complex (v_total, bins) raster, each spot as fine as its averaging allows."""
        if self.locked:
            return self.shown
        return self.start.picture() if self.start.half else None


def box(x: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    for axis, n in enumerate(size):
        if n > 1:
            x = (uniform_filter1d(x.real, n, axis, mode="wrap")
                 + 1j * uniform_filter1d(x.imag, n, axis, mode="wrap")) if np.iscomplexobj(x) \
                else uniform_filter1d(x, n, axis, mode="wrap")
    return x


def clean(x: np.ndarray, var: np.ndarray) -> np.ndarray:
    """Take out what noise of the given power explains. The picture is split into ever coarser
    detail (a bin is as wide as about 16 rows, so rows first), and detail is kept as far as it
    stands out around that spot."""
    out = np.zeros_like(x)
    for rows, bins, share, strict in LEVELS:
        low = smooth(x, rows, bins)
        d = x - low
        p = box(d.real ** 2 + d.imag ** 2, (4 * rows + 1, 3))
        out += d * np.maximum(0, 1 - strict * share * var / (p + 1e-30))
        x = low
    return out + x


# rows and bins between the taps of each split, the share of white noise in its detail, and how
# many times that the detail has to be: single lines look like noise the most
LEVELS = ((2, 1, 0.375, 2.5), (4, 1, 0.110, 2.5), (8, 1, 0.045, 1.5), (16, 2, 0.0475, 1.5),
          (32, 4, 0.0079, 1.5))


def smooth(x: np.ndarray, rows: int, bins: int) -> np.ndarray:
    """[1 2 1] / 4 with holes, periodic."""
    r = rows // 2
    x = (np.roll(x, r, 0) + np.roll(x, -r, 0)) / 4 + x / 2
    if bins > 1:
        c = bins // 2
        x = (np.roll(x, c, 1) + np.roll(x, -c, 1)) / 4 + x / 2
    return x
