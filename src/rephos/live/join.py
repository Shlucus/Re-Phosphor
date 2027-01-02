"""Sharper still pages: join the picture heard at neighbouring frequencies.

A still page repeats every frame, so everything it sends out sits on the comb of the frame rate. One
tuning hears a slice of that comb as wide as the radio's sample rate; slices heard one after the other
at frequencies a little apart overlap, and where they overlap they hear the same lines. That overlap
tells how to put each slice next to the others (a small delay, a phase and a gain), and the slices
together hold finer detail across the line than any one of them.

Measured with an RTL-SDR at 1.5 ft on an 800x600 page: three slices 1 MHz apart, 3 s each, in one
stream (the radio retuned in between) raised how well the headline matched the page from 0.64 to 0.78.

Everything here is done on samples that were already heard: Spectrum per slice, then join()."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.fft import fft, ifft

from rephos.live.folder import cu8_to_complex
from rephos.live.still import compiled

ROW = 1000              # samples turned by the same phase
PIECE_S = 0.1           # the tone's phase is followed piece by piece, it wanders a little
TRIES_PPM = 0.04        # no finer steps than this while nothing is known about the frame rate yet
MISS_LINES = 8          # how many frame-rate lines a tuning may miss the frequency asked for by
SHIFT_BINS = 12         # how far slices of one stream may sit apart in time, in bins
EDGE = 0.47             # of the sample rate: past this, a slice's own filter takes over (Radio.edge)
RAMP = 0.08             # of the sample rate: weights fade out over this towards the edge


@dataclass
class Slice:
    """Samples heard at one tuning, complex or as the radio sends them: (samples, 2) of 8-bit I and Q,
    a quarter of the memory. at: number of the first sample in the stream, so that every slice of one
    stream shares one clock."""
    freq_hz: float
    x: np.ndarray
    at: int = 0


@dataclass
class Spectrum:
    """One slice on the frame-rate comb. line: number of the comb line (absolute frequency over the
    frame rate) for each value; s: the average; s1, s2: of each half (they tell what is noise);
    f: offset from the tuning, Hz; w: how much each value can be trusted, 0..1."""
    line: np.ndarray
    s: np.ndarray
    s1: np.ndarray
    s2: np.ndarray
    f: np.ndarray
    w: np.ndarray
    agree: float
    ppm: float = 0.0


def _complex(x: np.ndarray) -> np.ndarray:
    return x if np.iscomplexobj(x) else cu8_to_complex(x.ravel())


def _offset(x: np.ndarray, rate: float, freq_hz: float, frame_hz: float, v_total: int,
            edge: float) -> float:
    """How far (Hz) the comb sits from where the tuning says, within half a frame rate: the offset
    that puts the most power on the lines of the line rate and their frame-rate neighbours. Which
    line is which is told later (_label)."""
    n = len(x)
    z = fft(_complex(x), overwrite_x=x.dtype == np.uint8)

    def power(at: np.ndarray) -> np.ndarray:        # only a fifth of it is ever looked at
        v = z[at]
        return v.real ** 2 + v.imag ** 2

    d = rate / n
    line_hz = frame_hz * v_total
    lines = np.arange(np.ceil((freq_hz - edge * rate) / line_hz),
                      np.floor((freq_hz + edge * rate) / line_hz) + 1) * line_hz - freq_hz
    near = (lines[:, None] + np.arange(-3, 4)[None] * frame_hz).ravel()
    span = int(3000 / d)
    centre = np.round(lines / d).astype(np.int64)
    ref = np.median(power((centre[:, None] + np.arange(-span, span + 1)[None]) % n), axis=1)
    ref = np.repeat(ref, 7)
    tries = np.arange(-frame_hz / 2, frame_hz / 2, d / 2)       # the comb repeats every frame_hz
    at = np.round((near[None] + tries[:, None]) / d).astype(np.int64) % n
    score = np.minimum(power(at) / ref[None], 60).sum(1)
    return float(tries[int(np.argmax(score))])


def _lock(v: np.ndarray, rounds: int = 10) -> tuple[np.ndarray, float]:
    """Phase of each piece that makes them add up, each against all the others, and how well they
    then add up (0: noise, more is better)."""
    ph = np.zeros(len(v))
    for _ in range(rounds):
        u = v * np.exp(-1j * ph)[:, None]
        total = u.sum(0)
        ph = np.angle(np.einsum("ij,ij->i", v, np.conj(total[None] - u)))
    u = v * np.exp(-1j * ph)[:, None]
    return ph, float(np.sum(np.abs(u.sum(0)) ** 2) / np.sum(np.abs(u) ** 2) - 1)


def _off_ppm(tilted: Callable[[float, int], np.ndarray], pieces: int, step: float) -> float:
    """How far off the frame rate is, in ppm. tilted: the first so many pieces as they are if it is that
    far off; step: fine enough for one piece. The wider and the longer the signal, the sharper the right
    value stands out, and the easier it is stepped over. So first with a part of the pieces, in wide
    steps, then with twice as many near there, until it is all of them."""
    ppm, reach, many = 0.0, 1.2, min(pieces, max(3, int(step / TRIES_PPM)))
    while True:
        fine = step / many
        side = math.ceil(reach / fine)
        fit = [_lock(tilted(ppm + k * fine, many), 6)[1] for k in range(-side, side + 1)]
        best = int(np.argmax(fit))
        ppm += (best - side) * fine
        if many == pieces:
            break
        reach, many = 2 * fine, min(pieces, 2 * many)
    if 0 < best < 2 * side:                             # the top lies between two steps
        a, b, c = fit[best - 1:best + 2]
        ppm += fine * (a - c) / (2 * (a - 2 * b + c) or 1.0)
    return ppm


def _frame(x: np.ndarray, start: int, turn: float, per_frame: float, bins: int) -> np.ndarray:
    """Average frame of a piece of signal, `bins` values. start: number of its first sample, turn: of
    the signal per sample, in cycles, to be undone; per_frame: samples in a frame."""
    n = len(x)
    first = (turn * start) % 1
    if compiled is not None and n % ROW == 0 and x.dtype in (np.uint8, np.complex64):
        fine = np.exp(-2j * np.pi * turn * np.arange(ROW)).astype(np.complex64)
        coarse = np.exp(-2j * np.pi * ((first + turn * ROW * np.arange(n // ROW)) % 1))
        total, seen = np.zeros(bins, np.complex64), np.zeros(bins, np.int32)
        compiled.comb(np.ascontiguousarray(x), total, seen, fine, coarse.astype(np.complex64),
                      min((start / per_frame) % 1.0 * bins, bins - 1e-6), bins / per_frame)
        return total / np.maximum(seen, 1)
    j = np.arange(n)
    y = _complex(x) * np.exp(-2j * np.pi * (first + turn * j)).astype(np.complex64)
    where = np.minimum((((j + start) / per_frame) % 1.0 * bins).astype(np.int64), bins - 1)
    total = np.bincount(where, y.real, bins) + 1j * np.bincount(where, y.imag, bins)
    return total / np.maximum(np.bincount(where, None, bins), 1)


def _trust(line: np.ndarray, s1: np.ndarray, s2: np.ndarray, f: np.ndarray, v_total: int,
           rate: float) -> np.ndarray:
    """How alike the two halves are, in groups of values with about the same height of detail
    (lines of the comb a few frames apart are the same few rows) and part of the slice."""
    up = np.abs((line + v_total // 2) % v_total - v_total // 2)
    edges = np.unique(np.r_[0, 1, 2 ** np.arange(1, max(2, int(np.log2(v_total))) + 1),
                            v_total // 2 + 1])
    tall = np.digitize(up, edges) - 1
    part = np.clip(((f + rate / 2) / (rate / 25)).astype(int), 0, 24)
    group = tall * 25 + part
    k = int(group.max()) + 1
    same = np.bincount(group, (s1 * np.conj(s2)).real, k)
    both = np.bincount(group, (np.abs(s1) ** 2 + np.abs(s2) ** 2) / 2, k)
    return np.clip(same / np.maximum(both, 1e-30), 0, 1)[group]


def spectrum(sl: Slice, rate: float, frame_hz: float, v_total: int, per_line: int,
             ppm: float | None = None, edge: float = EDGE) -> Spectrum:
    """The slice's average frame, as values on the comb. frame_hz: the screen's frame rate as this
    radio measures it (its tone over the number of frame-rate lines below it), so that it fits the
    radio's own sample clock; per_line: values per line of the raster (about rate / line rate).
    ppm: what is still wrong with frame_hz, if known (slices of one stream share it); found here
    otherwise, and given back in Spectrum.ppm."""
    m_all = v_total * per_line
    p = rate / frame_hz                              # samples per frame
    near_line = round(sl.freq_hz / frame_hz)
    car = near_line * frame_hz - sl.freq_hz          # puts the comb on whole values
    car += _offset(sl.x, rate, sl.freq_hz, frame_hz, v_total, edge)
    n = int(PIECE_S * rate)
    z = np.array([fft(_frame(sl.x[b:b + n], sl.at + b, car / rate, p, m_all))
                  for b in range(0, len(sl.x) - n + 1, n)])
    k = np.round(np.fft.fftfreq(m_all, 1 / m_all)).astype(np.int64)
    f = k * frame_hz
    # a tuning misses by a few lines of the comb (tuner steps): the strongest lines are those of the
    # line rate, every v_total-th one, which tells which line is which
    inside = np.abs(f) < edge * rate
    power = (np.abs(z) ** 2).mean(0)
    power = np.minimum(power, np.percentile(power[inside], 99.9))
    near_line -= max(range(-MISS_LINES, MISS_LINES + 1), key=lambda g: float(
        power[inside & ((near_line + k - g) % v_total == 0)].sum()))
    on_line = np.abs((near_line + k + v_total // 2) % v_total - v_total // 2) <= 4   # line rate
    near = on_line & inside
    # the frame rate is known to a fraction of a ppm: the rest shows as a delay growing from piece
    # to piece, which is tried here on the folded pieces instead of folding again. Counted from the
    # start of the stream, so that slices heard one after the other still fit together
    late = (sl.at + (np.arange(len(z)) + 0.5) * n) / p * m_all * 1e-6         # bins per ppm
    v = z[:, near]
    v = v / np.sqrt(np.median(np.abs(v) ** 2) + 1e-30)
    v = v * np.minimum(1, np.percentile(np.abs(v), 99.5) / np.maximum(np.abs(v), 1e-30))
    kn = k[near]

    def tilted(e: float, many: int | None = None) -> np.ndarray:
        return v[:many] * np.exp(2j * np.pi * np.outer(late[:many] * e, kn) / m_all)

    if ppm is None:
        ppm = _off_ppm(tilted, len(z), 0.25e6 / (edge * n))
    ph, _ = _lock(tilted(ppm))
    for one, by, turn in zip(z, late * ppm, ph, strict=True):
        one *= np.exp(2j * np.pi * by / m_all * k - 1j * turn)
    fix = np.sinc(k / m_all)
    half = len(z) // 2
    s, s1, s2 = z.mean(0) / fix, z[:half].mean(0) / fix, z[half:].mean(0) / fix
    order = np.argsort(k[inside])
    line = (near_line + k[inside])[order]
    s, s1, s2, f = (v[inside][order] for v in (s, s1, s2, f))
    return Spectrum(line, s, s1, s2, f, _trust(line, s1, s2, f, v_total, rate),
                    _agree(line, s1, s2, v_total), ppm)


def _agree(line: np.ndarray, s1: np.ndarray, s2: np.ndarray, v_total: int) -> float:
    """How alike the two halves are on the lines of the line rate, where the picture is strongest:
    0 for noise alone, near 1 for a clean slice."""
    ok = np.abs((line + v_total // 2) % v_total - v_total // 2) <= 4
    a, b = s1[ok], s2[ok]
    return float(abs(np.vdot(b, a)) / np.sqrt(np.vdot(a, a).real * np.vdot(b, b).real + 1e-30))


def _common(a: Spectrum, b: Spectrum) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _, i, j = np.intersect1d(a.line, b.line, assume_unique=True, return_indices=True)
    return a.line[i], i, j


def _place(fixed: Spectrum, sl: Spectrum, per_frame: int, centre: int) -> Spectrum | None:
    """sl moved to fit `fixed` where they overlap: a small delay, then phase and gain."""
    line, i, j = _common(fixed, sl)
    if len(line) < 16:
        return None
    w = fixed.w[i] * sl.w[j]
    x = fixed.s[i] * np.conj(sl.s[j]) * w
    k = (line - centre).astype(np.float64)
    # to a quarter bin over all delays at once, then finer near the best within reach
    up = 4
    spread = np.zeros(per_frame * up, np.complex128)
    np.add.at(spread, (line - centre) % (per_frame * up), x)
    rough = np.abs(fft(spread))
    reach = np.r_[np.arange(0, SHIFT_BINS * up + 1), np.arange(-SHIFT_BINS * up, 0)] % len(rough)
    top = reach[int(np.argmax(rough[reach]))]
    t0 = (top if top < len(rough) // 2 else top - len(rough)) / up
    tries = t0 + np.arange(-0.5, 0.501, 0.02)
    # every try turns each value a little further than the one before
    turned, further = (np.exp(-2j * np.pi * k * by / per_frame) for by in (tries[0], 0.02))
    turned *= x
    fit = np.empty(len(tries), np.complex128)
    for n in range(len(tries)):
        fit[n] = turned.sum()
        turned *= further
    best = int(np.argmax(np.abs(fit)))
    t, phase = tries[best], np.angle(fit[best])
    step = np.exp(1j * phase + 2j * np.pi * (sl.line - centre) * t / per_frame)
    b1, b2 = sl.s1[j] * step[j], sl.s2[j] * step[j]
    gain = float(np.clip(np.sum((fixed.s[i] * np.conj(sl.s[j] * step[j])).real * w)
                         / max(float(np.sum((b1 * np.conj(b2)).real * w)), 1e-30), 0.3, 3.0))
    return Spectrum(sl.line, sl.s * step * gain, sl.s1 * step * gain, sl.s2 * step * gain, sl.f,
                    sl.w, sl.agree, sl.ppm)


def join(spectra: list[Spectrum], v_total: int, per_line: int, rate: float, up: int = 4,
         first: int = 0, edge: float = EDGE) -> np.ndarray:
    """One complex frame (v_total, per_line * up) from slices of one still page; spectra[first] stays
    where it is and the others are put next to it, nearest first. Slices that share too little with
    the rest are left out."""
    per_frame = v_total * per_line
    base = spectra[first]
    centre = int(base.line[len(base.line) // 2] // v_total * v_total)
    placed = [base]
    rest = sorted((s for n, s in enumerate(spectra) if n != first),
                  key=lambda s: abs(float(np.median(s.line)) - float(np.median(base.line))))
    for s in rest:
        near = max(placed, key=lambda p: len(_common(p, s)[0]))
        moved = _place(near, s, per_frame, centre)
        if moved is not None:
            placed.append(moved)
    n = per_frame * up
    num = np.zeros(n, np.complex128)
    den = np.zeros(n)
    trust = np.zeros(n)
    for s in placed:
        q = np.clip((edge * rate - np.abs(s.f)) / (RAMP * rate), 0.02, 1)
        at = (s.line - centre) % n
        np.add.at(num, at, s.s * q)
        np.add.at(den, at, q)
        np.maximum.at(trust, at, s.w)
    # what the halves don't agree on is noise. The root of the trust: the trust itself left faint detail
    # so much fainter than it is that letters ran together (two screens, two receivers)
    return (ifft(num / np.maximum(den, 1e-9) * np.sqrt(trust)) * n).reshape(v_total, per_line * up)


def usable(spectra: list[Spectrum], least: float) -> list[Spectrum]:
    """Those of a Hopper's slices, in its order, that are more than noise. Each is put next to the one
    before it on its side, so a side ends at the first that is too noisy to be put anywhere."""
    out = spectra[:1]
    for side in (1, 2):
        for s in spectra[side::2]:
            if s.agree < least:
                break
            out.append(s)
    return out


def _onto(ref: Spectrum, sl: Spectrum, per_frame: int) -> Spectrum:
    """sl, heard at the same tuning as ref in another pass, moved onto it: a delay and a phase. The
    gain stays: the radio's setting did not change between them."""
    _, i, j = np.intersect1d(ref.line, sl.line, assume_unique=True, return_indices=True)
    if len(i) < 16:
        return sl
    c0 = int(ref.line[0])
    k = ref.line[i] - c0
    x = ref.s[i] * np.conj(sl.s[j]) * np.sqrt(ref.w[i] * sl.w[j])
    up = 4
    spread = np.zeros(per_frame * up, np.complex128)
    np.add.at(spread, k % (per_frame * up), x)
    top = int(np.argmax(np.abs(fft(spread))))
    t0 = (top if top < per_frame * up // 2 else top - per_frame * up) / up
    tries = t0 + np.arange(-0.5, 0.501, 0.02)
    fit = np.exp(-2j * np.pi * np.outer(tries, k) / per_frame) @ x
    best = int(np.argmax(np.abs(fit)))
    step = np.exp(1j * np.angle(fit[best]) + 2j * np.pi * (sl.line - c0) * tries[best] / per_frame)
    return Spectrum(sl.line, sl.s * step, sl.s1 * step, sl.s2 * step, sl.f, sl.w, sl.agree, sl.ppm)


class Pool:
    """The slices of every pass on one still page, averaged before they are joined. One pass on a
    weak signal is often too noisy to use; several, each moved onto those before and added up, are
    clean enough (recorded at 1.5 ft, 7 runs of 4-6 passes: the headline matched the page 0.63
    instead of 0.48 when each pass was joined on its own, better in all 7). A pass counts by how
    clean each of its slices is, as heard: the halves are only averaged, never smoothed, so that
    how alike they are still tells signal from noise."""

    LEAST = 0.02                    # what even a slice of noise alone counts for

    def __init__(self, v_total: int, per_line: int, rate: float) -> None:
        self.v_total, self.rate = v_total, rate
        self.per_frame = v_total * per_line
        self.ref: list[Spectrum] = []           # the first pass: where the others are put
        self.sums: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.now: list[Spectrum] = []           # the average so far
        self.passes = 0

    def add(self, spectra: list[Spectrum]) -> list[Spectrum]:
        """Adds one pass (its slices in the order of the first) and gives every slice averaged over
        all passes so far; agree of each tells how alike its averaged halves are."""
        if self.passes and len(spectra) != len(self.ref):
            raise ValueError("a pass must have as many slices as the first")
        out = []
        for n, sl in enumerate(spectra):
            if self.passes:
                sl = _onto(self.now[n], sl, self.per_frame)
            w = max(Blend.worth(sl.agree), self.LEAST)
            if not self.passes:
                self.ref.append(sl)
                self.sums.append((sl.s1 * w, sl.s2 * w, np.full(len(sl.line), w)))
            else:
                ref = self.ref[n]
                _, i, j = np.intersect1d(ref.line, sl.line, assume_unique=True,
                                         return_indices=True)
                a, b, ws = self.sums[n]
                a[i] += w * sl.s1[j]
                b[i] += w * sl.s2[j]
                ws[i] += w
            ref, (a, b, ws) = self.ref[n], self.sums[n]
            s1, s2 = a / ws, b / ws
            out.append(Spectrum(ref.line, (s1 + s2) / 2, s1, s2, ref.f,
                                _trust(ref.line, s1, s2, ref.f, self.v_total, self.rate),
                                _agree(ref.line, s1, s2, self.v_total), ref.ppm))
        self.now = out
        self.passes += 1
        return out


def frame_rate(freq_hz: float, tone_hz: float, harmonic: int, h_total: int, v_total: int) -> float:
    """The screen's frame rate as the radio hears it: its tone is the harmonic-th multiple of the
    pixel clock, which is h_total * v_total times the frame rate."""
    return (freq_hz + tone_hz) / (harmonic * h_total * v_total)


class Hopper:
    """Hears the slices for join() while the live view runs: the samples at the tuned frequency go on
    to the picture as always, then the radio hops below and above for a few seconds each, further out
    each time (side: how often), and back.
    Lives in the thread that reads the radio: route() is told every piece of samples as it comes and
    says whether it belongs to the picture. begin() and stop() may be called from any thread."""

    def __init__(self, radio, centre_hz: float, rate: float, listen_s: float = 3.0,
                 settle_s: float = 0.3, step: float = 0.4, back_s: float = 1.0, side: int = 1) -> None:
        self.radio, self.centre, self.rate = radio, float(centre_hz), float(rate)
        self.listen, self.settle = int(listen_s * rate), int(settle_s * rate)
        # back at the picture a little longer: a sample from beside the band in it tears it apart
        self.back = int(max(back_s, settle_s) * rate)
        self.plan = [self.centre, *(self.centre + way * k * step * rate
                                    for k in range(1, side + 1) for way in (-1, 1))]
        self.wanted = self.stopping = False
        self.busy = False
        self.slices: list[Slice] | None = None        # one round, until taken

    @property
    def asked(self) -> bool:
        """A round is on, or begins with the next piece of samples."""
        return self.wanted or self.busy

    def begin(self) -> None:
        if not self.busy:
            self.wanted = True

    def stop(self) -> None:
        """Back to the tuned frequency as soon as the radio allows; nothing is kept."""
        self.wanted = False
        self.stopping = self.busy

    def route(self, b: bytes, at: int, gap: int = 0) -> bool:
        """b: the next piece of samples, at: the number of its first sample in the stream (lost ones
        included), gap: samples lost just before it. True if the picture should have it."""
        if not self.busy:
            if not self.wanted:
                return True
            self.busy, self.wanted, self.stopping = True, False, False      # asked all along
            self.part, self.wait, self.done, self.keep, self.since = 0, 0, [], [], at
        if gap and self.part < len(self.plan):
            self.stopping = True                         # a slice must be unbroken
        if self.stopping and self.part < len(self.plan):
            if self.part:
                self.wait = self._hop(self.centre)
            self.part, self.done = len(self.plan), []
        n = len(b) // 2
        if self.wait > 0:
            self.wait -= n
            return False
        if self.part == len(self.plan):                  # back where the picture is
            self.slices = self.done or None              # before busy ends: no second round meanwhile
            self.busy = False
            return True
        if not self.keep:
            self.since = at
        self.keep.append(np.frombuffer(b, np.uint8).reshape(-1, 2))
        mine = self.part == 0
        if sum(map(len, self.keep)) >= self.listen:
            self.done.append(Slice(self.plan[self.part], np.concatenate(self.keep)[:self.listen],
                                   self.since))
            self.keep, self.part = [], self.part + 1
            self.wait = self._hop(self.plan[self.part] if self.part < len(self.plan) else self.centre)
        return mine

    def _hop(self, freq_hz: float) -> int:
        """Samples to leave out after the hop: those still from before, and the tuner settling."""
        return int(self.radio.hop(freq_hz) * self.rate) + \
            (self.back if freq_hz == self.centre else self.settle)

    def finish(self) -> None:
        """At the end of the live view: the radio must be where it was tuned."""
        if self.busy and self.radio.freq_hz != self.centre:
            self.radio.hop(self.centre)
        self.busy = False


TRIES = 3                           # places tried when a joined frame is put onto the live one


def _peaks(x: np.ndarray, n: int) -> list[int]:
    """Where x is highest, n places at least 3 apart (x wraps around)."""
    out: list[int] = []
    for i in np.argsort(x)[::-1][:64]:
        if all(min(abs(int(i) - j), len(x) - abs(int(i) - j)) >= 3 for j in out):
            out.append(int(i))
            if len(out) == n:
                break
    return out


def _untone(spec: np.ndarray, outer: np.ndarray, share: float) -> None:
    """Takes out, in place, single values that hold most of what lies beyond the live band: a page's
    detail spreads over many values, a stray tone (a clock nearby) sits on one and draws stripes."""
    for _ in range(3):
        power = np.abs(spec) ** 2 * outer
        top = int(np.argmax(power))
        if power[top] <= share * power.sum():
            return
        spec[top] = 0


class Blend:
    """Joined frames on top of the live raster. Both are one frame of the same screen, so in the
    Fourier transform of the whole frame, read as one long signal, line k of one is line k of the
    other. The live raster keeps the middle of the band, where it has been averaged far longer than
    any round of slices; the joined frames add only what lies beyond it, and each round adds up with
    those before, so the outer part grows clearer as the page stays."""

    KEEP, EDGE = 0.7, 0.9           # of the live band's half: the live raster alone, then none of it
    # beside the band, only the detail that changes slowly down the page: the side slices are heard
    # for seconds, not the live raster's half a minute, and their finest detail down the page was
    # mostly noise (live at 1280x720: never worse, up to 0.07 better on the headline)
    ROWS = 0.13                     # of the rows of the frame
    TONE = 0.25                     # one value with this share of all a round adds is a stray tone
    DOUBT = 1.0                     # added to what the rounds are worth: one noisy round alone shows
                                    # only part of its detail (halves alike 0.5 = worth 1: half of it)
    REFUSE = 0.6                    # a joined frame fitting the live one less is not put on it (live:
                                    # right places 0.84-0.86, a wrong one 0.43-0.44)

    def __init__(self) -> None:
        self.sum: np.ndarray | None = None      # the joined frames' transforms, moved onto the live
        self.rounds = 0
        self.weight = 0.0                       # what all rounds are worth together (see take())
        self.shape: tuple[int, int] | None = None
        self.ready: tuple | None = None         # see _outer()
        self.lock = threading.Lock()            # pictures are drawn on another thread than take()'s
        self.pool: Pool | None = None           # the passes' slices, averaged (Post)

    def _outer(self, nl: int) -> tuple[np.ndarray, ...]:
        """What picture() needs of the rounds so far, the same for every live raster of nl values."""
        if self.ready is None or self.ready[0] != nl:
            nj = self.sum.size
            lines = self._lines(nj)
            a = np.abs(lines) / (nl / 2)
            w = np.clip((self.EDGE - a) / (self.EDGE - self.KEEP), 0.0, 1.0)
            inside = a < self.EDGE
            v = self.shape[0]
            joined = self.sum / (self.weight + self.DOUBT) * (np.abs((lines + v // 2) % v - v // 2)
                                               <= self.ROWS * v)
            # in single precision, as the raster is: a picture is needed ten times a second
            self.ready = (nl, (joined * (1 - w)).astype(np.complex64), inside,
                          lines[inside].astype(np.int64) % nl, joined[inside].astype(np.complex64),
                          w[inside].astype(np.float32), self.shape)
        return self.ready[1:]

    @staticmethod
    def worth(agree: float) -> float:
        """What a round whose high slice's halves were alike by agree is worth."""
        a = min(max(agree, 0.0), 0.98)
        return a / (1 - a)

    def _lines(self, n: int) -> np.ndarray:
        return np.fft.fftfreq(n, 1.0 / n)        # line of the comb at each place of a transform

    def add(self, frame: np.ndarray, live: np.ndarray) -> float | None:
        """align() and take() in one."""
        found = self.align(frame, live)
        return None if found is None else self.take(*found)

    def take(self, moved: np.ndarray, alike: float, shape: tuple[int, int],
             agree: float = 0.95, alone: bool = False) -> float:
        """Adds a round that align() moved into place. agree: how alike the halves of its high slice
        were. A round counts by how clean it is: halves alike by a share a mean a signal to noise of
        about a / (1 - a), so a noisy round counts for less instead of being lost. alone: the round
        already holds all those before (Pool) and takes their place."""
        w = self.worth(agree)
        with self.lock:
            if alone or self.sum is None:
                self.sum, self.weight = moved * w, w
            else:
                self.sum, self.weight = self.sum + moved * w, self.weight + w
            self.shape, self.ready = shape, None
            self.rounds += 1
        return alike

    def align(self, frame: np.ndarray, live: np.ndarray
              ) -> tuple[np.ndarray, float, tuple[int, int]] | None:
        """Moves the joined frame onto the live raster (time and phase, found where both heard the
        same lines) and says how alike the two were there (0..1); None if they are not the same
        picture. Changes nothing: may run on another thread."""
        nl, nj = live.size, frame.size
        if nj <= nl or (self.shape is not None and frame.shape != self.shape):
            return None
        L = np.fft.fft(live.ravel())
        J = np.fft.fft(frame.ravel()) * (nl / nj)
        lines = self._lines(nj)
        # the slices are mixed down from where the radio was tuned, the live raster from the tone:
        # the same lines, a whole number of them apart. Found where their strengths match best
        heard = lines[np.abs(lines) < nl / 2].astype(np.int64)
        near = np.zeros(nj)
        near[heard % nj] = np.abs(L[heard % nl]) ** 2
        match = np.real(np.fft.ifft(np.fft.fft(np.abs(J) ** 2) * np.conj(np.fft.fft(near))))
        both = np.abs(lines) < self.KEEP * nl / 2
        k = lines[both]
        at = k.astype(np.int64) % nl
        ll = float(np.vdot(L[at], L[at]).real)
        # the strongest match is not always the right one (seen half a page off): the best few
        # places are each tried, by how well the picture then fits
        tried = None
        for moved_by in _peaks(match, TRIES):
            Jm = np.roll(J, -moved_by)
            c = L[at] * np.conj(Jm[both])
            found = np.zeros(nl, complex)
            found[at] = c
            fits = np.abs(np.fft.ifft(found)) * nl
            jj = float(np.vdot(Jm[both], Jm[both]).real)
            for coarse in _peaks(fits, TRIES):
                a = fits[coarse] / np.sqrt(jj * ll + 1e-30)
                if tried is None or a > tried[0]:
                    tried = (a, Jm, c, jj, coarse)
        _, J, c, jj, coarse = tried
        shifts = coarse + np.linspace(-0.5, 0.5, 21)
        sums = np.exp(2j * np.pi * np.outer(shifts, k) / nl) @ c
        best = int(np.argmax(np.abs(sums)))
        alike = float(np.abs(sums[best]) / np.sqrt(jj * ll + 1e-30))
        if alike < self.REFUSE:
            return None
        gain = sums[best] / max(jj, 1e-30)
        moved = J * gain * np.exp(-2j * np.pi * lines * shifts[best] / nl)
        _untone(moved, np.abs(lines) >= self.KEEP * nl / 2, self.TONE)
        return moved, alike, frame.shape

    def picture(self, live: np.ndarray) -> np.ndarray:
        """The live raster as fine as the joined frames, with what only they heard added."""
        with self.lock:
            outer, inside, at, joined, w, shape = self._outer(live.size)
        L = fft(live.ravel())[at]
        # the live phase may have turned a little since: put the joined part back onto it
        turn = complex(np.vdot(joined, L))
        out = outer * np.complex64(turn / abs(turn) if abs(turn) > 0 else 1.0)
        L *= w
        out[inside] += L
        out *= np.float32(1 / live.size)
        return ifft(out, norm="forward", overwrite_x=True).reshape(shape)
