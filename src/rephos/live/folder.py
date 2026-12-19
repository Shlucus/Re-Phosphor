"""Live raster folding: lock to the target's line rate and keep a rolling frame average.

The receiver sees the HDMI link as an amplitude pattern that repeats every line (h_total pixels)
and every frame (v_total lines). We never resample: each incoming sample is dropped into the
(row, column) bin its timestamp maps to, and the bins are averaged with an exponential decay.
At RTL rates (2-3 MS/s) a bin holds ~16 pixels horizontally and one line vertically.

Lock:
  * line rate  - estimated once from the envelope spectrum (line-rate harmonics), then tracked
                 with a 2nd-order PLL. Its phase detector matches each ~0.25 s block, row by
                 row, against a slow (~8 s) average, so moving content can't drag the lock.
  * frame row  - the absolute line count is arbitrary; slips (dropped USB samples) are fixed by
                 cross-correlating each chunk's row profile with the running one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def cu8_to_complex(buf: bytes | np.ndarray) -> np.ndarray:
    """Interleaved unsigned 8-bit I/Q (rtl_sdr format) -> complex64."""
    a = np.frombuffer(buf, dtype=np.uint8).astype(np.float32)
    a -= 127.5
    return (a[0::2] + 1j * a[1::2]).astype(np.complex64)


def envelope(iq: np.ndarray) -> np.ndarray:
    return np.abs(iq).astype(np.float32)


_CU8_ENV: np.ndarray | None = None


def cu8_envelope(buf: bytes | np.ndarray) -> np.ndarray:
    """rtl_sdr bytes straight to |I + jQ| (float32) through a 64k-entry table: one gather per
    sample instead of a float conversion, a complex build and a square root."""
    global _CU8_ENV
    if _CU8_ENV is None:
        v = np.arange(65536)
        i = (v & 0xFF).astype(np.float64) - 127.5          # little-endian: low byte is I
        q = (v >> 8).astype(np.float64) - 127.5
        _CU8_ENV = np.hypot(i, q).astype(np.float32)
    a = np.frombuffer(buf, dtype=np.uint8)
    return _CU8_ENV[a[: len(a) // 2 * 2].view("<u2")]


def estimate_line_rate(env: np.ndarray, fs: float, nominal: float, ppm: float = 400.0,
                       harmonics: int = 6) -> tuple[float, float]:
    """Line rate from the envelope spectrum.

    Searches +-ppm around k*nominal for k=1..harmonics, interpolates each peak and returns
    (line_rate_hz, snr_db of the strongest harmonic). snr_db < ~15 means no lock.
    """
    e = env.astype(np.float64) - float(env.mean())
    n = len(e)
    spec = np.abs(np.fft.rfft(e * np.hanning(n))) ** 2
    df = fs / n
    found = []  # (estimate, snr_db, k)
    for k in range(1, harmonics + 1):
        f0 = k * nominal
        half = max(3, int(np.ceil(f0 * ppm * 1e-6 / df)))
        i0 = int(round(f0 / df))
        lo, hi = i0 - half, i0 + half + 1
        if lo - 4 * half < 1 or hi + 4 * half >= len(spec):
            break
        seg = spec[lo:hi]
        j = int(np.argmax(seg))
        side = np.r_[spec[lo - 4 * half:lo], spec[hi:hi + 4 * half]]
        snr = 10 * np.log10(seg[j] / max(np.median(side), 1e-30))
        if 0 < j < len(seg) - 1:  # parabolic interpolation on log power
            a, b, c = np.log(seg[j - 1:j + 2] + 1e-30)
            den = a - 2 * b + c
            delta = 0.5 * (a - c) / den if den != 0 else 0.0
        else:
            delta = 0.0
        found.append(((lo + j + delta) * df / k, snr, k))
    if not found:
        return nominal, float("-inf")
    best_snr = max(s for _, s, _ in found)
    # a weak harmonic (a TMDS/screen-content null) just picks a noise peak: drop it
    keep = [(f, s, k) for f, s, k in found if s >= max(12.0, best_snr - 20.0)]
    if not keep:
        return nominal, float(best_snr)
    ests = [f for f, _, _ in keep]
    weights = [10 ** (s / 10) * k * k for _, s, k in keep]  # higher k pins the rate tighter
    return float(np.average(ests, weights=weights)), float(best_snr)


def refine_line_rate(env: np.ndarray, fs: float, guess: float, span_hz: float = 3.0,
                     harmonics: int = 6, step_hz: float = 0.005) -> float:
    """Sharpen a line-rate guess by folding all harmonics together on a fine grid.

    Moving content puts sidebands around each harmonic, so the single strongest FFT bin can
    sit a bin or two off. The rate that makes the folded line profile sharpest is the one
    where the harmonics add up coherently: sum_k |X(k f)|^2, searched within +-span_hz.
    """
    e = env.astype(np.float64) - float(env.mean())
    dec = max(1, int(fs // (20 * harmonics * span_hz + 200)))
    m = len(e) // dec
    if m < 16:
        return guess
    e = e[: m * dec]
    t0 = np.arange(dec) / fs
    tau = (np.arange(m) * dec) / fs
    base = []
    for k in range(1, harmonics + 1):
        rot = np.exp(-2j * np.pi * k * guess * t0)                 # within one block
        blk = np.exp(-2j * np.pi * k * guess * tau)                # block starts
        base.append((e.reshape(m, dec) * rot).sum(axis=1) * blk)
    grid = np.arange(-span_hz, span_hz + step_hz / 2, step_hz)
    score = np.zeros(len(grid))
    for k, y in enumerate(base, start=1):
        w = np.exp(-2j * np.pi * k * np.outer(grid, tau))
        p = np.abs(w @ y) ** 2
        score += p / max(p.max(), 1e-30)                           # each harmonic counts once
    return float(guess + grid[int(np.argmax(score))])


@dataclass
class LockState:
    line_rate: float
    phase: float          # absolute line count (integer part = line index), float64
    locked: bool = False
    snr_db: float = float("nan")


class LiveFolder:
    """Accumulates envelope samples into a (v_total, cols) rolling average."""

    def __init__(self, fs: float, line_rate: float, v_total: int, cols: int | None = None,
                 memory_s: float = 2.0, pll_bw_hz: float = 0.3) -> None:
        self.fs = float(fs)
        self.v_total = int(v_total)
        self.cols = int(cols or max(8, round(fs / line_rate)))
        self.memory_s = float(memory_s)
        self.state = LockState(line_rate=float(line_rate), phase=0.0)
        self.sum = np.zeros(self.v_total * self.cols, np.float64)
        self.cnt = np.zeros(self.v_total * self.cols, np.float64)
        # slow copy of the image that the lock compares against: moving things smear out of it
        self.ref_memory_s = max(self.memory_s, 8.0)
        self.ref_sum = np.zeros_like(self.sum)
        self.ref_cnt = np.zeros_like(self.cnt)
        self._ref_phase: float | None = None
        self._pll_bw = pll_bw_hz
        self._ref_rows: np.ndarray | None = None
        self.slips = 0
        self._pending_lag: int | None = None
        self.seconds = 0.0
        self.settle_s = 1.5
        self._ref_ready = False
        self._k: np.ndarray | None = None
        self.lock_s = 0.25
        self._lock_s = np.zeros_like(self.sum)
        self._lock_c = np.zeros_like(self.cnt)
        self._lock_dt = 0.0

    # ---- lock -------------------------------------------------------------------------------
    def _bin(self, env: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(sum, count) of this chunk per (row, column) bin at the current phase, flattened.

        Bin index = floor(line position * cols) mod (v_total * cols): one multiply-add, one
        cast and one remainder per sample."""
        n = len(env)
        if self._k is None or len(self._k) < n:
            self._k = np.arange(n, dtype=np.float64)
        x = self._k[:n] * (self.state.line_rate * self.cols / self.fs)
        x += self.state.phase * self.cols
        idx = x.astype(np.int64)
        np.remainder(idx, self.sum.size, out=idx)
        s = np.bincount(idx, weights=env, minlength=self.sum.size)
        c = np.bincount(idx, minlength=self.sum.size).astype(np.float64)
        return s, c

    def _profile_err(self, s: np.ndarray, c: np.ndarray) -> float | None:
        """Phase of the whole line profile against the first one (cycles). Coarse: a moving
        object drags it, so it only pulls the rate in until the running image has settled."""
        prof = s.reshape(self.v_total, self.cols).sum(0)
        prof /= np.maximum(c.reshape(self.v_total, self.cols).sum(0), 1)
        z = np.sum((prof - prof.mean()) * np.exp(-2j * np.pi * np.arange(self.cols) / self.cols))
        if abs(z) == 0:
            return None
        ph = float(np.angle(z)) / (2 * np.pi)      # cycles
        if self._ref_phase is None:
            self._ref_phase = ph
            return None
        return (ph - self._ref_phase + 0.5) % 1.0 - 0.5

    def _image_err(self, s: np.ndarray, c: np.ndarray) -> float | None:
        """Horizontal shift of this chunk against the running image, from every row at once.

        Each row is matched against the same row of the running image, so the static parts
        of the screen (and the sync on every line) outvote whatever is moving.
        """
        n = c.reshape(self.v_total, self.cols)
        s = s.reshape(self.v_total, self.cols)
        ok = n.min(axis=1) > 0
        if ok.sum() < self.v_total // 4:
            return None
        cur = s[ok] / n[ok]
        ref = (self.ref_sum / np.maximum(self.ref_cnt, 1e-9)).reshape(self.v_total, self.cols)[ok]
        cur = cur - cur.mean(axis=1, keepdims=True)
        ref = ref - ref.mean(axis=1, keepdims=True)
        xc = np.fft.irfft((np.fft.rfft(cur, axis=1) * np.conj(np.fft.rfft(ref, axis=1))).sum(0),
                          n=self.cols)
        reach = max(1, self.cols // 4)
        lags = np.r_[np.arange(0, reach + 1), np.arange(-reach, 0)]
        vals = xc[lags % self.cols]
        i = int(np.argmax(vals))
        lag = float(lags[i])
        a, b, c = xc[(lags[i] - 1) % self.cols], xc[lags[i] % self.cols], xc[(lags[i] + 1) % self.cols]
        den = a - 2 * b + c
        if den < 0:
            lag += 0.5 * (a - c) / den
        return -lag / self.cols

    def _pll(self, s: np.ndarray, c: np.ndarray, dt: float) -> None:
        if self.seconds >= self.settle_s:
            if not self._ref_ready:  # start the reference from the settled, short-memory image
                self.ref_sum[:] = self.sum
                self.ref_cnt[:] = self.cnt
                self._ref_ready = True
            err = self._image_err(s, c)
        else:
            err = self._profile_err(s, c)
        if err is None:
            return
        # 2nd-order loop: correct phase now, integrate frequency
        wn = 2 * np.pi * self._pll_bw
        kp = min(0.8, 2 * 0.707 * wn * dt)
        ki = (wn * dt) ** 2
        self.state.phase += kp * err
        self.state.line_rate += ki * err / dt

    def _fix_row_slip(self, s: np.ndarray, c: np.ndarray) -> None:
        rp = s.reshape(self.v_total, self.cols).sum(1)
        rp /= np.maximum(c.reshape(self.v_total, self.cols).sum(1), 1)
        rp -= rp.mean()
        acc = self.row_profile()
        if acc is None or not np.any(rp):
            return
        acc = acc - acc.mean()
        norm = np.sqrt(np.dot(rp, rp) * np.dot(acc, acc))
        if norm == 0:
            return
        xc = np.fft.irfft(np.fft.rfft(rp) * np.conj(np.fft.rfft(acc)), n=self.v_total) / norm
        lag = int(np.argmax(xc))
        if lag > self.v_total // 2:
            lag -= self.v_total
        # a real slip moves the whole frame: the chunk must match the running image clearly
        # better at the new lag than in place, and twice in a row (dark or moving content
        # gives weak, wandering row profiles)
        if lag == 0 or xc.max() < 0.6 or xc.max() - xc[0] < 0.3:
            self._pending_lag = None
            return
        if self._pending_lag is None or abs(self._pending_lag - lag) > 1:
            self._pending_lag = lag
            return
        self._pending_lag = None
        self.state.phase -= lag  # chunk content sits `lag` rows lower -> pull it back
        self.slips += 1

    def skip(self, n: int) -> None:
        """The source dropped `n` samples on purpose: step the phase over them."""
        self.state.phase += n * self.state.line_rate / self.fs
        self.state.phase -= self.v_total * np.floor(self.state.phase / self.v_total)

    def row_profile(self) -> np.ndarray | None:
        if self.cnt.sum() == 0:
            return None
        img = self.image()
        return img.mean(axis=1)

    # ---- accumulate -------------------------------------------------------------------------
    def push(self, env: np.ndarray) -> None:
        """Add a chunk of envelope samples. Any chunk length works: the lock itself always
        looks at ~lock_s of signal at a time (shorter blocks are too noisy to lock on), so
        short chunks only make the picture update more often."""
        n = len(env)
        if n == 0:
            return
        dt = n / self.fs
        s, c = self._bin(env)
        self._lock_s += s
        self._lock_c += c
        self._lock_dt += dt
        if self._lock_dt >= self.lock_s * 0.999:
            before = self.state.phase
            self._pll(self._lock_s, self._lock_c, self._lock_dt)
            if self.seconds >= self.memory_s:  # need a settled running image to compare with
                self._fix_row_slip(self._lock_s, self._lock_c)
            # the lock moved the phase: every sample moves by the same number of bins, so a
            # (near) whole-bin move is just a roll of this chunk's bins; otherwise bin again
            shift = (self.state.phase - before) * self.cols
            m = int(round(shift))
            if abs(shift - m) <= 0.25:
                if m:
                    s, c = np.roll(s, m), np.roll(c, m)
            else:
                s, c = self._bin(env)
            self._lock_s[:] = 0.0
            self._lock_c[:] = 0.0
            self._lock_dt = 0.0
        decay = np.exp(-dt / self.memory_s)
        self.sum *= decay
        self.cnt *= decay
        self.sum += s
        self.cnt += c
        slow = np.exp(-dt / self.ref_memory_s)
        self.ref_sum *= slow
        self.ref_cnt *= slow
        self.ref_sum += s
        self.ref_cnt += c
        self.state.phase += n * self.state.line_rate / self.fs
        self.seconds += dt
        # keep the float exact: drop whole frames
        self.state.phase -= self.v_total * np.floor(self.state.phase / self.v_total)

    def image(self) -> np.ndarray:
        return (self.sum / np.maximum(self.cnt, 1e-9)).reshape(self.v_total, self.cols)

    def slow_image(self) -> np.ndarray:
        return (self.ref_sum / np.maximum(self.ref_cnt, 1e-9)).reshape(self.v_total, self.cols)

    def view(self, adaptive: bool = True, smooth_rows: int = 1) -> np.ndarray:
        """The picture to show.

        adaptive: per pixel, use the slow (~8 s) average where the screen is still and the
        fast one only where it changed. Still areas get the long average's low noise (and
        interference that drifts across the frame averages out); moving areas stay live.
        smooth_rows: average this many neighbouring lines. A bin is ~16 px wide but only one
        line tall, so a few lines of vertical blur cost almost no visible detail and cut the
        noise by sqrt(smooth_rows).
        """
        img = self.image()
        if adaptive and self._ref_ready:
            slow = self.slow_image()
            d = img - slow
            ds = _box(d, 5, 3)                      # motion is a blob, noise is not
            med = float(np.median(ds))
            sig = 1.4826 * float(np.median(np.abs(ds - med))) + 1e-12
            moving = np.clip((np.abs(ds - med) - 2.0 * sig) / (2.0 * sig), 0.0, 1.0)
            img = slow + moving * d
        if smooth_rows > 1:
            img = _box(img, smooth_rows, 1)
        return img


def _box(a: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Mean over a rows x cols window, wrapping around (the raster is periodic both ways)."""
    out = np.zeros_like(a, dtype=np.float64)
    for dr in range(-(rows // 2), rows - rows // 2):
        for dc in range(-(cols // 2), cols - cols // 2):
            out += np.roll(a, (dr, dc), axis=(0, 1))
    return out / (rows * cols)


def _rect_sums(t: np.ndarray, h: int, w: int, v: int, c: int) -> np.ndarray:
    """Sum of every wrapped h x w window of a v x c array (t is its 2x2 tiling)."""
    ii = np.zeros((t.shape[0] + 1, t.shape[1] + 1))
    ii[1:, 1:] = t.cumsum(0).cumsum(1)
    return ii[h:h + v, w:w + c] - ii[:v, w:w + c] - ii[h:h + v, :c] + ii[:v, :c]


def find_blanking(img: np.ndarray, h_blank_frac: float, v_blank_lines: int) -> tuple[int, int]:
    """(first active row, first active col) of a folded raster whose origin is arbitrary.

    The blanking is an L: the horizontal blanking columns on every line plus the vertical
    blanking lines all the way across. Both carry the same control period, so the true L is
    the one place where the whole L sits at one level. A dark strip of screen content can be
    as flat as blanking on its own, but its L crosses the real blanking and picks up variance.
    """
    v, c = img.shape
    wc = min(c - 1, max(1, int(round(h_blank_frac * c))))
    k = min(v - 1, max(1, v_blank_lines))
    x = img.astype(np.float64)
    x = (x - x.mean()) / (x.std() + 1e-12)
    out = []
    for z in (x, x * x):
        t = np.tile(z, (2, 2))
        col = _rect_sums(t, v, wc, v, c)[0]          # all rows, columns [b, b+wc)
        row = _rect_sums(t, k, c, v, c)[:, 0]        # rows [a, a+k), all columns
        both = _rect_sums(t, k, wc, v, c)            # the corner, counted twice
        out.append(col[None, :] + row[:, None] - both)
    n = v * wc + k * c - k * wc
    mean, sq = out[0] / n, out[1] / n
    a, b = np.unravel_index(int(np.argmin(sq - mean * mean)), (v, c))
    return (int(a) + k) % v, (int(b) + wc) % c


def active_view(img: np.ndarray, width: int, height: int, h_total: int, v_total: int,
                origin: tuple[int, int] | None = None) -> np.ndarray:
    """Roll the raster so the blanking sits at the right/bottom and crop the visible area.

    `origin` = (first active row, first active col); found with find_blanking when omitted.
    """
    v, c = img.shape
    r0, c0 = origin if origin is not None else find_blanking(img, 1 - width / h_total,
                                                             v_total - height)
    out = np.roll(np.roll(img, -r0, axis=0), -c0, axis=1)
    return out[:height, : max(1, int(round(c * width / h_total)))]


class CropLock:
    """Debounced blanking position: a new origin must repeat `confirm` times before it is used.

    Dark screen content can look like blanking for a refresh or two; the raster itself does
    not move (the folder keeps the phase), so the origin should only change after a real slip.
    """

    def __init__(self, confirm: int = 3) -> None:
        self.origin: tuple[int, int] | None = None
        self._cand: tuple[int, int] | None = None
        self._seen = 0
        self.confirm = confirm

    def update(self, found: tuple[int, int], tol: int = 2) -> tuple[int, int]:
        def near(a, b):
            return a is not None and abs(a[0] - b[0]) <= tol and abs(a[1] - b[1]) <= 1

        if self.origin is None or near(self.origin, found):
            self.origin = self.origin or found
            self._cand, self._seen = None, 0
            return self.origin
        if near(self._cand, found):
            self._seen += 1
        else:
            self._cand, self._seen = found, 1
        if self._seen >= self.confirm:
            self.origin, self._cand, self._seen = found, None, 0
        return self.origin


def to_gray8(img: np.ndarray, lo_pct: float = 1.0, hi_pct: float = 99.0) -> np.ndarray:
    lo, hi = np.percentile(img, [lo_pct, hi_pct])
    g = (img - lo) / max(hi - lo, 1e-9)
    return (np.clip(g, 0, 1) * 255).astype(np.uint8)
