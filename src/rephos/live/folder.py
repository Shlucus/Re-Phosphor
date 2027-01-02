"""Live raster folding: lock to the target's line rate and keep a rolling frame average.

The receiver sees the HDMI link as an amplitude pattern that repeats every line (h_total pixels)
and every frame (v_total lines). We never resample: each incoming sample is dropped into the
(row, column) bin its timestamp maps to, and each bin keeps a running estimate.
At RTL rates (2-3 MS/s) a sample spans ~16 pixels horizontally and a bin one line vertically.

Bins can be finer than one sample (equivalent-time sampling): a frame is rarely a whole number
of samples, so every frame lands the samples at a new sub-sample offset, and static parts of
the screen fill k sub-bins per sample over a second or so.

Lock:
  * line rate  - estimated once from the envelope spectrum (line-rate harmonics), then tracked
                 with a 2nd-order PLL. Its phase detector matches each ~0.25 s block, row by
                 row, against a slow (~8 s) average, so moving content can't drag the lock.
  * frame row  - the absolute line count is arbitrary; slips (dropped USB samples) are fixed by
                 cross-correlating each chunk's row profile with the running one.

Average: per-pixel recursive (Kalman) average with change detection, see LiveFolder.
"""

from __future__ import annotations

import itertools
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.fft import fft2, irfft2

from rephos.raster.fold import fold


def cu8_to_complex(buf: bytes | np.ndarray) -> np.ndarray:
    """Interleaved unsigned 8-bit I/Q (rtl_sdr format) -> complex64."""
    a = np.frombuffer(buf, dtype=np.uint8).astype(np.float32)
    a -= 127.5
    return a[:len(a) // 2 * 2].view(np.complex64)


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
        _CU8_ENV = np.hypot(i, q)   # float64: np.bincount would convert to it anyway
    a = np.frombuffer(buf, dtype=np.uint8)
    return _CU8_ENV[a[: len(a) // 2 * 2].view("<u2")]


def estimate_line_rate(env: np.ndarray, fs: float, nominal: float, ppm: float = 400.0,
                       harmonics: int = 6) -> tuple[float, float]:
    """Line rate from the envelope spectrum.

    Searches +-ppm around k*nominal for k=1..harmonics, interpolates each peak and returns
    (line_rate_hz, snr_db of the strongest harmonic). snr_db < ~15 means no lock.
    """
    return _estimate_from_spectrum(_power_spectrum(env), fs / len(env), nominal, ppm, harmonics)


def _power_spectrum(env: np.ndarray) -> np.ndarray:
    e = env.astype(np.float32) - np.float32(env.mean())
    e *= np.hanning(len(e)).astype(np.float32)
    spec = np.abs(np.fft.rfft(e))
    spec *= spec
    return spec


def _estimate_from_spectrum(spec: np.ndarray, df: float, nominal: float, ppm: float,
                            harmonics: int) -> tuple[float, float]:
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
        snr = 10 * np.log10(float(seg[j]) / max(float(np.median(side)), 1e-30))
        if 0 < j < len(seg) - 1:  # parabolic interpolation on log power
            a, b, c = np.log(seg[j - 1:j + 2].astype(np.float64) + 1e-30)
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


def search_line_rate(env: np.ndarray, fs: float, nominal: float, ppm: float = 1500.0,
                     harmonics: int = 6) -> tuple[float, float]:
    """Line rate within +-ppm of nominal (wide enough for 59.94 vs 60 Hz and a cheap crystal).

    Screen content puts sidebands at multiples of the frame rate around every harmonic, and
    over a wide window one of them can beat the carrier. Only the true rate lines up at every
    harmonic at once (a sideband sits at a different offset/k for each k), so candidates are
    scored by their summed log-SNR over the harmonics, then estimate_line_rate interpolates
    close around the winner.
    """
    spec = _power_spectrum(env)
    df = fs / len(env)
    span = nominal * ppm * 1e-6
    grid = nominal + np.arange(-span, span + df / 4, df / 2)
    score = np.zeros(len(grid))
    used = 0
    for k in range(1, harmonics + 1):
        i = np.round(k * grid / df).astype(np.int64)
        lo, hi = int(i[0]) - 2, int(i[-1]) + 3
        if lo < 1 or hi >= len(spec):
            break
        seg = spec[lo:hi]
        noise = max(float(np.median(seg)), 1e-30)
        p = np.maximum(np.maximum(spec[i - 1], spec[i]), spec[i + 1])   # rounding: +-1 bin
        score += np.clip(np.log10(p / noise), 0.0, None)
        used += 1
    if not used:
        return _estimate_from_spectrum(spec, df, nominal, 400.0, harmonics)
    best = float(grid[int(np.argmax(score))])
    # close in: a few bins around each harmonic of the winner
    return _estimate_from_spectrum(spec, df, best, max(1.0, 3 * df / best * 1e6), harmonics)


def refine_line_rate(env: np.ndarray, fs: float, guess: float, span_hz: float = 3.0,
                     harmonics: int = 6, step_hz: float = 0.005) -> float:
    """Sharpen a line-rate guess by folding all harmonics together on a fine grid.

    Moving content puts sidebands around each harmonic, so the single strongest FFT bin can
    sit a bin or two off. The rate that makes the folded line profile sharpest is the one
    where the harmonics add up coherently: sum_k |X(k f)|^2, searched within +-span_hz.
    """
    e = env.astype(np.float32) - np.float32(env.mean())
    dec = max(1, int(fs // (20 * harmonics * span_hz + 200)))
    m = len(e) // dec
    if m < 16:
        return guess
    blocks = e[: m * dec].reshape(m, dec)
    t0 = np.arange(dec) / fs
    tau = (np.arange(m) * dec) / fs
    fb = fs / dec                                                  # block rate
    grid = np.arange(-span_hz, span_hz + step_hz / 2, step_hz)
    score = np.zeros(len(grid))
    for k in range(1, harmonics + 1):
        ph = 2 * np.pi * k * guess * t0
        y = (blocks @ np.cos(ph).astype(np.float32)) - 1j * (blocks @ np.sin(ph).astype(np.float32))
        y = y * np.exp(-2j * np.pi * k * guess * tau)              # baseband, one value a block
        # |sum_j y_j exp(-2 pi i k g tau_j)|^2 on the grid g: a zero-padded FFT samples it
        # every fb/nfft Hz in k*g, i.e. pick nfft so that spacing is k*step_hz
        nfft = max(m, int(round(fb / (k * step_hz))))
        spec = np.fft.fft(y, nfft)
        bins = np.round(k * grid * nfft / fb).astype(np.int64) % nfft
        p = np.abs(spec[bins]) ** 2
        score += p / max(p.max(), 1e-30)                           # each harmonic counts once
    return float(guess + grid[int(np.argmax(score))])


@dataclass
class LockState:
    line_rate: float
    phase: float          # absolute line count (integer part = line index), float64
    locked: bool = False
    snr_db: float = float("nan")


def ets_factor(fs: float, line_rate: float, v_total: int, px_per_sample: float,
               max_bins: int = 4, fill_s: float = 1.0, max_raster: int = 1_000_000) -> int:
    """How many bins per sample the fold can fill (equivalent-time sampling).

    The screen repeats every frame, and a frame is rarely a whole number of samples, so each
    frame lands the samples at a slightly different sub-sample offset. Over a second the
    offsets cover the sample spacing, and the bins can be k times finer than one sample.
    Returns the largest k (<= max_bins, <= pixels per sample) whose k sub-bins all get a fair
    share of visits within fill_s; 1 when samples per frame is (near) a whole number. The
    work per chunk grows with the raster, so k also keeps it under max_raster bins (1080p at
    20 MS/s gets 2-3; ask for more with an explicit ets on a fast host).
    """
    spf = fs * v_total / line_rate                    # samples per frame
    frames = max(4, int(fill_s * line_rate / v_total))
    u = (np.arange(frames) * spf) % 1.0               # sub-sample offset of each frame's visit
    base = v_total * max(8, round(fs / line_rate))
    top = min(max_bins, max(1, int(px_per_sample)), max(1, max_raster // base))
    for k in range(top, 1, -1):
        hits = np.bincount((u * k).astype(np.int64) % k, minlength=k)
        if hits.min() * k >= 0.4 * frames:            # every sub-bin gets >= 40 % of its share
            return k
    return 1


class LiveFolder:
    """Accumulates envelope samples into a (v_total, cols) per-pixel running estimate.

    cols = base columns (about one per sample) x `ets` sub-sample bins.

    Lock: a fixed-gain 2nd-order PLL. Each ~lock_s block is matched against a slow (~8 s)
    copy of the image that starts over where the picture changed.

    Average: a per-pixel recursive (Kalman / Wiener) average. Each pixel keeps its mean and
    the variance of that mean; still pixels keep averaging (up to max_memory_s), and where
    the new samples disagree with the mean by more than the noise allows (pooled over a small
    blob so noise alone doesn't trip it), the gain jumps toward 1 and the pixel follows at once.
    """

    def __init__(self, fs: float, line_rate: float, v_total: int, cols: int | None = None,
                 memory_s: float = 2.0, ets: int = 1, adaptive: bool = True,
                 max_memory_s: float = 3.0, pll_bw_hz: float = 0.3, slices: int = 0,
                 slice_s: float = 0.75) -> None:
        self.fs = float(fs)
        self.v_total = int(v_total)
        self.ets = max(1, int(ets))
        self.base_cols = int(cols or max(8, round(fs / line_rate)))
        self.cols = self.base_cols * self.ets
        self.memory_s = float(memory_s)
        self.adaptive = bool(adaptive)
        self.max_memory_s = float(max(max_memory_s, memory_s))
        self.state = LockState(line_rate=float(line_rate), phase=0.0)
        size = self.v_total * self.cols
        # per-pixel estimate: mean and variance of the mean (envelope units^2)
        # float32: the state is touched every chunk and memory bandwidth is the cost
        self.mean = np.zeros(size, np.float32)
        self.var = np.full(size, _UNSEEN, np.float32)
        self.noise_var: float | None = None             # one sample's noise variance
        self._ref_cache: tuple[np.ndarray, np.ndarray] | None = None
        self._img_cache: np.ndarray | None = None
        self._noise_t = 0.0
        # lock: 2nd-order PLL against a slow (~8 s) copy of the image at one bin per sample,
        # restarted where the picture changed so a moved window doesn't drag it
        self._pll_bw = pll_bw_hz
        self.ref_memory_s = 8.0
        self.ref_sum = np.zeros((self.v_total, self.base_cols), np.float64)
        self.ref_cnt = np.zeros_like(self.ref_sum)
        self._ref_phase: float | None = None
        self._ref_ready = False
        self._changed: np.ndarray | None = None
        self.slips = 0
        self._pending_lag: int | None = None
        self.seconds = 0.0
        self.settle_s = 1.5
        self.lock_s = 0.25
        self._lock_s = np.zeros(size, np.float32)
        self._lock_c = np.zeros(size, np.float32)
        self._lock_dt = 0.0
        # change-detection blob: ~1 % of the frame tall, ~5 % of a line wide
        self._blob = (max(3, round(self.v_total / 120)) | 1, max(1, round(self.base_cols / 22)) | 1)
        self._noise_infl = 1.0     # chunk-to-chunk noise over what the in-bin spread predicts
        # short averages ("slices") of the last few seconds for a multi-frame restore model;
        # they live in the same frame as the running image, so they need no re-alignment
        self.slice_s = float(slice_s)
        self._slices: deque = deque(maxlen=max(0, int(slices)))
        self._change_frac: deque = deque(maxlen=8)   # recent changed-area fractions
        self._slice_s = np.zeros(size, np.float32) if slices else None
        self._slice_c = np.zeros(size, np.float32) if slices else None
        self._slice_dt = 0.0

    # ---- binning ----------------------------------------------------------------------------
    def _bin(self, env: np.ndarray, squares: bool = False):
        """(sum, count[, sum of squares]) of this chunk per (row, column) bin, flattened.

        Bin index = floor(line position * cols) mod (v_total * cols)."""
        size = self.mean.size
        s, *sq, c = fold((self.state.phase * self.cols) % size,
                         self.state.line_rate * self.cols / self.fs, size,
                         *((env, env * env) if squares else (env,)))
        return s.astype(np.float32), c.astype(np.float32), *sq

    def _coarse(self, a: np.ndarray) -> np.ndarray:
        """Sum the ets sub-bins of every sample-wide bin: (v_total, base_cols)."""
        a = a.reshape(self.v_total, self.base_cols, self.ets)
        out = a[..., 0].copy()
        for j in range(1, self.ets):            # explicit adds: a sum over a short last axis
            out += a[..., j]                    # is several times slower in numpy
        return out

    # ---- noise ------------------------------------------------------------------------------
    def _update_noise(self, s: np.ndarray, c: np.ndarray, sq: np.ndarray) -> None:
        """One sample's noise variance from the spread inside each bin (median over bins, so
        edges inside a bin and moving areas don't count)."""
        ok = c >= 2
        if ok.sum() < 16:
            return
        cc = c[ok]
        v = (sq[ok] - s[ok] * s[ok] / cc) / (cc - 1)
        dof = float(np.median(cc)) - 1
        est = float(np.median(v)) / (1 - 2 / (9 * dof)) ** 3      # median -> mean of chi2/dof
        if est <= 0:
            return
        self.noise_var = est if self.noise_var is None else 0.7 * self.noise_var + 0.3 * est

    # ---- lock -------------------------------------------------------------------------------
    def _ref(self) -> tuple[np.ndarray, np.ndarray]:
        """(mean, variance) of the running image at one bin per sample."""
        if self._ref_cache is None:
            if self.ets == 1:
                shape = (self.v_total, self.cols)
                self._ref_cache = self.mean.reshape(shape), self.var.reshape(shape)
            else:
                w = 1.0 / self.var
                ws = self._coarse(w)
                self._ref_cache = self._coarse(self.mean * w) / ws, 1.0 / ws
        return self._ref_cache

    def _profile_err(self, s: np.ndarray, c: np.ndarray) -> float | None:
        """Phase of the whole line profile against the first one (cycles). Coarse: a moving
        object drags it, so it only pulls the rate in until the running image has settled."""
        s, c = self._coarse(s), self._coarse(c)
        prof = s.sum(0) / np.maximum(c.sum(0), 1)
        n = len(prof)
        z = np.sum((prof - prof.mean()) * np.exp(-2j * np.pi * np.arange(n) / n))
        if abs(z) == 0:
            return None
        ph = float(np.angle(z)) / (2 * np.pi)      # cycles
        if self._ref_phase is None:
            self._ref_phase = ph
            return None
        return (ph - self._ref_phase + 0.5) % 1.0 - 0.5

    def _image_err(self, s: np.ndarray, c: np.ndarray) -> float | None:
        """Horizontal shift of this chunk against the slow image, from every row at once.

        Each row is matched against the same row of the slow image, so the static parts
        of the screen (and the sync on every line) outvote whatever is moving.
        """
        s, n = self._coarse(s), self._coarse(c)
        cols = self.base_cols
        ok = n.min(axis=1) > 0
        if ok.sum() < self.v_total // 4:
            return None
        cur = s[ok] / n[ok]
        ref = (self.ref_sum / np.maximum(self.ref_cnt, 1e-9))[ok]
        cur = cur - cur.mean(axis=1, keepdims=True)
        ref = ref - ref.mean(axis=1, keepdims=True)
        xc = np.fft.irfft((np.fft.rfft(cur, axis=1) * np.conj(np.fft.rfft(ref, axis=1))).sum(0),
                          n=cols)
        reach = max(1, cols // 4)
        lags = np.r_[np.arange(0, reach + 1), np.arange(-reach, 0)]
        i = int(np.argmax(xc[lags % cols]))
        lag = float(lags[i])
        a, b, cc = xc[(lags[i] - 1) % cols], xc[lags[i] % cols], xc[(lags[i] + 1) % cols]
        den = a - 2 * b + cc
        if den < 0:
            lag += 0.5 * (a - cc) / den
        return -lag / cols

    def _lock(self, s: np.ndarray, c: np.ndarray, dt: float) -> None:
        if self.seconds >= self.settle_s:
            if not self._ref_ready:  # start the slow image from the settled running one
                ref, _ = self._ref()
                self.ref_cnt[:] = np.maximum(self._coarse(c), 1.0)
                self.ref_sum[:] = ref * self.ref_cnt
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
        ref, rvar = self._ref()
        if not np.any(rvar < _UNSEEN / 10):
            return None
        return ref.mean(axis=1)

    # ---- accumulate -------------------------------------------------------------------------
    def push(self, env: np.ndarray) -> None:
        """Add a chunk of envelope samples. Any chunk length works: the lock itself always
        looks at ~lock_s of signal at a time (shorter blocks are too noisy to lock on), so
        short chunks only make the picture update more often."""
        n = len(env)
        if n == 0:
            return
        dt = n / self.fs
        # the noise level drifts slowly: measure it on the first chunks, then ~once a second
        want_sq = self.noise_var is None or self.seconds >= self._noise_t
        if want_sq:
            s, c, sq = self._bin(env, squares=True)
            self._update_noise(s, c, sq)
            self._noise_t = self.seconds + 1.0
        else:
            s, c = self._bin(env)
        self._lock_s += s
        self._lock_c += c
        self._lock_dt += dt
        if self._lock_dt >= self.lock_s * 0.999:
            before = self.state.phase
            self._lock(self._lock_s, self._lock_c, self._lock_dt)
            if self.seconds >= self.settle_s:          # needs a settled running image
                self._fix_row_slip(self._lock_s, self._lock_c)
            # the lock moved the phase: every sample moves by the same number of bins, so a
            # (near) whole-bin move is just a roll of this chunk's bins; otherwise bin again
            shift = (self.state.phase - before) * self.cols
            m = int(round(shift))
            # off by under a quarter sample either way (always, with sub-sample bins)
            if abs(shift - m) <= 0.25 * self.ets:
                if m:
                    s, c = np.roll(s, m), np.roll(c, m)
            else:
                s, c = self._bin(env)
            self._lock_s[:] = 0.0
            self._lock_c[:] = 0.0
            self._lock_dt = 0.0
        self._changed = None
        self._average(s, c)
        if self._slice_s is not None:
            self._add_slice(s, c, dt)
        # slow image for the lock: where the picture just changed it starts over from this
        # chunk, so the old content can't hold the lock back and a moving window can't drag it
        cs, cc = self._coarse(s), self._coarse(c)
        decay = np.exp(-dt / self.ref_memory_s)
        self.ref_sum *= decay
        self.ref_cnt *= decay
        if self._changed is not None and self._changed.any():
            self.ref_sum[self._changed] = 0.0
            self.ref_cnt[self._changed] = 0.0
        self.ref_sum += cs
        self.ref_cnt += cc
        self.state.phase += n * self.state.line_rate / self.fs
        self.seconds += dt
        # keep the float exact: drop whole frames
        self.state.phase -= self.v_total * np.floor(self.state.phase / self.v_total)

    def _average(self, s: np.ndarray, c: np.ndarray) -> None:
        """Per-pixel recursive average: gain = (P + D) / (P + D + noise/count), where P is the
        variance of the current mean and D the change power seen around the pixel."""
        nv = self.noise_var
        if nv is None:
            return
        # innovation; where a bin got no samples it is junk, but every use multiplies it by c
        nu = np.divide(s, c, out=np.zeros_like(s), where=c > 0)
        nu -= self.mean
        p = self.var
        if self.adaptive:
            change, self._changed = self._change_power(nu, c, p, nv)
            pd = p.reshape(self.v_total, self.base_cols, self.ets) + change[..., None]
            pd = pd.reshape(-1)
            floor = nv / (self._rate_per_bin * self.max_memory_s)
        else:
            pd = p.copy()
            floor = nv / (self._rate_per_bin * self.memory_s)
        np.minimum(pd, _UNSEEN, out=pd)
        cp = c * pd
        den = cp + nv
        cp /= den
        cp *= nu
        self.mean += cp                                     # mean += gain * innovation
        pd *= nv
        pd /= den
        np.maximum(pd, floor, out=self.var)                 # (1 - gain) * P, without cancelling
        self._ref_cache = self._img_cache = None

    @property
    def _rate_per_bin(self) -> float:
        return self.fs / self.mean.size

    def _change_power(self, nu: np.ndarray, c: np.ndarray, p: np.ndarray,
                      nv: float) -> tuple[np.ndarray, np.ndarray]:
        """Change power (envelope units^2) per sample-wide bin, (v_total, base_cols): how much
        more the samples disagree with the mean than noise + the mean's own uncertainty
        explain, pooled over a small blob (a real change is a blob; noise is not).

        Also returns the bins that changed beyond the chunk-to-chunk noise actually seen
        (see below): those restart the lock's slow reference."""
        r, w = self._blob
        # only bins that had a mean to compare with (a first visit says nothing about change,
        # and its huge variance would swamp the running sums)
        cv = np.where(p < _UNSEEN / 10, c, 0.0).astype(np.float32)
        a = _wsum2c(self._coarse(cv * nu * nu), r, w)       # E[a] = c P + noise if unchanged
        n = _wsum2c(self._coarse((cv > 0).astype(np.float32)), r, w)
        b = _wsum2c(self._coarse(cv * p), r, w) + nv * n
        cnt = _wsum2c(self._coarse(cv), r, w)
        # under no change a/b ~ chi2(n)/n: only the excess beyond its 1-in-1000 point counts
        # (Wilson-Hilferty; a fixed "3 sigma" fires far too often when n is small)
        q = 2.0 / (9.0 * np.maximum(n, 1.0))
        # Real interference (frame-locked stripes, slow spurs) moves a whole chunk's mean more
        # than the spread inside a bin predicts, and flags a quarter of a still real screen as
        # changed. Restarting the lock's reference there makes the lock follow itself, and
        # the line rate walks off (+60 ppm on real RTL captures). Most of the screen is still
        # in any chunk, so the median blob's ratio says how much louder the chunk-to-chunk
        # noise really is; the reference restarts only beyond that. (The average keeps the
        # plain null: following a false change there costs a little noise, not the lock.)
        # A scene change moves most of the screen at once and would look like loud noise, so
        # the factor only learns from chunks within a few x of it (a slow, capped climb).
        seen = n > 0
        if seen.any():
            med = float(np.median(a[seen] / np.maximum(b[seen], 1e-30)))
            expect = float(np.median((1.0 - q[seen]) ** 3))     # median of chi2(n)/n
            ratio = med / max(expect, 1e-9)
            if ratio < 4.0 * self._noise_infl:
                infl = min(16.0, max(1.0, ratio))
                self._noise_infl += 0.3 * (infl - self._noise_infl)
        b *= (1.0 - q + 3.1 * np.sqrt(q)) ** 3
        changed = a > b * self._noise_infl
        a -= b
        np.maximum(a, 0.0, out=a)
        a /= np.maximum(cnt, 1e-9)
        return a, changed

    # ---- views ------------------------------------------------------------------------------
    def image(self) -> np.ndarray:
        """Current estimate per bin.

        With sub-sample bins, each bin is split into its sample-wide mean plus its own
        deviation from it, and the deviation is kept only as far as it beats its noise
        (Wiener shrinkage, pooled over a few lines): edges keep their sub-sample detail, flat
        areas get the full sample-wide average, and bins with few samples lean on it."""
        if self._img_cache is None:
            v, cols, k = self.v_total, self.cols, self.ets
            if k == 1:
                self._img_cache = self.mean.reshape(v, cols).copy()
            else:
                ref, _ = self._ref()
                m = self.mean.reshape(v, self.base_cols, k)
                # a bin with no samples only needs to read as far noisier than the rest
                var = np.minimum(self.var.reshape(v, self.base_cols, k),
                                 1e3 * (self.noise_var or 1.0))
                dev = m - ref[..., None]
                rows = self._blob[0]
                power = _box((dev * dev).mean(axis=2), rows, 1)
                noise = _box(var.mean(axis=2), rows, 1)
                keep = np.clip(1.0 - noise / np.maximum(power, 1e-30), 0.0, 1.0)
                self._img_cache = (ref[..., None] + keep[..., None] * dev).reshape(v, cols)
        return self._img_cache.copy()

    def _add_slice(self, s: np.ndarray, c: np.ndarray, dt: float) -> None:
        # the scene switched: older slices show the old picture, drop them. Real interference
        # flags a steady few % of a still screen as changed in every chunk, so a switch is a
        # jump well above that recent level (a switch itself only flags 10-20 %: the blob
        # test is strict)
        if self._changed is not None:
            f = float(self._changed.mean())
            base = float(np.median(self._change_frac)) if self._change_frac else 0.0
            if f > max(0.08, 3.0 * base):
                self._slices.clear()
                self._slice_s[:] = 0.0
                self._slice_c[:] = 0.0
                self._slice_dt = 0.0
            self._change_frac.append(f)
        self._slice_s += s
        self._slice_c += c
        self._slice_dt += dt
        if self._slice_dt >= self.slice_s * 0.999:
            self._slices.append(_Slice(self._slice_s.copy(), self._slice_c.copy()))
            self._slice_s[:] = 0.0
            self._slice_c[:] = 0.0
            self._slice_dt = 0.0

    def slice_images(self, clean: Callable[[np.ndarray], np.ndarray] | None = None) -> np.ndarray:
        """(n, v_total, cols) the last n completed short averages (n <= slices; 0 before the
        first one), each passed through `clean`. Bins a slice never visited take the running
        image's value; a slice that has them all never changes, so its picture is made once."""
        if not self._slices:
            return np.empty((0, self.v_total, self.cols), np.float32)
        out = []
        for x in self._slices:
            if x.picture is None or x.clean is not clean:
                m = x.sum / np.maximum(x.count, 1e-9)
                if not x.full:
                    m = np.where(x.count > 0, m, self.image().ravel())
                m = m.reshape(self.v_total, self.cols).astype(np.float32)
                m = clean(m) if clean is not None else m
                if not x.full:
                    out.append(m)
                    continue
                x.picture, x.clean = m, clean
            out.append(x.picture)
        return np.stack(out).astype(np.float32)

    def slice_key(self) -> tuple | None:
        """Equal keys = equal slice_images(); None when they follow the running image."""
        if not self._slices or not all(x.full for x in self._slices):
            return None
        return tuple(x.serial for x in self._slices)

    def slow_image(self) -> np.ndarray:
        return self.image()

    def view(self, smooth_rows: int = 1) -> np.ndarray:
        """The picture to show.

        smooth_rows: average this many neighbouring lines. A bin is many pixels wide (the pixel
        clock over the sample rate) but only one line tall, so a few lines of vertical blur
        cost almost no visible detail and cut the noise by sqrt(smooth_rows).
        """
        img = self.image()
        if smooth_rows > 1:
            img = _box(img, smooth_rows, 1)
        return img


_UNSEEN = 1e30     # variance of a bin with no samples yet
_serials = itertools.count()


class _Slice:
    """A finished short average: sums and counts per bin, and its picture once asked for."""

    def __init__(self, total: np.ndarray, count: np.ndarray) -> None:
        self.sum, self.count = total, count
        self.full = bool(count.min() > 0)
        self.serial = next(_serials)
        self.picture: np.ndarray | None = None
        self.clean: Callable | None = None


def _wsum2c(z: np.ndarray, h: int, w: int) -> np.ndarray:
    """Sum of the wrapped h x w window centred on each element."""
    import cv2  # slow to load, and only the strength view needs it

    up, left = h // 2, w // 2
    around = cv2.copyMakeBorder(z, up, h - 1 - up, left, w - 1 - left, cv2.BORDER_WRAP)
    out = cv2.boxFilter(around, -1, (w, h), normalize=False, anchor=(0, 0),
                        borderType=cv2.BORDER_CONSTANT)
    return out[:z.shape[0], :z.shape[1]].copy()


def _box(a: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Mean over a centred rows x cols window, wrapping around (the raster is periodic both
    ways). Running sums: the cost doesn't grow with the window."""
    out = a if a.dtype in (np.float32, np.float64) else a.astype(np.float64)
    if rows > 1 or cols > 1:
        out = _wsum2c(out, rows, cols)
        out /= rows * cols
    return out


def _wsum(v: np.ndarray, w: int) -> np.ndarray:
    """Sum of every wrapped window [i, i+w) of a 1-D array."""
    p = np.concatenate([[0.0], np.cumsum(np.concatenate([v, v[:w]]))])
    return p[w:w + len(v)] - p[:len(v)]


def _wsum2(z: np.ndarray, h: int, w: int) -> np.ndarray:
    """Sum of every wrapped h x w window of a 2-D array (top-left corner at each element)."""
    v, c = z.shape
    r = z
    if h > 1:
        cs = np.cumsum(np.concatenate([z, z[:h]], axis=0), axis=0)
        r = cs[h - 1:h - 1 + v].copy()
        r[1:] -= cs[:v - 1]
    if w <= 1:
        return r if h > 1 else r.copy()
    cs = np.cumsum(np.concatenate([r, r[:, :w]], axis=1), axis=1)
    out = cs[:, w - 1:w - 1 + c].copy()
    out[:, 1:] -= cs[:, :c - 1]
    return out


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
        col = _wsum(z.sum(0), wc)                    # all rows, columns [b, b+wc)
        row = _wsum(z.sum(1), k)                     # rows [a, a+k), all columns
        both = _wsum2(z, k, wc)                      # the corner, counted twice
        out.append(col[None, :] + row[:, None] - both)
    n = v * wc + k * c - k * wc
    mean, sq = out[0] / n, out[1] / n
    a, b = np.unravel_index(int(np.argmin(sq - mean * mean)), (v, c))
    return (int(a) + k) % v, (int(b) + wc) % c


def active_view(img: np.ndarray, width: int, height: int, h_total: int, v_total: int,
                origin: tuple[int, int] | None = None) -> np.ndarray:
    """The visible area, as if the raster were rolled so that the blanking sits at the right/bottom.

    `origin` = (first active row, first active col); found with find_blanking when omitted.
    """
    v, c = img.shape
    r0, c0 = origin if origin is not None else find_blanking(img, 1 - width / h_total,
                                                             v_total - height)
    r0, c0, wide = r0 % v, c0 % c, min(c, max(1, int(round(c * width / h_total))))
    height = min(v, height)
    # what goes over an edge carries on at the other: up to four blocks, each copied once
    out = np.empty((height, wide), img.dtype)
    down, across = min(height, v - r0), min(wide, c - c0)
    out[:down, :across] = img[r0:r0 + down, c0:c0 + across]
    out[:down, across:] = img[r0:r0 + down, :wide - across]
    out[down:, :across] = img[:height - down, c0:c0 + across]
    out[down:, across:] = img[:height - down, :wide - across]
    return out


@lru_cache
def _between_taps(k: int, count: int = 16, beta: float = 3.0) -> np.ndarray:
    """(k - 1, count) weights of the samples around each point between two samples. On real
    pictures the strength is within 0.5 % (rms) of what a Fourier transform of it all gives."""
    off = np.arange(1, k)[:, None] / k - np.arange(1 - count // 2, count // 2 + 1)
    window = np.i0(beta * np.sqrt(np.clip(1 - (2 * off / count) ** 2, 0, 1)))
    h = np.sinc(off) * window
    return (h / h.sum(1, keepdims=True)).astype(np.float32)


def finer(raster: np.ndarray, k: int) -> np.ndarray:
    """The complex raster with k bins for every one. It is one long signal, so what lies between two
    bins is known. Take the strength only after this: it has more detail than the bins can hold."""
    if k == 1:
        return raster
    from rephos.live.still import compiled

    taps = _between_taps(k)
    n, count = raster.size, taps.shape[1]
    before = np.arange(1 - count // 2, 0) % n          # the end goes on at the start
    x = np.concatenate([raster.ravel()[before], np.resize(raster, n + count // 2)])
    x = x.astype(np.complex64, copy=False)
    out = np.empty((n, k), np.complex64)
    if compiled is not None:
        compiled.between(x, out, taps, count)
    else:
        out[:, 0] = raster.ravel()
        for j, h in enumerate(taps, 1):
            out[:, j] = np.convolve(x, h[::-1], "valid")
    return out.reshape(raster.shape[0], -1)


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

    def update(self, found: tuple[int, int], tol: int = 2, col_tol: int = 1) -> tuple[int, int]:
        def near(a, b):
            return a is not None and abs(a[0] - b[0]) <= tol and abs(a[1] - b[1]) <= col_tol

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


def deinterfere(fold_img: np.ndarray, peak: float = 8.0) -> np.ndarray:
    """Take frame-locked interference out of a fold image (rows, bins).

    An interferer near a multiple of the line rate folds into straight stripes or bands that
    cross the whole frame, so each is a narrow peak in the 2-D spectrum, while screen content
    spreads its energy. Use it on the WHOLE raster (v_total rows, blanking included), before
    the crop: the raster is exactly periodic both ways, so a stripe is one spectral line there,
    while a crop smears it over many. Spectral bins more than `peak` x the median of their 5x5
    neighbourhood are zeroed, except where content lives in a line-wide or column-wide shape
    (|fx| <= 2, or fy = 0: vertical bars). Two FFTs, ~7 ms for 628 x 264."""
    import cv2  # slow to load, and only the strength view needs it

    x = fold_img.astype(np.float64)
    m = float(x.mean())
    spec = fft2(x - m)
    logp = np.log(spec.real ** 2 + spec.imag ** 2 + 1e-12)
    med = np.fft.ifftshift(cv2.medianBlur(np.fft.fftshift(logp).astype(np.float32), 5))
    mask = (logp - med) > np.log(peak)
    fx = np.abs(np.fft.fftfreq(x.shape[1]) * x.shape[1])
    mask[:, fx <= 2] = False
    mask[0, :] = False
    # real part of the inverse = inverse of the Hermitian part, which needs half the columns
    rows, cols = x.shape
    half = cols // 2 + 1
    mirror = mask[np.ix_(-np.arange(rows) % rows, -np.arange(half) % cols)]
    kept = spec[:, :half] * (1.0 - 0.5 * mask[:, :half] - 0.5 * mirror)
    return (irfft2(kept, x.shape) + m).astype(np.float32)


def to_gray8(img: np.ndarray, lo_pct: float = 1.0, hi_pct: float = 99.0) -> np.ndarray:
    flat = img.ravel()
    lo, hi = np.percentile(flat[:: max(1, flat.size // 20000)], [lo_pct, hi_pct])
    g = img - np.float32(lo)           # a double here would turn the whole picture into doubles
    g *= np.float32(255 / max(hi - lo, 1e-9))
    return np.clip(g, 0, 255, out=g).astype(np.uint8)
