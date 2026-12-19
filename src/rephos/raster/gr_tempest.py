"""Offline-from-IQ port of the deep-tempest gr-tempest raster chain (`raster.method: gr_tempest`).

The deep-tempest flowgraph cannot run offline as-is: its frame sync (`fft_peak_fine_sampling_sync`)
works by sending a sample-rate command back to the radio, and the module needs GNU Radio 3.8.
This is a numpy re-implementation of the same signal chain so a recorded `.cf32` / `.cu8` rasters
reproducibly with no GNU Radio install:

1. Frame period  - autocorrelation peak of |IQ| near one nominal frame (the fork's FFT-peak
                   finder), refined by cross-correlating frame 0 against frames 4, 16, 64, ...
                   later, so the period error shrinks ~1/K. Replaces the hardware rate loop:
                   we resample at the measured period instead of retuning the radio.
2. Carrier drift - the fork's x[n]*conj(x[n-line]) -> moving average -> arg -> FM-modulator
                   chain: estimate the phase advance per line and de-rotate, keeping the phase
                   continuous across frames, plus an optional manual `fine_phase_rad` trim.
3. Resample      - band-limited (FFT) resampling of each frame's samples onto the h_total x v_total
                   pixel grid, with the exact fractional start (`signal.resample` in the fork).
4. Blanking      - find the active area from the blanking edges in the mean magnitude (the fork's
                   Canny + Hough `apply_blanking_shift`), then emit the active area only.

Complex output is (2,H,W) float32 [I, Q]; magnitude output is (H,W). Residual slow drift over long
captures is left to the stack stage's alignment.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import scipy.fft as sfft

from rephos.config import Config
from rephos.io_utils import magnitude

_MARGIN = 16  # samples of context either side of a frame (FFT edge effects, interp support)


@dataclass
class SyncEstimate:
    frame_period_samples: float  # measured samples per frame (fractional)
    nominal_period_samples: float
    period_ppm: float  # measured vs nominal
    refresh_hz_est: float
    period_refine_frames: int  # largest frame distance used to refine the period
    line_phase_rad: float  # mean carrier phase advance per line (first frames)
    carrier_offset_hz_mod_line: float  # carrier offset, modulo the line rate
    start_sample: float  # sample index of the first active pixel of frame 0
    h_shift_px: int  # detected active-area start within a line (pixels)
    v_shift_lines: int
    blanking_phase_rad: float = 0.0  # residual carrier phase per line measured on blanking
    tracked_max_offset: float = 0.0  # largest per-frame timing correction applied (samples)
    blanking_confidence: float = 0.0  # z-score of the blanking match vs other offsets (<~3: check)

    def as_dict(self) -> dict:
        return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in asdict(self).items()}


# ------------------------------------------------------------------ helpers
def _parabolic(y: np.ndarray, i: int) -> float:
    """Sub-sample peak position around integer index i."""
    if i <= 0 or i >= len(y) - 1:
        return float(i)
    a, b, c = y[i - 1], y[i], y[i + 1]
    den = a - 2 * b + c
    return float(i) if den == 0 else float(i) + 0.5 * (a - c) / den


def _xcorr(ref: np.ndarray, seg: np.ndarray, phat: bool = True) -> np.ndarray:
    """|cross-correlation| of complex ref at every lag inside seg (GCC-PHAT by default).

    Complex, so a carrier offset only rotates the result. PHAT (unit-magnitude cross-spectrum)
    so a few strong narrowband spurs or PSU hash lines get the same weight as any other bin
    instead of dominating: with plain correlation they pull the peak by whole lines. Whitening
    also sharpens the peak, which separates the true frame lag from a lag one or two lines off
    (adjacent lines look alike at low SDR bandwidth)."""
    n = len(ref) + len(seg)
    nfft = 1 << (n - 1).bit_length()
    C = sfft.fft(seg, nfft, workers=-1) * np.conj(sfft.fft(ref, nfft, workers=-1))
    if phat:
        C /= np.abs(C) + 1e-12
    return np.abs(sfft.ifft(C, workers=-1, overwrite_x=True))[: len(seg) - len(ref) + 1]


def _subsample(ref: np.ndarray, seg: np.ndarray, i: int) -> float:
    """Sub-sample lag near integer lag i: parabola on the smooth plain correlation (the PHAT
    peak is too sharp for an unbiased parabolic fit)."""
    lo = max(0, i - 3)
    w = seg[lo : i + 3 + len(ref)]
    r = np.array([abs(np.vdot(ref, w[j : j + len(ref)])) for j in range(len(w) - len(ref) + 1)])
    j = int(np.argmax(r))
    return lo + _parabolic(r, j)


def _xcorr_peak(ref: np.ndarray, seg: np.ndarray) -> tuple[float, float]:
    """Lag (sub-sample) of `ref` inside `seg` and the PHAT peak height (lock quality: the share of
    spectrum that agrees on this lag, comparable across window sizes)."""
    r = _xcorr(ref, seg)
    i = int(np.argmax(r))
    return _subsample(ref, seg, i), float(r[i])


def _mag(x: np.ndarray) -> np.ndarray:
    """Complex samples, mean removed (DC offset / LO leakage would dominate the correlation)."""
    x = np.asarray(x).astype(np.complex128)
    return x - x.mean()


def estimate_frame_period(iq, nominal: float, search_frac: float, max_refine_frames: int,
                          start: int = 0, coarse_pairs: int = 4) -> tuple[float, int]:
    """Frame period in samples (the fork's FFT-peak finder, made robust).

    Coarse: frame-to-frame GCC-PHAT summed over a few frame pairs. Refine on long baselines:
    frame 0 vs frame k (k = 4, 16, ...) inside a window that shrinks as the estimate improves, so
    the error falls ~1/k without slipping a line.
    """
    n_total = len(iq)
    L0 = int(round(nominal))
    search = max(4, int(nominal * search_frac))
    if n_total - start < 2 * L0 + search:
        raise RuntimeError("capture too short for frame sync: need at least ~2 frames of IQ")
    pairs = max(1, min(coarse_pairs, int((n_total - start - search) // L0) - 1))
    acc = None
    for j in range(pairs):
        a = start + j * L0
        r = _xcorr(_mag(iq[a : a + L0]), _mag(iq[a + L0 - search : a + 2 * L0 + search]))
        acc = r if acc is None else acc + r
    i = int(np.argmax(acc))
    ref = _mag(iq[start : start + L0])
    seg1 = _mag(iq[start + L0 - search : start + 2 * L0 + search])
    period = L0 - search + _subsample(ref, seg1, i)
    conf1 = float(_xcorr(ref, seg1)[i])  # single-pair lock quality, as in the refinement

    used, k = 1, 4
    while k <= max_refine_frames:
        win = int(np.ceil(k * (0.5 / used) * 4)) + 4
        pos = start + k * period
        lo = int(np.floor(pos)) - win
        hi = int(np.floor(pos)) + L0 + win
        if hi > n_total:
            break
        lag, conf = _xcorr_peak(ref, _mag(iq[lo:hi]))
        if conf < 0.25 * conf1:  # lost the lock (scene change, fade): keep the last good one
            break
        period = (lo + lag - start) / k
        used = k
        k *= 4
    return period, used


def estimate_line_phase(x: np.ndarray, line_len: int) -> float:
    """Mean phase advance across one line: arg(sum x[n] conj(x[n - L]))."""
    if len(x) <= line_len:
        return 0.0
    return float(np.angle(np.vdot(x[:-line_len], x[line_len:])))


def fft_upsample(x: np.ndarray, factor: int) -> np.ndarray:
    """Band-limited integer upsampling (zero-padded spectrum): output j sits at input j / factor.

    The input is zero-padded to an FFT-friendly length first (awkward lengths are ~10x slower);
    that only touches the last samples, which callers keep as margin.
    """
    if factor <= 1:
        return x
    n = len(x)
    m = sfft.next_fast_len(n)
    X = sfft.fft(x, m, workers=-1)
    Y = np.zeros(m * factor, dtype=X.dtype)
    h = m // 2
    Y[:h] = X[:h]
    Y[-(m - h):] = X[h:]
    return sfft.ifft(Y, workers=-1, overwrite_x=True)[: n * factor] * factor


def _window_contrast(profile: np.ndarray, blank: int) -> np.ndarray:
    """mean(profile in circular window [i, i + blank)) - mean(rest), for every start i."""
    n = len(profile)
    c = np.concatenate([[0.0], np.cumsum(np.concatenate([profile, profile]))])
    inside = (c[np.arange(n) + blank] - c[np.arange(n)]) / blank
    outside = (c[n] - inside * blank) / (n - blank)
    d = inside - outside
    scale = float(np.median(np.abs(d - np.median(d)))) or 1e-12
    return d / scale


def find_blanking(mean_mag: np.ndarray, active_w: int, active_h: int) -> tuple[int, int, float]:
    """(column, row) where the active area starts in a full-raster mean-magnitude frame.

    Blanking is a band of fixed width that is the same on every line (HDMI control periods). Two
    cues, each a box matched filter over the profile along one axis, robust to the soft edges the
    SDR bandwidth leaves (the fork uses Canny + Hough on the same edges):
      * level: the band differs from the rest (brighter or darker),
      * flatness: across the other axis the band barely varies, while active content does.
    """
    def axis_start(img: np.ndarray, active: int) -> tuple[int, float]:
        n = img.shape[1]
        blank = n - active
        if blank <= 0:
            return 0, float("nan")
        score = np.abs(_window_contrast(img.mean(axis=0), blank)) \
            - _window_contrast(img.std(axis=0), blank)
        i = int(np.argmax(score))
        rest = np.delete(score, np.arange(i - blank // 2, i + blank // 2 + 1) % n)
        return (i + blank) % n, float(score[i] - np.median(rest)) / (float(np.std(rest)) or 1e-12)

    cx, conf_x = axis_start(mean_mag, active_w)
    # Re-cut the raster so every row starts at the active start: rows then match real lines
    # instead of straddling two, which makes the vertical band crisp.
    lines = np.roll(mean_mag.ravel(), -cx).reshape(mean_mag.shape)
    ry, conf_y = axis_start(lines.T, active_h)
    return cx, ry, min(conf_x, conf_y)


# ------------------------------------------------------------------ the rasterizer
class GrTempestRaster:
    def __init__(self, cfg: Config, sample_rate: float) -> None:
        self.cfg = cfg
        self.fs = sample_rate
        t = cfg.target
        self.ht, self.vt = t.h_total, t.v_total
        self.w, self.h = t.resolution
        self.nominal = sample_rate / t.pixel_clock * self.ht * self.vt

    def _frame_grid(self, iq, start: float, period: float, rate: float,
                    lines: int) -> np.ndarray | None:
        """Resample `lines` full raster lines starting at sample `start` onto a (lines, h_total)
        grid at exactly period / (h_total * v_total) samples per pixel."""
        r = self.cfg.raster
        spp = period / (self.ht * self.vt)
        n_out = lines * self.ht
        i0 = int(np.floor(start)) - _MARGIN
        n_in = int(np.ceil(n_out * spp)) + 2 * _MARGIN + 2
        if i0 + n_in > len(iq):
            return None
        lo = max(i0, 0)
        x = np.zeros(n_in, np.complex128)
        x[lo - i0 :] = np.asarray(iq[lo : i0 + n_in])
        if rate:  # carrier de-rotation on the absolute sample index keeps phase continuous
            x *= np.exp(-1j * rate * (i0 + np.arange(n_in, dtype=np.float64)))
        pos = (start - i0) + (np.arange(n_out) + 0.5) * spp - 0.5  # in input samples
        up = 1
        if r.interp == "fft":
            up = max(1, int(np.ceil(1.0 / spp)))
            x = fft_upsample(x, up)
        grid = np.arange(len(x), dtype=np.float64) / up
        y = np.interp(pos, grid, x.real) + 1j * np.interp(pos, grid, x.imag)
        return y.reshape(lines, self.ht)

    def run(self, iq):
        """Yield (src_index, frame); `self.sync` is populated before the first frame."""
        r = self.cfg.raster
        n_total = len(iq)
        period, used = estimate_frame_period(iq, self.nominal, r.sync_search_frac,
                                             r.sync_refine_frames)
        line = period / self.vt
        L = int(round(line))
        probe = np.asarray(iq[: int(min(n_total, 4 * period))]).astype(np.complex128)
        line_phase = estimate_line_phase(probe, L) if r.carrier_correction else 0.0
        rate = (line_phase + r.fine_phase_rad) / L if r.carrier_correction else 0.0

        # Blanking lock on the mean magnitude of the first few full-raster frames.
        n_lock = max(1, min(r.sync_lock_frames, int((n_total - 1) // period) - 1))
        acc = np.zeros((self.vt, self.ht))
        for k in range(n_lock):
            g = self._frame_grid(iq, _MARGIN + k * period, period, rate, self.vt)
            if g is None:
                break
            acc += np.abs(g)
        cx, ry, conf = find_blanking(acc, self.w, self.h)
        if not r.align_blanking:
            cx, ry, conf = 0, 0, float("nan")
        blank_phase = 0.0
        if r.carrier_correction and r.blanking_carrier_refine and self.ht > self.w:
            # Blanking carries the same control tokens on every line, so the phase step between
            # consecutive lines there is the residual carrier rate, free of the content bias of
            # the line-lag estimate (which compares different pixels at a fractional lag).
            cols = (cx + self.w + np.arange(self.ht - self.w)) % self.ht
            step = 0j
            for k in range(min(2, n_lock)):
                g = self._frame_grid(iq, _MARGIN + k * period, period, rate, self.vt)
                if g is None:
                    break
                b = g[:, cols]
                step += np.vdot(b[:-1], b[1:])
            if step:
                blank_phase = float(np.angle(step))
                rate += blank_phase / line
        spp = period / (self.ht * self.vt)
        start0 = _MARGIN + ((ry + r.v_offset_lines) * line + (cx + r.h_offset_px) * spp) % period
        self.sync = SyncEstimate(
            frame_period_samples=period, nominal_period_samples=self.nominal,
            period_ppm=(period / self.nominal - 1) * 1e6, refresh_hz_est=self.fs / period,
            period_refine_frames=used, line_phase_rad=line_phase,
            carrier_offset_hz_mod_line=(rate * L) / (2 * np.pi) * self.fs / L,
            blanking_phase_rad=blank_phase,
            start_sample=start0, h_shift_px=cx, v_shift_lines=ry, blanking_confidence=conf,
        )

        W = r.width or self.w
        complex_out = r.output == "complex"
        k = 0
        L0 = int(round(period))
        trk_ref = _mag(iq[int(start0) : int(start0) + L0]) if r.track_frames else None
        trk_win = max(4, int(np.ceil(period * 2e-5)) + 4)  # +-20 ppm of a frame per step
        conf0 = None
        offset = 0.0  # tracked correction to start0 + k * period (clock wander)
        self.sync.tracked_max_offset = 0.0
        while r.max_frames is None or k < r.max_frames:
            s = start0 + k * period + offset
            if trk_ref is not None and k > 0:
                lo = int(np.floor(s)) - trk_win
                if lo >= 0 and lo + L0 + 2 * trk_win <= n_total:
                    lag, conf = _xcorr_peak(trk_ref, _mag(iq[lo : lo + L0 + 2 * trk_win]))
                    conf0 = conf0 or conf
                    if conf >= 0.5 * conf0:  # keep the prediction through scene changes
                        s = lo + lag + (start0 - int(start0))  # ref began at int(start0)
                        offset = s - (start0 + k * period)
                        self.sync.tracked_max_offset = max(self.sync.tracked_max_offset,
                                                           abs(offset))
            # Active lines only, then active columns (wrap-safe: lines run past h_total).
            g = self._frame_grid(iq, s, period, rate, self.vt if r.full_frame else self.h)
            if g is None:
                break
            act = g if r.full_frame else g[:, : self.w]
            if W != self.w and not r.full_frame:
                xs = (np.arange(W) + 0.5) * (self.w / W) - 0.5
                act = np.stack([np.interp(xs, np.arange(self.w), row.real)
                                + 1j * np.interp(xs, np.arange(self.w), row.imag) for row in act])
            fr = np.stack([act.real, act.imag]).astype(np.float32)
            yield k, (fr if complex_out else magnitude(fr))
            k += 1
