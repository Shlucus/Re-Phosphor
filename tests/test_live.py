"""rephos live: line-rate estimate, PLL fold, blanking crop and slip recovery on a synthetic raster."""

from __future__ import annotations

import numpy as np

from rephos.live import LiveConfig, active_view, estimate_line_rate, run_live, view_shape
from rephos.live.folder import CropLock, LiveFolder, cu8_to_complex, envelope, ets_factor

FS = 1.0e6
H_TOTAL, V_TOTAL, W, H = 1056, 628, 800, 600
NOMINAL = 40e6 / H_TOTAL


def truth_screen() -> np.ndarray:
    """8 horizontal bands, like the hbands_75 test pattern."""
    y = np.arange(H)[:, None]
    return np.where((y // 75) % 2 == 0, 1.0, 0.0) * np.ones((1, W))


def synth_cu8(seconds: float, ppm: float = 35.0, snr_db: float = 0.0, seed: int = 0,
              drop_at: float | None = None, box_speed: float = 0.0,
              interferer: float = 0.0) -> bytes:
    rng = np.random.default_rng(seed)
    fl = NOMINAL * (1 + ppm * 1e-6)
    n = int(FS * seconds)
    theta = 0.37 + np.arange(n) * fl / FS
    line = np.floor(theta).astype(np.int64)
    x = ((theta - line) * H_TOTAL).astype(np.int64)
    y = line % V_TOTAL
    scr = truth_screen()
    amp = np.full(n, 0.35)                      # blanking (control periods) level
    act = (x < W) & (y < H)
    amp[act] = 0.2 + 0.6 * scr[y[act], x[act]]
    if box_speed:                               # a 160 px box sliding across the lower half
        bx = box_x(np.arange(n) / FS, box_speed)
        inbox = act & (y >= 400) & (y < 560) & (x >= bx) & (x < bx + 160)
        amp[inbox] = 0.8
    if interferer:   # not line-locked: folds into stripes that crawl from chunk to chunk
        t = np.arange(n) / FS
        amp = amp + interferer * np.sin(2 * np.pi * (2000 * fl / V_TOTAL + 0.4) * t)
    sig = amp * 30.0
    noise = 30.0 * 10 ** (-snr_db / 20) / np.sqrt(2)
    iq = sig * np.exp(1j * rng.uniform(0, 2 * np.pi)) + noise * (
        rng.standard_normal(n) + 1j * rng.standard_normal(n))
    if drop_at is not None:                     # a USB overrun: lose ~1234 samples
        k = int(drop_at * FS)
        iq = np.r_[iq[:k], iq[k + 1234:]]
    out = np.empty(2 * len(iq), np.uint8)
    out[0::2] = np.clip(np.round(iq.real + 127.5), 0, 255)
    out[1::2] = np.clip(np.round(iq.imag + 127.5), 0, 255)
    return out.tobytes()


def box_x(t: np.ndarray, speed: float) -> np.ndarray:
    span = W - 160
    p = (t * speed) % (2 * span)
    return np.where(p < span, p, 2 * span - p)


class _BytesSource:
    def __init__(self, data: bytes) -> None:
        self.data = data

    def chunks(self, nbytes: int):
        for i in range(0, len(self.data) - nbytes + 1, nbytes):
            yield self.data[i:i + nbytes]

    def close(self) -> None:
        pass


class _Keep:
    def __init__(self) -> None:
        self.frames = []

    def show(self, frame) -> bool:
        self.frames.append(frame)
        return True

    def close(self) -> None:
        pass


def _band_corr(view: np.ndarray) -> float:
    rows = view.astype(np.float64).mean(axis=1)
    ref = truth_screen()[:, 0]
    # the view may be off by a few rows at the blanking edge: best of small shifts
    return max(np.corrcoef(np.roll(rows, s), ref)[0, 1] for s in range(-6, 7))


def test_estimate_line_rate_finds_ppm_offset():
    env = envelope(cu8_to_complex(synth_cu8(3.0, ppm=35.0)))
    fl, snr = estimate_line_rate(env, FS, NOMINAL)
    assert abs(fl - NOMINAL * (1 + 35e-6)) < 0.05
    assert snr > 30


def test_no_signal_reports_low_snr():
    rng = np.random.default_rng(1)
    noise = rng.integers(100, 156, size=2 * int(3 * FS), dtype=np.uint8).tobytes()
    _, snr = estimate_line_rate(envelope(cu8_to_complex(noise)), FS, NOMINAL)
    assert snr < 15


def test_live_fold_recovers_bands():
    cfg = LiveConfig(rate_sps=FS, memory_s=1.5, refresh_s=0.0, acquire_s=2.0)
    keep = _Keep()
    folder = run_live(cfg, _BytesSource(synth_cu8(6.0, snr_db=0.0)), [keep], log=lambda *_: None)
    assert folder is not None and keep.frames
    assert keep.frames[-1].shape == view_shape(cfg, folder.ets)
    assert _band_corr(keep.frames[-1]) > 0.9
    assert abs(folder.state.line_rate - NOMINAL * (1 + 35e-6)) < 0.05


def test_live_fold_survives_dropped_samples():
    cfg = LiveConfig(rate_sps=FS, memory_s=1.0, refresh_s=0.0, acquire_s=2.0)
    keep = _Keep()
    folder = run_live(cfg, _BytesSource(synth_cu8(7.0, drop_at=3.6)), [keep], log=lambda *_: None)
    assert folder is not None
    assert _band_corr(keep.frames[-1]) > 0.9


def test_crop_lock_ignores_one_off_jumps():
    lock = CropLock(confirm=3)
    assert lock.update((10, 4)) == (10, 4)
    assert lock.update((300, 4)) == (10, 4)      # a dark band looked like blanking once
    assert lock.update((11, 4)) == (10, 4)
    for _ in range(3):
        got = lock.update((40, 5))                 # a real slip repeats
    assert got == (40, 5)


def test_active_view_crops_visible_area():
    f = LiveFolder(FS, NOMINAL, V_TOTAL)
    img = np.full((V_TOTAL, f.cols), 0.35)
    act_cols = int(round(f.cols * W / H_TOTAL))
    img[:H, :act_cols] = 0.2 + 0.6 * truth_screen()[:, ::H_TOTAL // f.cols][:, :act_cols]
    rolled = np.roll(np.roll(img, 211, axis=0), 9, axis=1)
    view = active_view(rolled, W, H, H_TOTAL, V_TOTAL)
    assert view.shape == (H, act_cols)
    assert _band_corr(view) > 0.95


def test_lock_ignores_a_moving_object():
    """A box sliding across the screen must show up as motion, not drag the lock with it."""
    fl = NOMINAL * (1 + 35e-6)
    env = envelope(cu8_to_complex(synth_cu8(6.0, snr_db=6.0, box_speed=300.0)))
    f = LiveFolder(FS, fl * (1 + 2e-6), V_TOTAL, memory_s=0.3)
    step = int(0.25 * FS)
    seen = []
    for i in range(0, len(env) - step + 1, step):
        f.push(env[i:i + step])
        if f.seconds >= 2.0:
            img = f.image()
            rows = img[400:560].mean(axis=0) - img[:300].mean(axis=0)   # box minus static bands
            seen.append((f.seconds, int(np.argmax(rows))))
    assert abs(f.state.line_rate / fl - 1) < 1e-6
    # the box's column follows its true position across the screen
    # (the box sweeps 640 of 800 px: a lock that follows it keeps it in a few columns)
    assert len({c for _, c in seen}) >= 0.3 * f.cols


def test_view_follows_a_whole_scene_change():
    f = LiveFolder(FS, NOMINAL, V_TOTAL, memory_s=0.5)
    rng = np.random.default_rng(3)
    n = int(FS * 0.125)
    bands = ((np.arange(V_TOTAL) // 75) % 2 == 0).astype(np.float64)

    def chunk(i: int, scene: np.ndarray) -> np.ndarray:
        line = (np.arange(i * n, (i + 1) * n) * (NOMINAL / FS)).astype(np.int64) % V_TOTAL
        return scene[line] + 0.5 * rng.standard_normal(n)

    for i in range(80):                      # 10 s: the slow average has settled on scene 1
        f.push(chunk(i, bands))
    for i in range(80, 88):                  # 1 s of the inverted scene
        f.push(chunk(i, 1.0 - bands))
    rows = f.view(1).mean(axis=1)
    # the new scene, not a ghost of the old one
    assert max(np.corrcoef(np.roll(rows, s), 1.0 - bands)[0, 1] for s in range(-4, 5)) > 0.9


def _bars_env(seconds: float, bar_px: int, fs: float = FS, snr_db: float = 10.0,
              seed: int = 5) -> tuple[np.ndarray, float]:
    """Envelope of a screen of vertical bars bar_px wide (narrower than one sample), sampled
    the way the radio does: each sample averages the pixels it spans."""
    rng = np.random.default_rng(seed)
    fl = NOMINAL * (1 + 35e-6)
    n = int(fs * seconds)
    span = 40e6 * (1 + 35e-6) / fs                              # pixels per sample
    sub = 8
    t = (np.arange(n)[:, None] + (np.arange(sub)[None, :] + 0.5) / sub) * (fl / fs)
    x = ((t % 1.0) * H_TOTAL).astype(np.int64)
    amp = np.where(x < W, np.where((x // bar_px) % 2 == 0, 0.8, 0.2), 0.35).mean(axis=1)
    noise = 10 ** (-snr_db / 20) * 0.3
    assert span > bar_px                                        # really sub-sample detail
    return amp + noise * rng.standard_normal(n), fl


def _bar_contrast(img: np.ndarray, bar_px: int) -> float:
    """How well the folded line profile follows the true bars (1 = perfectly)."""
    prof = img.mean(axis=0)
    cols = len(prof)
    x = ((np.arange(cols) + 0.5) / cols * H_TOTAL).astype(np.int64)
    truth = np.where(x < W, np.where((x // bar_px) % 2 == 0, 0.8, 0.2), 0.35)
    best = max(np.corrcoef(np.roll(prof, s), truth)[0, 1] for s in range(cols))
    return float(best)


def test_ets_factor_needs_sub_sample_offsets():
    fl = NOMINAL
    spf = FS * V_TOTAL / fl
    # samples per frame a whole number: every frame hits the same offsets
    whole = fl * spf / round(spf)
    assert ets_factor(FS, whole, V_TOTAL, px_per_sample=40) == 1
    assert ets_factor(FS, NOMINAL * (1 + 35e-6), V_TOTAL, px_per_sample=40) == 4
    assert ets_factor(FS, NOMINAL * (1 + 35e-6), V_TOTAL, px_per_sample=2.5) == 2
    assert ets_factor(FS, NOMINAL * (1 + 35e-6), V_TOTAL, px_per_sample=40,
                      max_raster=2 * V_TOTAL * 27) == 2


def test_sub_sample_bins_resolve_bars_narrower_than_a_sample():
    env, fl = _bars_env(4.0, bar_px=32)        # a sample spans ~40 px
    got = {}
    for ets in (1, 4):
        f = LiveFolder(FS, fl, V_TOTAL, ets=ets)
        step = int(0.25 * FS)
        for i in range(0, len(env) - step + 1, step):
            f.push(env[i:i + step])
        got[ets] = _bar_contrast(f.view(1), 32)
    # ideal (noise-free, infinitely many bins): 0.86. One bin per sample used to land near
    # 0.49 here only because its lock crept off; with a steady lock it reaches ~0.68 (the
    # bars alias into a coarse beat), so the margin asked of the finer bins is smaller.
    assert got[4] > 0.75 and got[4] > got[1] + 0.08, got


def test_noise_estimate_matches_the_samples():
    f = LiveFolder(FS, NOMINAL, V_TOTAL)
    rng = np.random.default_rng(7)
    f.push(1.0 + 0.5 * rng.standard_normal(int(0.25 * FS)))
    assert abs(f.noise_var / 0.25 - 1) < 0.1


def test_still_areas_keep_averaging():
    """A still screen keeps getting cleaner (the old fixed memory stopped at ~8 s)."""
    fl = NOMINAL * (1 + 35e-6)
    env = envelope(cu8_to_complex(synth_cu8(16.0, snr_db=0.0)))
    f = LiveFolder(FS, fl, V_TOTAL, max_memory_s=60.0)
    step = int(0.25 * FS)
    noise_at = {}
    for i in range(0, len(env) - step + 1, step):
        f.push(env[i:i + step])
        if f.seconds in (2.0, 16.0):
            v = active_view(f.view(1), W, H, H_TOTAL, V_TOTAL)
            mid = np.concatenate([v[b * 75 + 15:b * 75 + 60, 2:-2] for b in range(8)])
            noise_at[f.seconds] = float(np.std(mid - mid.mean(axis=1, keepdims=True)))
    assert noise_at[16.0] < 0.5 * noise_at[2.0], noise_at   # ~ sqrt(2 / 16) = 0.35


def test_auto_bins_fit_the_cpu_budget():
    """A host too slow for sub-sample bins gets one bin per sample, not a stalled view."""
    data = synth_cu8(3.0)
    picks = {}
    for budget in (1e-6, 100.0):
        cfg = LiveConfig(rate_sps=FS, refresh_s=0.0, acquire_s=2.0, fold_budget=budget)
        folder = run_live(cfg, _BytesSource(data), [_Keep()], max_seconds=0.0,
                          log=lambda *_: None)
        picks[budget] = folder.ets
    assert picks[1e-6] == 1 and picks[100.0] == 4, picks


def test_drifting_interference_does_not_drag_the_lock():
    """Real captures carry near frame-locked interference that moves the chunk mean more than
    the spread inside a bin predicts. Counted as screen changes, it reset the lock's reference
    to the current chunk and the line rate walked away (+60 ppm on real RTL recordings)."""
    fl = NOMINAL * (1 + 35e-6)
    env = envelope(cu8_to_complex(synth_cu8(12.0, snr_db=10.0, interferer=0.12)))
    f = LiveFolder(FS, fl, V_TOTAL, max_memory_s=3.0, slices=4, slice_s=0.75)
    step = int(0.25 * FS)
    changed = []
    for i in range(0, len(env) - step + 1, step):
        f.push(env[i:i + step])
        if f._changed is not None and f.seconds > 3:
            changed.append(float(f._changed.mean()))
    assert abs(f.state.line_rate / fl - 1) < 0.5e-6, (f.state.line_rate / fl - 1) * 1e6
    assert np.mean(changed) < 0.03, np.mean(changed)
    # a still screen keeps its short averages (they feed the restore model)
    assert len(f.slice_images()) == 4


def test_slices_keep_the_last_few_short_averages():
    env = envelope(cu8_to_complex(synth_cu8(4.0, snr_db=10.0)))
    fl = NOMINAL * (1 + 35e-6)
    f = LiveFolder(FS, fl, V_TOTAL, slices=4, slice_s=0.5)
    step = int(0.25 * FS)
    for i in range(0, len(env) - step + 1, step):
        f.push(env[i:i + step])
    sl = f.slice_images()
    assert sl.shape == (4, V_TOTAL, f.cols)
    # each slice is the same still screen: it matches the running image
    img = f.image()
    for s in sl:
        assert np.corrcoef(s.ravel(), img.ravel())[0, 1] > 0.8
    # finished slices don't change, so each is cleaned once and the key says when one is new
    calls = []

    def clean(x):
        calls.append(1)
        return x + 1

    key = f.slice_key()
    assert np.allclose(f.slice_images(clean), sl + 1) and np.allclose(f.slice_images(clean), sl + 1)
    assert len(calls) == 4 and f.slice_key() == key
    for i in range(2):
        f.push(env[i * step:(i + 1) * step])
    f.slice_images(clean)
    assert len(calls) == 5 and f.slice_key() != key
