"""`rephos live` main loop: acquire -> lock line rate -> rolling fold -> view every refresh."""

from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from rephos.live.folder import (
    CropLock,
    LiveFolder,
    active_view,
    cu8_envelope,
    cu8_to_complex,
    deinterfere,
    ets_factor,
    find_blanking,
    refine_line_rate,
    search_line_rate,
    to_gray8,
)
from rephos.live.still import CarrierFinder, StillFolder, find_steady_blanking


@dataclass
class LiveConfig:
    rate_sps: float = 2.5e6
    pixel_clock_hz: float = 40.0e6
    width: int = 800
    height: int = 600
    h_total: int = 1056
    v_total: int = 628
    memory_s: float = 0.5           # averaging memory with adaptive off
    max_memory_s: float = 3.0       # adaptive: longest average where the screen stays still
    refresh_s: float = 0.25
    chunk_s: float = 0.25          # never longer than refresh_s (see run_live)
    crop_every_s: float = 1.0
    acquire_s: float = 3.0
    pll_bw_hz: float = 0.3
    ets: int | None = None          # sub-sample bins per sample; None: as many as fill (<= 4)
                                    # and this host can fold in real time
    fold_budget: float = 0.35       # auto ets: max CPU share for fold + view (leave room for
                                    # the radio reader, crop and the window)
    crop: bool = True
    deinterfere: bool = False       # notch frame-locked interference stripes out of the view
    slices: int = 4                 # short averages kept for a multi-frame restore model
    min_snr_db: float = 15.0
    adaptive: bool = True          # long average where still, follow at once where it changes
    smooth_rows: int | None = None  # None: from how many pixels one sample spans
    max_load: float = 0.75          # stretch the view interval if the host is busier than this

    @property
    def nominal_line_rate(self) -> float:
        return self.pixel_clock_hz / self.h_total

    @property
    def px_per_sample(self) -> float:
        return self.pixel_clock_hz / self.rate_sps

    @property
    def rows_to_smooth(self) -> int:
        """A sample spans many pixels across but one line down: blur about a fifth as many
        lines as it spans pixels (16 px -> 3 lines at 800x600, 59 px -> 12 at 1080p)."""
        if self.smooth_rows is not None:
            return max(1, self.smooth_rows)
        return int(min(15, max(1, round(self.px_per_sample / 5))))


def run_live(cfg: LiveConfig, source, sinks: list, max_seconds: float | None = None,
             log=None, restore=None) -> LiveFolder | None:
    """restore: optional callable (K short averages of the cropped view, (K, rows, bins)) ->
    content map in [0, 1]; each view is then shown as [live | restored] side by side."""
    log = log or (lambda m: print(m, flush=True))
    # a view can't come faster than a chunk (refresh_s 0 = a view per chunk)
    chunk_s = min(cfg.chunk_s, cfg.refresh_s) if cfg.refresh_s > 0 else cfg.chunk_s
    chunk_bytes = 2 * int(round(cfg.rate_sps * chunk_s))
    chunks = source.chunks(chunk_bytes)

    # 1) acquire + estimate the line rate
    acq = []
    need = int(cfg.acquire_s / chunk_s)
    for b in chunks:
        if getattr(source, "last_gap_bytes", 0):
            acq = []                  # the estimate needs unbroken samples: start over
        acq.append(cu8_envelope(b))
        if len(acq) >= need:
            break
    if not acq:
        log("no samples from source")
        return None
    env0 = np.concatenate(acq)
    fl, snr = search_line_rate(env0, cfg.rate_sps, cfg.nominal_line_rate)
    if snr >= cfg.min_snr_db:
        fl = refine_line_rate(env0, cfg.rate_sps, fl)
    ppm = (fl / cfg.nominal_line_rate - 1) * 1e6
    log(f"line rate {fl:.3f} Hz ({ppm:+.1f} ppm vs {cfg.nominal_line_rate:.3f}), "
        f"strongest harmonic {snr:.1f} dB")
    if snr < cfg.min_snr_db:
        log(f"WARNING: weak line-rate signal (<{cfg.min_snr_db:.0f} dB): no lock likely. "
            "Check frequency, antenna on the cable, screen mode.")

    top = cfg.ets if cfg.ets is not None else ets_factor(cfg.rate_sps, fl, cfg.v_total,
                                                         cfg.px_per_sample)
    if cfg.ets is None and top == 1 and cfg.px_per_sample >= 2:
        log("note: the sample rate is (near) a whole number of samples per frame, so the fold "
            "can't get finer than one sample; a rate a little off (e.g. +0.3 %) lets it")
    # finer bins cost CPU in proportion: time the fold + a view on this host and take the
    # finest that keeps up (an explicit --ets is used as given)
    rows = cfg.rows_to_smooth
    for ets in range(top, 0, -1):
        folder = LiveFolder(cfg.rate_sps, fl, cfg.v_total, cols=view_cols(cfg),
                            memory_s=cfg.memory_s, ets=ets, adaptive=cfg.adaptive,
                            max_memory_s=cfg.max_memory_s, pll_bw_hz=cfg.pll_bw_hz,
                            slices=cfg.slices if restore is not None else 0,
                            slice_s=cfg.max_memory_s / max(1, cfg.slices))
        load = _fold_load(folder, acq, chunk_s, rows,
                          give_up=None if ets == 1 or cfg.ets is not None else 1.5 * cfg.fold_budget)
        if cfg.ets is not None or ets == 1 or load <= cfg.fold_budget:
            break
        log(f"fold: {ets} bins per sample needs {100 * load:.0f}% of this CPU "
            f"(budget {100 * cfg.fold_budget:.0f}%), trying fewer")
    log(f"fold: {folder.cols} bins per line ({ets} per sample), "
        f"~{100 * load:.0f}% CPU for fold + view")
    folder.state.snr_db = snr

    # 2) live loop
    crop = CropLock()
    restored_from = None               # what the last restored picture `r` was made from
    paced = getattr(source, "realtime", False)   # a live radio, or a file replayed in real time
    # a file read flat out keeps the view on signal time, so every refresh_s of the recording
    # gets its view however fast the host is (a radio or paced replay runs on the wall clock)
    signal_t = 0.0

    def clock() -> float:
        return time.monotonic() if paced else signal_t

    t_start = clock()
    t_wall = time.monotonic()
    t_next = t_start
    t_crop = t_start
    busy = 0.0
    frames = 0
    refresh = cfg.refresh_s
    load = 0.0                         # recent share of wall time spent working
    h_blank = 1 - cfg.width / cfg.h_total
    col_tol = max(1, round(0.02 * folder.cols))
    for b in chunks:
        t0 = time.monotonic()
        gap = getattr(source, "last_gap_bytes", 0)
        if gap:
            folder.skip(gap // 2)
        folder.push(cu8_envelope(b))
        signal_t += len(b) / (2 * cfg.rate_sps)
        for s in sinks:
            if hasattr(s, "poll") and not s.poll():
                max_seconds = 0.0  # window closed
        now = clock()
        if now >= t_next - 0.5 * chunk_s:   # chunks arrive on a fixed beat: don't miss one
            img = folder.view(rows)
            if cfg.deinterfere:
                img = deinterfere(img)
            if cfg.crop:
                # the raster only moves on a slip, so the (costly) search runs about once a
                # second; CropLock still wants a few agreeing looks before it moves the crop
                if crop.origin is None or now >= t_crop:
                    found = find_blanking(folder.slow_image(), h_blank, cfg.v_total - cfg.height)
                    crop.update(found, tol=max(2, cfg.v_total // 300), col_tol=col_tol)
                    t_crop = now + cfg.crop_every_s
                img = active_view(img, cfg.width, cfg.height, cfg.h_total, cfg.v_total,
                                  origin=crop.origin)
            g = to_gray8(img)
            if restore is not None:
                # the model wants the plain fold slices (it learnt its own smoothing), with
                # frame-locked interference taken out on the whole periodic raster
                key = folder.slice_key(), crop.origin
                if key[0] is None or key != restored_from:   # views come faster than slices
                    sl = folder.slice_images(deinterfere)
                    if len(sl) == 0:
                        sl = deinterfere(folder.view(1))[None]
                    if cfg.crop:
                        sl = np.stack([active_view(x, cfg.width, cfg.height, cfg.h_total,
                                                   cfg.v_total, origin=crop.origin) for x in sl])
                    r = (np.clip(restore(sl), 0.0, 1.0) * 255).astype(np.uint8)
                    restored_from = key
                g = np.hstack([_stretch(g, r.shape), r])
            alive = all(s.show(g) for s in sinks)
            frames += 1
            elapsed = max(now - t_start, 1e-9)
            wall = max(time.monotonic() - t_wall, 1e-9)
            sys.stderr.write(f"\r[{elapsed:6.1f}s] line {folder.state.line_rate:.3f} Hz  "
                             f"slips {folder.slips}  dropped {getattr(source, 'dropped_s', 0.0):.1f}s  "
                             f"cpu {100 * busy / wall:4.0f}%  "
                             f"views {frames} ({1 / max(refresh, chunk_s):.0f}/s)   ")
            sys.stderr.flush()
            t_next = max(t_next + refresh, now - 0.5 * chunk_s)
            if not alive:
                break
        work = time.monotonic() - t0
        busy += work
        if paced:
            # a slow host shows fewer views rather than dropping radio samples
            load += 0.2 * (work / chunk_s - load)
            if load > cfg.max_load:
                refresh = min(2.0, max(refresh, chunk_s) * 1.25)
            elif load < 0.5 * cfg.max_load and refresh > cfg.refresh_s:
                refresh = max(cfg.refresh_s, refresh / 1.25)
        if max_seconds is not None and now - t_start >= max_seconds:
            break
    sys.stderr.write("\n")
    return folder


def run_still(cfg: LiveConfig, source, sinks: list, freq_hz: float, window_s: float = 20.0,
              max_seconds: float | None = None, log=None) -> StillFolder | None:
    """Live view for a weak leak from a screen that stays still: see rephos.live.still. The
    picture is worked out again about once a second, beside the radio, from the last window_s."""
    log = log or (lambda m: print(m, flush=True))
    finder = CarrierFinder(cfg.rate_sps, freq_hz, cfg.pixel_clock_hz, cfg.h_total)
    chunks = source.chunks(2 * int(round(cfg.rate_sps * cfg.chunk_s)))
    block, first = [], []
    for b in chunks:
        if getattr(source, "last_gap_bytes", 0):
            block = []                # a look at the spectrum needs unbroken samples
        block.append(cu8_to_complex(b))
        if len(block) * cfg.chunk_s >= 1.0:
            first = block
            finder.push(np.concatenate(block))
            block = []
            if finder.count * cfg.chunk_s * len(first) >= cfg.acquire_s:
                break
    if finder.power is None:
        log("no samples from source")
        return None
    tone, score = finder.find()
    clock = (freq_hz + tone) / finder.harmonic
    log(f"tone at {(freq_hz + tone) / 1e6:.6f} MHz, {finder.harmonic} x the pixel clock "
        f"({(clock / cfg.pixel_clock_hz - 1) * 1e6:+.1f} ppm), stands out {score:.0f}x")
    if score < 12:
        log("WARNING: no clear leak here. Check the frequency, the antenna and the screen mode.")
    folder = StillFolder(cfg.rate_sps, freq_hz, tone, finder.harmonic, cfg.h_total, cfg.v_total,
                         window_s)
    h_blank = 1 - cfg.width / cfg.h_total
    paced = getattr(source, "realtime", False)

    def work(pieces) -> tuple[np.ndarray, float]:
        t0 = time.monotonic()
        folder.solve(pieces)
        img = folder.picture()
        if cfg.crop:
            o = find_steady_blanking(img, h_blank, cfg.v_total - cfg.height)
            img = active_view(img, cfg.width, cfg.height, cfg.h_total, cfg.v_total, origin=o)
        return to_gray8(np.abs(img)), time.monotonic() - t0

    signal_t = due = 0.0
    job = None
    with ThreadPoolExecutor(1) as pool:
        for b in chunks:
            gap = getattr(source, "last_gap_bytes", 0)
            if gap:
                folder.skip(gap // 2)
            folder.push(cu8_to_complex(b))
            signal_t += (len(b) + gap) / (2 * cfg.rate_sps)
            alive = all(not hasattr(s, "poll") or s.poll() for s in sinks)
            if job is not None and (job.done() or not paced):
                g, spent = job.result()
                alive = all([s.show(g) for s in sinks]) and alive
                sys.stderr.write(f"\r[{signal_t:6.1f}s] averaging {folder.seconds:4.0f} s  "
                                 f"halves agree {100 * folder.agreement():3.0f}%  "
                                 f"dropped {getattr(source, 'dropped_s', 0.0):.1f}s  "
                                 f"{spent:.2f} s per picture   ")
                sys.stderr.flush()
                job = None
            if job is None and signal_t >= due and folder.seconds >= 2:
                job = pool.submit(work, folder.pieces())
                due = signal_t + 1.0
            if not alive or (max_seconds is not None and signal_t >= max_seconds):
                break
    sys.stderr.write("\n")
    return folder


def _stretch(g: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour stretch of the live view to the restored picture's (h, w)."""
    h, w = shape
    if g.shape == (h, w):
        return g
    ys = np.minimum((np.arange(h) * g.shape[0] / h).astype(np.int64), g.shape[0] - 1)
    xs = np.minimum((np.arange(w) * g.shape[1] / w).astype(np.int64), g.shape[1] - 1)
    return g[ys][:, xs]


def _fold_load(folder: LiveFolder, acq: list, chunk_s: float, rows: int,
               give_up: float | None = None) -> float:
    """Push the acquisition chunks into `folder` and return the CPU share (of real time) that
    folding plus one view per chunk took on this thread, from the chunks after the first.
    With give_up, stop early once a second of signal shows the share is clearly above it."""
    spent, signal = 0.0, 0.0
    for i, e in enumerate(acq):
        t0 = time.thread_time()
        folder.push(e)
        folder.view(rows)
        if i:
            spent += time.thread_time() - t0
            signal += chunk_s
            if give_up is not None and signal >= 1.0 and spent / signal > give_up:
                break
    return spent / signal if signal else 0.0


def view_cols(cfg: LiveConfig) -> int:
    """Raster columns at one bin per sample (the fold may split each into sub-sample bins)."""
    return max(8, round(cfg.rate_sps / cfg.nominal_line_rate))


def view_shape(cfg: LiveConfig, ets: int = 1) -> tuple[int, int]:
    """(height, width) of the frames run_live hands to the sinks, for `ets` bins per sample."""
    cols = view_cols(cfg) * ets
    if not cfg.crop:
        return cfg.v_total, cols
    return cfg.height, max(1, int(round(cols * cfg.width / cfg.h_total)))
