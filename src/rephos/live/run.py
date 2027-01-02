"""`rephos live` main loop: acquire -> lock line rate -> rolling fold -> view every refresh."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from functools import partial

import numpy as np

from rephos.live.clear import ClearFolder
from rephos.live.draw import Drawer
from rephos.live.folder import (
    CropLock,
    LiveFolder,
    active_view,
    cu8_envelope,
    deinterfere,
    ets_factor,
    find_blanking,
    refine_line_rate,
    search_line_rate,
    to_gray8,
)
from rephos.live.hear import Hearing
from rephos.live.lanes import WAIT_S, Bell, Lane, ahead
from rephos.live.post import Post
from rephos.live.show import SILENT_S, Playout, Report, Sinks

PIECE_S = 0.05                  # of signal taken at a time when every picture is wanted at once: with
                                # longer pieces the pictures would come late and in bursts
AHEAD_S = 0.75                  # of signal that may wait, ready, for a picture that is late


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
    refresh_s: float = 0.25         # between two pictures. 0: every new one, as soon as it is there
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


def run_clear(cfg: LiveConfig, source, sinks: list, freq_hz: float, max_s: float = 30.0,
              max_seconds: float | None = None, log=None, stop=None,
              start: tuple[float, np.ndarray] | None = None) -> ClearFolder | None:
    """The live view for close and far, still and moving: see rephos.live.clear. It needs to know
    where the radio is tuned. stop: optional callable (folder) -> bool, asked after every
    chunk, picture or not; the source is left open, so another run can carry on with it.
    start: (tone, samples) just heard at this frequency, to begin with instead of a new search.

    Four stages, each in a module of its own and each beside the others on its own thread:

        Hearing.stretches  ->  ClearFolder.take  ->  Drawer.draw  ->  Sinks.show
        bytes to signal        signal to raster      raster to grey   grey to the window

    This thread is the window's. It hands the work on, and looks after the window while it waits. The
    stages never meet: what one gives to the next is not changed any more after that."""
    log = log or (lambda m: print(m, flush=True))
    paced = getattr(source, "realtime", False)
    piece_s = min(cfg.chunk_s, cfg.refresh_s) if cfg.refresh_s > 0 else PIECE_S
    out = Sinks(sinks, getattr(source, "start_phase", False))
    hearing = Hearing(cfg, source, freq_hz, piece_s, log)
    if not hearing.search(start, out.poll):
        return None
    del start
    folder = ClearFolder(cfg.rate_sps, freq_hz, hearing.tone, hearing.harmonic, cfg.h_total,
                         cfg.v_total, max_s)
    folder.unsure = hearing.unsure
    say = getattr(out.sidebar, "answer", None) or (lambda text: text and log(text))
    post = Post(cfg, source, freq_hz, hearing.harmonic, getattr(out.sidebar, "options", None), say)
    folder.follow = post.on("follow")
    if post.hopper is None and post.on("join"):
        log("slice joining is on, but needs a radio that can retune without stopping "
            "(rtl_tcp, HackRF, SoapySDR): not with this one")
    signal_t = due = hearing.begin(folder)
    drawer = Drawer(cfg, folder.nc, post.detail, out.fits, inline=not paced)
    out.on_redraw(drawer.redraw)
    report, playout = Report(out, cfg.rate_sps, hearing.tone), Playout(paced)
    bell = Bell()
    folding, drawing = Lane(bell, inline=not paced), Lane(bell, inline=not paced)
    raster: tuple[np.ndarray, float] | None = None      # the newest picture not drawn yet, and when
    seen = -1                               # the folder's picture that was drawn last
    came = time.monotonic()

    def show() -> bool:
        """Puts what is drawn on the window, starts on what comes next, and lets the window answer."""
        nonlocal raster
        while True:
            alive, now = True, time.monotonic()
            done = drawing.take()
            if done is not None and (done.phase == out.phase or not paced):   # else drawn anew since
                alive = out.show(done)
                report.showed(done.sent)
            if not drawing.idle:
                break
            frame = playout.next(now)
            if frame is not None:
                report.singles.append(frame[0])
            elif raster is not None:
                frame, raster = raster, None
            else:
                break
            drawing.run(partial(drawer.draw, *frame, out.phase))
            if not alive:
                return False
        return alive and out.poll()

    def pause() -> float:
        """Until there may be something to do. A frame that is due while another is drawn has to wait for
        the bell: asking again and again would take the time from the threads that work."""
        return playout.wait_s(time.monotonic(), WAIT_S) if drawing.idle else WAIT_S

    def meanwhile() -> bool:
        if paced and time.monotonic() - came > SILENT_S:
            out.silent()
        return show()

    def fold(pieces: list, measure: bool) -> None:
        folder.take(pieces)
        if measure:
            report.measure(folder, drawer.cut)

    def finish(lane: Lane) -> bool:
        """The window answers until the lane is done. False: it was closed."""
        alive = True
        while not lane.idle and alive:
            alive = show()
            if not lane.idle:
                bell.wait(pause())
        lane.take()
        return alive

    try:
        stretches = ahead(hearing.stretches(folder, post.route), lambda: folder.locked, meanwhile,
                          depth=max(3, round(AHEAD_S / piece_s)), bell=bell,
                          wait_s=pause)
        for heard in stretches:
            came = time.monotonic()
            single = folder.locked and folder.max_n < 1     # Average Disabled: every frame alone
            folder.keep_frames = single
            folding.run(partial(fold, heard.pieces, drawer.placed and report.detail_due(signal_t)))
            alive = finish(folding)
            before, signal_t = signal_t, signal_t + heard.took
            report.heard(heard.took, heard.gone)
            if paced:
                report.behind.heard(signal_t, heard.came, bool(heard.pieces))
            post.tick(folder, signal_t, folder.start.rider.tone if folder.locked else hearing.tone,
                      out.phase)
            if single:
                raster = None
                playout.add(list(folder.frames), before + heard.gone, signal_t, time.monotonic())
            else:
                playout.clear()
            folder.frames.clear()
            # by the clock, the same picture again if there is no other; or whenever there is a new one
            if signal_t >= due - 0.5 * piece_s if cfg.refresh_s > 0 else folder.pictures != seen:
                img = folder.picture()
                if img is not None:
                    seen = folder.pictures
                    due = max(due + cfg.refresh_s, signal_t - 0.5 * piece_s)
                    drawer.watch(img, folder.locked, signal_t)
                    if not single:
                        raster = post.clean(img, signal_t), signal_t
            alive = alive and show()
            report.busy += time.monotonic() - came
            report.tell(signal_t, folder, hearing.sample, post.progress,
                        getattr(source, "dropped_s", 0.0))
            if not alive or (max_seconds is not None and signal_t >= max_seconds):
                break
            if stop is not None and stop(folder):
                break
    finally:
        post.close()
        folding.close()
        drawing.close()
        drawer.close()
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
