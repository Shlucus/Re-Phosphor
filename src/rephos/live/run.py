"""`rephos live` main loop: acquire -> lock line rate -> rolling fold -> view every refresh."""

from __future__ import annotations

import math
import queue
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from rephos.live.clear import ClearFolder
from rephos.live.folder import (
    CropLock,
    LiveFolder,
    active_view,
    cu8_envelope,
    cu8_to_complex,
    deinterfere,
    ets_factor,
    find_blanking,
    finer,
    refine_line_rate,
    search_line_rate,
    to_gray8,
)
from rephos.live.mode import porches
from rephos.live.phase import PhaseView
from rephos.live.post import Post
from rephos.live.scan import proven
from rephos.live.sidebar import BINS, PIECES, Status
from rephos.live.stats import alike, estimate
from rephos.live.still import BlankingFinder, CarrierFinder, Notch, inside

FINER = 4                       # bins shown for each bin of the raster, at most: 4 pixels each is enough
DETAIL_S = 1.5                  # between two looks at how clear the picture is
WAIT_S = 0.015                  # between two looks at what the user does
SILENT_S = 1.0                  # a live radio never pauses this long: say so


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


def mode_porches(cfg: LiveConfig) -> tuple:
    """(mode, porches) for BlankingFinder, or nothing for a mode whose syncs are not known."""
    mode = cfg.width, cfg.height, cfg.h_total, cfg.v_total
    p = porches(*mode, cfg.pixel_clock_hz / (cfg.h_total * cfg.v_total))
    return (mode, p) if p else ()


def run_clear(cfg: LiveConfig, source, sinks: list, freq_hz: float, max_s: float = 30.0,
              max_seconds: float | None = None, log=None, stop=None,
              start: tuple[float, np.ndarray] | None = None) -> ClearFolder | None:
    """The live view for close and far, still and moving: see rephos.live.clear. It needs to know
    where the radio is tuned. stop: optional callable (folder) -> bool, asked after every
    chunk, picture or not; the source is left open, so another run can carry on with it.
    start: (tone, samples) just heard at this frequency, to begin with instead of a new search."""
    log = log or (lambda m: print(m, flush=True))
    finder = CarrierFinder(cfg.rate_sps, freq_hz, cfg.pixel_clock_hz, cfg.h_total, cfg.v_total)
    chunk_s = min(cfg.chunk_s, cfg.refresh_s) if cfg.refresh_s > 0 else cfg.chunk_s
    chunks = source.chunks(2 * int(round(cfg.rate_sps * chunk_s)))
    sidebar = sidebar_of(sinks)
    newest = np.zeros(0, np.complex64)      # samples for the sidebar's live graph
    block, heard = [], []
    need = max(1, round(1.0 / chunk_s))
    tone = score = 0.0
    if start is not None:
        tone, heard = start[0], [start[1]]
        finder.push(start[1])
    for b in chunks if start is None else ():
        if getattr(source, "last_gap_bytes", 0):
            block, heard = [], []     # a look at the spectrum needs unbroken samples
        block.append(cu8_to_complex(b))
        if not all([not hasattr(s, "poll") or s.poll() for s in sinks]):
            return None                   # window closed
        if len(block) >= need:
            heard += block
            finder.push(np.concatenate(block))
            block = []
            tone, score = finder.find()
            if score >= 18 or finder.count >= cfg.acquire_s:
                break
    if finder.power is None:
        log("no samples from source")
        return None
    clock = (freq_hz + tone) / finder.harmonic
    log(f"tone at {(freq_hz + tone) / 1e6:.6f} MHz, {finder.harmonic} x the pixel clock "
        f"({(clock / cfg.pixel_clock_hz - 1) * 1e6:+.1f} ppm)"
        + (f", stands out {score:.0f}x" if start is None else ""))
    if start is None and score < 12:
        log("WARNING: no clear leak here. Check the frequency, the antenna and the screen mode.")
    notch = Notch(cfg.rate_sps, finder.others(tone))
    if notch.tones:
        log(f"taking out {len(notch.tones)} strong tone(s) of other devices")
    folder = ClearFolder(cfg.rate_sps, freq_hz, tone, finder.harmonic, cfg.h_total, cfg.v_total,
                         max_s)
    say = getattr(sidebar, "answer", None) or (lambda text: text and log(text))
    options = getattr(sidebar, "options", None)
    post = Post(cfg, source, freq_hz, finder.harmonic, options, say)
    folder.follow = post.on("follow")
    if post.hopper is None and post.on("join"):
        log("slice joining is on, but needs a radio that can retune without stopping "
            "(rtl_tcp, SoapySDR): not with this one")
    for x in heard:                   # what the tone was found in counts for the picture too
        folder.push(notch.clean(x))
    h_blank = 1 - cfg.width / cfg.h_total
    place = mode_porches(cfg)      # where the syncs sit, for a known mode: the cut needs no guess
    more = min(FINER, math.ceil(cfg.h_total / folder.nc / 4))
    crop, crop_locked = None, False
    signal_t = due = due_crop = sum(map(len, heard)) / cfg.rate_sps
    del finder, start, heard, block   # a second and more of samples
    busy, frames, wall = 0.0, 0, time.monotonic()
    lost, due_detail = 0.0, 0.0
    phases, last = None, None         # only while they are asked for; the picture on show
    g = None                          # ... and in greys

    def grey(phase: bool, new: bool = False) -> np.ndarray:
        nonlocal phases
        if not phase:
            phases = None
            return to_gray8(np.abs(last))
        if phases is None or new:
            phases = phases or PhaseView()
            phases.follow(last)
        return phases.draw(last)

    def ridden():
        """Everything up to the picture: read, decode, take out other devices, follow the tone.
        Samples heard beside the band for slice joining are left out of the picture."""
        nonlocal newest
        at, away = 0, False
        for b in chunks:
            gap = getattr(source, "last_gap_bytes", 0)
            if gap:
                folder.skip(gap // 2)
            at += gap // 2
            mine = post.route(b, at, gap // 2)
            at += len(b) // 2
            took = (len(b) + gap) / (2 * cfg.rate_sps)
            if not mine:
                folder.skip(len(b) // 2)
                away = True
                yield [], took, gap / (2 * cfg.rate_sps)
                continue
            if away:                      # back from beside the band
                folder.expect_slip()
                away = False
            if sidebar is not None:
                newest = cu8_to_complex(b[:2 * PIECES * BINS])
            yield folder.ride(notch.raw(b)), took, gap / (2 * cfg.rate_sps)

    def alive_now() -> bool:
        return all([not hasattr(s, "poll") or s.poll() for s in sinks])

    came = time.monotonic()
    paced = getattr(source, "realtime", False)
    drawn = time.monotonic()
    sched = None
    draw_s = cfg.h_total * cfg.v_total / cfg.pixel_clock_hz    # one picture's work, measured
    singles: deque[np.ndarray] = deque(maxlen=2)               # the last frames shown on their own
    single_clean = None               # how free of noise those are

    def waiting() -> bool:
        """While no samples come. The picture that stays must not look as if it were live."""
        if paced and time.monotonic() - came > SILENT_S:
            for s in sinks:
                if hasattr(s, "note"):
                    s.note("nothing comes from the radio")
            if sidebar is not None:
                sidebar.say("nothing comes from the radio")
        return alive_now()

    def draw(f: np.ndarray) -> bool:
        """One frame on its own in the window, cut and drawn like the averaged picture."""
        nonlocal last, g, frames
        singles.append(f)
        if crop is not None:
            y, x = crop.origin
            last = active_view(finer(f, more), cfg.width, cfg.height, cfg.h_total, cfg.v_total,
                               origin=(y, x * more - more // 2))
        else:
            last = finer(f, more)
        look = getattr(sidebar, "look", None)
        g = grey(look is not None and look.phase, new=True)
        frames += 1
        return all([s.show(g) for s in sinks])

    def status() -> None:
        nonlocal due_detail, single_clean
        if sidebar is None:
            return
        detail = proven(folder.detail, folder.looked_s) if folder.looks else None
        if not detail or not folder.locked:
            clean = None
        elif folder.max_n < 1:
            clean = single_clean
        else:
            clean = estimate(detail, folder.seconds)
        sidebar.status(Status(folder.locked, folder.quality, folder.seconds, lost, cfg.rate_sps,
                              tone, newest, None if detail is None else detail > 0, clean))
        if hasattr(sidebar, "joining"):
            sidebar.joining(post.progress)
        if crop is not None and crop_locked and signal_t >= due_detail:
            due_detail = signal_t + DETAIL_S

            def cut(r: np.ndarray, at=crop.origin) -> np.ndarray:
                return active_view(r, cfg.width, cfg.height, cfg.h_total, cfg.v_total, origin=at)

            folder.look(cut)
            if folder.max_n < 1 and len(singles) == 2 and options is not None and options.stats:
                single_clean = alike(*(inside(cut(np.abs(f))) for f in singles)) or None

    try:
        for pieces, took, gone in _ahead(ridden(), lambda: folder.locked, waiting):
            t0 = came = time.monotonic()
            alive = True
            # Average Disabled: every frame on its own, as a single-frame viewer shows it
            single = folder.locked and folder.max_n < 1
            folder.keep_frames = single
            if not single:
                folder.frames.clear()
            if single and paced and pieces:
                # one frame at a time, drawn between them, so that the work of the beats beneath is
                # spread out too: taking a whole chunk first left a gap four times a second
                # on a clock that runs on from chunk to chunk, a tenth spare to catch up with. What
                # was lost is no time to fill, or every loss would slow the next chunk down
                per = 0.9 * (took - gone) / len(pieces)
                sched = t0 if sched is None else max(t0 - 1.0, min(t0, sched + took))
                for i, p in enumerate(pieces):
                    folder.take([p])
                    if folder.frames and alive and time.monotonic() - drawn >= max(per, draw_s):
                        f = folder.frames[-1]       # the newest: one that waited is old news
                        folder.frames.clear()
                        t1 = time.monotonic()
                        alive = draw(f) and alive
                        drawn = time.monotonic()
                        draw_s += (drawn - t1 - draw_s) * 0.1
                    wait = sched + (i + 1) * per - time.monotonic()
                    if wait > 0:                    # as the screen sent them, not in bursts
                        time.sleep(wait)
                folder.frames.clear()
            else:
                folder.take(pieces)
            signal_t += took
            # as a share of the last ten seconds. What was missed before the first piece is no loss
            lost += (gone / took - lost) * min(1.0, took / 10) if frames else 0.0
            alive = alive_now() and alive
            look = getattr(sidebar, "look", None)
            post.tick(folder, signal_t, folder.start.rider.tone if folder.locked else tone,
                      look is not None and look.phase)
            img = folder.picture() if signal_t >= due - 0.5 * chunk_s else None
            if img is not None and single:          # only where the page sits, and the sidebar
                if crop is None or signal_t >= due_crop:
                    crop = crop or BlankingFinder(img.shape, h_blank, cfg.v_total - cfg.height, *place)
                    crop.look(img)
                    due_crop = signal_t + cfg.crop_every_s
                img = None
                status()
                due = max(due + cfg.refresh_s, signal_t - 0.5 * chunk_s)
            if img is not None:
                shown, before = post.clean(img, signal_t), last
                if cfg.crop:
                    if crop is None or not folder.locked or not crop_locked or signal_t >= due_crop:
                        if not crop_locked:        # before the lock every raster may start elsewhere
                            crop = BlankingFinder(img.shape, h_blank, cfg.v_total - cfg.height, *place)
                            crop_locked = folder.locked
                        crop.look(img)
                        due_crop = signal_t + cfg.crop_every_s
                    y, x = crop.origin
                    last = post.view(shown, crop.origin, signal_t) if post.joining else \
                        active_view(finer(shown, more), cfg.width, cfg.height, cfg.h_total,
                                    cfg.v_total, origin=(y, x * more - more // 2))
                else:
                    last = finer(shown, more)
                for s in sinks:
                    if hasattr(s, "redraw"):
                        s.redraw = grey
                if g is None or last is not before:       # a joined one stays for a while
                    g = grey(look is not None and look.phase, new=True)
                status()
                alive = all([s.show(g) for s in sinks]) and alive
                frames += 1
                due = max(due + cfg.refresh_s, signal_t - 0.5 * chunk_s)
            while single and folder.frames and alive:     # read flat out: every one
                alive = draw(folder.frames.popleft()) and alive
            busy += time.monotonic() - t0
            sys.stderr.write(f"\r[{signal_t:6.1f}s] {'locked   ' if folder.locked else 'searching'}  "
                             f"sure {100 * folder.quality:3.0f}%  averaging {folder.seconds:4.1f} s  "
                             f"dropped {getattr(source, 'dropped_s', 0.0):.1f}s  "
                             f"cpu {100 * busy / max(time.monotonic() - wall, 1e-9):4.0f}%  "
                             f"views {frames}   ")
            sys.stderr.flush()
            if not alive or (max_seconds is not None and signal_t >= max_seconds):
                break
            if stop is not None and stop(folder):
                break
    finally:
        post.close()
    sys.stderr.write("\n")
    return folder


def sidebar_of(sinks: list):
    """The sidebar of the first window that has one."""
    return next((s.sidebar for s in sinks if getattr(s, "sidebar", None) is not None), None)


def _ahead(items, ready, meanwhile=None, depth: int = 3):
    """The same items, made on a second thread: one at a time, and from when ready() says so up to
    `depth` ahead, so that two cores share the work. What is left of those when the caller stops is
    lost. meanwhile: called all the time while there is nothing to do yet, so that a window answers at
    once; ends it all by returning False."""
    made: queue.SimpleQueue = queue.SimpleQueue()
    wanted, done, end = threading.Semaphore(1), threading.Event(), object()

    def work() -> None:
        try:
            for _ in iter(wanted.acquire, None):
                if done.is_set():
                    return
                item = next(items, end)
                made.put((item, None))
                if item is end:
                    return
        except BaseException as e:      # raised again where the items are used
            made.put((end, e))

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    alone = False
    try:
        while True:
            try:
                item, error = made.get(timeout=None if meanwhile is None else WAIT_S)
            except queue.Empty:
                if not meanwhile():
                    return
                continue
            if error is not None:
                raise error
            if item is end:
                return
            yield item
            wanted.release()
            if not alone and ready():
                alone = True
                wanted.release(depth)
    finally:
        done.set()
        wanted.release()
        worker.join(2)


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
