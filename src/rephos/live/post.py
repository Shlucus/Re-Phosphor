"""What the live view does on top of its picture, when the user has it turned on (rephos.live.options):
slice joining while the page stands still, motion following, FoldNet. The heavy parts run on a thread
of their own at low priority, so the window keeps answering; the picture goes on meanwhile."""

from __future__ import annotations

import math
import os
import threading
import time
from collections.abc import Callable
from functools import partial

import numpy as np

from rephos.live.folder import active_view
from rephos.live.join import EDGE, Blend, Hopper, Pool, frame_rate, join, spectrum, usable

AGAIN_S = 10.0              # after the page changed, before the next round
WIDE_SPS = 6e6              # from here on joining never starts by itself
QUIET_S = 6.0               # after the radio came back: the tuner settles, its tone looks weaker
SURE = 0.5                  # folder quality worth a round
CLEAN_EVERY_S = 3.0         # FoldNet cleans the average this often (it changes slowly)
STALE = 0.15                # the average changed this much since: FoldNet's last noise is not for it
SHARE = 4.0                 # FoldNet waits this many times as long as it took
# how much of FoldNet's cleaning to take, by the share of noise in the average: measured on 42 real
# recordings at 7 distances and 4 screen modes, judged by a half of the signal it never saw
SHARES = (0.005, 0.014, 0.025, 0.045, 0.07, 0.12)
STRENGTH = (0.4, 0.75, 0.8, 0.85, 0.95, 1.0)
LITTLE = 0.05               # share of noise below which FoldNet is not run at all
CHANGED = 0.03              # share of the page that started again: it is not the same page (noise
                            # alone restarts about 1 %)
GIVE_UP_S = 60.0            # Join now waits this long for a still, clear screen, then says why not
STILL = 0.01                # a page with less of it changing is still (live: a still page 0.13 %,
                            # scrolling 8 % or more; one noisy spot used to stop joining)
CHANGED_S = 0.5             # ... for this long: a single beat may reach 5-15 % now and then
DOUBT_S = 3.0               # after the page looked changed, before it is compared with the old one
SAME_PAGE = 0.7             # detail this alike to when joining began: still the same page
SLIP_S = 3.0                # after lost samples were put right, only a lost average means a new page
MOSTLY = 0.3                # ... or this much of it at once: a new page (the average starts over)
FAR = 1 / 3             # of the pixel clock: how far beside the band slices are any good, detail of
                        # a pixel and a half. Further out a plain area has a tone of its own (HDMI
                        # sends a few values in turn for one colour): bars all over the picture
AGREE = 0.4                 # how alike the two halves of the high slice must be, averaged over every
                            # pass so far (Pool), for the joined picture to be shown: noise alone
                            # averaged the same way reached 0.27 (28 tries); live at 1.5 ft 0.51-0.89
ALONE = 0.6                 # the same for one pass on its own, when passes are not averaged (live,
                            # good passes 0.87-0.98; lost samples or a busy graphics card 0.39-0.57);
                            # above it a pass counts by how clean it is (Blend.take)


def _low_priority() -> None:
    try:
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
    except (AttributeError, OSError):
        pass


class Worker:
    """One job at a time on its own thread; the newest result waits to be taken. inline: at once, in
    run() itself, so that a signal read faster than it was sent gives the same on every computer."""

    def __init__(self, inline: bool = False) -> None:
        self.inline = inline
        self.thread: threading.Thread | None = None
        self.result = None
        self.error: BaseException | None = None

    @property
    def idle(self) -> bool:
        return self.thread is None or not self.thread.is_alive()

    def run(self, job: Callable[[], object]) -> None:
        def work() -> None:
            if not self.inline:
                _low_priority()
            try:
                self.result = job()
            except Exception as e:      # shown to the user, the live view goes on
                self.error = e

        if self.inline:
            work()
            return
        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()

    def take(self):
        out, self.result = self.result, None
        return out


class Post:
    """cfg: LiveConfig; options: rephos.live.options.Options or None (all as they start); say: tells
    the user a short line."""

    def __init__(self, cfg, source, freq_hz: float, harmonic: int, options, say: Callable[[str], None]
                 ) -> None:
        self.cfg, self.options, self.say = cfg, options, say
        self.harmonic, self.freq = harmonic, freq_hz
        self.source = source
        self.edge = getattr(source, "edge", EDGE)
        self.hopper = self._hopper() if getattr(source, "can_hop", False) else None
        self.rounds = 0                             # asked for on this page: by Join now, or auto
        flat_out = not getattr(source, "realtime", False)
        self.joiner, self.aligner, self.cleaner = Worker(flat_out), Worker(flat_out), Worker()
        self.aligning = False
        self.blend = Blend()
        self.started = 0                            # rounds begun on this page
        self.page: np.ndarray | None = None         # the page's detail when joining began
        self.doubt_at: float | None = None          # since when the page may have changed
        self.skipped = 0                            # ... of them too noisy to keep
        self.changed_at: float | None = None        # since when the page looks changed
        self.why = ""                               # what joining waits for, on the button
        self.seconds_before = 0.0                   # how long the average was at the last tick
        self.slips, self.slip_t, self.slip_seconds = 0, -1e9, 0.0   # last lost samples, and then
        self.waiting_at: float | None = None        # since when Join now waits for it
        self.pending: np.ndarray | None = None      # joined, waiting for the page to settle again
        self.pending_agree = self.aligned_agree = 1.0   # how clean that pass was
        self.next_round = 0.0
        self.model = None
        self.noise: np.ndarray | None = None         # what FoldNet last took away from the average
        self.noise_of: np.ndarray | None = None      # ... and that average
        self.noise_scale = 0.0
        self.noise_share = 1.0                       # of each bin of the average (folder.locked)
        self.still = True                            # the picture stays as it is (tick)
        self.clean_every = CLEAN_EVERY_S
        self.cleaned_at = -1e9

    def on(self, key: str):
        """An option's switch, or a finer setting's value (rephos.live.options)."""
        if self.options is None:
            from rephos.live.options import BY_KEY, SETTING
            return SETTING[key].start if key in SETTING else BY_KEY[key].on
        return getattr(self.options, key)

    def _hopper(self) -> Hopper:
        self.plan_of = self._plan()
        listen_s, step, side = self.plan_of
        return Hopper(self.source, self.freq, self.cfg.rate_sps, listen_s=listen_s, step=step,
                      side=side)

    def _plan(self) -> tuple[float, float, int]:
        """Listening time, slice spacing, slices on each side: no further out than they are good for."""
        step, side = float(self.on("join_step")), int(self.on("join_side"))
        reach = FAR * self.cfg.pixel_clock_hz / self.cfg.rate_sps
        return float(self.on("join_listen_s")), step, max(1, min(side, int((reach - self.edge) / step)))

    # -- the radio's thread -----------------------------------------------------------------------

    def route(self, b: bytes, at: int, gap: int) -> bool:
        return self.hopper is None or self.hopper.route(b, at, gap)

    # -- the window's thread ----------------------------------------------------------------------

    def tick(self, folder, signal_t: float, tone_hz: float, phase: bool) -> None:
        """After every piece of signal: start a round, take what the threads finished, and forget the
        joined picture once the page changed."""
        folder.follow = self.on("follow")
        # FoldNet's noise is only worth finding on a picture that stays as it is for a while
        self.still = folder.locked and _calm(folder) and folder.resets <= CHANGED
        if folder.locked and self.on("foldnet"):    # how much of each bin of the average is still noise
            n2 = float(np.mean(1 / np.maximum(folder.known, 1e-30)))
            self.noise_share = n2 / (n2 + folder.contrast + 1e-30)
        if self.hopper is None:
            return
        # while the radio is away nothing is folded: resets keeps its last value, which is no news
        resets = 0.0 if self.hopper.busy else folder.resets
        if resets <= CHANGED:
            self.changed_at = None
        elif self.changed_at is None:
            self.changed_at = signal_t
        # a new page: much of it starts again at once, and the average starts over
        restarted = folder.seconds + 2.0 < self.seconds_before
        slips = getattr(folder, "slips", 0)
        if slips != self.slips:        # samples lost and put right: the picture jolts for a moment
            self.slips, self.slip_t = slips, signal_t
            self.slip_seconds = max(self.seconds_before, folder.seconds)
        self.seconds_before = folder.seconds
        if signal_t - self.slip_t < SLIP_S:
            # live: a jolt reset 40 % at once and cut 30 s of average to 26 s on a still page
            changed = folder.seconds + 2.0 < 0.5 * self.slip_seconds
            self.changed_at = None
        else:
            changed = restarted or (self.changed_at is not None and (
                signal_t - self.changed_at >= CHANGED_S or resets > MOSTLY))
        if self.page is not None and folder.locked and (changed or self.doubt_at is not None):
            # only a page that looks different ends joining: lost samples, a blink or a small
            # update can restart much of the average and still leave the same page. The average
            # is given a moment to build up again before the two are compared
            if self.doubt_at is None:
                self.doubt_at = signal_t
            if signal_t - self.doubt_at < DOUBT_S:
                changed = False
            else:
                changed = _alike(_detail(folder.picture()), self.page) < SAME_PAGE
                self.doubt_at = self.changed_at = None
        if self.hopper.busy:                    # nothing came from the band: no fade to act on
            folder.quiet_until = time.monotonic() + QUIET_S
        wanted = bool(self.on("join"))         # in the Strength view and the Phase view alike
        still = self.doubt_at is None and folder.locked and _calm(folder) and folder.quality > SURE \
            and folder.seconds >= float(self.on("join_still_s"))
        rounds = int(self.on("join_rounds"))
        # the picture stands still for seconds while the radio listens elsewhere. A wide one has most of
        # the detail anyway: there only a press of Join now is worth that (live: 29 times in an hour)
        manual = self.on("join_mode") == "Manual" or self.cfg.rate_sps >= WIDE_SPS
        need = float(self.on("join_still_s"))
        if not folder.locked:
            self.why = "No picture"
        elif folder.quality <= SURE:
            self.why = "Too faint"
        elif folder.moving > STILL or folder.layer is not None:
            self.why = "Screen moving"
        elif folder.seconds < need or not _calm(folder):
            self.why = f"Starts in {max(1, math.ceil(need - folder.seconds))} s"
        elif signal_t < self.next_round:
            self.why = f"Next in {math.ceil(self.next_round - signal_t)} s"
        else:
            self.why = ""
        if self.options is not None and self.options.take("join"):          # Join now
            if not wanted:
                self.say("turn on Slice joining first")
            else:
                self.rounds = self.started + rounds
                self.next_round = 0.0
                if not still:
                    self.say("joining starts as soon as the screen is still...")
        if not manual:
            self.rounds = max(self.rounds, rounds)
        if not self.hopper.asked and self._plan() != self.plan_of:
            self.hopper = self._hopper()                # times changed in Advanced settings
        busy = self.pending is not None or self.aligning or not self.joiner.idle
        if (self.blend.rounds or busy) and (not wanted or changed):
            self._forget()
            self.next_round = signal_t + AGAIN_S
            if wanted:
                self.say("page changed: back to the live picture")
        if not wanted:
            self.hopper.stop()
            self.pending = None
            return
        waiting = self.started < self.rounds and not self.hopper.asked and self.joiner.idle \
            and self.pending is None and not self.aligning and self.why != ""
        if not waiting or not manual:
            self.waiting_at = None
        elif self.waiting_at is None:
            self.waiting_at = signal_t
        elif signal_t - self.waiting_at >= GIVE_UP_S and not self.why.startswith(("Starts", "Next")):
            self.rounds, self.waiting_at = self.started, None
            self.say({"No picture": "joining stopped: no picture for a minute",
                      "Too faint": "joining stopped: the picture is too faint, try the antenna "
                                   "closer to the cable",
                      "Screen moving": "joining stopped: the screen kept moving; it needs a still "
                                       "page"}[self.why])
        if still and self.started < self.rounds and not self.hopper.asked and self.joiner.idle \
                and not self.aligning \
                and self.pending is None and self.hopper.slices is None \
                and signal_t >= self.next_round:
            self.started += 1
            if self.page is None:
                self.page = _detail(folder.picture())
            self.hopper.begin()
            # by hand: one round after the other; on its own: the wait set for it
            self.next_round = signal_t + (0.0 if manual else float(self.on("join_between_s")))
            self.say(f"joining pass {self.started} of {self.rounds}: listening beside the band...")
        slices = self.hopper.slices
        if slices is not None:
            self.hopper.slices = None
            if len(slices) == len(self.hopper.plan):
                frame_hz = frame_rate(self.freq, tone_hz, self.harmonic, self.cfg.h_total,
                                      self.cfg.v_total)
                n, blend = self.started, self.blend
                self.joiner.run(lambda: (n, blend, *self._join(blend, slices, frame_hz)))
            else:
                self.skipped += 1
                if self.started:
                    self.say(f"joining pass {self.started} skipped: the radio lost samples")
        for w in (self.joiner, self.aligner):
            if w.error is not None:
                self.say(f"slice joining failed: {w.error}")
                w.error = None
        done = self.joiner.take()
        if done is not None and done[1] is self.blend:          # not from a page since changed
            n, _, frame, agree = done
            if agree < self.least:
                self.skipped += 1
                self.say(f"joining pass {n}: still too noisy ({agree:.2f}), kept for the next one"
                         if self.averaging else f"joining pass {n} skipped: too noisy ({agree:.2f})")
            else:
                self.pending = frame
                self.pending_agree = agree
        if self.pending is not None and changed:
            self.pending = None                 # the page changed while it was being joined
            self.say("page changed: back to the live picture")
        if self.pending is not None and still and self.aligner.idle:
            frame, self.pending, blend = self.pending, None, self.blend
            self.aligned_agree = self.pending_agree
            live = folder.picture().copy()
            self.aligner.run(lambda: (blend, blend.align(frame, live)))
            self.aligning = True
        if self.aligning and self.aligner.idle:
            self.aligning = False
            done = self.aligner.take()
            if done is not None and done[0] is self.blend:      # not from a page since changed
                if done[1] is None:
                    self.skipped += 1
                    self.say("slice joining: the slices did not fit, live picture kept")
                else:
                    self.blend.take(*done[1], agree=self.aligned_agree,
                                    alone=self.blend.pool is not None)
                    n = self.blend.rounds
                    self.say(f"sharper picture: {n} pass{'es' if n > 1 else ''} joined")

    def _forget(self) -> None:
        self.blend, self.pending, self.started = Blend(), None, 0
        self.page = self.doubt_at = None
        self.skipped = 0
        self.rounds = 0                         # a new page: Join now is asked for again
        if self.hopper is not None:
            self.hopper.stop()                  # what it hears now is from the old page

    @property
    def progress(self) -> str:
        """What joining is doing, shown on the Join now button: "" when nothing was asked for."""
        if self.hopper is None or not self.on("join"):
            return ""
        working = self.hopper.asked or self.hopper.slices is not None or not self.joiner.idle \
            or self.pending is not None or self.aligning
        if self.started < self.rounds or working:
            if not working and self.why:
                return self.why
            if not self.started:
                return "Waiting..."
            return f"Joining {self.started} of {self.rounds}"
        if self.started:
            return "Join more"
        return ""

    def _join(self, blend: Blend, slices, frame_hz: float) -> tuple[np.ndarray | None, float]:
        """The pass added to the page's others (blend.pool), all of them joined, and how alike the
        halves of the best slice beside the band were; no frame while that is too little to show."""
        cfg = self.cfg
        per_line = max(8, round(cfg.rate_sps / cfg.nominal_line_rate))
        heard = partial(spectrum, rate=cfg.rate_sps, frame_hz=frame_hz, v_total=cfg.v_total,
                        per_line=per_line, edge=self.edge)
        first = heard(slices[0])
        rest = [heard(s, ppm=first.ppm) for s in slices[1:]]
        spectra = [first, *rest]
        if self.averaging:
            if blend.pool is None:
                blend.pool = Pool(cfg.v_total, per_line, cfg.rate_sps)
            spectra = blend.pool.add(spectra)
        agree = max(s.agree for s in spectra[1:3])
        good = usable(spectra, self.least)
        if len(good) < 2:
            return None, agree
        return join(good, cfg.v_total, per_line, cfg.rate_sps, edge=self.edge), agree

    @property
    def averaging(self) -> bool:
        return self.on("join_average") != "Off"

    @property
    def least(self) -> float:
        """How alike a slice's halves must be for it to be joined."""
        # by chance, halves with more values are less alike: noise alone reached 0.17 at 2.5 MS/s, 0.06
        # at 8 and 0.04 at 16. And the slices of a fast radio lie further out, where a page is fainter
        wide = min(1.0, math.sqrt(2.5e6 / self.cfg.rate_sps))
        return (AGREE if self.averaging else ALONE) * wide

    @property
    def joining(self) -> bool:
        return self.blend.rounds > 0

    def detail(self, img: np.ndarray, origin: tuple[int, int]) -> np.ndarray | None:
        """The live raster img with the joined detail, cut out like the live one (origin: in bins of
        img). None while nothing is joined. Runs on the drawing thread, beside tick()."""
        cfg, blend = self.cfg, self.blend
        if not blend.rounds:
            return None
        joined = blend.picture(img)
        k = joined.shape[1] / img.shape[1]
        # as the live view does it with finer(): bin x is at x * k, the cut starts half a bin early
        at = origin[0], int(round(origin[1] * k)) - int(k) // 2
        return active_view(joined, cfg.width, cfg.height, cfg.h_total, cfg.v_total, origin=at)

    def clean(self, img: np.ndarray, signal_t: float) -> np.ndarray:
        """img with FoldNet's cleaning, once there is one. FoldNet runs on its own thread every few
        seconds; in between, what it took away from the average then is taken away from the
        average now, so the picture still follows the screen."""
        if not self.on("foldnet"):
            self.noise = None
            return img
        if self.cleaner.error is not None:
            self.say(f"FoldNet failed: {self.cleaner.error}")
            self.cleaner.error = None
            self.noise = None
            if self.options is not None:
                self.options.set("foldnet", False)
            return img
        done = self.cleaner.take()
        if done is not None:
            self.noise, self.noise_of, took = done
            self.noise_scale = float(np.linalg.norm(self.noise_of - self.noise_of.mean()))
            # never more than about a quarter of one core, however slow the computer
            self.clean_every = max(CLEAN_EVERY_S, SHARE * took)
        if self.noise_share < LITTLE:          # clean enough already: FoldNet would only smooth
            self.noise = None
            return img
        if self.still and self.cleaner.idle and signal_t - self.cleaned_at >= self.clean_every:
            self.cleaned_at = signal_t
            z = img.copy()
            self.cleaner.run(lambda: self._noise(z))
        n, of = self.noise, self.noise_of
        if n is None or n.shape != img.shape:
            return img
        # after a page change, a jump, scrolling or a new start the noise found then is not the
        # noise now: taking it away would stamp the old page into the picture
        # (measured on the picture, without the level that is the same everywhere)
        if np.linalg.norm(img - of - (img.mean() - of.mean())) > STALE * self.noise_scale:
            self.noise = None
            self.cleaned_at = -1e9               # find it again once the picture stands still
            return img
        # all of it while the picture is young or weak, less and less as the average gets clean
        return img - np.float32(np.interp(self.noise_share, SHARES, STRENGTH)) * n

    def _noise(self, z: np.ndarray) -> np.ndarray:
        if self.model is None:
            from rephos.live.options import foldnet_model
            from rephos.restore.foldclean import load
            self.model = load(foldnet_model())
        from rephos.restore.foldclean import clean
        took = time.perf_counter()
        out = clean(self.model, z)
        return z - out, z, time.perf_counter() - took

    def close(self) -> None:
        if self.hopper is not None:
            self.hopper.finish()


def wait_idle(post: Post, seconds: float = 30.0) -> None:
    """For tests: until the join thread is done."""
    end = time.monotonic() + seconds
    while not (post.joiner.idle and post.aligner.idle) and time.monotonic() < end:
        time.sleep(0.01)


def _calm(folder) -> bool:
    """The page stands still enough to join: under STILL of it changing (one noisy spot is not a
    moving screen), no layer on top, and the average past its first looks."""
    return folder.moving <= STILL and folder.layer is None and folder.beats > 2 * folder.LOOKS


def _detail(raster: np.ndarray) -> np.ndarray:
    """What is on the page, not the even blanking: the change from each spot to the next."""
    a = np.abs(raster).astype(np.float32)
    return np.diff(a, axis=1)


def _alike(a: np.ndarray, b: np.ndarray) -> float:
    """0..1: how alike two pages' detail is."""
    if a.shape != b.shape:
        return 0.0
    a, b = a - a.mean(), b - b.mean()
    return float(np.vdot(a, b) / np.sqrt(np.vdot(a, a) * np.vdot(b, b) + 1e-30))
