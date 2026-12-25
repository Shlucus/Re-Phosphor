"""What the live view does on top of its picture, when the user has it turned on (rephos.live.options):
slice joining while the page stands still, motion following, FoldNet. The heavy parts run on a thread
of their own at low priority, so the window keeps answering; the picture goes on meanwhile."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable

import numpy as np

from rephos.live.folder import active_view
from rephos.live.join import Blend, Hopper, frame_rate, join, spectrum

ROUNDS = 4                  # of slice joining on one still page: each makes the outer detail clearer
BETWEEN_S = 15.0            # of still page between two rounds
AGAIN_S = 10.0              # after the page changed, before the next round
QUIET_S = 6.0               # after the radio came back: the tuner settles, its tone looks weaker
STILL_S = 8.0               # averaged this long, and nothing moved: worth a round
SURE = 0.5                  # folder quality worth a round
RESTORE_EVERY_S = 1.0       # FoldNet at most this often
CHANGED = 0.03              # share of the page that started again: it is not the same page (noise
                            # alone restarts about 1 %)
REDRAW_S = 1.0              # the joined picture follows the live one this often


def _low_priority() -> None:
    try:
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
    except (AttributeError, OSError):
        pass


class Worker:
    """One job at a time on its own thread; the newest result waits to be taken."""

    def __init__(self) -> None:
        self.thread: threading.Thread | None = None
        self.result = None
        self.error: BaseException | None = None

    @property
    def idle(self) -> bool:
        return self.thread is None or not self.thread.is_alive()

    def run(self, job: Callable[[], object]) -> None:
        def work() -> None:
            _low_priority()
            try:
                self.result = job()
            except Exception as e:      # shown to the user, the live view goes on
                self.error = e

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
        self.hopper = Hopper(source, freq_hz, cfg.rate_sps) if getattr(source, "can_hop", False) \
            else None
        self.joiner, self.aligner, self.restorer = Worker(), Worker(), Worker()
        self.aligning = False
        self.blend = Blend()
        self.started = 0                            # rounds begun on this page
        self.joined: np.ndarray | None = None       # the joined raster, on top of the live one
        self.drawn_at = -1e9
        self.pending: np.ndarray | None = None      # joined, waiting for the page to settle again
        self.next_round = 0.0
        self.model = None
        self.restored: np.ndarray | None = None
        self.restored_at = -1e9

    def on(self, key: str) -> bool:
        if self.options is None:
            from rephos.live.options import BY_KEY
            return BY_KEY[key].on
        return getattr(self.options, key)

    # -- the radio's thread -----------------------------------------------------------------------

    def route(self, b: bytes, at: int, gap: int) -> bool:
        return self.hopper is None or self.hopper.route(b, at, gap)

    # -- the window's thread ----------------------------------------------------------------------

    def tick(self, folder, signal_t: float, tone_hz: float, phase: bool) -> None:
        """After every piece of signal: start a round, take what the threads finished, and forget the
        joined picture once the page changed."""
        folder.follow = self.on("follow")
        if self.hopper is None:
            return
        if self.hopper.busy:                    # nothing came from the band: no fade to act on
            folder.quiet_until = time.monotonic() + QUIET_S
        wanted = self.on("join") and not phase
        still = folder.locked and folder._settled() and folder.quality > SURE \
            and folder.seconds >= STILL_S
        if self.blend.rounds and (not wanted or folder.resets > CHANGED):
            self._forget()
            self.next_round = signal_t + AGAIN_S
            self.say("page changed: back to the live picture" if wanted else "")
        if not wanted:
            self.hopper.stop()
            self.pending = None
            return
        if still and self.started < ROUNDS and not self.hopper.busy and self.joiner.idle \
                and not self.aligning \
                and self.pending is None and self.hopper.slices is None \
                and signal_t >= self.next_round:
            self.started += 1
            self.hopper.begin()
            self.next_round = signal_t + BETWEEN_S
            self.say(f"slice joining {self.started}/{ROUNDS}: listening beside the band...")
        slices = self.hopper.slices
        if slices is not None:
            self.hopper.slices = None
            if len(slices) == len(self.hopper.plan):
                frame_hz = frame_rate(self.freq, tone_hz, self.harmonic, self.cfg.h_total,
                                      self.cfg.v_total)
                self.joiner.run(lambda: self._join(slices, frame_hz))
        for w in (self.joiner, self.aligner):
            if w.error is not None:
                self.say(f"slice joining failed: {w.error}")
                w.error = None
        frame = self.joiner.take()
        if frame is not None:
            self.pending = frame
        if self.pending is not None and folder.resets > CHANGED:
            self.pending = None                 # the page changed while it was being joined
            self.say("page changed: back to the live picture")
        if self.pending is not None and still and self.aligner.idle:
            frame, self.pending, blend = self.pending, None, self.blend
            live = folder.picture().copy()
            self.aligner.run(lambda: (blend, blend.align(frame, live)))
            self.aligning = True
        if self.aligning and self.aligner.idle:
            self.aligning = False
            done = self.aligner.take()
            if done is not None and done[0] is self.blend:      # not from a page since changed
                if done[1] is None:
                    self.say("slice joining: the slices did not fit, live picture kept")
                else:
                    self.blend.take(*done[1])
                    self.drawn_at = -1e9
                    self.say(f"sharper picture: {self.blend.rounds} round(s) of 3 slices joined")
        if self.blend.rounds and signal_t - self.drawn_at >= REDRAW_S:
            self.joined = self.blend.picture(folder.picture())
            self.drawn_at = signal_t

    def _forget(self) -> None:
        self.blend, self.joined, self.pending, self.started = Blend(), None, None, 0

    def _join(self, slices, frame_hz: float) -> np.ndarray:
        cfg = self.cfg
        per_line = max(8, round(cfg.rate_sps / cfg.nominal_line_rate))
        first = spectrum(slices[0], cfg.rate_sps, frame_hz, cfg.v_total, per_line)
        rest = [spectrum(s, cfg.rate_sps, frame_hz, cfg.v_total, per_line, ppm=first.ppm)
                for s in slices[1:]]
        return join([first, *rest], cfg.v_total, per_line, cfg.rate_sps)

    def view(self, raster_cols: int, origin: tuple[int, int]) -> np.ndarray:
        """The joined picture, cut out like the live one (origin: in bins of the live raster)."""
        cfg = self.cfg
        k = self.joined.shape[1] / raster_cols
        # as the live view does it with finer(): bin x is at x * k, the cut starts half a bin early
        return active_view(self.joined, cfg.width, cfg.height, cfg.h_total, cfg.v_total,
                           origin=(origin[0], int(round(origin[1] * k)) - int(k) // 2))

    def restore(self, grey: np.ndarray, signal_t: float) -> np.ndarray:
        """FoldNet's picture of `grey`, once there is one (it comes a little later), else grey."""
        if not self.on("foldnet"):
            self.restored = None
            return grey
        if self.restorer.error is not None:
            self.say(f"FoldNet failed: {self.restorer.error}")
            self.restorer.error = None
            if self.options is not None:
                self.options.set("foldnet", False)
            return grey
        out = self.restorer.take()
        if out is not None:
            self.restored = (np.clip(out, 0, 1) * 255).astype(np.uint8)
        if self.restorer.idle and signal_t - self.restored_at >= RESTORE_EVERY_S:
            self.restored_at = signal_t
            strength = grey.astype(np.float32)[None] / 255
            self.restorer.run(lambda: self._restore(strength, grey.shape[1]))
        r = self.restored
        return r if r is not None and r.shape == grey.shape else grey

    def _restore(self, strength: np.ndarray, width: int) -> np.ndarray:
        if self.model is None:
            import torch

            from rephos.live.options import foldnet_model
            from rephos.restore.foldnet import load_foldnet
            self.model = load_foldnet(foldnet_model(), "cuda" if torch.cuda.is_available() else "cpu")
        from rephos.restore.foldnet import restore_slices
        return restore_slices(self.model, strength, self.cfg.width / strength.shape[2], width)

    def close(self) -> None:
        if self.hopper is not None:
            self.hopper.finish()


def wait_idle(post: Post, seconds: float = 30.0) -> None:
    """For tests: until the join thread is done."""
    end = time.monotonic() + seconds
    while not (post.joiner.idle and post.aligner.idle) and time.monotonic() < end:
        time.sleep(0.01)
