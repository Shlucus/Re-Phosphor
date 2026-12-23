"""`rephos live` with nothing typed in: find the screens, pick one, stay with it.

The finder (rephos.live.scan) lists every screen it can hear. The chosen one is measured at each
multiple of its clock and shown where its picture is best. While it is shown, its signal is watched:
when it fades, as it does when the antenna moves, the frequency and gain are picked again for the
same screen, recognised by its clock."""

from __future__ import annotations

import queue
import sys
import threading
import time
from dataclasses import replace

import numpy as np

from rephos.live.run import LiveConfig, run_clear
from rephos.live.scan import SURE, Finder, Screen


def describe(s: Screen) -> str:
    t = s.timing
    where = f"{s.best.freq_hz / 1e6:.1f} MHz"
    size = " or ".join([s.name, *s.others])
    text = f"{size}  {t.refresh_hz:.2f} Hz  clock {s.ppm:+.1f} ppm  signal {s.score:.0f}  at {where}"
    if s.best.detail is not None:
        wait = s.seconds_to_clear
        clear = f"clear in about {max(1, wait):.0f} s"
        if wait > 120:
            clear = "too weak here" if s.score < SURE else \
                "not found: too weak, an empty page or copy-protected video"
        elif s.best.detail < 1:             # little enough to be the frame around an empty page
            clear = "maybe " + clear
        text += f"  picture {clear}"
    return text


class Watch:
    """Decides from the strength of the leak's tone when it is time to pick again."""

    FADE = 0.4          # of its usual strength
    PATIENCE_S = 4.0    # noise bursts pass by themselves
    LOCK_S = 20.0       # long enough for a lock on anything that can be shown

    def __init__(self, clock=time.monotonic) -> None:
        self.clock = clock
        self.hold = 10.0                # seconds between two picks, doubled when picking didn't help
        self.start()

    def start(self) -> None:
        self.began = self.locked = self.clock()
        self.usual = 0.0
        self.faint_since: float | None = None

    def again(self, folder) -> str:
        """Why to pick again, or an empty string."""
        now = self.clock()
        if not folder.locked:
            late = now - self.locked > max(self.LOCK_S, self.hold)
            return "no picture yet" if late else ""
        self.locked = now
        rider = folder.start.rider
        strength = max(rider.level, 0.0) / max(rider.noise, 1e-30)
        if now - self.began < 3.0 or self.usual == 0.0:
            self.usual = max(self.usual, strength)
            return ""
        if strength > self.FADE * self.usual:
            self.faint_since = None
            self.usual += (strength - self.usual) * 0.02
            return ""
        if self.faint_since is None:
            self.faint_since = now
        if now - self.faint_since > self.PATIENCE_S and now - self.began > self.hold:
            return "the signal faded"
        return ""

    def picked(self, better: bool) -> None:
        self.hold = 10.0 if better else min(120.0, 2 * self.hold)
        self.start()


class Keys:
    """Lines typed in the terminal, without waiting for them."""

    def __init__(self) -> None:
        self.lines: queue.Queue[str] = queue.Queue()
        self.typed = sys.stdin is not None and sys.stdin.isatty()
        if self.typed:
            threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in sys.stdin:
            self.lines.put(line.strip())

    def number(self, wait_s: float = 0.0) -> int | None:
        try:
            line = self.lines.get(timeout=wait_s) if wait_s else self.lines.get_nowait()
        except queue.Empty:
            return None
        return int(line) if line.isdigit() else None


def choose(screens: list[Screen], keys: Keys, log, wait_s: float = 15.0) -> int | None:
    """The list, and the place in it that the user typed. None: nothing typed."""
    log(f"{len(screens)} screen{'s' if len(screens) > 1 else ''} in reach:")
    for i, s in enumerate(screens, 1):
        log(f"  {i}  {describe(s)}")
    if keys.typed and len(screens) > 1:
        log(f"type a number and Enter, or wait {wait_s:.0f} s for the first one with a picture. "
            "Later too, to change to another screen")
        n = keys.number(wait_s)
        if n and n <= len(screens):
            return n - 1
    return None


PICTURE = 0.25          # detail that says picture: other devices mostly stay under half of it


def with_a_picture(finder: Finder, screens: list[Screen], log) -> int:
    """The first screen with a clear picture, or else the clearest. The strongest signal
    can be an empty page, a protected video or a device that is no screen at all."""
    for i, s in enumerate(screens):
        if finder.survey(s) and (s.best.detail or 0.0) >= PICTURE:
            return i
        if i + 1 < len(screens):
            log(f"\nno clear picture on {s.name}, trying {screens[i + 1].name}")
    return min(range(len(screens)), key=lambda i: screens[i].seconds_to_clear)


def config_for(s: Screen, base: LiveConfig, rate_sps: float) -> LiveConfig:
    t = s.timing
    return replace(base, rate_sps=rate_sps, pixel_clock_hz=s.pixel_clock_hz, width=t.width,
                   height=t.height, h_total=t.h_total, v_total=t.v_total)


def fit(sinks: list, s: Screen) -> None:
    """Windows and pictures in the shape of the screen, which nobody knew when they were opened."""
    shape = s.timing.height / s.timing.width
    for sink in sinks:
        if getattr(sink, "scale_w", None):
            sink.scale_h = round(sink.scale_w * shape)
        elif isinstance(getattr(sink, "size", None), tuple) and hasattr(sink, "root"):
            sink.size = (sink.size[0], round(sink.size[0] * shape))


def run_auto(finder: Finder, sinks: list, base: LiveConfig | None = None, max_s: float = 30.0,
             max_seconds: float | None = None, pick: int | None = None, log=None,
             everything: bool = False, first: bool = False) -> Screen | None:
    """pick: number of the screen in the list, from 1 (default: ask, or take the first one with a
    picture). first: show the first screen found at once, without a search for the others."""
    log = log or (lambda m: print(m, flush=True))
    radio, base, keys = finder.radio, base or LiveConfig(), Keys()

    def alive() -> bool:
        return all([not hasattr(s, "poll") or s.poll() for s in sinks])

    def progress(m: str) -> None:
        sys.stderr.write(f"\r{m:70s}")
        sys.stderr.flush()
        if not alive():
            raise KeyboardInterrupt          # window closed while looking around

    finder.log = progress

    def search() -> list[Screen]:
        log("looking for screens...")
        finder.screens = []
        out = finder.sweep(everything=everything,
                           found=lambda s: log(f"\nfound {s.name} ({s.ppm:+.1f} ppm)"))
        sys.stderr.write("\n")
        return out

    def nearest() -> list[Screen]:
        """The first screen with a picture, or else all there are, the clearest first."""
        log("looking for screens...")
        seen: list[Screen] = []
        while (s := finder.another()) is not None:
            log(f"\nfound {s.name} ({s.ppm:+.1f} ppm)")
            if finder.survey(s) and (s.best.detail or 0.0) >= PICTURE:
                log("\nthere may be more screens: --full-search lists them all first")
                return [s]
            seen.append(s)
            log(f"\nno clear picture on {s.name}, looking further")
        return sorted(seen, key=lambda s: s.seconds_to_clear)

    known = first and not pick and not everything       # known: it was just measured
    screens = nearest() if known else search()
    if not screens:
        log("no screen found. Move the antenna closer to the screen's cable, or say what it is "
            "with --mode and where it leaks with --freq.")
        return None
    at = 0 if known else min(pick, len(screens)) - 1 if pick else choose(screens, keys, log)
    if at is None and len(screens) > 1:
        at, known = with_a_picture(finder, screens, log), True
    at = at or 0

    end = None if max_seconds is None else time.monotonic() + max_seconds
    watch = Watch()
    before: tuple[int, float] | None = None
    while True:
        s = screens[at]
        heard = known or finder.survey(s)
        known = False
        sys.stderr.write("\n")
        if not heard:
            log(f"can't hear {s.name} any more, looking again")
            if end is not None and time.monotonic() > end:
                return s
            continue
        now = (s.best.harmonic, s.best.gain_db)
        watch.picked(better=now != before)
        before = now
        log(f"showing {describe(s)}, gain {s.best.gain_db:.0f}")
        fit(sinks, s)
        start = None
        if finder.last is not None and finder.last[0] is s.best and radio.freq_hz == s.best.freq_hz:
            start = s.best.tone_hz, finder.last[1]      # still tuned in: carry on from there
        else:
            radio.tune(s.best.freq_hz, s.best.gain_db)
        finder.last = None
        why: list[str] = []

        def stop(folder, why=why, at=at, watch=watch) -> bool:
            n = keys.number()
            if n and n <= len(screens) and n - 1 != at:
                why[:] = ["other", str(n)]
            else:
                reason = watch.again(folder)
                if reason:
                    why[:] = [reason]
            return bool(why)

        left = None if end is None else max(0.0, end - time.monotonic())
        run_clear(config_for(s, base, radio.rate_sps), radio, sinks, radio.freq_hz, max_s=max_s,
                  max_seconds=left, log=log, stop=stop, start=start)
        if not why:
            return s                         # window closed, time is up, or the radio stopped
        if why[0] == "other":
            at, before = int(why[1]) - 1, None
            watch = Watch()
        else:
            log(f"{why[0]}: picking the frequency again")


def previews(finder: Finder, screens: list[Screen], seconds: float = 4.0) -> list[np.ndarray]:
    """A small picture of each screen, from its best frequency, to tell them apart by eye."""
    out = []
    for s in screens:
        keep: list[np.ndarray] = []

        class Last:
            def show(self, g: np.ndarray, keep=keep) -> bool:
                keep[:] = [g]
                return True

        finder.radio.tune(s.best.freq_hz, s.best.gain_db)
        run_clear(config_for(s, LiveConfig(), finder.radio.rate_sps), finder.radio, [Last()],
                  finder.radio.freq_hz, max_seconds=seconds, log=lambda m: None)
        out.append(keep[0] if keep else np.zeros((s.timing.height, 8), np.uint8))
    return out
