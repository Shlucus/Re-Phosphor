"""Live, waiting or hung: the sign at the start of the stats bar."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest
from test_clear import FREQ, FS, Source, leak
from test_sidebar import Strip, Window, tuning, window  # noqa: F401

from rephos.live import hung, stats
from rephos.live.run import LiveConfig, run_clear
from rephos.live.show import Behind


def test_what_the_sign_says() -> None:
    assert stats.sign(None, 0.0) == ("\u25cf Waiting", stats.AMBER)
    assert stats.sign(0.3, 0.12) == ("\u25cf Live, 0.1 s behind", stats.RED)
    assert stats.sign(0.3, 0.12, recording=True)[0] == "\u25cf Recording"
    assert stats.sign(7.0, 0.12) == stats.sign(7.0, 0.12, True) == ("\u25cf Waiting 7 s", stats.AMBER)


def test_the_delay_is_what_a_picture_had_to_wait() -> None:
    b = Behind()
    assert b.showed(1.0, 5.0) is None                   # nothing heard yet
    b.heard(1.0, 101.0, True)
    assert b.showed(1.0, 101.2) == pytest.approx(0.2)
    b.heard(1.25, 101.95, True)                         # held up for 0.7 s on the way
    assert b.showed(1.25, 102.0) == pytest.approx(0.75, abs=1e-3)
    b.heard(1.5, 101.96, False)                         # the radio is elsewhere: nothing new,
    assert b.showed(1.5, 102.1) is None                 # however often it is drawn


def test_a_delayed_radio_is_told_from_one_in_time() -> None:
    class Late(Source):
        """As a radio sends it, but what comes after the lock is handed on late, and then never."""
        realtime, hold = True, 0.0

        def chunks(self, nbytes: int):
            t0 = time.monotonic()
            for i, b in enumerate(super().chunks(nbytes)):
                end = (i + 1) * nbytes / (2 * FS) + (self.hold if i * nbytes / (2 * FS) > 3.5 else 0)
                time.sleep(max(0.0, t0 + end - time.monotonic()))
                yield b

    class Keep(Window):
        def __init__(self, strip) -> None:
            super().__init__(strip)
            self.late = []

        def live(self, late_s: float) -> None:
            self.late.append(late_s)

    def late(hold: float) -> float:
        source = Late(leak(5.0, 0.0))
        source.hold = hold
        w = Keep(Strip([], pictures=10**6))
        run_clear(LiveConfig(rate_sps=FS), source, [w], FREQ, log=lambda m: None)
        assert len(w.late) > 5
        return float(np.median(w.late[-4:]))

    assert late(0.0) < 0.35
    assert 0.6 < late(0.6) < 1.1


def test_letters_are_rows_of_pixels() -> None:
    rows = hung.letters("Hung 3 s", 14)
    assert rows and all(0 <= y < 14 and n > 0 for _, y, n in rows)
    assert hung.letters("Hung 30 s", 14) != rows


def grab(window, label) -> np.ndarray:  # noqa: F811
    from PIL import ImageGrab

    x, y = label.winfo_rootx(), label.winfo_rooty()
    try:
        im = ImageGrab.grab((x, y, x + label.winfo_width(), y + label.winfo_height()))
    except OSError as e:
        pytest.skip(str(e))
    return np.asarray(im.convert("RGB")).astype(int)


def share_of(im: np.ndarray, colour: int) -> float:
    want = np.array([colour >> 16, colour >> 8 & 255, colour & 255])
    return float((np.abs(im - want).max(-1) < 30).mean())


def turn(window, seconds: float) -> None:  # noqa: F811
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        window.poll()
        time.sleep(0.01)


def test_a_stuck_window_says_so_and_recovers(window) -> None:  # noqa: F811
    bar = window.stats
    window.sidebar.tuned(tuning())
    turn(window, 0.8)
    assert bar.watcher is not None and bar.sign.cget("text") == "\u25cf Waiting"
    window.live(0.1)
    turn(window, 0.6)
    assert "Live" in bar.sign.cget("text")
    bar.watcher.hung_s = 0.3
    time.sleep(1.2)                                     # stuck: nothing of Tk runs
    im = grab(window, bar.sign)
    assert share_of(im, hung.RED) > 0.6 and share_of(im, hung.WHITE) > 0.01
    bar.watcher.hung_s = 60.0
    turn(window, 0.7)
    assert share_of(grab(window, bar.sign), hung.RED) < 0.05
    assert "Waiting" in bar.sign.cget("text")           # nothing new came in all that time


def test_hiding_the_bar_or_closing_ends_the_watch(window) -> None:  # noqa: F811
    turn(window, 0.7)
    first = window.stats.watcher
    window.sidebar.switch_stats()
    assert window.stats.watcher is None and not first._thread.is_alive()
    window.sidebar.switch_stats()
    turn(window, 0.7)
    again = window.stats.watcher._thread
    assert again.is_alive()
    window.close()
    assert not again.is_alive() and window.stats.watcher is None
    assert threading.current_thread() is threading.main_thread()


def test_a_recording_is_not_live(window) -> None:  # noqa: F811
    window.sidebar.tuned(tuning(gain_db=None))
    window.live(0.1)
    turn(window, 0.7)
    assert window.stats.sign.cget("text") == "\u25cf Recording"
